"""Outlier-index cost (research/PLAN_ROUND1.md point 11; hypotheses_alternatives.md 2B):
for unstructured outlier masks holding a fraction p of a matrix's weights, the bits of an
entropy-coded position index against 16 bits per outlier (SpQR's column index; row pointers
left out of both, since they are the same for both).

Selection (top k = round(p * n) weights of the matrix by score):
- "mag":    |w|                      (= magnitude x H_jj with H = I);
- "err3":   d^2, d = w - RTN3g128(w) (= SpQR's d^2 / [H^-1]_jj with H = I);
- with --hdir: "mag_h": w^2 * H_jj; "spqr_h": d^2 / [H^-1]_jj, H damped by 1% of its mean
  diagonal before inversion (GPTQ/SpQR's percdamp = 0.01). d is the RTN 3-bit g128 error,
  not the GPTQ-updated error SpQR uses (an approximation).
Coders (bits): idx16 = 16 k; bound = log2 C(n, k) (one k-subset with no structure); gaps
in row-major and in column-major order, each coded by mpq.entropy_code.encode_positions
(Huffman-coded Elias-gamma lengths + raw bits; really encoded and decoded, decode checked),
plus 1 bit for the order chosen.

    python scripts/outlier_index.py --out results/devbox/ecsq/qwen3-0.6b-base/outliers [--hdir DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecsq_study import (
    TYPES,
    env_info,
    linear_names,
    load_bf16,
    load_hessian,
    model_file,
    mtype,
)

from mpq import ecsq
from mpq import entropy_code as ec

FRACTIONS = [0.002, 0.005, 0.01]


def topk_positions(score, k):
    s = score.reshape(-1)
    idx = np.argpartition(-s, k - 1)[:k] if k < s.size else np.arange(s.size)
    return np.sort(idx)


def code_mask(pos, shape):
    out_, in_ = shape
    n = out_ * in_
    k = len(pos)
    row_e = ec.encode_positions(pos)
    r, c = np.divmod(pos, in_)
    colmajor = np.sort(c * out_ + r)
    col_e = ec.encode_positions(colmajor)
    ok = bool(np.array_equal(ec.decode_positions(row_e), pos)) and bool(
        np.array_equal(ec.decode_positions(col_e), colmajor)
    )
    rb, cb = row_e.size_bits(), col_e.size_bits()
    return {
        "k": k,
        "idx16": 16 * k,
        "bound": ec.log2_binomial(n, k),
        "row_major": rb,
        "col_major": cb,
        "coded": min(rb, cb) + 1,
        "roundtrip_equal": ok,
        "outlier_columns": len(np.unique(c)),
        "outlier_rows": len(np.unique(r)),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--hdir", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = model_file()
    names = linear_names(path)[: a.limit]
    tag = "_weighted" if a.hdir else ""
    (out / f"env_info{tag}.json").write_text(
        json.dumps(
            env_info(a, {"fractions": FRACTIONS, "n_matrices": len(names)}), indent=1
        )
    )
    res = {}
    t0 = time.time()
    for i, nm in enumerate(names):
        W = np.ascontiguousarray(load_bf16(path, nm + ".weight"))
        R, _ = ecsq.rtn_quantize(W, 3)
        d2 = (W - R) ** 2
        scores = {"mag": np.abs(W), "err3": d2}
        if a.hdir:
            try:  # follows H/map.json: k/v share q's input, up shares gate's
                H = load_hessian(a.hdir, nm).astype(np.float64)
            except (FileNotFoundError, KeyError):
                print(f"SKIP {nm}: no H file", flush=True)
                continue
            hd = np.diag(H).copy()
            Hd = H + 0.01 * hd.mean() * np.eye(len(H))
            hinv = np.diag(np.linalg.inv(Hd))
            scores = {
                "mag_h": W * W * hd[None, :].astype(np.float32),
                "spqr_h": d2 / hinv[None, :].astype(np.float32),
            }
        n = W.size
        res[nm] = {"type": mtype(nm), "shape": list(W.shape), "n": n, "masks": {}}
        for crit, sc in scores.items():
            for p in FRACTIONS:
                k = round(p * n)
                m = code_mask(topk_positions(sc, k), W.shape)
                res[nm]["masks"][f"{crit}@{p}"] = m
        print(f"{i + 1}/{len(names)} {nm} {time.time() - t0:.0f} s", flush=True)
    (out / f"outliers{tag}.json").write_text(json.dumps(res))
    # summary: bits per weight of the index, and saving vs 16-bit per 1% of outliers
    crits = sorted({c.split("@")[0] for v in res.values() for c in v["masks"]})
    summ = {
        "all_roundtrip_equal": all(
            m["roundtrip_equal"] for v in res.values() for m in v["masks"].values()
        ),
        "n_matrices": len(res),
        "rows": {},
    }
    for crit in crits:
        for p in FRACTIONS:
            key = f"{crit}@{p}"
            ms = [
                v["masks"][key] | {"n": v["n"], "type": v["type"]} for v in res.values()
            ]
            tot_n = sum(m["n"] for m in ms)
            agg = {
                f: sum(m[f] for m in ms) / tot_n for f in ("idx16", "bound", "coded")
            }
            sav = np.array([(m["idx16"] - m["coded"]) / m["n"] for m in ms])
            ratio = np.array([m["coded"] / m["bound"] for m in ms])
            summ["rows"][key] = {
                "bpw_idx16": agg["idx16"],
                "bpw_bound_random": agg["bound"],
                "bpw_coded": agg["coded"],
                "saving_bpw_all": agg["idx16"] - agg["coded"],
                "saving_bpw_per_1pct": (agg["idx16"] - agg["coded"]) / (p * 100),
                "saving_bpw_median_matrix": float(np.median(sav)),
                "saving_bpw_min_max": [float(sav.min()), float(sav.max())],
                "coded_over_bound_median": float(np.median(ratio)),
                "coded_over_bound_min_max": [float(ratio.min()), float(ratio.max())],
                "share_col_major_better": float(
                    np.mean([m["col_major"] < m["row_major"] for m in ms])
                ),
                "by_type_coded_over_bound_median": {
                    t: float(
                        np.median(
                            [m["coded"] / m["bound"] for m in ms if m["type"] == t]
                        )
                    )
                    for t in TYPES
                    if any(m["type"] == t for m in ms)
                },
            }
    (out / f"summary{tag}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ["rows"], indent=1)[:3000])
    print(
        f"done in {time.time() - t0:.0f} s; all round trips equal: {summ['all_roundtrip_equal']}"
    )


if __name__ == "__main__":
    main()
