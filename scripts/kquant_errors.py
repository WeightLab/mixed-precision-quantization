"""Per-matrix weight errors of llama.cpp tiers and of our RTN g128, plain and weighted by llama.cpp's imatrix (session G).

For each linear m and each tier t: plain = ||W_t - W||^2 and weighted = sum_j a_j sum_i (W_t - W)_ij^2, with a_j the
mean squared activation of input column j (imatrix ``in_sum2 / counts``, calibration set C1). Tiers: the dequantized
llama.cpp arms named with --arms (directories of ``<matrix>.npy``) and RTN g128 at 4-8 bits.

    python scripts/kquant_errors.py --dir work/llamacpp_f --imatrix work/llamacpp_f/imatrix-C1.gguf \
        --arms Q8_0 Q6_K-imat-pure Q5_K_S-imat-pure Q4_K_S-imat-pure Q6_K-pure Q5_K_S-pure Q4_K_S-pure \
        --out results/desktop/session_g/kquant_errors.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prep_baselines import linear_names, model_dir

from mpq import quant

RTN_BITS = (4, 5, 6, 7, 8)


def column_weights(imatrix_path: str, hf_names: list[str], n_block: int) -> dict[str, np.ndarray]:
    """Mean squared input activation per column, from a llama.cpp imatrix GGUF, under the HF matrix names."""
    import gguf

    r = gguf.GGUFReader(imatrix_path)
    t = {x.name: np.asarray(x.data, np.float64).reshape(-1) for x in r.tensors}
    tmap = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, n_block)
    out = {}
    for m in hf_names:
        g = tmap.get_name(m + ".weight", try_suffixes=(".weight",))
        s2, c = t[f"{g}.in_sum2"], t[f"{g}.counts"]
        if c.size != 1:
            raise ValueError(f"{g}: {c.size} counts (expert tensors not supported)")
        out[m] = s2 / c[0]
    return out


def errors(wq: np.ndarray, w: np.ndarray, a: np.ndarray) -> tuple[float, float]:
    d2 = (wq.astype(np.float64) - w) ** 2
    return float(d2.sum()), float(d2.sum(axis=0) @ a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    a = ap.parse_args()
    md = Path(model_dir(a.model, None))
    W = {}
    for f in sorted(md.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():  # noqa: SIM118 (safe_open has no iterator)
                W[k] = h.get_tensor(k)
    lin = linear_names(W)
    n_block = 1 + max(int(m.split(".")[2]) for m in lin)
    A = column_weights(a.imatrix, lin, n_block)
    rows = {}
    for m in lin:
        w = W[m + ".weight"].to(torch.float32).numpy().astype(np.float64)
        if A[m].shape[0] != w.shape[1]:
            raise ValueError(f"{m}: imatrix has {A[m].shape[0]} columns, weight has {w.shape[1]}")
        r = {"n": int(w.size), "norm2": float((w**2).sum()), "plain": {}, "weighted": {}}
        for t in a.arms:
            r["plain"][t], r["weighted"][t] = errors(np.load(Path(a.dir) / t / f"{m}.npy"), w, A[m])
        for b in RTN_BITS:
            r["plain"][f"rtn{b}"], r["weighted"][f"rtn{b}"] = errors(quant.rtn(w, b, 128), w, A[m])
        rows[m] = r
    out = {"imatrix": Path(a.imatrix).name, "arms": a.arms, "rtn_bits": list(RTN_BITS), "matrices": rows}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    tot = {k: sum(r["weighted"][k] for r in rows.values()) for k in next(iter(rows.values()))["weighted"]}
    print(json.dumps({k: v / tot["rtn8"] for k, v in tot.items()}, indent=1))


if __name__ == "__main__":
    main()
