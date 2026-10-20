"""Entropy of the RTN integer codes (how much an ideal lossless coder could still take) and the Shannon lower bound at
the same distortion, per matrix, for Qwen3-0.6B-Base at the given widths and group sizes. CPU, one matrix at a time.

For each matrix W [out, in] and (bits b, group g):
- codes q in 0..2^b-1 (mpq.quant.quantize); H0 = order-0 entropy of the codes pooled over the matrix;
  Hc = order-0 entropy of the centred codes q - zero (the per-group offset removed; what a coder with the zero as side
  information sees). Bits per weight with ideal coding = H + (16 + b) / g (scale and zero per group, uncoded).
- D = mean squared error of the dequantized matrix; h(W) = differential entropy of the weights estimated from a
  histogram with bin sigma/200 (H(hist) + log2(bin)); SLB = h(W) - 0.5 log2(2 pi e D) is the rate below which no
  quantizer of any kind can reach distortion D (Shannon 1959); the Gaussian rate 0.5 log2(sigma^2 / D) is its upper
  companion (the hardest source of that variance). Both are per weight, without side information.
Outputs <out>/q8_entropy.json (per matrix) and <out>/summary.md (medians and totals weighted by weight count).

Usage: .venv/bin/python scripts/q8_entropy.py --out results/devbox/q8_entropy [--bits 8 4] [--groups 128 64]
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
from adapter_study import REVISION, env_info, linear_names, load_bf16, model_file

from mpq import quant


def entropy_bits(counts: np.ndarray) -> float:
    p = counts[counts > 0].astype(np.float64)
    p /= p.sum()
    return float(-(p * np.log2(p)).sum())


def diff_entropy(W: np.ndarray, bins_per_sigma: int = 200) -> float:
    sd = float(W.std())
    bin_w = sd / bins_per_sigma
    lo, hi = float(W.min()), float(W.max())
    n = int(np.ceil((hi - lo) / bin_w)) + 1
    counts, _ = np.histogram(W, bins=n, range=(lo, lo + n * bin_w))
    return entropy_bits(counts) + np.log2(bin_w)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, nargs="+", default=[8, 4])
    ap.add_argument("--groups", type=int, nargs="+", default=[128, 64])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.threads, a.machine = 4, "devbox"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = model_file()
    names = linear_names(path)[: a.limit or None]
    res = {}
    t0 = time.time()
    for name in names:
        W = load_bf16(path, name)
        n = W.size
        sd = float(W.std())
        hW = diff_entropy(W)
        rec = {"n": int(n), "std": sd, "h_W_bits": hW, "configs": {}}
        for b in a.bits:
            L = 1 << b
            for g in a.groups:
                q = quant.quantize(W, b, g)
                codes = q.codes.astype(np.int32)
                zero = np.repeat(q.zeros.astype(np.int32), g, axis=1)[:, : W.shape[1]]
                centred = codes - zero + (L - 1)  # 0 .. 2L-2
                H0 = entropy_bits(np.bincount(codes.ravel(), minlength=L))
                Hc = entropy_bits(np.bincount(centred.ravel(), minlength=2 * L - 1))
                D = float(((q.dequant() - W) ** 2).mean())
                slb = hW - 0.5 * np.log2(2 * np.pi * np.e * D)
                gauss = 0.5 * np.log2(sd * sd / D)
                rec["configs"][f"b{b}_g{g}"] = {
                    "bits": b,
                    "group": g,
                    "overhead_bpw": (16 + b) / g,
                    "bpw_fixed": b + (16 + b) / g,
                    "H0_codes": H0,
                    "H_centred": Hc,
                    "bpw_ideal_H0": H0 + (16 + b) / g,
                    "bpw_ideal_centred": Hc + (16 + b) / g,
                    "mse": D,
                    "rms_err_over_std": float(np.sqrt(D) / sd),
                    "slb_bpw": float(slb),
                    "gaussian_rate_bpw": float(gauss),
                }
        res[name] = rec
        print(
            f"{name}: h(W) {hW:.3f}  "
            + "  ".join(
                f"{k}: H0 {v['H0_codes']:.3f} Hc {v['H_centred']:.3f} SLB {v['slb_bpw']:.3f}"
                for k, v in rec["configs"].items()
            ),
            flush=True,
        )
    (out / "q8_entropy.json").write_text(
        json.dumps(
            {"env": env_info(a), "revision": REVISION, "matrices": res}, indent=1
        )
        + "\n"
    )
    # summary: weight-count-weighted totals and medians
    lines = [
        "# Entropy of the RTN codes and the Shannon lower bound (Qwen3-0.6B-Base, 196 linear matrices)\n",
        f"Generated {time.strftime('%Y-%m-%d')} by `scripts/q8_entropy.py`; per-matrix values in `q8_entropy.json`. Weighted = by weight count.\n",
        "| config | fixed bpw | H0 codes (weighted / median) | ideal bpw (H0) | centred H (weighted) | ideal bpw (centred) | rms err / std (median) | SLB bpw (weighted / median) | Gaussian rate (weighted) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    N = sum(r["n"] for r in res.values())
    for key in next(iter(res.values()))["configs"]:
        c = [(r["n"], r["configs"][key]) for r in res.values()]

        def wavg(f, c=c):
            return sum(n * v[f] for n, v in c) / N

        def med(f, c=c):
            return float(np.median([v[f] for _, v in c]))

        v0 = c[0][1]
        lines.append(
            f"| {key} | {v0['bpw_fixed']:.4f} | {wavg('H0_codes'):.3f} / {med('H0_codes'):.3f} | {wavg('bpw_ideal_H0'):.3f} | "
            f"{wavg('H_centred'):.3f} | {wavg('bpw_ideal_centred'):.3f} | {med('rms_err_over_std'):.4f} | "
            f"{wavg('slb_bpw'):.3f} / {med('slb_bpw'):.3f} | {wavg('gaussian_rate_bpw'):.3f} |"
        )
    lines.append(
        f"\nWeighted h(W): {sum(r['n'] * r['h_W_bits'] for r in res.values()) / N:.3f} bits (differential entropy, histogram bin sigma/200)."
    )
    lines.append(f"Run time {time.time() - t0:.0f} s, {len(res)} matrices.")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
