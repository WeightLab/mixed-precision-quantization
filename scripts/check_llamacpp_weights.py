"""Weight-level check of session F's llama.cpp arms: relative squared error ||W_q - W||^2 / ||W||^2 of the dequantized
Q8_0, Q6_K and Q5_K_M linears against the BF16 weights, next to our RTN g128 at 5-8 bits, and a ground-truth check of
the Q8_0 dequantization against a direct implementation of Q8_0 (32-weight blocks, scale max|w| / 127 stored as fp16,
round to nearest).

    python scripts/check_llamacpp_weights.py --arms work/llamacpp_f --out results/desktop/session_f/weights_check.json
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

TYPES = ("Q8_0", "Q6_K", "Q5_K_M")


def q8_0(w: np.ndarray) -> np.ndarray:
    """Q8_0 as in ggml's quantize_row_q8_0_ref: d = max|x| / 127, q = roundf(x * (1/d)) (ties away from zero) with the
    fp32 d; the stored scale, used to dequantize, is d rounded to fp16."""
    b = w.reshape(-1, 32).astype(np.float32)
    d = np.abs(b).max(axis=1, keepdims=True) / np.float32(127)
    inv = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d != 0)
    x = b * inv
    q = np.sign(x) * np.floor(np.abs(x) + np.float32(0.5))
    return (q * d.astype(np.float16).astype(np.float32)).reshape(w.shape)


def rel(a, w) -> float:
    return float(((a - w) ** 2).sum() / (w**2).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", required=True)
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
    rows, num, den = {}, {}, 0.0
    q8_maxdiff = 0.0
    q8_ndiff = n_all = 0
    for m in lin:
        w = W[m + ".weight"].to(torch.float32).numpy()
        n2 = float((w**2).sum())
        den += n2
        r = {}
        for t in TYPES:
            r[t] = rel(np.load(Path(a.arms) / t / f"{m}.npy"), w)
        q8 = np.load(Path(a.arms) / "Q8_0" / f"{m}.npy")
        diff = np.abs(q8 - q8_0(w))
        q8_maxdiff = max(q8_maxdiff, float(diff.max()))
        q8_ndiff += int((diff > 0).sum())
        n_all += w.size
        for b in (5, 6, 7, 8):
            r[f"rtn{b}_g128"] = rel(quant.rtn(w, b, 128), w)
        rows[m] = r
        for k, v in r.items():
            num[k] = num.get(k, 0.0) + v * n2
    out = {
        "matrices": len(lin),
        "q8_0_max_abs_diff_vs_direct": q8_maxdiff,
        "q8_0_weights_differing_vs_direct": q8_ndiff,
        "weights": n_all,
        "pooled_rel_sq_error": {k: v / den for k, v in num.items()},
        "median_rel_sq_error": {k: float(np.median([r[k] for r in rows.values()])) for k in num},
        "per_matrix": rows,
    }
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(
        json.dumps(
            {
                k: out[k]
                for k in (
                    "matrices",
                    "q8_0_max_abs_diff_vs_direct",
                    "q8_0_weights_differing_vs_direct",
                    "weights",
                    "pooled_rel_sq_error",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
