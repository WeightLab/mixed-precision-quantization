"""Lossless (idx8) size of each linear matrix of Qwen3-0.6B-Base, for allocations whose "keep exact" tier is stored
with idx8 instead of raw BF16 (session C, research/SESSION_C_PROTOCOL.md).

idx8 sizes were measured per decoder layer (7 matrices together), not per matrix: idx8-kernels
``cuda/results/m3/sizes_qwen3-0.6b.json``, field ``units[].idx8_bytes`` (10.8348 bits per weight over the 28 layers).
Per matrix we estimate the same format from the weights: 8 bits of sign and mantissa per weight, the exponent coded
with a Huffman code built on that matrix's exponent histogram (lengths capped at 32 bits), and the idx8 index
(8 bits per 64 weights, a 32-bit offset per 32 blocks). Then each matrix's estimate is scaled by its layer's
measured / estimated ratio, so the 7 matrices of a layer add up to the measured layer size exactly.
Estimated, not measured per matrix: the real file shares one code table per layer, and the scaling spreads the
difference evenly in proportion to size.

    python scripts/idx8_sizes.py --measured ../idx8-kernels/cuda/results/m3/sizes_qwen3-0.6b.json \
        --out results/devbox/idx8_sizes/qwen3-0.6b-base.json

Without ``--measured`` (models with no measured idx8 file, such as SmolLM2-360M for session S) ``bits`` is the
unscaled per-matrix estimate (on Qwen3-0.6B-Base the estimate gave 10.82 bits per weight against 10.83 measured).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mpq.entropy_code import huffman_lengths

SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
BLOCK, SUPER = 64, 32


def estimate_bits(w_bits: np.ndarray) -> float:
    """idx8-style size of one BF16 matrix given as raw uint16 bit patterns."""
    w = np.asarray(w_bits, np.uint16).reshape(-1)
    c = np.bincount((w >> 7) & 0xFF, minlength=256)
    nb = w.size / BLOCK
    return float(8 * w.size + int((c * huffman_lengths(c)).sum()) + nb * 8 + nb / SUPER * 32)


def calibrate(est: dict[str, float], layer_of: dict[str, str], measured: dict[str, float]) -> dict[str, float]:
    """Scale each estimate by measured / estimated of its layer, so each layer sums to its measured size."""
    tot: dict[str, float] = {}
    for m, b in est.items():
        tot[layer_of[m]] = tot.get(layer_of[m], 0.0) + b
    return {m: b * measured[layer_of[m]] / tot[layer_of[m]] for m, b in est.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--revision", default="da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
    ap.add_argument("--measured", help="measured per-layer idx8 sizes; omitted: unscaled estimates")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(a.model, "model.safetensors", revision=a.revision)
    meas = (
        {u["unit"]: 8.0 * u["idx8_bytes"] for u in json.loads(Path(a.measured).read_text())["units"]}
        if a.measured
        else None
    )
    est, n, layer_of = {}, {}, {}
    with safe_open(path, "pt") as sf:
        keys = list(sf.keys())
        units = (
            meas
            if meas is not None
            else sorted(
                {k.rsplit(".", 3)[0] for k in keys if k.endswith("_proj.weight")}, key=lambda u: int(u.split(".")[-1])
            )
        )
        for unit in units:
            for s in SUFFIXES:
                name = next(k for k in keys if k.startswith(unit + ".") and k.endswith(f".{s}.weight"))
                t = sf.get_tensor(name)
                m = name.removesuffix(".weight")
                est[m] = estimate_bits(t.view(torch.int16).numpy().view(np.uint16))
                n[m], layer_of[m] = t.numel(), unit
    cal = calibrate(est, layer_of, meas) if meas is not None else dict(est)
    N = sum(n.values())
    out = {
        "model": a.model,
        "revision": a.revision,
        "measured_file": a.measured,
        "estimated_bits_per_weight": sum(est.values()) / N,
        "measured_bits_per_weight": sum(meas.values()) / N if meas is not None else None,
        "matrices": {m: {"n": n[m], "estimated_bits": est[m], "bits": cal[m]} for m in est},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    r = [cal[m] / n[m] for m in cal]
    print(
        f"estimated {out['estimated_bits_per_weight']:.4f}, measured {out['measured_bits_per_weight']} bits/weight;"
        f" per matrix after scaling {min(r):.4f}-{max(r):.4f}"
    )


if __name__ == "__main__":
    main()
