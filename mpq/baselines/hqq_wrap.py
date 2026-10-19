"""HQQ baseline (Badri & Shaji, half-quadratic quantization), through the ``hqq`` package (pip, version in ``VERSION``).

``quantize(W, nbits, group=128)`` builds ``hqq.core.quantize.HQQLinear`` with
``BaseQuantizeConfig(nbits=nbits, group_size=group)`` (axis 1: groups of ``group`` consecutive weights along the input
dimension, as our RTN), on CPU, ``compute_dtype=float32`` (fp16 matmuls are not used; the optimizer runs in fp32).
HQQ's scale and zero are floats (``round_zero=False``); they are rounded to fp16, the dtype HQQ serializes them in
when ``compute_dtype=float16`` (its usual setting), and the dequantized weights are recomputed from the rounded values,
so the returned weights are exactly what the counted bytes decode to.

Bits are counted from the serialized tensors: the packed ``W_q`` (HQQ packs 3-bit codes as 10 per int32, so 3-bit
costs 3.2 bits/weight before padding) plus scale and zero at 16 bits each. ``bits_ideal`` is
``nbits + 32 / group`` for comparison.
"""

from __future__ import annotations

from importlib.metadata import version

import torch

VERSION = version("hqq")


def quantize(W: torch.Tensor, nbits: int, group: int = 128) -> dict:
    """Quantize ``W [out, in]``; returns ``{"W": dequantized fp32, "W_q", "scale", "zero", "bits", "bpw", ...}``."""
    from hqq.core.quantize import BaseQuantizeConfig, HQQLinear

    out_f, in_f = W.shape
    lin = torch.nn.Linear(in_f, out_f, bias=False)
    with torch.no_grad():
        lin.weight.copy_(W.to(torch.float32))
    cfg = BaseQuantizeConfig(nbits=nbits, group_size=group)
    h = HQQLinear(lin, cfg, compute_dtype=torch.float32, device="cpu", del_orig=True)
    h.meta["scale"] = h.meta["scale"].to(torch.float16).to(torch.float32)
    h.meta["zero"] = h.meta["zero"].to(torch.float16).to(torch.float32)
    with torch.no_grad():
        Wd = h.dequantize().to(torch.float32).reshape(out_f, in_f).clone()
    wq_bits = h.W_q.numel() * h.W_q.element_size() * 8
    meta_bits = 16 * (h.meta["scale"].numel() + h.meta["zero"].numel())
    n = out_f * in_f
    return {
        "W": Wd,
        "W_q": h.W_q.clone(),
        "scale": h.meta["scale"].to(torch.float16).clone(),
        "zero": h.meta["zero"].to(torch.float16).clone(),
        "packing": h.meta["packing"],
        "bits": wq_bits + meta_bits,
        "bpw": (wq_bits + meta_bits) / n,
        "bits_ideal": nbits + 32 / group,
        "hqq_version": VERSION,
    }
