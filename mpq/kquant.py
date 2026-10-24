"""llama.cpp's Q4_K format in NumPy and PyTorch: unpack and pack the 144-byte blocks, dequantize exactly as gguf-py
does (``gguf.quants.Q4_K.dequantize_blocks``, which session H found bit-exact against ggml's ``to_float``), and a
fake-quantizer whose codes and 6-bit scales are rounded with a straight-through estimator (research/QAT_PLAN.md).

A Q4_K super-block holds 256 weights: fp16 ``d`` and ``dmin``, 8 sub-blocks of 32 weights each with a 6-bit scale
``sc`` and a 6-bit minimum ``m`` (packed in 12 bytes), and 4-bit codes ``q`` (128 bytes; sub-blocks 2g and 2g+1 share
the low and high nibbles of bytes 32g..32g+31). Weight = (d * sc) * q - (dmin * m), in float32.
"""

from __future__ import annotations

import numpy as np
import torch

QK_K = 256
Q4K_BYTES = 144


def unpack_q4k(blocks: np.ndarray) -> dict[str, np.ndarray]:
    """[nb, 144] uint8 -> d, dmin [nb] float16; sc, m [nb, 8] uint8; q [nb, 8, 32] uint8."""
    b = np.ascontiguousarray(blocks, np.uint8).reshape(-1, Q4K_BYTES)
    nb = b.shape[0]
    d = b[:, 0:2].copy().view(np.float16).reshape(nb)
    dmin = b[:, 2:4].copy().view(np.float16).reshape(nb)
    s = b[:, 4:16].reshape(nb, 3, 4)
    lo, hi, mix = s[:, 0], s[:, 1], s[:, 2]
    sc = np.concatenate([lo & 0x3F, (mix & 0x0F) | ((lo >> 2) & 0x30)], axis=1)
    m = np.concatenate([hi & 0x3F, (mix >> 4) | ((hi >> 2) & 0x30)], axis=1)
    qs = b[:, 16:].reshape(nb, 4, 1, 32) >> np.array([0, 4], np.uint8).reshape(1, 1, 2, 1)
    q = (qs & 0x0F).reshape(nb, 8, 32)
    return {"d": d, "dmin": dmin, "sc": sc.astype(np.uint8), "m": m.astype(np.uint8), "q": q.astype(np.uint8)}


def pack_q4k(d, dmin, sc, m, q) -> np.ndarray:
    """Inverse of unpack_q4k: [nb, 144] uint8. sc, m in 0..63; q in 0..15."""
    sc, m, q = (np.asarray(x, np.uint8) for x in (sc, m, q))
    if sc.max(initial=0) > 63 or m.max(initial=0) > 63 or q.max(initial=0) > 15:
        raise ValueError("scale, minimum or code out of range")
    nb = sc.shape[0]
    out = np.zeros((nb, Q4K_BYTES), np.uint8)
    out[:, 0:2] = np.asarray(d, np.float16).reshape(nb, 1).view(np.uint8)
    out[:, 2:4] = np.asarray(dmin, np.float16).reshape(nb, 1).view(np.uint8)
    out[:, 4:8] = (sc[:, :4] & 0x3F) | ((sc[:, 4:] & 0x30) << 2)
    out[:, 8:12] = (m[:, :4] & 0x3F) | ((m[:, 4:] & 0x30) << 2)
    out[:, 12:16] = (sc[:, 4:] & 0x0F) | ((m[:, 4:] & 0x0F) << 4)
    qq = q.reshape(nb, 4, 2, 32)
    out[:, 16:] = (qq[:, :, 0] | (qq[:, :, 1] << 4)).reshape(nb, 128)
    return out


def dequant_np(p: dict) -> np.ndarray:
    """Weights [nb, 256] float32, in gguf-py's operation order."""
    nb = p["sc"].shape[0]
    d = p["d"].astype(np.float32).reshape(nb, 1)
    dmin = p["dmin"].astype(np.float32).reshape(nb, 1)
    dd = (d * p["sc"].astype(np.float32)).reshape(nb, 8, 1)
    dm = (dmin * p["m"].astype(np.float32)).reshape(nb, 8, 1)
    return (dd * p["q"].astype(np.float32) - dm).reshape(nb, QK_K)


def dequant_torch(d, dmin, sc, m, q) -> torch.Tensor:
    """Same as dequant_np on float32 tensors (d, dmin [nb]; sc, m [nb, 8]; q [nb, 8, 32]); one elementwise op per
    step, as gguf-py, so no fused multiply-add changes the rounding."""
    dd = (d[:, None] * sc)[:, :, None]
    dm = (dmin[:, None] * m)[:, :, None]
    return (dd * q - dm).reshape(-1, QK_K)


def ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def ste_fp16(x: torch.Tensor) -> torch.Tensor:
    return x + (x.to(torch.float16).to(torch.float32) - x).detach()


def codes(w: torch.Tensor, d, dmin, sc, m) -> torch.Tensor:
    """Nearest 4-bit codes of weights w [nb, 256] for the given (already rounded) scales: round((w + dmin*m) /
    (d*sc)), clamped to 0..15; 0 where d*sc is 0. The rounding is straight-through, the clamp is not (as LSQ): inside
    the range the dequantized weight follows w and ``dmin`` gets no gradient (the offset cancels); the clamped weights
    give ``dmin`` and ``m`` theirs."""
    dd = (d[:, None] * sc)[:, :, None]
    dm = (dmin[:, None] * m)[:, :, None]
    x = (w.reshape(-1, 8, 32) + dm) / torch.where(dd == 0, torch.ones_like(dd), dd)
    x = torch.where(dd == 0, torch.zeros_like(x), x)
    return ste_round(x).clamp(0.0, 15.0)


class Q4KFake(torch.nn.Module):
    """A Q4_K tensor whose latent weights ``w`` and scales are trained through the quantizer. Initialised from
    llama.cpp's blocks: ``d``, ``dmin``, ``sc``, ``m`` from the file and ``w`` the original (BF16) weights; at
    initialisation the codes are the nearest codes of ``w`` for those scales. ``forward`` returns the dequantized
    matrix; ``export`` the integer parts for pack_q4k."""

    def __init__(self, w: torch.Tensor, blocks: np.ndarray):
        super().__init__()
        p = unpack_q4k(blocks)
        self.shape = tuple(w.shape)
        f = torch.float32
        self.w = torch.nn.Parameter(w.detach().to(f).reshape(-1, QK_K).clone())
        self.d = torch.nn.Parameter(torch.from_numpy(p["d"].astype(np.float32)))
        self.dmin = torch.nn.Parameter(torch.from_numpy(p["dmin"].astype(np.float32)))
        self.sc = torch.nn.Parameter(torch.from_numpy(p["sc"].astype(np.float32)))
        self.m = torch.nn.Parameter(torch.from_numpy(p["m"].astype(np.float32)))

    def parts(self):
        d, dmin = ste_fp16(self.d), ste_fp16(self.dmin)
        sc = ste_round(self.sc).clamp(0.0, 63.0)
        m = ste_round(self.m).clamp(0.0, 63.0)
        return d, dmin, sc, m, codes(self.w, d, dmin, sc, m)

    def forward(self) -> torch.Tensor:
        return dequant_torch(*self.parts()).reshape(self.shape)

    @torch.no_grad()
    def export(self) -> dict[str, np.ndarray]:
        d, dmin, sc, m, q = self.parts()
        return {
            "d": d.cpu().numpy().astype(np.float16),
            "dmin": dmin.cpu().numpy().astype(np.float16),
            "sc": sc.cpu().numpy().astype(np.uint8),
            "m": m.cpu().numpy().astype(np.uint8),
            "q": q.reshape(-1, 8, 32).cpu().numpy().astype(np.uint8),
        }
