"""llama.cpp's Q4_K format in NumPy and PyTorch: unpack and pack the 144-byte blocks, dequantize exactly as gguf-py
does (``gguf.quants.Q4_K.dequantize_blocks``, which session H found bit-exact against ggml's ``to_float``), and a
fake-quantizer whose codes and 6-bit scales are rounded with a straight-through estimator (research/QAT_PLAN.md).

A Q4_K super-block holds 256 weights: fp16 ``d`` and ``dmin``, 8 sub-blocks of 32 weights each with a 6-bit scale
``sc`` and a 6-bit minimum ``m`` (packed in 12 bytes), and 4-bit codes ``q`` (128 bytes; sub-blocks 2g and 2g+1 share
the low and high nibbles of bytes 32g..32g+31). Weight = (d * sc) * q - (dmin * m), in float32.

Q5_K (176 bytes) is the same with 5-bit codes: after the scales, 32 bytes ``qh`` whose bit i of byte j is the fifth bit
of weight j of sub-block i, then the low 4 bits as in Q4_K (``gguf.quants.Q5_K.dequantize_blocks``).

Q6_K (210 bytes per 256 weights): 128 bytes of low 4 bits, 64 bytes of high 2 bits, 16 int8 scales (one per 16
weights), fp16 ``d``; weight = (d * scale) * (q - 32), q in 0..63. Q8_0 (34 bytes per 32 weights): fp16 ``d`` and 32
int8 codes; weight = q * d. In both every product is exact in float32 (``gguf.quants.Q6_K``, ``Q8_0``).
"""

from __future__ import annotations

import numpy as np
import torch

QK_K = 256
Q4K_BYTES = 144
Q5K_BYTES = 176


def _unpack_head(b: np.ndarray):
    nb = b.shape[0]
    d = b[:, 0:2].copy().view(np.float16).reshape(nb)
    dmin = b[:, 2:4].copy().view(np.float16).reshape(nb)
    s = b[:, 4:16].reshape(nb, 3, 4)
    lo, hi, mix = s[:, 0], s[:, 1], s[:, 2]
    sc = np.concatenate([lo & 0x3F, (mix & 0x0F) | ((lo >> 2) & 0x30)], axis=1)
    m = np.concatenate([hi & 0x3F, (mix >> 4) | ((hi >> 2) & 0x30)], axis=1)
    return d, dmin, sc.astype(np.uint8), m.astype(np.uint8)


def _pack_head(out: np.ndarray, d, dmin, sc, m) -> None:
    nb = sc.shape[0]
    out[:, 0:2] = np.asarray(d, np.float16).reshape(nb, 1).view(np.uint8)
    out[:, 2:4] = np.asarray(dmin, np.float16).reshape(nb, 1).view(np.uint8)
    out[:, 4:8] = (sc[:, :4] & 0x3F) | ((sc[:, 4:] & 0x30) << 2)
    out[:, 8:12] = (m[:, :4] & 0x3F) | ((m[:, 4:] & 0x30) << 2)
    out[:, 12:16] = (sc[:, 4:] & 0x0F) | ((m[:, 4:] & 0x0F) << 4)


def _nibbles(qs: np.ndarray) -> np.ndarray:
    """[nb, 128] bytes -> [nb, 8, 32] low 4 bits (sub-blocks 2g, 2g+1 in the low, high nibbles of row g)."""
    nb = qs.shape[0]
    x = qs.reshape(nb, 4, 1, 32) >> np.array([0, 4], np.uint8).reshape(1, 1, 2, 1)
    return (x & 0x0F).reshape(nb, 8, 32)


def _pack_nibbles(q: np.ndarray) -> np.ndarray:
    nb = q.shape[0]
    qq = (q & 0x0F).reshape(nb, 4, 2, 32)
    return (qq[:, :, 0] | (qq[:, :, 1] << 4)).reshape(nb, 128)


def _check(sc, m, q, qmax: int) -> None:
    if sc.max(initial=0) > 63 or m.max(initial=0) > 63 or q.max(initial=0) > qmax:
        raise ValueError("scale, minimum or code out of range")


def unpack_q5k(blocks: np.ndarray) -> dict[str, np.ndarray]:
    """[nb, 176] uint8 -> d, dmin [nb] float16; sc, m [nb, 8] uint8; q [nb, 8, 32] uint8 (0..31)."""
    b = np.ascontiguousarray(blocks, np.uint8).reshape(-1, Q5K_BYTES)
    nb = b.shape[0]
    d, dmin, sc, m = _unpack_head(b)
    qh = b[:, 16:48].reshape(nb, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(1, 8, 1)
    q = _nibbles(b[:, 48:]) | ((qh & 0x01) << 4)
    return {"d": d, "dmin": dmin, "sc": sc, "m": m, "q": q.astype(np.uint8)}


def pack_q5k(d, dmin, sc, m, q) -> np.ndarray:
    """Inverse of unpack_q5k: [nb, 176] uint8. sc, m in 0..63; q in 0..31."""
    sc, m, q = (np.asarray(x, np.uint8) for x in (sc, m, q))
    _check(sc, m, q, 31)
    nb = sc.shape[0]
    out = np.zeros((nb, Q5K_BYTES), np.uint8)
    _pack_head(out, d, dmin, sc, m)
    hb = ((q >> 4) & 0x01).astype(np.uint8)  # [nb, 8, 32]
    out[:, 16:48] = np.bitwise_or.reduce(hb << np.arange(8, dtype=np.uint8).reshape(1, 8, 1), axis=1)
    out[:, 48:] = _pack_nibbles(q)
    return out


def unpack_q4k(blocks: np.ndarray) -> dict[str, np.ndarray]:
    """[nb, 144] uint8 -> d, dmin [nb] float16; sc, m [nb, 8] uint8; q [nb, 8, 32] uint8."""
    b = np.ascontiguousarray(blocks, np.uint8).reshape(-1, Q4K_BYTES)
    d, dmin, sc, m = _unpack_head(b)
    return {"d": d, "dmin": dmin, "sc": sc, "m": m, "q": _nibbles(b[:, 16:]).astype(np.uint8)}


def pack_q4k(d, dmin, sc, m, q) -> np.ndarray:
    """Inverse of unpack_q4k: [nb, 144] uint8. sc, m in 0..63; q in 0..15."""
    sc, m, q = (np.asarray(x, np.uint8) for x in (sc, m, q))
    _check(sc, m, q, 15)
    out = np.zeros((sc.shape[0], Q4K_BYTES), np.uint8)
    _pack_head(out, d, dmin, sc, m)
    out[:, 16:] = _pack_nibbles(q)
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


def codes(w: torch.Tensor, d, dmin, sc, m, qmax: float = 15.0) -> torch.Tensor:
    """Nearest codes of weights w [nb, 256] for the given (already rounded) scales: round((w + dmin*m) / (d*sc)),
    clamped to 0..qmax (15 for Q4_K, 31 for Q5_K); 0 where d*sc is 0. The rounding is straight-through, the clamp is not (as LSQ): inside
    the range the dequantized weight follows w and ``dmin`` gets no gradient (the offset cancels); the clamped weights
    give ``dmin`` and ``m`` theirs."""
    dd = (d[:, None] * sc)[:, :, None]
    dm = (dmin[:, None] * m)[:, :, None]
    x = (w.reshape(-1, 8, 32) + dm) / torch.where(dd == 0, torch.ones_like(dd), dd)
    x = torch.where(dd == 0, torch.zeros_like(x), x)
    return ste_round(x).clamp(0.0, qmax)


class Q4KFake(torch.nn.Module):
    """A Q4_K tensor whose latent weights ``w`` and scales are trained through the quantizer. Initialised from
    llama.cpp's blocks: ``d``, ``dmin``, ``sc``, ``m`` from the file and ``w`` the original (BF16) weights; at
    initialisation the codes are the nearest codes of ``w`` for those scales. ``forward`` returns the dequantized
    matrix; ``export`` the integer parts for ``PACK`` (pack_q4k)."""

    QMAX = 15.0
    UNPACK = staticmethod(unpack_q4k)
    PACK = staticmethod(pack_q4k)
    DEQUANT = staticmethod(dequant_np)
    BYTES = Q4K_BYTES
    FP16 = ("d", "dmin")  # parts stored as fp16 (compared by bit pattern)

    def scale_params(self) -> list:
        """The float scales (trained at a rate relative to their magnitude)."""
        return [self.d, self.dmin]

    def int_params(self) -> list:
        """The integer-valued scales (trained through rounding, in integer units)."""
        return [self.sc, self.m]

    def __init__(self, w: torch.Tensor, blocks: np.ndarray):
        super().__init__()
        p = self.UNPACK(blocks)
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
        return d, dmin, sc, m, codes(self.w, d, dmin, sc, m, self.QMAX)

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


class Q5KFake(Q4KFake):
    """Q4KFake for Q5_K blocks: 5-bit codes (0..31), same scales."""

    QMAX = 31.0
    UNPACK = staticmethod(unpack_q5k)
    PACK = staticmethod(pack_q5k)
    BYTES = Q5K_BYTES


Q6K_BYTES = 210
Q8_0_BYTES = 34
Q8_0_BLOCK = 32


def unpack_q6k(blocks: np.ndarray) -> dict[str, np.ndarray]:
    """[nb, 210] uint8 -> d [nb] float16; sc [nb, 16] int8; q [nb, 16, 16] int8 (code - 32, -32..31)."""
    b = np.ascontiguousarray(blocks, np.uint8).reshape(-1, Q6K_BYTES)
    nb = b.shape[0]
    ql = b[:, :128].reshape(nb, 2, 1, 64) >> np.array([0, 4], np.uint8).reshape(1, 1, 2, 1)
    ql = (ql & 0x0F).reshape(nb, 8, 32)
    qh = b[:, 128:192].reshape(nb, 2, 1, 32) >> np.array([0, 2, 4, 6], np.uint8).reshape(1, 1, 4, 1)
    qh = (qh & 0x03).reshape(nb, 8, 32)
    q = ((ql | (qh << 4)).astype(np.int16) - 32).astype(np.int8).reshape(nb, 16, 16)
    sc = b[:, 192:208].copy().view(np.int8)
    d = b[:, 208:210].copy().view(np.float16).reshape(nb)
    return {"d": d, "sc": sc, "q": q}


def pack_q6k(d, sc, q) -> np.ndarray:
    """Inverse of unpack_q6k: [nb, 210] uint8. sc int8; q in -32..31."""
    q = np.asarray(q, np.int16)
    if q.min(initial=0) < -32 or q.max(initial=0) > 31:
        raise ValueError("code out of range")
    nb = q.shape[0]
    u = (q + 32).astype(np.uint8).reshape(nb, 2, 4, 32)
    lo, hi = u & 0x0F, u >> 4
    out = np.zeros((nb, Q6K_BYTES), np.uint8)
    ql = lo[:, :, 0:2, :].reshape(nb, 2, 64) | (lo[:, :, 2:4, :].reshape(nb, 2, 64) << 4)
    out[:, :128] = ql.reshape(nb, 128)
    qh = np.bitwise_or.reduce(hi << (2 * np.arange(4, dtype=np.uint8)).reshape(1, 1, 4, 1), axis=2)
    out[:, 128:192] = qh.reshape(nb, 64)
    out[:, 192:208] = np.asarray(sc, np.int8).reshape(nb, 16).view(np.uint8)
    out[:, 208:210] = np.asarray(d, np.float16).reshape(nb, 1).view(np.uint8)
    return out


def dequant_q6k_np(p: dict) -> np.ndarray:
    nb = p["q"].shape[0]
    dd = (p["d"].astype(np.float32).reshape(nb, 1) * p["sc"].astype(np.float32)).reshape(nb, 16, 1)
    return (dd * p["q"].astype(np.float32)).reshape(nb, QK_K)


def unpack_q8_0(blocks: np.ndarray) -> dict[str, np.ndarray]:
    """[nb, 34] uint8 -> d [nb] float16; q [nb, 32] int8."""
    b = np.ascontiguousarray(blocks, np.uint8).reshape(-1, Q8_0_BYTES)
    return {"d": b[:, :2].copy().view(np.float16).reshape(-1), "q": b[:, 2:].copy().view(np.int8)}


def pack_q8_0(d, q) -> np.ndarray:
    q = np.asarray(q, np.int16)
    if q.min(initial=0) < -128 or q.max(initial=0) > 127:
        raise ValueError("code out of range")
    nb = q.shape[0]
    out = np.zeros((nb, Q8_0_BYTES), np.uint8)
    out[:, :2] = np.asarray(d, np.float16).reshape(nb, 1).view(np.uint8)
    out[:, 2:] = q.astype(np.int8).reshape(nb, Q8_0_BLOCK).view(np.uint8)
    return out


def dequant_q8_0_np(p: dict) -> np.ndarray:
    return p["q"].astype(np.float32) * p["d"].astype(np.float32).reshape(-1, 1)


def _nearest(x: torch.Tensor, step: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """round(x / step) clamped to lo..hi (straight-through rounding, true clamp); 0 where step is 0."""
    y = x / torch.where(step == 0, torch.ones_like(step), step)
    y = torch.where(step == 0, torch.zeros_like(y), y)
    return ste_round(y).clamp(lo, hi)


class Q6KFake(torch.nn.Module):
    """A Q6_K tensor trained through the quantizer, as Q4KFake: latent weights ``w``, fp16 ``d``, int8 scales ``sc``;
    codes the nearest of ``w`` for the rounded scales."""

    UNPACK = staticmethod(unpack_q6k)
    PACK = staticmethod(pack_q6k)
    DEQUANT = staticmethod(dequant_q6k_np)
    BYTES = Q6K_BYTES
    FP16 = ("d",)

    def __init__(self, w: torch.Tensor, blocks: np.ndarray):
        super().__init__()
        p = self.UNPACK(blocks)
        self.shape = tuple(w.shape)
        self.w = torch.nn.Parameter(w.detach().to(torch.float32).reshape(-1, QK_K).clone())
        self.d = torch.nn.Parameter(torch.from_numpy(p["d"].astype(np.float32)))
        self.sc = torch.nn.Parameter(torch.from_numpy(p["sc"].astype(np.float32)))

    def scale_params(self) -> list:
        return [self.d]

    def int_params(self) -> list:
        return [self.sc]

    def parts(self):
        d = ste_fp16(self.d)
        sc = ste_round(self.sc).clamp(-128.0, 127.0)
        step = (d[:, None] * sc)[:, :, None]
        return d, sc, step, _nearest(self.w.reshape(-1, 16, 16), step, -32.0, 31.0)

    def forward(self) -> torch.Tensor:
        _, _, step, q = self.parts()
        return (step * q).reshape(self.shape)

    @torch.no_grad()
    def export(self) -> dict[str, np.ndarray]:
        d, sc, _, q = self.parts()
        return {
            "d": d.cpu().numpy().astype(np.float16),
            "sc": sc.cpu().numpy().astype(np.int8),
            "q": q.cpu().numpy().astype(np.int8),
        }


class Q8_0Fake(torch.nn.Module):
    """A Q8_0 tensor trained through the quantizer: latent weights ``w`` and fp16 ``d`` per 32 weights. The latent
    weights start at the file's dequantized tensor, not at the BF16 weights: llama.cpp's Q8_0 quantizer rounds
    x / d with d before its fp16 rounding (``gguf.quants.Q8_0.quantize_blocks``, "bit-exact ... as ggml-quants.c"), so
    its codes are not always the nearest for the stored d (5 of 1,280 differ by one in tests/test_kquant.py); starting
    from the dequantized tensor reproduces the file's codes exactly."""

    UNPACK = staticmethod(unpack_q8_0)
    PACK = staticmethod(pack_q8_0)
    DEQUANT = staticmethod(dequant_q8_0_np)
    BYTES = Q8_0_BYTES
    FP16 = ("d",)

    def __init__(self, w: torch.Tensor, blocks: np.ndarray):
        super().__init__()
        p = self.UNPACK(blocks)
        self.shape = tuple(w.shape)
        start = dequant_q8_0_np(p)
        if start.size != w.numel():
            raise ValueError("blocks and weights differ in size")
        self.w = torch.nn.Parameter(torch.from_numpy(start).reshape(-1, Q8_0_BLOCK).clone())
        self.d = torch.nn.Parameter(torch.from_numpy(p["d"].astype(np.float32)))

    def scale_params(self) -> list:
        return [self.d]

    def int_params(self) -> list:
        return []

    def parts(self):
        d = ste_fp16(self.d)
        return d, _nearest(self.w, d[:, None], -128.0, 127.0)

    def forward(self) -> torch.Tensor:
        d, q = self.parts()
        return (q * d[:, None]).reshape(self.shape)

    @torch.no_grad()
    def export(self) -> dict[str, np.ndarray]:
        d, q = self.parts()
        return {"d": d.cpu().numpy().astype(np.float16), "q": q.cpu().numpy().astype(np.int8)}


FAKE = {"Q4_K": Q4KFake, "Q5_K": Q5KFake, "Q6_K": Q6KFake, "Q8_0": Q8_0Fake}  # GGUF type name -> fake-quantizer
