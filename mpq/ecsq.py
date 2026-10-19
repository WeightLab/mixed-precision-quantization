"""Entropy-constrained scalar quantization (ECSQ) of a weight matrix, and the fixed-rate
comparators of H9 (`PREDICTIONS.md`): RTN g128 (definition in `docs/INTERFACES.md`) and
llama.cpp's Q3_K/Q4_K/Q5_K/Q6_K block quantizers.

ECSQ here: a uniform reconstruction grid q * step, q an integer code, one fp16 step per
scale unit; the codes of a matrix are entropy coded by `mpq.entropy_code` (canonical Huffman,
one table per matrix, idx8-style block index). Scale units (`mode`):
- "g128": one step per group of `group` consecutive weights along the input dimension (the
  same granularity as RTN g128), step = c * rms(group);
- "row": one step per output row, step = c * rms(row);
- "tensor": one step for the matrix, step = c * rms(matrix).
Optional `colw` (positive, one per input column): the step of column j is multiplied by
fp16(colw[j]), stored at 16 bits per column (for activation weighting: colw = H_jj^-1/2,
normalised).
Encoder: q = sign(x) * floor(|x| / step + f), f = `deadzone` in (0, 0.5]; f = 0.5 is plain
rounding, smaller f widens the zero bin (and pulls every threshold toward zero). The decoder
only computes q * step, whatever f was.

K-quants: numpy ports, vectorised over blocks, of `quantize_row_q{3,4,5,6}_K_ref` and their
helpers (`make_q3_quants`, `make_qkx2_quants`, `make_qx_quants`) in ggml/src/ggml-quants.c
at llama.cpp commit 098ce526b546b5a190327c1da82929cee051b9ac (the path llama-quantize takes
without an imatrix). Written from that source. Float32 arithmetic as in the C code, but sums
are reduced in a different order, so near-ties may break differently: against ggml's own
functions (compiled, 3 Qwen3-0.6B-Base matrices) 97.0-100% of blocks are byte-identical and
the MSE differs by at most 4e-5 relative (results/devbox/ecsq/kquant_crosscheck/). Fixed rates: Q3_K 110, Q4_K 144, Q5_K 176,
Q6_K 210 bytes per 256 weights.
"""

from __future__ import annotations

import numpy as np

F32 = np.float32
KQ_BYTES = {"Q3_K": 110, "Q4_K": 144, "Q5_K": 176, "Q6_K": 210}
QK_K = 256
GROUP_MAX_EPS = F32(1e-15)


def fp16(x):
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


# ------------------------------------------------------------------ ECSQ


def ecsq_steps(
    W: np.ndarray, c: float, mode: str = "g128", group: int = 128
) -> np.ndarray:
    """fp16 step per scale unit, broadcastable to W viewed as [out, in // group, group]."""
    W = np.asarray(W, dtype=np.float32)
    out, inn = W.shape
    if mode == "g128":
        base = np.sqrt(
            (W.reshape(out, inn // group, group).astype(np.float64) ** 2).mean(
                2, keepdims=True
            )
        )
    elif mode == "row":
        base = np.sqrt((W.astype(np.float64) ** 2).mean(1)).reshape(out, 1, 1)
    elif mode == "tensor":
        base = np.sqrt((W.astype(np.float64) ** 2).mean()).reshape(1, 1, 1)
    else:
        raise ValueError(mode)
    base = np.where(base > 0, base, 1.0)
    step = fp16(c * base)
    if (step <= 0).any() or not np.isfinite(step).all():
        raise ValueError("step underflows or overflows fp16")
    return step


def ecsq_quantize(
    W, c: float, mode: str = "g128", deadzone: float = 0.5, colw=None, group: int = 128
):
    """Returns (codes int64 [out, in], reconstruction float32 [out, in], side-information bits).
    Side information = the fp16 steps (and fp16 column factors if colw is given)."""
    W = np.asarray(W, dtype=np.float32)
    out, inn = W.shape
    step = ecsq_steps(W, c, mode, group)
    side = 16 * step.size
    eff = np.broadcast_to(step, (out, inn // group, group)).reshape(out, inn)
    if colw is not None:
        cw = fp16(colw).reshape(1, inn)
        if (cw <= 0).any():
            raise ValueError("column factors must be positive in fp16")
        eff = eff * cw
        side += 16 * inn
    a = np.abs(W) / eff
    q = np.floor(a + F32(deadzone)).astype(np.int64)
    q = np.where(W < 0, -q, q)
    rec = (q * eff).astype(np.float32)
    return q, rec, side


# ------------------------------------------------------------------ RTN g128


def rtn_bpw(bits: int, group: int = 128) -> float:
    """Formula of docs/INTERFACES.md: b + (16 + b) / group."""
    return bits + (16 + bits) / group


def rtn_quantize(W, bits: int, group: int = 128):
    """Asymmetric RTN, groups of `group` along the input dimension, fp16 scale and b-bit zero
    per group. Returns (reconstruction, fields) with fields q, scale (fp16), zero."""
    W = np.asarray(W, dtype=np.float32)
    out, inn = W.shape
    x = W.reshape(-1, group)
    mn, mx = x.min(1, keepdims=True), x.max(1, keepdims=True)
    qmax = (1 << bits) - 1
    scale = fp16((mx - mn) / qmax)
    sdiv = np.where(scale > 0, scale, F32(1))
    zero = np.clip(np.rint(-mn / sdiv), 0, qmax)
    q = np.clip(np.rint(x / sdiv) + zero, 0, qmax)
    rec = (scale * (q - zero)).astype(np.float32).reshape(out, inn)
    return rec, {
        "q": q.astype(np.uint8 if bits <= 8 else np.uint16),
        "scale": scale.astype(np.float16),
        "zero": zero.astype(np.uint8),
        "bits": bits,
    }


def rtn_size_bits(fields) -> int:
    """Bits of the stored fields: b per code, 16 per fp16 scale, b per zero."""
    b = fields["bits"]
    return fields["q"].size * b + fields["scale"].size * 16 + fields["zero"].size * b


# ------------------------------------------------------------------ k-quants (ggml ports)


def _amax_signed(x):
    """Per row: the value with the largest |x| (first one on ties), and that |x|."""
    i = np.argmax(np.abs(x), axis=1)
    mx = np.take_along_axis(x, i[:, None], 1)[:, 0]
    return mx, np.abs(mx)


def make_qx_quants(x, nmax: int):
    """make_qx_quants with rmse_type = 1 and no quant weights. x [m, n] float32 -> scale [m]."""
    x = x.astype(F32)
    mx, amax = _amax_signed(x)
    zero = amax < GROUP_MAX_EPS
    mxs = np.where(zero, F32(1), mx)
    w = x * x
    iscale = (F32(-nmax) / mxs)[:, None]
    lv = np.clip(np.rint(iscale * x), -nmax, nmax - 1)
    sumlx = (w * x * lv).sum(1, dtype=F32)
    suml2 = (w * lv * lv).sum(1, dtype=F32)
    scale = np.where(
        suml2 != 0, sumlx / np.where(suml2 != 0, suml2, F32(1)), F32(0)
    ).astype(F32)
    best = scale * sumlx
    for is_ in range(-9, 10):
        if is_ == 0:
            continue
        iscale = (-(F32(nmax) + F32(0.1) * F32(is_)) / mxs)[:, None]
        lv = np.clip(np.rint(iscale * x), -nmax, nmax - 1)
        slx = (w * x * lv).sum(1, dtype=F32)
        sl2 = (w * lv * lv).sum(1, dtype=F32)
        better = (sl2 > 0) & (slx * slx > best * sl2)
        ns = slx / np.where(sl2 > 0, sl2, F32(1))
        scale = np.where(better, ns, scale).astype(F32)
        best = np.where(better, ns * slx, best).astype(F32)
    return np.where(zero, F32(0), scale)


def make_q3_quants(x, nmax: int = 4):
    """make_q3_quants with do_rmse = true. x [m, n] -> scale [m]."""
    x = x.astype(F32)
    mx, amax = _amax_signed(x)
    zero = amax < GROUP_MAX_EPS
    mxs = np.where(zero, F32(1), mx)
    iscale = (F32(-nmax) / mxs)[:, None]
    L = np.clip(np.rint(iscale * x), -nmax, nmax - 1).astype(F32)
    w = x * x
    sumlx = (w * x * L).sum(1, dtype=F32)
    suml2 = (w * L * L).sum(1, dtype=F32)
    active = ~zero
    for _ in range(5):
        changed = np.zeros(len(x), bool)
        for i in range(x.shape[1]):
            xi, wi, Li = x[:, i], w[:, i], L[:, i]
            slx = sumlx - wi * xi * Li
            c1 = active & (slx > 0)
            sl2 = suml2 - wi * Li * Li
            nl = np.clip(
                np.rint(xi * sl2 / np.where(c1, slx, F32(1))), -nmax, nmax - 1
            ).astype(F32)
            c2 = c1 & (nl != Li)
            slx2 = slx + wi * xi * nl
            sl22 = sl2 + wi * nl * nl
            c3 = c2 & (sl22 > 0) & (slx2 * slx2 * suml2 > sumlx * sumlx * sl22)
            L[:, i] = np.where(c3, nl, Li)
            sumlx = np.where(c3, slx2, sumlx).astype(F32)
            suml2 = np.where(c3, sl22, suml2).astype(F32)
            changed |= c3
        active &= changed
        if not active.any():
            break
    sc = np.where(suml2 > 0, sumlx / np.where(suml2 > 0, suml2, F32(1)), F32(0))
    return np.where(zero, F32(0), sc).astype(F32)


def make_qkx2_quants(x, weights, nmax: int, rmin: float, rdelta: float, nstep: int):
    """make_qkx2_quants (use_mad = false). x, weights [m, n] -> (scale [m], the_min [m])."""
    x = x.astype(F32)
    w = weights.astype(F32)
    mn = np.minimum(x.min(1), F32(0))
    mx = x.max(1)
    sum_w = w.sum(1, dtype=F32)
    sum_x = (w * x).sum(1, dtype=F32)
    degen = mx == mn
    rng = np.where(degen, F32(1), mx - mn)
    iscale = F32(nmax) / rng
    scale = (F32(1) / iscale).astype(F32)
    L = np.clip(np.rint(iscale[:, None] * (x - mn[:, None])), 0, nmax)
    best = (w * (scale[:, None] * L + mn[:, None] - x) ** 2).sum(1, dtype=F32)
    for is_ in range(nstep + 1):
        rng = np.where(degen, F32(1), mx - mn)
        iscale = (F32(rmin) + F32(rdelta) * F32(is_) + F32(nmax)) / rng
        La = np.clip(np.rint(iscale[:, None] * (x - mn[:, None])), 0, nmax)
        sum_l = (w * La).sum(1, dtype=F32)
        sum_l2 = (w * La * La).sum(1, dtype=F32)
        sum_xl = (w * La * x).sum(1, dtype=F32)
        D = sum_w * sum_l2 - sum_l * sum_l
        ok = D > 0
        Ds = np.where(ok, D, F32(1))
        ts = (sum_w * sum_xl - sum_x * sum_l) / Ds
        tm = (sum_l2 * sum_x - sum_l * sum_xl) / Ds
        pos = tm > 0
        tm = np.where(pos, F32(0), tm)
        ts = np.where(pos, sum_xl / np.where(sum_l2 != 0, sum_l2, F32(1)), ts)
        cur = (w * (ts[:, None] * La + tm[:, None] - x) ** 2).sum(1, dtype=F32)
        better = ok & (cur < best) & ~degen
        best = np.where(better, cur, best).astype(F32)
        scale = np.where(better, ts, scale).astype(F32)
        mn = np.where(better, tm, mn).astype(F32)
    scale = np.where(degen, F32(0), scale)
    return scale.astype(F32), (-mn).astype(F32)


def _q45k(W, nmax, rmin, rdelta, nstep):
    x = np.asarray(W, dtype=F32).reshape(-1, 8, 32)
    nb = len(x)
    av = np.sqrt((x * x).sum(2, keepdims=True, dtype=F32) / F32(32))
    wts = av + np.abs(x)
    sc, mi = make_qkx2_quants(
        x.reshape(-1, 32), wts.reshape(-1, 32), nmax, rmin, rdelta, nstep
    )
    sc, mi = sc.reshape(nb, 8), mi.reshape(nb, 8)
    max_scale = np.maximum(sc.max(1), F32(0))
    max_min = np.maximum(mi.max(1), F32(0))
    inv_s = np.where(
        max_scale > 0, F32(63) / np.where(max_scale > 0, max_scale, F32(1)), F32(0)
    )
    inv_m = np.where(
        max_min > 0, F32(63) / np.where(max_min > 0, max_min, F32(1)), F32(0)
    )
    ls = np.clip(np.rint(inv_s[:, None] * sc), 0, 63)
    lm = np.clip(np.rint(inv_m[:, None] * mi), 0, 63)
    d = fp16(max_scale / F32(63))
    dmin = fp16(max_min / F32(63))
    dd = (d[:, None] * ls)[:, :, None]
    dm = (dmin[:, None] * lm)[:, :, None]
    L = np.clip(np.rint((x + dm) / np.where(dd != 0, dd, F32(1))), 0, nmax)
    rec = dd * L - dm
    fields = {
        "q": L.reshape(nb, 256).astype(np.uint8),
        "scales": ls.astype(np.uint8),
        "mins": lm.astype(np.uint8),
        "d": d.astype(np.float16),
        "dmin": dmin.astype(np.float16),
    }
    return rec.reshape(-1).astype(F32), fields


def quant_q4k(W):
    return _q45k(W, 15, -1.0, 0.1, 20)


def quant_q5k(W):
    return _q45k(W, 31, -0.5, 0.1, 15)


def quant_q6k(W):
    x = np.asarray(W, dtype=F32).reshape(-1, 16, 16)
    nb = len(x)
    sc = make_qx_quants(x.reshape(-1, 16), 32).reshape(nb, 16)
    max_scale, max_abs = _amax_signed(sc)
    zero = max_abs < GROUP_MAX_EPS
    iscale = F32(-128) / np.where(zero, F32(1), max_scale)
    d = np.where(zero, F32(0), fp16(F32(1) / iscale))
    s8 = np.minimum(127, np.rint(iscale[:, None] * sc))
    s8 = np.where(zero[:, None], 0, s8)
    dd = (d[:, None] * s8)[:, :, None]
    lv = np.clip(np.rint(x / np.where(dd != 0, dd, F32(1))), -32, 31)
    lv = np.where(dd != 0, lv, 0)
    rec = dd * lv
    fields = {
        "q": (lv + 32).reshape(nb, 256).astype(np.uint8),
        "scales": s8.astype(np.int8),
        "d": d.astype(np.float16),
    }
    return rec.reshape(-1).astype(F32), fields


def quant_q3k(W):
    x = np.asarray(W, dtype=F32).reshape(-1, 16, 16)
    nb = len(x)
    sc = make_q3_quants(x.reshape(-1, 16), 4).reshape(nb, 16)
    max_scale, _ = _amax_signed(sc)
    nz = max_scale != 0
    iscale = F32(-32) / np.where(nz, max_scale, F32(1))
    lsc = np.clip(np.rint(iscale[:, None] * sc), -32, 31)
    lsc = np.where(nz[:, None], lsc, -32)  # scales memset to 0 -> decoded 0 - 32
    d = np.where(nz, fp16(F32(1) / iscale), F32(0))
    dd = (d[:, None] * lsc)[:, :, None]
    lv = np.clip(np.rint(x / np.where(dd != 0, dd, F32(1))), -4, 3)
    lv = np.where(dd != 0, lv, 0)
    rec = dd * lv
    fields = {
        "q": (lv + 4).reshape(nb, 256).astype(np.uint8),
        "scales": (lsc + 32).astype(np.uint8),
        "d": d.astype(np.float16),
    }
    return rec.reshape(-1).astype(F32), fields


KQUANT = {"Q3_K": quant_q3k, "Q4_K": quant_q4k, "Q5_K": quant_q5k, "Q6_K": quant_q6k}


def kquant_bpw(kind: str) -> float:
    return KQ_BYTES[kind] * 8 / QK_K


def kquant(W, kind: str):
    """Quantize W (any shape, size a multiple of 256, row-major along the input dim) and
    return the reconstruction with W's shape."""
    W = np.asarray(W, dtype=F32)
    rec, _ = KQUANT[kind](W.reshape(-1))
    return rec.reshape(W.shape)


# ------------------------------------------------------------------ distortion


def mse(W, R) -> float:
    d = np.asarray(W, np.float64) - np.asarray(R, np.float64)
    return float((d * d).mean())


def weighted_error(W, R, H) -> float:
    """sum over rows of d H d^T, divided by the number of weights; H is [in, in] (input side)."""
    d = np.asarray(W, F32) - np.asarray(R, F32)
    return float(((d @ np.asarray(H, F32)) * d).sum(dtype=np.float64) / d.size)
