"""AWQ-style activation-aware scaled RTN (Lin et al., arXiv 2306.00978, section 3.2: scale search only).

For a linear ``y = W x`` (``W [out, in]``) and per-input-channel activation magnitudes ``a = mean|x|`` (calibration,
teacher-forced), the scales are ``s = a^alpha``, normalised by ``sqrt(max(s) min(s))`` as in the AWQ reference code
(llm-awq, ``auto_scale.py``). The quantized weights are ``W_hat = RTN(W diag(s)) diag(1/s)``: ``diag(1/s)`` is folded back,
so the function is ``W_hat x``, the same as running ``RTN(W diag(s))`` on ``x / s`` (``1/s`` folded into the preceding
op). ``alpha`` is chosen on a grid (default ``0, 0.05, ..., 1``, 21 points; AWQ uses 20 points in ``[0, 1)``) to minimise
the output error ``tr(D H D^T)``, ``D = W_hat - W``, ``H = X^T X / n``. ``alpha = 0`` gives ``s = 1``, plain RTN.

Not implemented: AWQ's weight-clipping search (``auto_clip``); this is "AWQ-style scaled RTN", not the full AWQ.

Where ``1/s`` goes (bytes): matrices that share an input (q/k/v after ``input_layernorm``; gate/up after
``post_attention_layernorm``) can share one ``s`` (``search`` with several matrices), and then ``1/s`` is folded into
the RMSNorm weight exactly, at no extra bytes (``fold_into_norm``). A per-matrix ``s`` for o_proj or down_proj has no
free place to go in a Llama/Qwen3 block (v_proj rows can take it only without GQA; up_proj rows can, but up_proj is
itself quantized), so it costs ``16 / out_features`` extra bits per weight if stored as fp16 (``extra_bpw``).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from mpq.baselines.gptq import proxy_error, rtn

DEFAULT_GRID = tuple(i / 20 for i in range(21))


def scales(mean_abs: torch.Tensor, alpha: float) -> torch.Tensor:
    s = mean_abs.to(torch.float64).pow(alpha).clamp(min=1e-4)
    return s / torch.sqrt(s.max() * s.min())


def scaled_rtn(W: torch.Tensor, s: torch.Tensor, bits: int, group: int = 128, sym: bool = False) -> torch.Tensor:
    """``RTN(W diag(s)) diag(1/s)`` in float64, returned in the dtype of ``W``."""
    Wd = W.to(torch.float64)
    return (rtn(Wd * s, bits, group, sym) / s).to(W.dtype)


def search(
    Ws: Sequence[torch.Tensor] | torch.Tensor,
    H: torch.Tensor,
    mean_abs: torch.Tensor,
    bits: int,
    group: int = 128,
    grid: Sequence[float] = DEFAULT_GRID,
    sym: bool = False,
) -> dict:
    """Grid search of ``alpha`` for one matrix or for matrices sharing the same input (summed output error).

    Returns ``{"W": [W_hat...] (or one tensor), "alpha", "s", "errors": {alpha: err}, "rtn_error"}``; the error is
    ``sum_m tr(D_m H D_m^T)``.
    """
    single = isinstance(Ws, torch.Tensor)
    Ws = [Ws] if single else list(Ws)
    errors = {}
    best = None
    for a in grid:
        s = scales(mean_abs, a)
        Wh = [scaled_rtn(W, s, bits, group, sym) for W in Ws]
        e = sum(proxy_error(W, w, H) for W, w in zip(Ws, Wh))
        errors[float(a)] = e
        if best is None or e < best[0]:
            best = (e, float(a), s, Wh)
    rtn_err = sum(proxy_error(W, rtn(W.to(torch.float64), bits, group, sym), H) for W in Ws)
    e, a, s, Wh = best
    return {"W": Wh[0] if single else Wh, "alpha": a, "s": s, "errors": errors, "error": e, "rtn_error": rtn_err}


def fold_into_norm(
    norm_weight: torch.Tensor,
    Ws: Sequence[torch.Tensor],
    s: torch.Tensor,
    bits: int,
    group: int = 128,
    sym: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Deployable form for matrices after an RMSNorm: norm weight ``g / s`` and weights ``RTN(W diag(s))``.

    ``RTN(W diag(s)) (x * g / s) == (RTN(W diag(s)) diag(1/s)) (x * g)``: same function as ``scaled_rtn``.
    """
    g = (norm_weight.to(torch.float64) / s).to(norm_weight.dtype)
    Wq = [rtn(W.to(torch.float64) * s, bits, group, sym).to(W.dtype) for W in Ws]
    return g, Wq


def extra_bpw(out_features: int) -> float:
    """Extra bits per weight of a per-matrix fp16 ``1/s`` that cannot be folded (one value per input channel)."""
    return 16 / out_features
