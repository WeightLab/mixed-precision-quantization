"""GPTQ (Frantar et al., arXiv 2210.17323, Algorithm 1 of section 4) and the group-wise RTN it rounds with.

Conventions (docs/INTERFACES.md): a linear weight is ``[out, in]``; groups are ``group`` consecutive weights along the
input dimension; asymmetric RTN stores an fp16 scale and a b-bit integer zero per group.

GPTQ as implemented here follows Algorithm 1 and the reference code (github.com/IST-DASLab/gptq, ``gptq.py``):

* ``H`` is the input Hessian ``X^T X / n`` (the factor 2 of the paper does not change the result);
* dead inputs (``H_ii == 0``) get ``H_ii = 1`` and their weights are set to 0;
* dampening ``lambda = damp * mean(diag(H))`` is added to the diagonal (``damp = 0.01``);
* ``Hinv = cholesky(H^-1, upper=True)`` (rows of the upper Cholesky factor of the inverse give the OBS updates);
* columns are processed in order (no act-order), in blocks of ``block = 128`` with lazy batch updates;
* the scale/zero of a group are computed when its first column is reached, from the weights updated so far: the
  group's columns inside the current block from the block's working copy, those in later blocks from ``W`` (which
  holds the updates of finished blocks). The reference code reads all of them from ``W``; the two agree whenever
  each group starts at a block start (block 128, group 128). tests/test_baselines.py checks the result against
  the explicit sequential OBS equations for block 128 and block 32;
* the grid is that of our RTN (``mpq.quant``) for ``sym=False``; the last group of a row is shorter when ``group``
  does not divide ``in``.

Every row is quantized independently of the others (the error feedback runs along the input dimension only), so a
row-wise bit map can be assembled from per-bit-width GPTQ runs without re-running GPTQ (see ``assemble``).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable

import numpy as np
import torch

# ---------------------------------------------------------------------------------------------------------------- RTN


def rtn_params(w: torch.Tensor, bits: int, sym: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale and zero for each row of ``w`` (``[rows, g]``), one group per row; float64 tensors ``[rows, 1]``.

    Asymmetric: the scale/zero rule of ``mpq.quant`` (range ``[min(w_min, 0), max(w_max, 0)]``, fp16 scale searched
    so that both range ends land on codes 0 and ``2^b - 1``, integer zero), so that GPTQ rounds on exactly the grid
    of our RTN. Symmetric (GPTQ reference / GPTQModel ``sym=True``): ``m = max|w|``, ``scale = fp16(2 m / (2^b - 1))``
    (1 if ``m = 0``), ``zero = 2^(b-1)``.
    """
    if sym:
        m = w.abs().max(dim=1, keepdim=True).values.to(torch.float64)
        scale = 2 * m / (2**bits - 1)
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        scale = scale.to(torch.float16).to(torch.float64)
        zero = torch.full_like(scale, float(2 ** (bits - 1)))
        return scale, zero
    from mpq.quant import QuantStats, _choose_scale_zero

    wn = w.detach().to(torch.float64).numpy()
    lo = np.minimum(wn.min(axis=1, keepdims=True), 0.0)
    hi = np.maximum(wn.max(axis=1, keepdims=True), 0.0)
    scale, zero = _choose_scale_zero(lo, hi, bits, QuantStats())
    return (torch.from_numpy(scale.astype(np.float64)), torch.from_numpy(zero.astype(np.float64)))


def quantize_with(w: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, bits: int) -> torch.Tensor:
    """``(q - z) * s`` with ``q = clip(rint(w / s + z), 0, 2^b - 1)`` (as ``mpq.quant``), in float64."""
    q = torch.clamp(torch.round(w.to(torch.float64) / scale + zero), 0, 2**bits - 1)
    return (q - zero) * scale


def rtn(W: torch.Tensor, bits: int, group: int = 128, sym: bool = False) -> torch.Tensor:
    """Group-wise RTN of ``W [out, in]`` along the input dimension (last group shorter if ``group`` does not divide
    ``in``); returns dequantized weights in the dtype of ``W``. Asymmetric: ``mpq.quant.rtn`` (input cast to float32,
    as stored). Symmetric: the rule of ``rtn_params``.
    """
    if not sym:
        from mpq import quant

        return torch.from_numpy(quant.rtn(W.detach().to(torch.float32).numpy(), bits, group)).to(W.dtype)
    out = torch.empty(W.shape, dtype=torch.float64)
    for c in range(0, W.shape[1], group):
        g = W[:, c : c + group].to(torch.float64)
        scale, zero = rtn_params(g, bits, sym=True)
        out[:, c : c + group] = quantize_with(g, scale, zero, bits)
    return out.to(W.dtype)


# --------------------------------------------------------------------------------------------------------------- GPTQ


def gptq(
    W: torch.Tensor,
    H: torch.Tensor,
    bits: int,
    group: int = 128,
    block: int = 128,
    damp: float = 0.01,
    sym: bool = False,
    return_params: bool = False,
):
    """GPTQ Algorithm 1 on ``W [out, in]`` with input Hessian ``H [in, in]``; returns dequantized weights.

    Computation in float64 (the matrices of the dev models are small); the result has the dtype of ``W``.
    With ``return_params`` also returns ``(scale, zero)`` of shape ``[out, ceil(in / group)]``. The last group of a
    row is shorter when ``group`` does not divide ``in`` (576 = 4 x 128 + 64 in SmolLM2-135M), as in ``mpq.quant``.
    """
    if W.shape[1] != H.shape[0] or H.shape[0] != H.shape[1]:
        raise ValueError(f"shapes W {tuple(W.shape)} H {tuple(H.shape)}")
    dtype = W.dtype
    W = W.detach().to(torch.float64).clone()
    H = H.detach().to(torch.float64).clone()
    out, cols = W.shape

    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(cols, dtype=H.dtype)
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    Q = torch.zeros_like(W)
    scales = torch.zeros(out, -(-cols // group), dtype=torch.float64)
    zeros = torch.zeros_like(scales)
    scale = zero = None
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            c = i1 + i
            if c % group == 0:
                # reference code: params from W (updates of earlier blocks applied); the in-block columns of the
                # group come from W1 so that a group crossing no block boundary sees all updates.
                gw = torch.cat([W1[:, i : min(i + group, i2 - i1)], W[:, i2 : c + group]], dim=1)
                scale, zero = rtn_params(gw, bits, sym)
                scales[:, c // group] = scale[:, 0]
                zeros[:, c // group] = zero[:, 0]
            w = W1[:, i]
            d = Hinv1[i, i]
            q = quantize_with(w.unsqueeze(1), scale, zero, bits)[:, 0]
            Q1[:, i] = q
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    Q = Q.to(dtype)
    if return_params:
        return Q, (scales, zeros)
    return Q


def proxy_error(W: torch.Tensor, Wq: torch.Tensor, H: torch.Tensor) -> float:
    """``tr(D H D^T)`` with ``D = Wq - W``: the mean squared output error per token, summed over output rows."""
    D = (Wq - W).to(torch.float64)
    return float(((D @ H.to(torch.float64)) * D).sum())


# ---------------------------------------------------------------------------------------------- calibration statistics


def collect_input_stats(
    model: torch.nn.Module, ids: torch.Tensor, names: Iterable[str] | None = None, batch: int = 1
) -> dict[str, dict[str, torch.Tensor]]:
    """Teacher-forced input statistics of linear layers: ``{"H": X^T X / n, "mean_abs": mean|x|, "n": n}``.

    ``ids`` is ``[n_seq, seq_len]`` int token ids; the model runs unquantized (teacher forcing: every layer sees the
    inputs of the unquantized model). Accumulation in float64. ``names`` restricts to those module paths (default:
    every ``nn.Linear`` except ``lm_head``).
    """
    mods = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n != "lm_head"}
    if names is not None:
        names = list(names)
        missing = [n for n in names if n not in mods]
        if missing:
            raise KeyError(f"not linear modules: {missing}")
        mods = {n: mods[n] for n in names}
    stats = {n: {"H": None, "sum_abs": None, "n": 0} for n in mods}
    hooks = []

    def make_hook(name):
        def hook(_m, inp, _out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)
            s = stats[name]
            if s["H"] is None:
                s["H"] = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64)
                s["sum_abs"] = torch.zeros(x.shape[1], dtype=torch.float64)
            s["H"] += x.T @ x
            s["sum_abs"] += x.abs().sum(0)
            s["n"] += x.shape[0]

        return hook

    for n, m in mods.items():
        hooks.append(m.register_forward_hook(make_hook(n)))
    try:
        with torch.no_grad():
            for b0 in range(0, ids.shape[0], batch):
                model(input_ids=ids[b0 : b0 + batch].long())
    finally:
        for h in hooks:
            h.remove()
    return {n: {"H": s["H"] / s["n"], "mean_abs": s["sum_abs"] / s["n"], "n": s["n"]} for n, s in stats.items()}


# ------------------------------------------------------------------------------------- once per matrix and bit width


def _hessian_map(h_dir: str) -> dict[str, str]:
    """``{matrix: file}`` from ``<h_dir>/map.json`` (mpq.proxies stores a shared input once), else one file each."""
    mp = os.path.join(h_dir, "map.json")
    if os.path.exists(mp):
        with open(mp) as f:
            return json.load(f)
    return {fn[: -len(".npy")]: fn for fn in os.listdir(h_dir) if fn.endswith(".npy")}


def load_hessian(h_dir: str, matrix: str) -> torch.Tensor:
    """Read the H of ``matrix`` as written by ``mpq.proxies`` (fp32, input side, ``X^T X / n_tokens``), as float64."""
    fn = _hessian_map(h_dir)[matrix]
    return torch.from_numpy(np.load(os.path.join(h_dir, fn)).astype(np.float64))


def quantize_all(
    state_dict: dict[str, torch.Tensor],
    h_dir: str,
    out_dir: str,
    bits_list: Iterable[int] = (2, 3, 4),
    group: int = 128,
    sym: bool = False,
    matrices: Iterable[str] | None = None,
    hessians: dict[str, torch.Tensor] | None = None,
) -> dict:
    """GPTQ every matrix once per bit width, from teacher-forced (unquantized-model) inputs.

    Writes ``<out_dir>/b<bits>/<matrix>.npy`` (dequantized fp32) and ``<out_dir>/gptq_manifest.json``; any allocation
    is then assembled by ``assemble`` without further GPTQ runs. ``matrices`` defaults to every key ending in
    ``.weight`` listed in ``h_dir`` (``map.json`` of mpq.proxies; ``hessians`` overrides the files, for tests). Disk:
    4 bytes per weight per bit width (Qwen3-0.6B-Base, 440 M non-embedding weights, 3 widths: about 5.3 GB).
    """
    os.makedirs(out_dir, exist_ok=True)
    if matrices is None:
        if hessians is not None:
            matrices = list(hessians)
        else:
            hmap = _hessian_map(h_dir)
            matrices = [k.removesuffix(".weight") for k in state_dict if k.removesuffix(".weight") in hmap]
    manifest = {"group": group, "sym": sym, "block": 128, "damp": 0.01, "bits": list(bits_list), "matrices": {}}
    for m in matrices:
        W = state_dict[m + ".weight"].to(torch.float32)
        H = hessians[m] if hessians is not None else load_hessian(h_dir, m)
        entry = {}
        for b in bits_list:
            Q = gptq(W, H, b, group=group, sym=sym)
            d = os.path.join(out_dir, f"b{b}")
            os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, f"{m}.npy"), Q.numpy().astype(np.float32))
            entry[f"b{b}"] = {
                "proxy_error": proxy_error(W, Q, H),
                "rtn_proxy_error": proxy_error(W, rtn(W, b, group, sym), H),
            }
        manifest["matrices"][m] = entry
    with open(os.path.join(out_dir, "gptq_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def assemble(state_dict: dict[str, torch.Tensor], plan: dict, gptq_dir: str) -> dict[str, torch.Tensor]:
    """State dict for a quantization plan (docs/INTERFACES.md) from the stored per-bit-width GPTQ results.

    ``bits == 16`` keeps the matrix unchanged. Bit maps are supported for kind ``row`` only (and ``hidden`` on
    gate_proj/up_proj, where hidden units are rows): rows are quantized independently by GPTQ, so taking row r from
    the b-bit run is exactly GPTQ with that row at b bits. Column-like units (``col``, ``hidden`` of down_proj,
    ``kvgroup``) interact through the error feedback and raise ``NotImplementedError``.
    """
    sd = {k: v.clone() for k, v in state_dict.items()}
    for m, spec in plan.items():

        def load(b, m=m):
            return torch.from_numpy(np.load(os.path.join(gptq_dir, f"b{b}", f"{m}.npy")))

        maps = spec.get("maps") or {}
        if maps:
            if len(maps) != 1:
                raise NotImplementedError("one map kind per matrix")
            ((kind, arr),) = maps.items()
            rowlike = kind == "row" or (kind == "hidden" and m.endswith(("gate_proj", "up_proj")))
            if not rowlike:
                raise NotImplementedError(f"GPTQ assembly for unit kind {kind!r} on {m}")
            arr = np.asarray(arr)
            W = sd[m + ".weight"].to(torch.float32).clone()
            for b in np.unique(arr):
                rows = torch.from_numpy(np.nonzero(arr == b)[0])
                if b != 16:
                    W[rows] = load(int(b))[rows]
            sd[m + ".weight"] = W
        elif spec["bits"] != 16:
            sd[m + ".weight"] = load(spec["bits"])
    return sd
