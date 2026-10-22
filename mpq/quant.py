"""RTN quantizer with per-unit bit maps (task T3 of the round-1 plan; conventions in docs/INTERFACES.md).

Quantizer
---------
Asymmetric round-to-nearest, groups of ``group`` consecutive weights along the input dimension (the last axis of a
``[out, in]`` weight). When ``in`` is not a multiple of ``group`` the last group of each row is shorter (for example
576 = 4 x 128 + 64 in SmolLM2-135M). Per group:

* the range is ``[min(w_min, 0), max(w_max, 0)]`` (zero is always inside the range, so the zero point is an integer
  in ``[0, L]`` with ``L = 2**b - 1``);
* the scale ``s`` is an fp16 value. It starts at the fp16 value nearest to ``range / L`` and is moved by at most
  ``SCALE_SEARCH`` fp16 steps (nearest first) until an integer zero point ``z`` exists for which the range minimum maps
  to code 0, the range maximum maps to code ``L``, and both lie within ``s/2`` of their grid points. Such a scale does
  not always exist (for a nearly symmetric group at odd ``L`` the admissible interval can be narrower than one fp16
  step; it happens in a few percent of groups at 8 bits and in fewer at 2-4 bits). Then (counted in
  ``QuantStats.fallback``) ``s`` is the largest fp16 value ``<= range/L`` and ``z = floor(-min/s + 1/2)``: codes 0
  and ``L`` are still attained, every error is ``<= s/2`` except at the maximum end of the group, where it is
  ``<= s/2 + L * (range/L - s)``, less than ``s/2`` plus ``L`` fp16 steps of ``s``;
* codes ``q = clip(rint(w / s + z), 0, L)`` (computed in float64), dequantized ``(q - z) * s`` (exact in float32).

Consequences, tested in tests/test_quant.py: ``|w - deq| <= s/2`` up to float rounding (fallback groups: the bound
above); requantizing a dequantized tensor returns it bit for bit (every dequantized group spans exactly ``L*s`` with
its endpoints on the grid, so the search accepts the same ``s`` and ``z`` at its first candidate).
``bits == 16`` means unchanged: the tensor is returned as float32 without rounding.

Bit maps (``spec["maps"]``)
---------------------------
A map gives the bits of each unit of one kind. It is expanded to a per-row or per-column bit vector:

* ``row``: one entry per output row; ``col``: one entry per input column;
* ``hidden``: one entry per MLP hidden unit j; on ``gate_proj``/``up_proj`` it acts on row j, on ``down_proj`` on
  column j. The same array must be given in the three specs of a layer (``hidden_plan`` builds them; ``apply_plan``
  checks they agree);
* ``kvgroup``: one entry per KV head; the unit is the KV head and its query heads: a contiguous block of rows of
  ``q_proj`` (``n_q/n_kv`` heads), of ``k_proj`` and of ``v_proj`` (one head each), and the matching block of columns of
  ``o_proj``. Because the unit is a whole head group, the rows ``i`` and ``i + head_dim/2`` that RoPE rotates together
  are always in the same unit and get the same bits. (A free ``row`` map on q/k does not keep the pairs; that is
  harmless here because dequantization un-permutes, but a runtime that computes in the permuted order would need
  head-level units.)

Tiers: rows (or columns) are stably sorted by their bits, which makes each bit width a contiguous dense block (a tier).
Each tier is quantized as its own tensor with its own groups, then the result is scattered back to the original order.
For a row tier this is the same as quantizing each row alone. For a column tier the columns of that tier, kept in
ascending original index, form a dense ``[out, n_tier]`` matrix; its groups are ``group`` consecutive columns *of that
tier* within each row (so a group may join columns that are far apart in the original matrix), and the last group of
each row is shorter when ``n_tier`` is not a multiple of ``group``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

SUPPORTED_BITS = (2, 3, 4, 5, 6, 7, 8, 16)  # 7 added 2026-10-22 for session C (uniform RTN 7)
UNIT_KINDS = ("row", "col", "hidden", "kvgroup")
SCALE_SEARCH = 8  # fp16 steps tried on each side of the nearest scale
_CHUNK = 1 << 22  # elements per float64 chunk when computing codes


@dataclass
class QuantStats:
    groups: int = 0
    fallback: int = 0  # groups where no fp16 scale meets the strict s/2 bound at both ends (see module docstring)


@dataclass
class QTensor:
    """One quantized dense tier: codes [rows, cols] uint8, scales [rows, ngroups] fp16, zeros [rows, ngroups] uint8."""

    bits: int
    group: int
    codes: np.ndarray
    scales: np.ndarray
    zeros: np.ndarray
    stats: QuantStats = field(default_factory=QuantStats)

    def dequant(self) -> np.ndarray:
        return dequant(self.codes, self.scales, self.zeros, self.group)


def n_groups(cols: int, group: int) -> int:
    return -(-cols // group)


def _group_minmax(w: np.ndarray, group: int) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = w.shape
    ng = n_groups(cols, group)
    nfull = cols // group
    lo = np.empty((rows, ng), np.float64)
    hi = np.empty((rows, ng), np.float64)
    if nfull:
        v = w[:, : nfull * group].reshape(rows, nfull, group)
        lo[:, :nfull] = v.min(axis=2)
        hi[:, :nfull] = v.max(axis=2)
    if ng > nfull:
        tail = w[:, nfull * group :]
        lo[:, nfull] = tail.min(axis=1)
        hi[:, nfull] = tail.max(axis=1)
    return np.minimum(lo, 0.0), np.maximum(hi, 0.0)


def _choose_scale_zero(lo: np.ndarray, hi: np.ndarray, bits: int, stats: QuantStats):
    """fp16 scale and integer zero per group (see module docstring)."""
    L = (1 << bits) - 1
    rng = hi - lo
    if not np.all(np.isfinite(rng)) or np.any(rng / L > 65504.0):
        raise ValueError("weight range not representable with an fp16 scale")
    zero_group = rng == 0
    s_near = (rng / L).astype(np.float16)
    s_near[zero_group] = np.float16(1.0)
    scale = np.zeros(lo.shape, np.float16)
    zero = np.zeros(lo.shape, np.int64)
    found = zero_group.copy()
    scale[zero_group] = 1.0
    # candidate order: 0, +1, -1, +2, -2, ... fp16 steps from the nearest value
    up = s_near.copy()
    down = s_near.copy()
    cands = [s_near]
    for _ in range(SCALE_SEARCH):
        up = np.nextafter(up, np.float16(np.inf))
        down = np.nextafter(down, np.float16(0))
        cands += [up.copy(), down.copy()]
    for s16 in cands:
        todo = ~found
        if not todo.any():
            break
        s = s16.astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            c1 = -lo / s  # min maps to code 0 and |err| <= s/2  <=>  z in [c1 - 1/2, c1 + 1/2]
            c2 = L - hi / s  # max maps to code L (rint at L - 1/2 goes down)  <=>  z > c2 - 1/2, z <= c2 + 1/2
            z = np.maximum(np.ceil(c1 - 0.5), np.floor(c2 - 0.5) + 1)
            ok = todo & (s > 0) & (z <= np.minimum(c1, c2) + 0.5) & (z >= 0) & (z <= L)
        scale[ok] = s16[ok]
        zero[ok] = z[ok].astype(np.int64)
        found |= ok
    miss = ~found
    if miss.any():
        # fallback: largest fp16 scale s <= range/L and z = floor(c1 + 1/2). Codes 0 and L are still attained (so the
        # result is idempotent); every error is <= s/2 except at the maximum end, where it is
        # (z - c2) * s <= s/2 + L * (range/L - s).
        se = rng[miss] / L
        s16 = se.astype(np.float16)
        above = s16.astype(np.float64) > se
        s16[above] = np.nextafter(s16[above], np.float16(0))
        scale[miss] = s16
        zero[miss] = np.floor(-lo[miss] / s16.astype(np.float64) + 0.5).astype(np.int64)
    stats.groups += lo.size
    stats.fallback += int(miss.sum())
    return scale, zero


def _expand(a: np.ndarray, cols: int, group: int) -> np.ndarray:
    return np.repeat(a, group, axis=1)[:, :cols]


def quantize(w, bits: int, group: int = 128) -> QTensor:
    """RTN-quantize a 2-D array (rows, cols) with groups along cols. Returns the codes, scales and zeros."""
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError("quantize expects a 2-D array")
    if bits not in SUPPORTED_BITS or bits == 16:
        raise ValueError(f"bits must be one of {SUPPORTED_BITS[:-1]} for quantize (16 = unchanged)")
    rows, cols = w.shape
    L = (1 << bits) - 1
    stats = QuantStats()
    lo, hi = _group_minmax(w, group)
    scale, zero = _choose_scale_zero(lo, hi, bits, stats)
    codes = np.empty((rows, cols), np.uint8)
    step = max(1, _CHUNK // max(cols, 1))
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        s = _expand(scale[r0:r1].astype(np.float64), cols, group)
        z = _expand(zero[r0:r1].astype(np.float64), cols, group)
        q = np.rint(w[r0:r1].astype(np.float64) / s + z)
        codes[r0:r1] = np.clip(q, 0, L).astype(np.uint8)
    return QTensor(bits, group, codes, scale, zero.astype(np.uint8), stats)


def dequant(codes: np.ndarray, scales: np.ndarray, zeros: np.ndarray, group: int) -> np.ndarray:
    """(q - z) * s in float32 (exact: s has 11 significant bits, q - z at most 9)."""
    rows, cols = codes.shape
    out = np.empty((rows, cols), np.float32)
    step = max(1, _CHUNK // max(cols, 1))
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        s = _expand(scales[r0:r1].astype(np.float32), cols, group)
        z = _expand(zeros[r0:r1].astype(np.float32), cols, group)
        out[r0:r1] = (codes[r0:r1].astype(np.float32) - z) * s
    return out


def rtn(w, bits: int, group: int = 128) -> np.ndarray:
    """Quantize and dequantize; bits == 16 returns the input unchanged as float32."""
    w = np.asarray(w, dtype=np.float32)
    if bits == 16:
        return w.copy()
    return quantize(w, bits, group).dequant()


# ---------------------------------------------------------------- maps and tiers


def map_axis(name: str, kind: str) -> int:
    """Axis of the weight [out, in] that a unit map of this kind indexes (0 = rows, 1 = columns)."""
    if kind == "row":
        return 0
    if kind == "col":
        return 1
    if kind == "hidden":
        return 1 if name.endswith("down_proj") else 0
    if kind == "kvgroup":
        return 1 if name.endswith("o_proj") else 0
    raise ValueError(f"unknown unit kind {kind!r}")


def spec_map(name: str, spec: dict, shape) -> tuple[str, int, np.ndarray] | None:
    """(kind, axis, per-row or per-column bits) of a spec with a map, else None."""
    maps = spec.get("maps") or {}
    if not maps:
        return None
    if len(maps) != 1:
        raise ValueError(f"{name}: one map kind per matrix, got {sorted(maps)}")
    (kind, units), = maps.items()
    units = np.asarray(units, dtype=np.int64).ravel()
    axis = map_axis(name, kind)
    dim = shape[axis]
    if dim % len(units):
        raise ValueError(f"{name}: {len(units)} {kind} units do not divide axis {axis} of size {dim}")
    bad = set(np.unique(units).tolist()) - set(SUPPORTED_BITS)
    if bad:
        raise ValueError(f"{name}: unsupported bits {sorted(bad)} in {kind} map")
    return kind, axis, np.repeat(units, dim // len(units))


def tier_layout(per_index_bits: np.ndarray):
    """Stable sort by bits: returns perm (tier order -> original index) and [(bits, start, stop)] in tier order."""
    perm = np.argsort(per_index_bits, kind="stable")
    sb = per_index_bits[perm]
    tiers = []
    start = 0
    for b in np.unique(sb):
        n = int((sb == b).sum())
        tiers.append((int(b), start, start + n))
        start += n
    return perm, tiers


def quantize_tiers(w: np.ndarray, per_index_bits: np.ndarray, axis: int, group: int):
    """Quantize each dense tier. Returns (perm, [(bits, QTensor or raw float32 block)])."""
    perm, tiers = tier_layout(per_index_bits)
    out = []
    for b, a, z in tiers:
        idx = perm[a:z]
        block = w[idx, :] if axis == 0 else w[:, idx]
        out.append((b, block.astype(np.float32) if b == 16 else quantize(block, b, group)))
    return perm, out


def assemble_tiers(shape, perm: np.ndarray, axis: int, tiers) -> np.ndarray:
    """Inverse of quantize_tiers: dequantize each tier and put its rows/columns back at their original index."""
    out = np.empty(shape, np.float32)
    start = 0
    for _b, t in tiers:
        block = t if isinstance(t, np.ndarray) else t.dequant()
        n = block.shape[axis]
        idx = perm[start : start + n]
        if axis == 0:
            out[idx, :] = block
        else:
            out[:, idx] = block
        start += n
    return out


def quantize_matrix(name: str, w, spec: dict) -> np.ndarray:
    """Dequantized float32 copy of one weight matrix under its spec."""
    w = np.asarray(w, dtype=np.float32)
    group = int(spec.get("group", 128))
    m = spec_map(name, spec, w.shape)
    if m is None:
        return rtn(w, int(spec["bits"]), group)
    _kind, axis, per = m
    perm, tiers = quantize_tiers(w, per, axis, group)
    return assemble_tiers(w.shape, perm, axis, tiers)


def _check_shared_maps(plan: dict) -> None:
    """hidden maps must agree across gate/up/down of a layer, kvgroup maps across q/k/v/o."""
    seen: dict[tuple[str, str], np.ndarray] = {}
    for name, spec in plan.items():
        for kind, units in (spec.get("maps") or {}).items():
            if kind not in ("hidden", "kvgroup"):
                continue
            key = (name.rsplit(".", 1)[0], kind)
            units = np.asarray(units)
            if key in seen and not np.array_equal(seen[key], units):
                raise ValueError(f"{kind} map of {name} differs from the other matrices of {key[0]}")
            seen[key] = units


def apply_plan(state_dict: dict, plan: dict) -> dict:
    """Return a new state dict: planned matrices dequantized to float32, the rest passed through unchanged.

    ``plan`` maps a matrix name (module path without ``.weight``) to ``{"bits", "group", "maps"?}``.
    """
    _check_shared_maps(plan)
    out = dict(state_dict)
    for name, spec in plan.items():
        key = name + ".weight"
        if key not in state_dict:
            raise KeyError(f"plan names {name} but the state dict has no {key}")
        t = state_dict[key]
        w = t.detach().to(torch.float32).cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, np.float32)
        out[key] = torch.from_numpy(quantize_matrix(name, w, spec))
    return out


def hidden_plan(layer: str, bits_per_unit, group: int = 128) -> dict:
    """Specs of gate_proj, up_proj and down_proj of ``layer`` (e.g. 'model.layers.3') sharing one hidden map."""
    u = np.asarray(bits_per_unit, dtype=np.int64)
    base = int(u.max())
    return {f"{layer}.mlp.{m}": {"bits": base, "group": group, "maps": {"hidden": u}}
            for m in ("gate_proj", "up_proj", "down_proj")}


def kvgroup_plan(layer: str, bits_per_unit, group: int = 128) -> dict:
    """Specs of q/k/v/o_proj of ``layer`` sharing one KV-group map (one entry per KV head)."""
    u = np.asarray(bits_per_unit, dtype=np.int64)
    base = int(u.max())
    return {f"{layer}.self_attn.{m}": {"bits": base, "group": group, "maps": {"kvgroup": u}}
            for m in ("q_proj", "k_proj", "v_proj", "o_proj")}
