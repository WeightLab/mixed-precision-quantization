"""Tests of mpq/quant.py (RTN quantizer, bit maps, dense tiers).

Mutants that make these tests fail (runs recorded in tests/MUTANTS.md):
- M-Q1 floor: codes use np.floor instead of np.rint -> test_error_bound, test_error_bound_smollm2.
- M-Q2 code range: L = 2**bits instead of 2**bits - 1 in quantize -> test_codes_in_range.
- M-Q3 16 quantized: bits == 16 in rtn quantizes at 8 bits -> test_b16_exact.
- M-Q4 round-up fallback: the fallback scale is rounded up instead of down -> test_idempotent.
- M-Q5 group off by one: _expand shifts the group of every element by one column -> test_group_off_by_one.
- M-Q6 wrong inverse: assemble_tiers scatters with argsort(perm) instead of perm -> test_row_map_equals_per_row,
  test_col_map_equals_masked_tiers.
- M-Q7 interleaved units: spec_map uses np.tile instead of np.repeat -> test_kvgroup_blocks_and_rope_pairs.
- M-Q8 col map on rows: map_axis returns 0 for kind "col" -> test_planted_outlier_column.
- M-Q9 hidden all rows: map_axis returns 0 for kind "hidden" on down_proj -> test_hidden_plan.
"""

import numpy as np
import pytest
import torch

from mpq import quant

REPO = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
ALL_BITS = (2, 3, 4, 5, 6, 7, 8)


def rand(shape, seed=0, sd=0.02):
    return (np.random.default_rng(seed).standard_normal(shape) * sd).astype(np.float32)


def per_element_scale(q, cols):
    return np.repeat(q.scales.astype(np.float64), q.group, axis=1)[:, :cols]


def check_bound(w, bits, group=128):
    """|w - deq| <= s/2 + spacing(w); at a group's maximum also + L * (range/L - s) when s < range/L (fallback)."""
    q = quant.quantize(w, bits, group)
    d = q.dequant().astype(np.float64)
    rows, cols = w.shape
    s = per_element_scale(q, cols)
    L = (1 << bits) - 1
    ng = quant.n_groups(cols, group)
    lo = np.empty((rows, ng))
    hi = np.empty((rows, ng))
    for g in range(ng):  # independent of the module's vectorised min/max
        sl = w[:, g * group : (g + 1) * group].astype(np.float64)
        lo[:, g] = np.minimum(sl.min(axis=1), 0)
        hi[:, g] = np.maximum(sl.max(axis=1), 0)
    se = np.repeat((hi - lo) / L, group, axis=1)[:, :cols]
    is_max = w.astype(np.float64) == np.repeat(hi, group, axis=1)[:, :cols]
    extra = np.where(is_max, np.maximum(0.0, L * (se - s)), 0.0)
    err = np.abs(d - w.astype(np.float64))
    tol = s / 2 + extra + np.spacing(np.abs(w)).astype(np.float64)
    assert np.all(err <= tol), f"bits={bits}: max err/s = {(err / s).max():.4f}"
    return q


@pytest.mark.parametrize("bits", ALL_BITS)
@pytest.mark.parametrize("shape", [(64, 1024), (48, 576), (33, 300)])
def test_error_bound(bits, shape):
    w = rand(shape, seed=bits)
    w[5, 7] = 0.4  # one outlier
    w[9, :] = np.abs(w[9, :])  # an all-positive row: zero must stay in range
    q = check_bound(w, bits)
    assert q.stats.fallback <= 0.1 * q.stats.groups


@pytest.mark.parametrize("bits", ALL_BITS)
def test_codes_in_range(bits):
    w = rand((40, 640), seed=1)
    q = quant.quantize(w, bits, 128)
    L = (1 << bits) - 1
    assert q.codes.dtype == np.uint8 and q.zeros.dtype == np.uint8
    assert q.codes.max() <= L and q.zeros.max() <= L
    # every group spans its grid: codes 0 and L both present (what makes the quantizer idempotent)
    c = q.codes.reshape(40, 5, 128)
    assert np.all(c.min(axis=2) == 0) and np.all(c.max(axis=2) == L)


def test_b16_exact():
    w = rand((16, 256), seed=2)
    assert np.array_equal(quant.rtn(w, 16).view(np.uint32), w.view(np.uint32))
    sd = {"m.weight": torch.from_numpy(w)}
    out = quant.apply_plan(sd, {"m": {"bits": 16, "group": 128}})
    assert torch.equal(out["m.weight"], sd["m.weight"])
    bits = np.array([16, 2] * 8)
    d = quant.quantize_matrix("m", w, {"bits": 16, "group": 128, "maps": {"row": bits}})
    assert np.array_equal(d[bits == 16], w[bits == 16])
    assert not np.array_equal(d[bits == 2], w[bits == 2])


@pytest.mark.parametrize("bits", ALL_BITS)
def test_idempotent(bits):
    w = rand((64, 576), seed=3)
    w[1, 2] = -0.3
    d = quant.rtn(w, bits)
    assert np.array_equal(quant.rtn(d, bits).view(np.uint32), d.view(np.uint32))
    spec = {"bits": 4, "group": 128, "maps": {"col": np.random.default_rng(3).choice([2, 3, 8], 576)}}
    d1 = quant.quantize_matrix("m", w, spec)
    assert np.array_equal(quant.quantize_matrix("m", d1, spec), d1)


def test_group_off_by_one():
    # groups alternate between magnitude 1 and 1e-3: an element assigned to its neighbour's group is clipped or rounded
    # far beyond half a step
    rows, cols, g = 8, 128 * 4 + 50, 128
    w = rand((rows, cols), seed=4, sd=1.0)
    for k in range(quant.n_groups(cols, g)):
        if k % 2:
            w[:, k * g : (k + 1) * g] *= 1e-3
    for bits in (2, 4, 8):
        q = check_bound(w, bits, g)
        assert q.scales.shape == (rows, 5)
        # scales from the module's groups match scales from explicit slices (within the search window)
        for k in range(5):
            sl = w[:, k * g : (k + 1) * g]
            se = (np.maximum(sl.max(1), 0) - np.minimum(sl.min(1), 0)) / ((1 << bits) - 1)
            assert np.allclose(q.scales[:, k].astype(np.float64), se, rtol=0.02)


def test_row_map_equals_per_row():
    w = rand((50, 384), seed=5)
    bits = np.random.default_rng(5).choice([2, 3, 4, 8, 16], 50)
    d = quant.quantize_matrix("x.q_proj", w, {"bits": 8, "group": 128, "maps": {"row": bits}})
    for r in range(50):
        ref = quant.rtn(w[r : r + 1], int(bits[r]))
        assert np.array_equal(d[r : r + 1], ref), r
    # rows at 16 exact, rows at 2 at most 4 distinct values per group
    assert np.array_equal(d[bits == 16], w[bits == 16])
    for r in np.nonzero(bits == 2)[0]:
        for k in range(3):
            assert np.unique(d[r, k * 128 : (k + 1) * 128]).size <= 4


def test_col_map_equals_masked_tiers():
    w = rand((24, 700), seed=6)
    bits = np.random.default_rng(6).choice([2, 4, 16], 700)
    d = quant.quantize_matrix("x.o_proj", w, {"bits": 4, "group": 128, "maps": {"col": bits}})
    ref = np.empty_like(w)
    for b in (2, 4, 16):
        cols = np.nonzero(bits == b)[0]  # ascending original index; groups of 128 within the tier
        ref[:, cols] = quant.rtn(w[:, cols], b, 128)
    assert np.array_equal(d, ref)


def test_hidden_plan():
    rng = np.random.default_rng(7)
    H, I = 64, 96
    sd = {
        "L.mlp.gate_proj.weight": torch.from_numpy(rand((I, H), 7)),
        "L.mlp.up_proj.weight": torch.from_numpy(rand((I, H), 8)),
        "L.mlp.down_proj.weight": torch.from_numpy(rand((H, I), 9)),
    }
    u = rng.choice([2, 4, 8], I)
    out = quant.apply_plan(sd, quant.hidden_plan("L", u, group=32))
    for m in ("gate_proj", "up_proj"):
        w = sd[f"L.mlp.{m}.weight"].numpy()
        for j in range(I):
            assert np.array_equal(out[f"L.mlp.{m}.weight"][j].numpy(), quant.rtn(w[j : j + 1], int(u[j]), 32)[0])
    w = sd["L.mlp.down_proj.weight"].numpy()
    ref = np.empty_like(w)
    for b in (2, 4, 8):
        cols = np.nonzero(u == b)[0]
        ref[:, cols] = quant.rtn(w[:, cols], b, 32)
    assert np.array_equal(out["L.mlp.down_proj.weight"].numpy(), ref)
    # inconsistent maps across the layer are refused
    bad = quant.hidden_plan("L", u, group=32)
    bad["L.mlp.up_proj"]["maps"]["hidden"] = np.roll(u, 1)
    with pytest.raises(ValueError):
        quant.apply_plan(sd, bad)


def test_kvgroup_blocks_and_rope_pairs():
    H, hd, n_q, n_kv = 48, 16, 6, 2
    shapes = {"q_proj": (n_q * hd, H), "k_proj": (n_kv * hd, H), "v_proj": (n_kv * hd, H), "o_proj": (H, n_q * hd)}
    u = np.array([2, 8])
    plan = quant.kvgroup_plan("L", u, group=16)
    r = n_q // n_kv
    for m, shp in shapes.items():
        name = f"L.self_attn.{m}"
        _kind, axis, per = quant.spec_map(name, plan[name], shp)
        assert axis == (1 if m == "o_proj" else 0)
        heads_per_group = r if m in ("q_proj", "o_proj") else 1
        for g in range(n_kv):
            blk = per[g * heads_per_group * hd : (g + 1) * heads_per_group * hd]
            assert np.all(blk == u[g]), (m, g)
        if m in ("q_proj", "k_proj"):  # RoPE pairs i, i + hd/2 inside each head get the same bits
            for h in range(shp[0] // hd):
                i = np.arange(hd // 2) + h * hd
                assert np.array_equal(per[i], per[i + hd // 2])


def test_planted_outlier_column():
    n, g = 512, 128
    w = rand((n, n), seed=10)
    out_col = 37
    w[:, out_col] *= 100.0
    others = np.ones(n, bool)
    others[out_col] = False
    in_group = others.copy()
    in_group[g:] = False  # the other columns of the outlier's group
    uni = quant.rtn(w, 3)
    bits = np.full(n, 3)
    bits[out_col] = 8
    tier = quant.quantize_matrix("x.down_proj", w, {"bits": 3, "group": g, "maps": {"col": bits}})
    clean = quant.rtn(np.where(others[None, :], w, 0), 3)
    mse = lambda d, m: float(((d - w)[:, m] ** 2).mean())
    assert mse(tier, in_group) < 0.1 * mse(uni, in_group)  # measured 0.053 on this seed
    # with the outlier in its own tier the rest is quantized about as well as a matrix without it
    assert mse(tier, others) < 1.5 * mse(clean, others)


def _smollm2_tensors(names):
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(REPO, "model.safetensors", revision=REVISION)  # fails (not skips) if unavailable
    with safe_open(path, framework="pt") as f:
        return {n: f.get_tensor(n) for n in names}


@pytest.mark.parametrize("bits", (2, 3, 4, 8))
def test_error_bound_smollm2(bits):
    names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.down_proj.weight",
             "model.layers.15.mlp.up_proj.weight"]
    for n, t in _smollm2_tensors(names).items():
        w = t.to(torch.float32).numpy()
        q = check_bound(w, bits)
        d = q.dequant()
        assert np.array_equal(quant.rtn(d, bits), d), n
