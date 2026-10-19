"""Tests of mpq/alloc.py (bit allocation under a byte budget, and its matched-size controls).

Mutants that make these tests fail (runs recorded in tests/MUTANTS.md):
- M-A1 no constraint: the MILP's size constraint has an infinite upper bound -> test_budget_respected_and_tight,
  test_hand_computed_three_units.
- M-A2 maximise: the MILP objective is negated -> test_hand_computed_three_units, test_monotone_in_budget.
- M-A3 budget-ignoring random: random_alloc draws a uniform random tier per unit -> test_controls_matched.
- M-A4 no repair: _repair returns its input unchanged -> test_controls_matched.
- M-A5 greedy without hull order: steps taken in unit order instead of by loss reduction per bit -> test_greedy_vs_milp.
- M-A6 map overhead ignored: allocate() does not subtract the map bits -> test_map_overhead_counted.
- M-A7 inverted not inverted: inverted_alloc orders units by decreasing sensitivity -> test_controls_matched.
"""

import itertools

import numpy as np
import pytest

from mpq import alloc


def instance(U, tiers, seed, group=128, spread=1.5):
    """Units of random size with a loss that falls ~4x per bit (RTN-like), scaled by a heavy-tailed sensitivity."""
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 20, U) * 1024
    a = rng.lognormal(0.0, spread, U)
    S = a[:, None] * n[:, None] * 4.0 ** (-np.asarray(tiers, float))[None, :]
    C = alloc.size_table(n, tiers, group)
    return S, C, n


def test_hand_computed_three_units():
    # tiers 2/4/8; sizes in bits; budget 1800. By enumeration (tiers of u0, u1, u2):
    # u2 at 8 needs 1600 + 400 > 1800; u2 at 2 leaves 1400: best (8, 4, 2) = 0 + 1 + 20 = 21;
    # u2 at 4 leaves 1000: (8, 2) = 0 + 4 + 2 = 6, (4, 4) = 4 + 1 + 2 = 7, (2, 8) = 12, (4, 2) = 10 -> optimum (8, 2, 4) = 6
    tiers = [2, 4, 8]
    S = np.array([[10, 4, 0], [4, 1, 0], [20, 2, 0]], float)
    C = np.array([[200, 400, 800], [200, 400, 800], [400, 800, 1600]], float)
    a = alloc.allocate(S, C, 1800, tiers, method="milp")
    assert a.bits.tolist() == [8, 2, 4]
    assert a.objective == 6 and a.size_bits == 1800
    # the greedy is not exact on this tiny instance: it stops at (4, 4, 4) = 7
    g = alloc.allocate(S, C, 1800, tiers, method="greedy")
    assert g.bits.tolist() == [4, 4, 4] and g.objective == 7


@pytest.mark.parametrize("tiers", [[8, 4, 2], [8, 4, 3], [6, 4, 3], [2, 3, 4, 5, 6, 8]])
def test_budget_respected_and_tight(tiers):
    S, C, n = instance(300, tiers, seed=len(tiers) + tiers[-1])
    budget = 0.5 * (C.min(axis=1).sum() + C.max(axis=1).sum())
    a = alloc.allocate(S, C, budget, tiers, method="milp")
    assert a.size_bits <= budget
    slack = budget - a.size_bits
    r = np.arange(len(n))
    cur_c, cur_s = C[r, a.tier_idx], S[r, a.tier_idx]
    fits = C - cur_c[:, None] <= slack
    assert not np.any(fits & (S < cur_s[:, None] - 1e-9 * np.abs(cur_s[:, None]))), "an upgrade still fits"
    assert slack < (C.max(axis=1) - C.min(axis=1)).max()


def test_tier_order_irrelevant():
    tiers = [8, 4, 3]
    S, C, _ = instance(120, tiers, seed=3)
    budget = C[:, 1].sum()
    a = alloc.allocate(S, C, budget, tiers, method="milp")
    p = [2, 0, 1]
    b = alloc.allocate(S[:, p], C[:, p], budget, [tiers[i] for i in p], method="milp")
    assert np.array_equal(a.bits, b.bits) and abs(a.objective - b.objective) <= 1e-9 * a.objective


@pytest.mark.parametrize("method", ["milp", "greedy"])
def test_monotone_in_budget(method):
    tiers = [8, 4, 2]
    S, C, _ = instance(200, tiers, seed=4)
    lo, hi = C.min(axis=1).sum(), C.max(axis=1).sum()
    objs = [alloc.allocate(S, C, lo + f * (hi - lo), tiers, method=method).objective
            for f in np.linspace(0, 1, 9)]
    assert all(b <= a * (1 + 1e-12) for a, b in itertools.pairwise(objs))
    assert objs[-1] < objs[0]


@pytest.mark.parametrize("tiers,seed", [([8, 4, 2], 0), ([8, 4, 3], 1), ([6, 4, 3], 2), (list(alloc.CONTINUOUS), 3)])
def test_greedy_vs_milp(tiers, seed):
    S, C, _ = instance(400, tiers, seed)
    lo, hi = C.min(axis=1).sum(), C.max(axis=1).sum()
    for f in (0.15, 0.4, 0.7):
        budget = lo + f * (hi - lo)
        m = alloc.allocate(S, C, budget, tiers, method="milp")
        g = alloc.allocate(S, C, budget, tiers, method="greedy")
        assert g.size_bits <= budget
        assert g.objective <= 1.01 * m.objective, (f, g.objective / m.objective)
        assert g.objective >= m.objective * (1 - 1e-9)


def test_auto_switches_to_greedy():
    tiers = [8, 4, 2]
    S, C, _ = instance(alloc.EXACT_LIMIT + 1, tiers, seed=5)
    a = alloc.allocate(S, C, C[:, 1].sum(), tiers)
    assert a.method == "greedy" and a.size_bits <= C[:, 1].sum()


def test_map_overhead_counted():
    tiers = [8, 4, 2]
    S, C, n = instance(150, tiers, seed=6)
    budget = C[:, 1].sum()
    a = alloc.allocate(S, C, budget, tiers, method="milp", map_units=len(n))
    assert a.overhead_bits == 2 * len(n)
    assert a.total_bits <= budget


def test_n_tiers_and_continuous():
    cands = alloc.CONTINUOUS
    S, C, _ = instance(60, cands, seed=7)
    budget = C[:, 2].sum()  # 4 bits per weight everywhere
    cont = alloc.allocate(S, C, budget, cands, method="milp", map_units=60)
    assert cont.overhead_bits == 3 * 60
    for k in (2, 3, 4):
        a = alloc.allocate_n_tiers(S, C, budget, cands, k, method="milp", map_units=60)
        assert len(a.tiers) == k and a.n_tiers_used == k
        assert a.total_bits <= budget and a.overhead_bits == 60 * alloc.map_bits(k)
    nomap = [alloc.allocate_n_tiers(S, C, budget, cands, k, method="milp").objective for k in (2, 3, 4)]
    full = alloc.allocate(S, C, budget, cands, method="milp").objective
    assert full <= min(nomap) * (1 + 1e-9)


def test_controls_matched():
    tiers = [8, 4, 2]
    S, C, n = instance(500, tiers, seed=8, spread=2.0)
    budget = C[:, 1].sum()
    ref = alloc.allocate(S, C, budget, tiers, method="milp")
    tol = alloc.bpw_tolerance(int(n.sum()))  # 0.01 bpw
    rand = [alloc.random_alloc(ref, C, n, seed, tol, S=S) for seed in range(5)]
    inv = alloc.inverted_alloc(ref, S, C, n, tol)
    for a in rand + [inv]:
        assert abs(a.size_bits - ref.size_bits) <= tol, a.method
        for t in range(3):  # same weight count per tier within the size of the largest unit
            assert abs(n[a.tier_idx == t].sum() - n[ref.tier_idx == t].sum()) <= 3 * n.max()
    rand_obj = np.mean([a.objective for a in rand])
    assert ref.objective < rand_obj < inv.objective
    assert len({tuple(a.tier_idx) for a in rand}) == 5  # seeds differ
    # within-matrix shuffle: 25 "matrices" of 20 equal-size units; per-matrix bits kept exactly
    groups = np.repeat(np.arange(25), 20)
    n2 = np.repeat(np.random.default_rng(9).integers(1, 9, 25) * 1024, 20)
    S2 = S[:, :] * (n2 / n)[:, None]
    C2 = alloc.size_table(n2, tiers)
    ref2 = alloc.allocate(S2, C2, C2[:, 1].sum(), tiers, method="milp")
    sh = alloc.within_matrix_shuffle(ref2, C2, groups, 0, alloc.bpw_tolerance(int(n2.sum())), S=S2)
    assert sh.size_bits == ref2.size_bits
    for g in range(25):
        m = groups == g
        assert sorted(sh.bits[m]) == sorted(ref2.bits[m])
    assert not np.array_equal(sh.bits, ref2.bits)
    assert sh.objective > ref2.objective


def test_controls_repair_heterogeneous_sizes():
    """Units of very different size: placement alone misses the band, the repair must bring it back."""
    tiers = [8, 4, 2]
    rng = np.random.default_rng(10)
    n = (rng.lognormal(0, 1.5, 400) * 4096).astype(int) // 128 * 128 + 128
    S = rng.lognormal(0, 2, 400)[:, None] * n[:, None] * 4.0 ** (-np.array(tiers, float))
    C = alloc.size_table(n, tiers)
    ref = alloc.allocate(S, C, C[:, 1].sum() * 0.97, tiers, method="milp")
    tol = alloc.bpw_tolerance(int(n.sum()), 0.002)
    for seed in range(3):
        a = alloc.random_alloc(ref, C, n, seed, tol, S=S)
        assert abs(a.size_bits - ref.size_bits) <= tol
    inv = alloc.inverted_alloc(ref, S, C, n, tol)
    assert abs(inv.size_bits - ref.size_bits) <= tol
