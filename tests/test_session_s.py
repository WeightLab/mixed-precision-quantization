"""Tests of scripts/session_s.py (plan logic, no model).

Mutants (tests/MUTANTS.md, M-SS1..M-SS4):
- M-SS1: ``singles`` reads the all-position KL (``METRIC`` -> "mean_kl"); test_singles_use_positions_1_510 fails.
- M-SS2: ``shapes`` counts whole groups only (``-(-c // 128)`` -> ``c // 128``); test_budget_is_uniform_size fails.
- M-SS3: ``_plan`` passes the exact tier as RTN 16 instead of leaving the matrix out; test_plan_leaves_exact_out fails.
- M-SS4: ``make_plan`` allocates against 97% of the budget; test_plan_is_brute_force_optimum fails.
- M-SS5: ``size_tables`` ignores ``exact_bits``; test_idx8_accounting_uses_given_exact_size fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import session_a as sa
import session_s as ss

from mpq import quant

LIN = ["a", "b", "c", "d"]
SHAPE = {"a": (8, 960), "b": (8, 960), "c": (16, 256), "d": (4, 2560)}


def rec(pos1: float, all_: float) -> dict:
    return {"domains": {d: {"mean_kl_pos1": pos1, "mean_kl": all_} for d in ss.PROBE}}


def records(cost: dict) -> dict:
    R = {ss.BASE: rec(0.001, 0.01)}
    for b in (4, 5, 6, 8):
        for m in LIN:
            c = cost[m] * 2.0 ** (-(b - 4))
            R[ss.single_key(m, b)] = rec(0.001 + c, 0.01 + 10 * c + (1.0 if m == "a" else 0.0))
    for b in ss.UNIFORM:
        R[ss.uniform_key(b)] = rec(0.002, 0.02)
    return R


def info() -> dict:
    sa._W.clear()
    sa._W.update({m: np.zeros(s, np.float32) for m, s in SHAPE.items()})

    class W:
        linears = LIN

    return ss.shapes(W)


def test_singles_use_positions_1_510():
    R = records({"a": 0.004, "b": 0.001, "c": 0.002, "d": 0.0005})
    np.testing.assert_allclose(ss.singles(R, LIN, 4), [0.004, 0.001, 0.002, 0.0005], rtol=1e-9)


def test_budget_is_uniform_size():
    I = info()
    assert I["a"]["n_groups"] == 8 * 8  # 960 = 7 x 128 + 64: 8 groups per row
    for b in (4, 6, 8):
        exp = sum(r * c * b + r * quant.n_groups(c, 128) * (16 + b) for r, c in SHAPE.values())
        assert ss.budget(I, LIN, b) == exp


def test_plan_is_brute_force_optimum():
    # ground truth: every assignment of the 4 matrices to the tiers, the cheapest predicted KL within the budget
    import itertools

    I = info()
    R = records({"a": 0.5, "b": 0.001, "c": 0.002, "d": 0.0005})
    P = ss.make_plan(R, I)
    for b, tiers in ss.ARMS:
        v = P["arms"][ss.arm_key(b, tiers)]
        _n, C = ss.size_tables(I, LIN, tiers)
        S = ss.cost_table(R, LIN, tiers)
        B = ss.budget(I, LIN, b)
        best = min(
            (sum(S[i, j] for i, j in enumerate(c)), c)
            for c in itertools.product(range(len(tiers)), repeat=len(LIN))
            if sum(C[i, j] for i, j in enumerate(c)) <= B
        )
        assert v["size_bits"] <= B + 1e-6
        assert abs(v["predicted_pos1"] - (P["base_pos1"] + best[0])) < 1e-12, (b, tiers)
    assert P["arms"][ss.arm_key(5, (16, 6, 5, 4))]["tiers"][LIN.index("a")] in (16, 6)


def test_idx8_accounting_uses_given_exact_size():
    I = info()
    R = records({"a": 0.5, "b": 0.001, "c": 0.002, "d": 0.0005})
    idx8 = {m: {"bits": 1.0} for m in LIN}  # exact nearly free: every matrix goes exact
    P = ss.make_plan(R, I, idx8)
    v = P["arms"][ss.arm_key(6, (16, 6, 5), "idx8")]
    assert v["tiers"] == [16] * 4 and v["size_bits"] == 4.0
    assert ss.arm_key(5, (6, 5, 4), "idx8") not in P["arms"]


def test_plan_leaves_exact_out():
    p = ss._plan(LIN, [16, 6, 5, 16])
    assert "a" not in p and "d" not in p
    assert p["b"] == {"bits": 6, "group": 128} and p[sa.EMB] == {"bits": 8, "group": 128}
