"""Tests of scripts/session_k.py (plan logic, synthetic records, no model).

Mutants (tests/MUTANTS.md, M-K1..M-K4):
- M-K1: ``costs`` does not subtract the bg16 base; test_costs_and_prediction fails.
- M-K2: ``size_bits`` sizes the idx8 exact tier at 16 bits; test_size_bits fails.
- M-K3: ``make_plan`` sizes the k-bf16 exact tier at its idx8 size; test_plan_is_brute_force_optimum fails.
- M-K4: ``predict`` gives the exact tier the Q8_0 cost; test_costs_and_prediction fails.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import session_k as sk

LIN = ["a", "b", "c"]
N = [4096, 2048, 8192]
IDX8 = [4096 * 10.8, 2048 * 10.9, 8192 * 10.7]


def rec(v: float) -> dict:
    return {"domains": {d: {"mean_kl_pos1": v, "mean_kl": 10 * v} for d in sk.PROBE}}


def records() -> dict:
    R = {sk.BASE: rec(0.001)}
    cost = {80: [1e-5, 2e-5, 5e-3], 60: [1e-4, 3e-4, 1e-2], 50: [4e-4, 1e-3, 2e-2], 40: [2e-3, 4e-3, 8e-2]}
    for t, c in cost.items():
        for m, x in zip(LIN, c, strict=True):
            R[sk.single_key(m, t)] = rec(0.001 + x)
    return R


def test_costs_and_prediction():
    R = records()
    np.testing.assert_allclose(sk.costs(R, LIN, 60), [1e-4, 3e-4, 1e-2], rtol=1e-9)
    assert np.all(sk.costs(R, LIN, 16) == 0)
    assert abs(sk.predict(R, LIN, [16, 60, 40]) - (0.001 + 3e-4 + 8e-2)) < 1e-12


def test_size_bits():
    C = sk.size_bits(N, IDX8, (16, 80, 40), "idx8")
    np.testing.assert_allclose(C[:, 0], IDX8)
    np.testing.assert_allclose(C[:, 1], np.array(N) * 8.5)
    np.testing.assert_allclose(C[:, 2], np.array(N) * 4.5)
    np.testing.assert_allclose(sk.size_bits(N, IDX8, (16,), "bf16")[:, 0], np.array(N) * 16.0)


def test_plan_is_brute_force_optimum():
    R = records()
    budgets = {"Q8_0": 8.5, "Q6_K": 6.5625, "Q5_K_M": 5.641666666666667}
    P = sk.make_plan(R, LIN, N, IDX8, budgets)
    n = np.asarray(N, np.float64)
    for s, b in budgets.items():
        for name, tiers in sk.SETS.items():
            key = f"k/{s}/{name}"
            if key not in P["arms"]:
                assert name == "k-only" and s == "Q8_0"
                continue
            S = np.stack([sk.costs(R, LIN, t) for t in tiers], 1)
            C = sk.size_bits(N, IDX8, tiers, "idx8" if name == "k-exact" else "bf16")
            best = min(
                sum(S[i, j] for i, j in enumerate(c))
                for c in itertools.product(range(len(tiers)), repeat=len(LIN))
                if sum(C[i, j] for i, j in enumerate(c)) <= b * n.sum()
            )
            assert abs(P["arms"][key]["predicted_pos1"] - (0.001 + best)) < 1e-12, key
    # c (8192 weights, costly at Q8_0) fits exact at its idx8 size (10.7 bits) but not at 16 bits
    assert P["arms"]["k/Q8_0/k-exact"]["tiers"][2] == 16
    assert P["arms"]["k/Q8_0/k-bf16"]["tiers"][2] != 16
