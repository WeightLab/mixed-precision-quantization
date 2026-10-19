"""Tests of mpq/noise.py (task T9 statistics) against synthetic data with known truth.

Mutants that make these tests fail (recorded in tests/MUTANTS.md):
- N1 design_effect without the 1/m (deff = Var(seq means) / Var(tokens)) -> test_design_effect_known_icc fails.
- N2 ci_vs_n uses all sequences for every n -> test_ci_vs_n_scaling fails.
- N3 compare ignores dtype/bytes (byte_identical from max_abs_diff == 0 only) -> test_compare fails.
"""

from __future__ import annotations

import numpy as np

from mpq.noise import ci_vs_n, compare, design_effect


def test_design_effect_known_icc():
    rng = np.random.default_rng(0)
    n, m = 400, 511
    for s_u, s_e in [(0.0, 1.0), (0.3, 1.0), (1.0, 1.0)]:
        x = s_u * rng.normal(size=(n, 1)) + s_e * rng.normal(size=(n, m))
        icc = s_u**2 / (s_u**2 + s_e**2)
        want = 1 + (m - 1) * icc
        got = design_effect(x)
        # sampling error of Var(seq means) with n = 400: about sqrt(2/n) = 7% relative
        assert abs(got["deff"] - want) <= 0.2 * want + 0.2, (s_u, got["deff"], want)
        assert abs(got["icc"] - icc) <= 0.2 * icc + 0.001


def test_ci_vs_n_scaling():
    rng = np.random.default_rng(1)
    base = np.exp(0.5 * rng.normal(size=128))
    a = base * 1.05 + 0.05 * rng.normal(size=128)
    b = base + 0.05 * rng.normal(size=128)
    r = ci_vs_n(a, b, ns=(16, 32, 64, 128))
    assert [x["n_seq"] for x in r] == [16, 32, 64, 128]
    hw = np.array([x["diff_ci_halfwidth"] for x in r])
    # 1/sqrt(n): halving per factor 4 in n; allow sampling noise
    assert 1.4 < hw[0] / hw[2] < 2.8, hw
    assert 1.4 < hw[1] / hw[3] < 2.8, hw


def test_compare():
    a = np.arange(10, dtype=np.float32)
    assert compare(a, a.copy())["byte_identical"]
    b = a.copy()
    b[3] = np.nextafter(b[3], np.float32(100))
    c = compare(a, b)
    assert not c["byte_identical"] and c["n_different"] == 1 and c["max_abs_diff"] > 0
    assert not compare(a, a.astype(np.float64))["byte_identical"]
