"""Tests of mpq/adapter.py on random matrices.

Mutants that make these tests fail (recorded in tests/MUTANTS.md):
- A1 ``fit``: B not multiplied by L^{-1} (B = sqrt(S) V^T) -> test_weighted_fit_is_optimal fails.
- A2 ``fit``: solve with L instead of L^T -> test_weighted_fit_is_optimal fails.
- A3 ``fit``: damping added to the error but not to the comparison (percdamp ignored in ``damped_cholesky``) ->
  test_weighted_fit_is_optimal (residual equality) fails on an ill-conditioned H.
- A4 ``captured_fraction`` uses S instead of S^2 -> test_captured_fraction_matches_residual fails.
- A5 ``adapter_bits`` charges 8 bits per value -> test_adapter_bits fails.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg

from mpq import adapter, quant


def psd(n: int, seed: int, cond: float = 1e3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    ev = np.logspace(0, -np.log10(cond), n)
    return (Q * ev) @ Q.T


def test_weighted_fit_is_optimal():
    rng = np.random.default_rng(0)
    E = rng.standard_normal((48, 32)) * 1e-2
    H = psd(32, 1)
    r = 5
    f = adapter.fit(E, H, r_max=r)
    A, B = f.truncate(r)
    Hd = H + f.damp * np.eye(32)
    res = adapter.weighted_error(E - A @ B, Hd)
    # equals the sum of the dropped squared singular values of E L
    assert np.isclose(res, (f.singular[r:] ** 2).sum(), rtol=1e-8)
    # not worse than the plain truncated SVD of E and than random rank-r matrices under the weighted error
    U, S, Vt = linalg.svd(E, full_matrices=False)
    plain = (U[:, :r] * S[:r]) @ Vt[:r]
    assert res <= adapter.weighted_error(E - plain, Hd) * (1 + 1e-9)
    for seed in range(5):
        g = np.random.default_rng(seed)
        R = (g.standard_normal((48, r)) @ g.standard_normal((r, 32))) * 1e-3
        assert res < adapter.weighted_error(E - R, Hd)
    # and strictly better than the plain SVD on this ill-conditioned H
    assert res < 0.999 * adapter.weighted_error(E - plain, Hd)


def test_identity_is_plain_svd():
    rng = np.random.default_rng(2)
    E = rng.standard_normal((20, 30))
    f = adapter.fit(E, None, r_max=4)
    A, B = f.truncate(4)
    U, S, Vt = linalg.svd(E, full_matrices=False)
    assert np.allclose(A @ B, (U[:, :4] * S[:4]) @ Vt[:4], atol=1e-10)
    assert np.isclose(adapter.weighted_error(E - A @ B, None), (S[4:] ** 2).sum())


def test_captured_fraction_matches_residual():
    rng = np.random.default_rng(3)
    E = rng.standard_normal((30, 24))
    H = psd(24, 4)
    f = adapter.fit(E, H, r_max=24)
    Hd = H + f.damp * np.eye(24)
    tot = adapter.weighted_error(E, Hd)
    last = 0.0
    for r in (1, 3, 8, 24):
        A, B = f.truncate(r)
        frac = 1 - adapter.weighted_error(E - A @ B, Hd) / tot
        assert np.isclose(frac, f.captured_fraction(r), atol=1e-8)
        assert frac >= last
        last = frac
    assert np.isclose(last, 1.0, atol=1e-8)


def test_fit_rtn_reduces_error_and_fp16_roundtrip():
    rng = np.random.default_rng(5)
    W = (rng.standard_normal((64, 256)) * 0.02).astype(np.float32)
    H = psd(256, 6, cond=1e2)
    Q, f, A16, B16 = adapter.fit_rtn(W, 3, H, r_max=8)
    assert np.array_equal(Q, quant.rtn(W, 3, 128))
    assert A16.dtype == np.float16 and B16.dtype == np.float16
    Hd = H + f.damp * np.eye(256)
    e0 = adapter.weighted_error(W - Q, Hd)
    e1 = adapter.weighted_error(W - adapter.apply(Q, A16, B16), Hd)
    assert e1 < 0.9 * e0
    # fp16 rounding costs little against the fit
    A, B = f.truncate(8)
    assert abs(e1 - adapter.weighted_error(W - Q - A @ B, Hd)) < 0.02 * e0
    Qa, _fa, A16a, B16a = adapter.fit_rtn(W, 3, H, r_max=8, alternate=2)
    e2 = adapter.weighted_error(W - adapter.apply(Qa, A16a, B16a), Hd)
    assert (
        e2 <= e1 * 1.001
    )  # on this seed the alternating refit does not lose; recorded in the study if it does elsewhere


def test_adapter_bits():
    assert adapter.adapter_bits((3072, 1024), 16) == 16 * 16 * 4096
    assert adapter.adapter_bits((10, 10), 1) == 320
