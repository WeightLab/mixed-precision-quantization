"""scripts/qat_scale_diff.py: integer scales, fp16 scales and codes counted apart, per type."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import qat_scale_diff as sd

from mpq import kquant as kq


def blocks_q6k(rng, n=3):
    d = rng.uniform(1e-3, 2e-3, n).astype(np.float16)
    sc = rng.integers(-60, 60, (n, 16)).astype(np.int8)
    q = rng.integers(-32, 32, (n, 256)).astype(np.int8)
    return d, sc, q


def test_q6k_counts():
    rng = np.random.default_rng(0)
    d, sc, q = blocks_q6k(rng)
    ref = kq.pack_q6k(d, sc, q)
    sc2 = sc.copy()
    sc2[0, 3] += 2
    sc2[2, 0] -= 1
    q2 = q.copy()
    q2[1, 5] = -q2[1, 5] - 1
    ty, out = sd.diff(ref, kq.pack_q6k(d, sc2, q2))
    assert ty == "Q6_K"
    assert out["int_total"] == 48
    assert out["int_changed"] == 2
    assert out["int_max_abs"] == 2
    assert out["codes_changed"] == 1
    assert out["fp16_changed"] == 0


def test_q5k_scales_and_mins():
    rng = np.random.default_rng(1)
    n = 2
    d = rng.uniform(1e-3, 2e-3, n).astype(np.float16)
    dmin = rng.uniform(1e-3, 2e-3, n).astype(np.float16)
    sc = rng.integers(0, 60, (n, 8)).astype(np.uint8)
    m = rng.integers(0, 60, (n, 8)).astype(np.uint8)
    q = rng.integers(0, 32, (n, 8, 32)).astype(np.uint8)
    ref = kq.pack_q5k(d, dmin, sc, m, q)
    m2 = m.copy()
    m2[1, 7] += 3
    d2 = d.copy()
    d2[0] = np.float16(float(d[0]) * 2)
    ty, out = sd.diff(ref, kq.pack_q5k(d2, dmin, sc, m2, q))
    assert ty == "Q5_K"
    assert (out["int_total"], out["int_changed"], out["int_max_abs"]) == (32, 1, 3)
    assert out["fp16_changed"] == 1
    assert out["codes_changed"] == 0
