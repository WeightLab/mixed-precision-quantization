"""Tests of scripts/make_data_m.py (no download).

Mutants (tests/MUTANTS.md, M-D1..M-D3):
- M-D1: ``interleave`` takes the domains in the order code, ca, en; test_interleave fails.
- M-D2: ``clean_windows`` keeps a window that shares a 32-token window with the forbidden set; test_clean_windows fails.
- M-D3: ``clean_windows`` steps by half a window (overlapping windows); test_clean_windows fails.
- M-D4: ``clean_windows`` ignores the stride; test_clean_windows_stride fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_data_m as mm

from mpq.data import window_keys


def test_interleave():
    en, ca, code = (np.full((n, 4), v) for n, v in ((2, 1), (2, 2), (1, 3)))
    out, order = mm.interleave(en, ca, code)
    assert order == ["en", "ca", "code", "en", "ca"] and out[:, 0].tolist() == [1, 2, 3, 1, 2]
    try:
        mm.interleave(en, ca, np.full((3, 4), 3))
        raise AssertionError("unbalanced counts accepted")
    except (ValueError, IndexError):
        pass


def test_clean_windows():
    ids = np.arange(64 * 10, dtype=np.int64)
    bad = ids[64 * 2 : 64 * 2 + 64][None]  # window 2 is forbidden
    out, keep, drop, end = mm.clean_windows(ids, 3, 64, window_keys(bad), start=0)
    assert keep == [0, 1, 3] and drop == [2] and end == 4 * 64
    assert np.array_equal(out[2], ids[192:256])
    assert not any(window_keys(w[None]) & window_keys(bad) for w in out)
    try:
        mm.clean_windows(ids, 20, 64, set(), start=0)
        raise AssertionError("ran past the end")
    except ValueError:
        pass


def test_clean_windows_stride():
    ids = np.arange(64 * 20, dtype=np.int64)
    bad = ids[64 * 3 : 64 * 4][None]  # the window at slot k=1 with stride 3
    out, keep, drop, end = mm.clean_windows(ids, 3, 64, window_keys(bad), start=0, stride=3)
    assert keep == [0, 2, 3] and drop == [1]
    assert [int(w[0]) for w in out] == [0, 6 * 64, 9 * 64] and end == 9 * 64 + 64
