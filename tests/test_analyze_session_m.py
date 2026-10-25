"""Tests of scripts/analyze_session_m.py on synthetic KLD records (no model, no llama.cpp).

Mutants (tests/MUTANTS.md, M-M5..M-M7):
- M-M5: ``long_ratios`` divides the reference by our file; test_long_ratios fails.
- M-M6: ``check`` M-6 drops the "below 1" condition; test_check_m6 fails.
- M-M7: ``SAME_SIZE`` keeps l/T1 (larger than Q8_0); test_check_m6 fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_session_m as am

TAGS = [f"{t}/c{c}" for t in am.LONG for c in (2048, 512)]


def runs(ours: float, refs: float, t1: float | None = None) -> dict:
    """Every reference at KLD ``refs``, every file of ours at ``ours`` (l/T1 at ``t1`` if given)."""
    R = {}
    for k, ref in am.LONG_PAIRS.items():
        R[ref] = {t: {"mean_kld": [refs, 0.0]} for t in TAGS}
        v = t1 if (k == "l/T1" and t1 is not None) else ours
        R[k] = {t: {"mean_kld": [v, 0.0]} for t in TAGS}
    return R


def test_long_ratios():
    L = am.long_ratios(runs(0.02, 0.04))
    assert set(L) == set(am.LONG_PAIRS) and set(L["m/B-qat"]) == set(TAGS)
    assert all(abs(v - 0.5) < 1e-12 for r in L.values() for v in r.values())


def base(lr: dict) -> dict:
    """Records where M-1..M-5 all hit, with the given long-context ratios."""
    f = {s: 1.0 for s in am.SETS}
    return {
        "imatrix_c3_over_c1": {k: f | {"E2": 0.9, "E3": 0.9} for k in (am.Q4K, am.Q6K)},
        "q4_over_llama": {"E1": 0.6, "E2": 0.7, "E3": 0.7},
        "q5_over_llama": {s: 0.8 for s in am.SETS},
        "B_over_llama_c3": {s: 0.5 for s in am.SETS},
        "B_over_run3_B": {"C1p": 1.1, "C2": 0.9, "E1": 1.1, "E2": 0.9, "E3": 0.9},
        "long_ratios": lr,
    }


def test_check_m6():
    assert all(am.check(base(am.long_ratios(runs(0.02, 0.04)))).values())
    # one same-size file above 1 at both lengths: same ratio at 2048 and 512, so only "below 1" can catch it
    above = am.long_ratios(runs(0.02, 0.04))
    above["l/Q8_0"] = {t: 1.05 for t in TAGS}
    assert not am.check(base(above))["M-6"]
    # T1 is not a same-size pair: its ratio does not count
    assert am.check(base(am.long_ratios(runs(0.02, 0.04, t1=0.08))))["M-6"]


def test_check_bounds():
    A = base(am.long_ratios(runs(0.02, 0.04)))
    A["B_over_llama_c3"]["E2"] = 0.39
    assert not am.check(A)["M-4"]
    A["B_over_run3_B"]["E1"] = 1.26
    assert not am.check(A)["M-5"]
