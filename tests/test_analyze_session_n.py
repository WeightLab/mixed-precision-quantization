"""Tests of scripts/analyze_session_n.py on synthetic records (no model).

Mutants (tests/MUTANTS.md, M-N6..M-N8):
- M-N6: ``same_base`` compares only the first domain; test_same_base fails.
- M-N7: ``tier_summary`` counts Q3_K costs at or above Q4_K's; test_tier_summary fails.
- M-N8: ``ref_of`` matches a file by its first four characters; test_ref_of fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_session_n as an
import session_k as k


def rec(v: float) -> dict:
    return {"domains": {d: {k.METRIC: v} for d in k.PROBE}}


def test_same_base():
    a, b = rec(0.1), rec(0.1)
    assert an.same_base(a, b)
    b["domains"][k.PROBE[-1]][k.METRIC] = 0.1000001
    assert not an.same_base(a, b)


def test_tier_summary():
    lin = ["a", "b"]
    R = {k.BASE: rec(0.0)}
    for m, c40, c42, c30 in (("a", 0.01, 0.012, 0.03), ("b", 0.02, 0.02, 0.02)):
        R[k.single_key(m, 40)], R[k.single_key(m, 42)], R[k.single_key(m, 30)] = rec(c40), rec(c42), rec(c30)
    S = an.tier_summary(R, lin)
    assert S["q3k_above_q4k"] == 1  # b ties: not above
    assert abs(S["summed"]["30"] - 0.05) < 1e-12 and abs(S["iq4xs_over_q4k_median"] - 1.1) < 1e-12


def test_ref_of():
    assert an.ref_of("n/Q3_K_M-imat-defemb/k-only/emb60") == "Q3_K_M-imat-defemb"
    assert an.ref_of("n/IQ4_XS-imat-defemb/k-only/emb") == "IQ4_XS-imat-defemb"
    assert an.ref_of("n/4.00/k-only/emb") == "Q3_K_S-imat-defemb"
