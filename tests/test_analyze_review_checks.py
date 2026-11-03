"""Tests of scripts/analyze_review_checks.py on synthetic KLD records (no model, no llama.cpp).

Mutants (tests/MUTANTS.md, M-RC1..M-RC2):
- M-RC1: ``ratio`` divides b by a; test_ratio_direction fails.
- M-RC2: ``a2`` takes a seed's llama.cpp ratio when a set is missing; test_a2_incomplete_seed fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_review_checks as ar


def rec(v: float, sets=ar.SETS) -> dict:
    return {s: {"mean_kld": [v, 0.0]} for s in sets}


def test_ratio_direction():
    A = {"ours": rec(0.02), "ref": rec(0.08)}
    r = ar.ratio(A, "ours", A, "ref")
    assert set(r) == set(ar.SETS) and all(abs(v - 0.25) < 1e-12 for v in r.values())


def test_a2_incomplete_seed(tmp_path, monkeypatch):
    R = tmp_path / "R"
    (R / "session_m/q4_gguf").mkdir(parents=True)
    (R / "session_m/q4").mkdir(parents=True)
    (R / "session_m/q4_gguf/h2_kld.json").write_text(json.dumps({"arms": {ar.Q4S: rec(0.1), ar.Q4T: rec(0.06)}}))
    h = {"ratios": {s: [0.5, 0.4, 0.6] for s in ar.SETS} | {"probe": 0.5}, "blocks": {"codes_changed_share": 0.01}}
    (R / "session_m/q4/analysis.json").write_text(json.dumps(h))
    monkeypatch.setattr(ar, "R", R)
    d = tmp_path / "d"
    for s in (0, 1):
        (d / f"a2/s{s}").mkdir(parents=True)
        (d / f"a2/s{s}_gguf").mkdir(parents=True)
        (d / f"a2/s{s}/analysis.json").write_text(json.dumps(h))
    (d / "a2/codes_compare.json").write_text("{}")
    full = {ar.Q4S: rec(0.1), ar.Q4T + "-s0": rec(0.05)}
    part = {ar.Q4S: rec(0.1), ar.Q4T + "-s1": rec(0.05, sets=("C1p", "C2"))}  # h2 stopped after the probe sets
    (d / "a2/s0_gguf/h2_kld.json").write_text(json.dumps({"arms": full}))
    (d / "a2/s1_gguf/h2_kld.json").write_text(json.dumps({"arms": part}))
    out = ar.a2(d)
    assert all(abs(v - 0.5) < 1e-12 for v in out["s0_llama"].values())
    assert abs(out["session_m_llama"]["E3"] - 0.6) < 1e-12
    assert "s1_llama" not in out
