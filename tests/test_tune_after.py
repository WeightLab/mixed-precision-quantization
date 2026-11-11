"""Tests of scripts/tune_after.py (no model): the job order, the arms against session PT's plan, and the analysis on
synthetic KLD logs and block records.

Mutants (tests/MUTANTS.md, M-TA1..M-TA3):
- M-TA1: ``analyze`` divides the tuned arm by the untuned mix (not the tuned mix); test_analyze fails.
- M-TA2: the held-out mean takes all five texts; test_analyze fails.
- M-TA3: ``jobs`` puts the controls' KLD after the tuning; test_jobs_order fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tune_after as ta

ROOT = Path(__file__).resolve().parents[1]
RUNNER_KINDS = {
    "fetch",
    "convert",
    "texts",
    "tokcheck",
    "base",
    "pquant",
    "kld",
    "qat",
    "qatgguf",
    "rmqat",
}


def test_arms_match_pt_plan():
    """Each arm's file, output and embedding types are session PT's (its jobs file)."""
    p = json.loads(
        (ROOT / "results/desktop/placement_tiers/plan2/plan.json").read_text()
    )["arms"]
    pq = {
        x.split()[1]: " ".join(x.split()[2:4])
        for x in (ROOT / "results/desktop/placement_tiers/plan2/jobs_pt2.txt")
        .read_text()
        .splitlines()
        if x.startswith("pquant ")
    }
    for arm, (f, q, mix) in ta.ARMS.items():
        assert p[arm]["file"] == f and p[arm]["mix"] == mix
        assert pq[f] == q


def test_jobs_order(tmp_path):
    j = ta.jobs(tmp_path)
    assert {x.split()[0] for x in j} <= RUNNER_KINDS
    pos = {x: i for i, x in enumerate(j)}
    last_base = max(i for i, x in enumerate(j) if x.startswith("base "))
    for f, types, _ in ta.ARMS.values():
        assert last_base < pos[f"pquant {f} {types} {f}.types.txt C3"]
        q = pos[f"qat {f}-tuned {f} C3"]
        assert pos[f"qatgguf {f}-tuned {f}"] == q + 1
        for t in ta.EVAL:
            assert pos[f"kld {f}-tuned {t}"] > q + 1
            if f in ta.CONTROLS:
                assert (
                    pos[f"kld {f} {t}"] < q
                )  # the untuned file is scored before its tuning


def _kld(d: Path, name: str, t: str, v: float) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / f"kld_{name}_{t}.log").write_text(
        f"...\nMean    KLD:   {v:.6f} ±   0.000100\n"
    )


def test_analyze(tmp_path):
    tad, pt, aq = tmp_path / "ta", tmp_path / "pt", tmp_path / "aq"
    arm, (f, _, mix) = next(iter(ta.ARMS.items()))
    vals = {"C1p": 1.0, "C2": 2.0, "E1": 1.0, "E2": 1.0, "E3": 4.0}
    for t, v in vals.items():
        _kld(tad, f"{f}-tuned", t, 0.01 * v)  # tuned arm
        _kld(pt, f, t, 0.02 * v)  # untuned arm: tuned / untuned 0.5
        _kld(aq, f"{mix}-C3-tuned", t, 0.04)  # tuned mix: flat
        _kld(aq, f"{mix}-C3", t, 0.05)
    _kld(tad, f, "C1p", 0.02)
    for t in ta.EVAL:
        _kld(tad, f, t, 0.02 * vals[t])
    (pt / "analysis_pt.json").write_text(
        json.dumps({"rows": {arm: {"time_over_ref": 0.97}}})
    )
    q = tad / f"qat_{f}-tuned"
    q.mkdir()
    (q / "blocks.jsonl").write_text(
        "\n".join(
            json.dumps({"block": b, "kept_epoch": 0 if b == 2 else 2, "seconds": 60.0})
            for b in range(28)
        )
        + "\n"
    )
    r = ta.analyze(tad, pt, aq)["rows"][arm]
    assert r["tuned_over_untuned_E_mean"] == pytest.approx(0.5)
    # tuned arm / tuned mix: E1 0.25, E2 0.25, E3 1.0 -> 0.5 (all five texts would give 0.45)
    assert r["tuned_over_tuned_mix"]["C2"] == pytest.approx(0.5)
    assert r["tuned_over_tuned_mix_E_mean"] == pytest.approx(0.5)
    assert r["untuned_over_mix_E_mean"] == pytest.approx(0.02 * 2 / 0.05)
    assert r["time_over_ref"] == 0.97
    assert r["block2_kept_epoch"] == 0 and r["minutes"] == pytest.approx(28.0)
    c = ta.analyze(tad, pt, aq)["controls"]["pa_00"]
    assert all(a == b for a, b in c.values())
