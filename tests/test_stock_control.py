"""Tests of scripts/stock_control.py on synthetic logs, and of stock_control.sh's file list against the analysis.

Mutants (tests/MUTANTS.md, M-SC1..M-SC3):
- M-SC1: ``analyze`` divides patched by stock (not stock by patched) for the KLD; test_analyze fails.
- M-SC2: the arm / ref time pairs every arm with the 1.0 GB ref's -ngl; test_analyze fails.
- M-SC3: the arm / ref time takes the ratio of the medians (not the median of the per-round ratios); test_analyze fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stock_control as sc

ROOT = Path(__file__).resolve().parents[1]


def _kld(d: Path, name: str, v: float) -> None:
    (d / f"kld_{name}.log").write_text(f"Mean    KLD:   {v:.6f} ±   0.000100\n")


def _bench(d: Path, name: str, ms: float) -> None:
    (d / f"bench_{name}.jsonl").write_text(
        json.dumps({"samples_ts": [1e3 / ms] * 3, "avg_ts": 1e3 / ms}) + "\n"
    )


def test_analyze(tmp_path):
    for b in sc.BUILDS:
        for f in sc.KLD_FILES:
            for t in sc.TEXTS:
                base = 0.04 if f.endswith("-C3") else 0.03
                _kld(tmp_path, f"{b}_{f}_{t}", base * (1.1 if b == "stock" else 1.0))
    # times: refs 100 ms patched; arms 95; the 1.0 GB refs (-ngl 25, 21, 19) 80; stock 1.2x everywhere; pa_00 and its
    # ref (patched) vary by round so that the median of per-round ratios (0.95) differs from the ratio of medians (2.85)
    arm_ms = [95.0, 285.0, 285.0, 600.0, 600.0]
    ref_ms = [100.0, 300.0, 300.0, 100.0, 100.0]
    files = {k for kv in sc.PAIRS.items() for k in kv} | {(f, 99) for f in sc.PURE}
    ten = {("Q4_K_M-C3", 25), ("Q5_K_M-C3", 21), ("Q6_K-C3", 19)}
    for b in sc.BUILDS:
        for f, n in files:
            for r in range(sc.ROUNDS):
                ms = 80.0 if (f, n) in ten else (100.0 if f.endswith("-C3") else 95.0)
                ms *= 1.2 if b == "stock" else 1.0
                if b == "patched" and f == "pa_00":
                    ms = arm_ms[r]
                if b == "patched" and (f, n) == ("Q4_K_M-C3", 8):
                    ms = ref_ms[r]
                _bench(tmp_path, f"{b}_{f}_n{n}_r{r}", ms)
    res = sc.analyze(tmp_path)
    assert res["kld_stock_over_patched"]["pa_00"]["C1p"] == pytest.approx(1.1)
    assert res["arm_over_mix_kld"]["stock"]["pa_00"]["E1"] == pytest.approx(0.75)
    assert res["arm_over_ref_time"]["patched"]["pa_00@10"] == pytest.approx(0.95)
    assert res["arm_over_ref_time"]["stock"]["pa_02@26"] == pytest.approx(95 / 80)
    assert res["time_stock_over_patched"]["pure_Q8_0@99"] == pytest.approx(1.2)


def test_shell_lists_match():
    """The shell runner scores and times exactly the files the analysis reads."""
    sh = (ROOT / "scripts/stock_control.sh").read_text()
    kline = next(
        x for x in sh.splitlines() if x.strip().startswith("for f in Q4_K_M-C3")
    )
    assert tuple(kline.split(" in ")[1].removesuffix("; do").split()) == sc.KLD_FILES
    pline = next(x for x in sh.splitlines() if x.startswith("PAIRS="))
    pairs = [
        (p.split(":")[0], int(p.split(":")[1])) for p in pline.split('"')[1].split()
    ]
    want = [k for kv in sc.PAIRS.items() for k in kv] + [(f, 99) for f in sc.PURE]
    assert pairs == want
