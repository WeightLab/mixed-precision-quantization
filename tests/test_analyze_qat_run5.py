"""Tests of scripts/analyze_qat_run5.py on synthetic records (no model, no llama.cpp).

Mutants (tests/MUTANTS.md, M-R5a..M-R5c):
- M-R5a: ``kept_tuned`` counts epoch 0 as tuned; test_kept_tuned fails.
- M-R5b: ``analyse`` divides the arm by run 4 the other way; test_analyse fails.
- M-R5c: R5-E from ``e_dir`` taken as run 4's T2; test_analyse fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_qat_run5 as a5


def rec(v: float) -> dict:
    return {s: {"mean_kld": [v, 0.0]} for s in a5.SETS}


def test_kept_tuned():
    assert a5.kept_tuned([{"kept_epoch": 0}, {"kept_epoch": 3}, {"kept_epoch": 6}]) == 2


def test_analyse(tmp_path):
    for v in a5.ARMS:
        (tmp_path / v).mkdir()
        (tmp_path / f"{v}_gguf").mkdir()
        (tmp_path / v / "blocks.jsonl").write_text("\n".join(json.dumps({"kept_epoch": e}) for e in (0, 2, 6)) + "\n")
        h = {"ratios": {s: [0.6, 0.5, 0.7] for s in a5.SETS} | {"probe": 0.6}}
        (tmp_path / v / "analysis.json").write_text(json.dumps(h))
        arms = {a5.Q8: rec(0.002), a5.R4: rec(0.005), a5.key(v): rec(0.004 if v == "E" else 0.003)}
        (tmp_path / f"{v}_gguf" / "h2_kld.json").write_text(json.dumps({"arms": arms}))
    A = a5.analyse(tmp_path)
    assert abs(A["E"]["t2_gpu"]["C1p"] - 2.0) < 1e-12 and abs(A["E"]["t2_gpu_run4"]["E3"] - 2.5) < 1e-12
    assert abs(A["E"]["t2_over_run4"]["C2"] - 0.8) < 1e-12
    assert abs(A["over_E_t2"]["S"]["E1"] - 0.75) < 1e-12
    assert A["S"]["kept_tuned_epoch"] == 2
    B = a5.analyse(tmp_path, ("S",), e_dir=tmp_path)  # R5-E read from another run's directory (run 5b)
    assert "E" not in B and abs(B["over_E_t2"]["S"]["C2"] - 0.75) < 1e-12
