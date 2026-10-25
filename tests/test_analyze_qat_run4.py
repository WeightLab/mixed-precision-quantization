"""Tests of scripts/analyze_qat_run4.py on synthetic h2 records (no model, no llama.cpp).

Mutants (tests/MUTANTS.md, M-R1..M-R2):
- M-R1: ``tuned_over_llama_Q8_0`` divides by the same-size file instead of Q8_0; test_ratios fails.
- M-R2: ``tuned_over_untuned`` divides by the same-size llama.cpp file; test_ratios fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_qat_run4 as ar


def h2(path: Path, vals: dict[str, float]):
    path.mkdir(parents=True, exist_ok=True)
    arms = {k: {s: {"mean_kld": [v, 0.0]} for s in ar.SETS} for k, v in vals.items()}
    (path / "h2_kld.json").write_text(json.dumps({"arms": arms}))


def test_ratios(tmp_path):
    q6, q8 = ar.ARMS["Q6"], ar.ARMS["Q8"]
    h2(tmp_path / "src", {q6[0]: 0.012, q6[2]: 0.016, q8[0]: 0.0024, ar.Q8: 0.0025})
    h2(tmp_path / "Q6_gguf", {q6[1]: 0.008})
    h2(tmp_path / "Q8_gguf", {q8[1]: 0.002})
    A = ar.analyse(tmp_path)["arms"]
    for s in ar.SETS:
        assert abs(A["Q6"]["tuned_over_untuned"][s] - 0.008 / 0.012) < 1e-12
        assert abs(A["Q6"]["tuned_over_llama_same_size"][s] - 0.5) < 1e-12
        assert abs(A["Q6"]["tuned_over_llama_Q8_0"][s] - 3.2) < 1e-12
        assert abs(A["Q8"]["tuned_over_llama_Q8_0"][s] - 0.8) < 1e-12
