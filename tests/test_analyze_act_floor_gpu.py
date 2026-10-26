"""Tests of scripts/analyze_act_floor_gpu.py on synthetic llama-perplexity logs (no model, no llama.cpp).

Mutants (tests/MUTANTS.md, M-G1..M-G3):
- M-G1: the gap is twin - file; test_gaps fails.
- M-G2: ``mean_kld`` ignores the exit line; test_failed_run_is_missing fails.
- M-G3: the sum-test gap subtracts the CPU twin instead of the GPU twin; test_sum_test fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_act_floor_gpu as af


def log(p: Path, kld: float, exit_code: int = 0):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        f"# kld\n====== KL divergence statistics ======\nMean    KLD:   {kld:.6f} ±   0.000010\nexit: {exit_code}\n"
    )


def fill(d: Path, gpu_twin: float = 0.009, cpu_twin: float = 0.0091):
    for be, tw in (("gpu", gpu_twin), ("cpu", cpu_twin)):
        log(d / "logs" / f"kld_BF16_{be}.txt", 0.00004)
        for i, t in enumerate(af.TYPES):
            log(d / "logs" / f"kld_{t}_{be}.txt", tw + 0.001 * (i + 1))
            log(d / "logs" / f"kld_{t}_twin_{be}.txt", tw)
    log(d / "logs" / "kld_F32_vs_cpu_base_gpu.txt", 0.0)


def test_gaps(tmp_path):
    fill(tmp_path)
    A = af.analyse(tmp_path)
    for i, t in enumerate(af.TYPES):
        assert abs(A["backends"]["gpu"]["types"][t]["gap"] - 0.001 * (i + 1)) < 1e-12
        assert abs(A["backends"]["cpu"]["types"][t]["gap"] - 0.001 * (i + 1)) < 1e-12
    assert A["control"]["gpu_f32_vs_cpu_base"] == 0.0


def test_failed_run_is_missing(tmp_path):
    fill(tmp_path)
    log(tmp_path / "logs" / "kld_Q6_K_gpu.txt", 0.5, exit_code=1)
    A = af.analyse(tmp_path)
    assert A["backends"]["gpu"]["types"]["Q6_K"]["file"] is None
    assert A["backends"]["gpu"]["types"]["Q6_K"]["gap"] is None
    assert "| Q6_K | - |" in af.report(A)


def test_sum_test(tmp_path):
    fill(tmp_path, gpu_twin=0.009, cpu_twin=0.0095)
    for m in af.MODES:
        for t in af.TYPES:
            log(tmp_path / "sum_test" / "logs" / f"kld_{t}_m{m}.txt", 0.0102)
    A = af.analyse(tmp_path)
    for m in af.MODES:
        for t in af.TYPES:
            assert abs(A["sum_test"][f"mode{m}"][t]["gap"] - 0.0012) < 1e-12


def test_cloud_gaps(tmp_path):
    p = tmp_path / af.CLOUD
    p.parent.mkdir(parents=True)
    p.write_text('{"Q8_0": {"difference": 0.0013}, "Q6_K": {"difference": 0.0072}}')
    assert af.load_cloud(tmp_path) == {"Q8_0": 0.0013, "Q6_K": 0.0072}
