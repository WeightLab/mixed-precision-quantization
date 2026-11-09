"""Tests of scripts/analyze_placement_step1.py on synthetic llama-bench output (no model).

Mutants (tests/MUTANTS.md, M-PL1..M-PL3):
- M-PL1: ``split`` puts n layers on the GPU (not n - 1 with the output); test_split fails.
- M-PL2: ``bench`` takes the mean of the jsonl repetitions, not the median; test_bench_median fails.
- M-PL3: the read bytes count the embedding too; test_analyze_recovers_rates fails.
- M-PL4: the sweep fit without the intercept; test_analyze_recovers_rates fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_placement_step1 as ap

PARAMS = ap.MATRIX_W + ap.NORM_W


def size_of(bpw: float) -> int:
    return round(bpw * ap.MATRIX_W + 4 * ap.NORM_W)


def write(d: Path, tag: str, samples: list[float], size: int) -> None:
    rec = {
        "samples_ts": samples,
        "avg_ts": sum(samples) / len(samples),
        "stddev_ts": 0.0,
        "model_size": size,
        "model_n_params": PARAMS,
    }
    (d / f"bench_{tag}.jsonl").write_text(json.dumps(rec) + "\n")


def test_split():
    bpw = 1.0
    layer, out = ap.LAYER_W, ap.EMB_W
    assert ap.split(0, bpw) == (28 * layer + out, 0.0)
    assert ap.split(1, bpw) == (28 * layer, out)
    assert ap.split(7, bpw) == (22 * layer, 6 * layer + out)
    assert ap.split(99, bpw) == (0.0, 28 * layer + out)


def test_bench_median(tmp_path):
    write(tmp_path, "x", [10.0, 11.0, 30.0], size_of(1.0))
    assert ap.bench(tmp_path, "x")["ts"] == 11.0


def test_analyze_recovers_rates(tmp_path):
    # a machine with exact rates per byte: CPU 20 GB/s, GPU 80 GB/s, 5 ms fixed per token in a split
    cpu, gpu, fixed = 20e9, 80e9, 5e-3
    for t in ap.TYPES:
        bpw = {"Q8_0": 1.0625, "Q4_K": 0.5625, "Q4_0": 0.5625}.get(t, 0.5)
        size = size_of(bpw)
        read = (ap.N_LAYER * ap.LAYER_W + ap.EMB_W) * bpw
        for tag in (f"cpu_rp0_{t}", f"cpu_rp1_{t}"):
            write(tmp_path, tag, [cpu / read] * 3, size)
        write(tmp_path, f"gpu_{t}", [gpu / read] * 3, size)
        if t in ("Q8_0", "Q4_K", "Q4_0"):
            for n in ap.NGL:
                c, g = ap.split(n, bpw)
                write(
                    tmp_path, f"ngl{n}_{t}", [1 / (fixed + c / cpu + g / gpu)] * 3, size
                )
    res = ap.analyze(tmp_path)
    assert res["rates"]["Q8_0"]["cpu_GBps"] == pytest.approx(20.0)
    assert res["rates"]["Q4_K"]["gpu_GBps"] == pytest.approx(80.0)
    assert res["rates"]["Q8_0"]["cpu_ms_per_Gw"] == pytest.approx(1e3 * 1.0625 / 20.0)
    f = res["fits"]["Q4_K"]
    # t = fixed + read / gpu + cpu_bytes * (1 / cpu - 1 / gpu): 50 - 12.5 ms per GB
    assert f["ms_per_cpu_GB"] == pytest.approx(37.5, rel=1e-6)
    read = (ap.N_LAYER * ap.LAYER_W + ap.EMB_W) * 0.5625
    assert f["a_ms"] == pytest.approx(5.0 + read / 1e9 * 12.5, rel=1e-6)
    assert f["max_abs_rel_err"] < 1e-9
