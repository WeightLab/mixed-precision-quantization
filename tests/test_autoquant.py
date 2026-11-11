"""Tests of scripts/autoquant.py (no model): the -ngl rule against placement step 2's, unit bytes from a GGUF, the
job order, the timing ratios and the analysis on synthetic logs.

Mutants (tests/MUTANTS.md, M-AQ1..M-AQ6):
- M-AQ1: ``max_ngl`` puts n layers with the output on the GPU (not n - 1); test_max_ngl and
  test_max_ngl_matches_step2 fail.
- M-AQ2: ``unit_bytes`` counts every tensor of a layer (norms too); test_unit_bytes fails.
- M-AQ3: ``timing`` divides every round by round 0's reference; test_timing_rounds fails.
- M-AQ4: ``jobs`` puts the KLD jobs before the tuning; test_jobs_order fails.
- M-AQ5: ``unit_bytes`` gives a tied file no output bytes; test_unit_bytes_tied fails.
- M-AQ6: ``unit_bytes`` adds token_embd.weight to the output when output.weight exists; test_unit_bytes fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import autoquant as aq
import placement_step2 as p2

STEP2_PLAN = (
    Path(__file__).resolve().parents[1]
    / "results/desktop/placement/placement2b_plan"
)


def uniform_units(b: float) -> dict[str, int]:
    return {f"blk.{i}": round(p2.LAYER_W * b) for i in range(aq.N_LAYER)} | {
        "output": round(p2.OUT_W * b)
    }


def test_max_ngl():
    u = {f"blk.{i}": 10 for i in range(aq.N_LAYER)} | {"output": 5}
    assert aq.max_ngl(u, 4) == 0
    assert aq.max_ngl(u, 5) == 1
    assert aq.max_ngl(u, 34) == 3  # output + 2 layers = 25, + 3 = 35
    assert aq.max_ngl(u, 35) == 4
    assert aq.max_ngl(u, 10**9) == aq.N_LAYER + 1


def test_max_ngl_matches_step2():
    for t in p2.TYPES:
        u = uniform_units(p2.BYTES[t])
        for b in (0.3e9, 0.5e9, 1.0e9, 3e9):
            assert aq.max_ngl(u, b) == p2.max_ngl(dict.fromkeys(p2.UNITS, t), b), (t, b)


def test_unit_bytes(tmp_path):
    import gguf

    w = gguf.GGUFWriter(str(tmp_path / "m.gguf"), "qwen3")
    for i in range(aq.N_LAYER):
        for k, lin in enumerate(aq.LINEARS):
            w.add_tensor(f"blk.{i}.{lin}.weight", np.zeros((2, 4 + k), np.float32))
        w.add_tensor(f"blk.{i}.attn_norm.weight", np.zeros(64, np.float32))
    w.add_tensor("output.weight", np.zeros((3, 8), np.float32))
    w.add_tensor("token_embd.weight", np.zeros((5, 8), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    u = aq.unit_bytes(tmp_path / "m.gguf")
    per_layer = sum(2 * (4 + k) * 4 for k in range(len(aq.LINEARS)))
    assert all(u[f"blk.{i}"] == per_layer for i in range(aq.N_LAYER))
    assert u["output"] == 3 * 8 * 4


def test_unit_bytes_tied(tmp_path):
    """Without output.weight, the output unit is token_embd.weight (llama.cpp duplicates it as the output)."""
    import gguf

    w = gguf.GGUFWriter(str(tmp_path / "m.gguf"), "qwen3")
    for i in range(aq.N_LAYER):
        for lin in aq.LINEARS:
            w.add_tensor(f"blk.{i}.{lin}.weight", np.zeros((2, 4), np.float32))
    w.add_tensor("token_embd.weight", np.zeros((5, 8), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    assert aq.unit_bytes(tmp_path / "m.gguf")["output"] == 5 * 8 * 4


def test_jobs_order(tmp_path):
    j = aq.jobs(STEP2_PLAN, tmp_path)
    made = set()
    first_kld = next(i for i, x in enumerate(j) if x.startswith("kld "))
    for i, x in enumerate(j):
        kind, *a = x.split()
        if kind in ("quant", "p2quant", "qatgguf"):
            made.add(a[0])
        if kind == "qat":
            assert a[1] in made and i < first_kld
        if kind == "kld":
            assert a[0] in made, x
            assert f"base {a[1]}" in j[:i]
        if kind == "p2quant":
            assert (STEP2_PLAN / a[2]).exists()
    assert {x.split()[1] for x in j if x.startswith("kld ")} == set(aq.files_a())
    assert j.index("ngl") == len(j) - 1


def write_bench(p: Path, ts: float) -> None:
    p.write_text(json.dumps({"samples_ts": [ts, ts * 1.01, ts * 0.99]}) + "\n")


def ngl_fixture() -> dict:
    return {
        f: {"ngl_0.5GB": 5, "ngl_1.0GB": 10, "file_bytes": 1}
        for f in aq.files_a()
        if not f.endswith("-tuned")
    }


def test_timing_rounds(tmp_path):
    ng = ngl_fixture()
    keys = aq.bench_keys(ng)
    assert ("Q5_K_M-C3", "0.5GB", 5) in keys and (
        "a_eqtime_Q6_K_1.0GB",
        "1.0GB",
        10,
    ) in keys
    assert not any(f == "a_eqtime_Q6_K_1.0GB" and g == "0.5GB" for f, g, _ in keys)
    # the machine slows by a different factor each round; every file 0.8 or 1.25 of the reference's time
    for r, slow in enumerate((1.0, 0.5, 0.8, 1.0, 0.6)):
        for f, g, _ in keys:
            k = 1.25 if f.startswith("a_") else 1.0 if f == "Q5_K_M-C3" else 0.8
            write_bench(tmp_path / f"bench_{f}_{g}_r{r}.jsonl", 20.0 * slow / k)
    t = aq.timing(tmp_path, ng)
    assert t["0.5GB"]["Q5_K_M-C3"]["time_over_Q5_K_M"] == pytest.approx(1.0)
    assert t["0.5GB"]["Q4_K_M-C3"]["time_over_Q5_K_M"] == pytest.approx(0.8)
    assert t["1.0GB"]["a_eqkld_Q5_K_1.0GB"]["time_over_Q5_K_M"] == pytest.approx(1.25)
    assert t["1.0GB"]["Q6_K-C3"]["rounds"] == aq.ROUNDS


def test_analyze(tmp_path):
    for i, f in enumerate(aq.files_a()):
        for t in aq.EVAL:
            v = 0.01 * (i + 1) * (2 if t == "E3" else 1)
            (tmp_path / f"kld_{f}_{t}.log").write_text(
                f"x\nMean    KLD:   {v:.6f} ±   0.000010\n"
            )
    (tmp_path / "ngl.json").write_text(json.dumps(ngl_fixture()))
    res = aq.analyze(tmp_path)
    i, j = aq.files_a().index("Q4_K_M-C3-tuned"), aq.files_a().index("Q4_K_M-C3")
    assert res["ratios"]["tuned / untuned, Q4_K_M"]["E3"] == pytest.approx(
        (i + 1) / (j + 1), rel=1e-4
    )
    assert set(res["kld"]) == set(aq.files_a())
    assert (tmp_path / "analysis_aq.md").read_text().startswith("# Session AQ")
