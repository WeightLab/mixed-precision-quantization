"""Tests of scripts/placement_step2.py (no model): llama.cpp's -ngl rule, the -ot pattern, the MILP against brute force
on a reduced problem, the plan on synthetic sensitivities.

Mutants (tests/MUTANTS.md, M-PS1..M-PS4):
- M-PS1: ``ngl_gpu_units`` puts n layers on the GPU (not n - 1 with the output); test_ngl_units fails.
- M-PS2: ``solve`` drops the VRAM row; test_solve_matches_brute_force fails.
- M-PS3: ``ot_regex`` leaves the output out; test_ot_regex fails.
- M-PS4: ``time_ms`` prices every unit at the CPU rate; test_baseline_numbers fails.
"""

from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import placement_step2 as p2

RATES = {(t, "cpu"): c for t, c in zip(p2.TYPES, (35.0, 32.0, 29.0, 22.0))} | {
    (t, "gpu"): g for t, g in zip(p2.TYPES, (12.0, 11.0, 10.0, 8.5))
}


def test_ngl_units():
    assert p2.ngl_gpu_units(0) == []
    assert p2.ngl_gpu_units(1) == ["output"]
    assert p2.ngl_gpu_units(4) == ["blk.25", "blk.26", "blk.27", "output"]
    assert len(p2.ngl_gpu_units(99)) == 29


def test_type_lines():
    lines = p2.type_lines(dict.fromkeys(p2.UNITS, "Q8_0") | {"blk.5": "Q4_K"})
    assert len(lines) == 28 * 7
    hit = [x for x in lines if x.endswith("q4_k")]
    assert len(hit) == 7 and all(re.match(r"^\^blk\\\.5\\\.", x) for x in hit)
    # the regex of blk.1 must not match blk.10..19
    pat = lines[7].split("=")[0]
    assert re.search(pat, "blk.1.attn_q.weight") and not re.search(
        pat, "blk.11.attn_q.weight"
    )


def test_ot_regex():
    gpu = ["blk.26", "blk.27"]
    pat, side = p2.ot_regex(gpu).rsplit("=", 1)
    assert side == "CPU"
    assert re.search(pat, "output.weight")
    assert re.search(pat, "blk.3.ffn_up.weight") and re.search(
        pat, "blk.25.attn_norm.weight"
    )
    assert not re.search(pat, "blk.26.ffn_up.weight") and not re.search(
        pat, "token_embd.weight"
    )
    assert not re.search(
        p2.ot_regex(p2.UNITS[:-1]).rsplit("=", 1)[0], "blk.0.attn_q.weight"
    )
    assert p2.ot_regex(p2.UNITS) is None


def test_baseline_numbers():
    # uniform Q8_0 under 0.5 GB: output + 3 layers (0.491 GB); time from the rates by hand
    t = dict.fromkeys(p2.UNITS, "Q8_0")
    n = p2.max_ngl(t, 0.5e9)
    assert n == 4
    gpu = p2.ngl_gpu_units(n)
    assert p2.vram(t, gpu) == pytest.approx((p2.OUT_W + 3 * p2.LAYER_W) * 34 / 32)
    want = 25 * p2.LAYER_W / 1e9 * 35.0 + (p2.OUT_W + 3 * p2.LAYER_W) / 1e9 * 12.0
    assert p2.time_ms(t, gpu, RATES) == pytest.approx(want)
    # file sizes on the desktop (2026-11-09): all Q8_0 2,165,038,976 bytes, with blk.5 at Q4_K 2,139,873,152
    t5 = t | {"blk.5": "Q4_K"}
    assert p2.total_bytes(t) - p2.total_bytes(t5) == 2_165_038_976 - 2_139_873_152


def brute(units, delta, rates, budget, time_max):
    best = None
    for combo in itertools.product(
        itertools.product(p2.TYPES, p2.SIDES), repeat=len(units)
    ):
        ty = dict(zip(units, (c[0] for c in combo)))
        gpu = [u for u, c in zip(units, combo) if c[1] == "gpu"]
        if sum(p2.WEIGHTS[u] * p2.BYTES[ty[u]] for u in gpu) > budget:
            continue
        tm = sum(
            p2.WEIGHTS[u] / 1e9 * rates[(ty[u], "gpu" if u in gpu else "cpu")]
            for u in units
        )
        if tm > time_max:
            continue
        d = sum(delta[(u, ty[u])] for u in units)
        if best is None or d < best[0] - 1e-15:
            best = (d, tm)
    return best


def test_solve_matches_brute_force(monkeypatch):
    units = ["blk.0", "blk.1", "output"]
    monkeypatch.setattr(p2, "UNITS", units)
    delta = {}
    for i, u in enumerate(units):
        for j, t in enumerate(p2.TYPES):
            delta[(u, t)] = j * (i + 1) * 1e-3 * (3 if u == "output" else 1)
    budget = 0.25e9
    for time_max in (8.0, 9.0, 10.0, 12.0):
        b = brute(units, delta, RATES, budget, time_max)
        ty, gpu = p2.solve(delta, RATES, budget, time_max=time_max)
        assert sum(p2.WEIGHTS[u] * p2.BYTES[ty[u]] for u in gpu) <= budget
        d = sum(delta[(u, ty[u])] for u in units)
        assert d == pytest.approx(b[0], abs=1e-12)


def test_plan_on_synthetic(tmp_path):
    base = 0.002
    lines = {"kld_u_Q8_0_C1p.log": base, "kld_u_Q8_0_C1p_r2.log": base}
    for i, u in enumerate(p2.UNITS):
        for j, t in enumerate(p2.TYPES[1:], 1):
            # the output and the first layers sensitive, the middle cheap
            s = 20 if u == "output" else (5 if i < 3 else 1)
            lines[f"kld_s_{u.replace('.', '')}_{t}_C1p.log"] = base + s * j * j * 1e-4
    for f, v in lines.items():
        (tmp_path / f).write_text(f"x\nMean    KLD:   {v:.6f} ±   0.000010\n")
    res = p2.plan(tmp_path, tmp_path / "plan", RATES)
    a = res["arms"]
    for key in ("Q6_K_0.5GB", "Q4_K_0.5GB", "Q6_K_1.0GB"):
        b = a[f"base_{key}"]
        assert a[f"eqkld_{key}"]["kld_pred"] <= b["kld_pred"] + 1e-9
        assert a[f"eqkld_{key}"]["time_ms"] <= b["time_ms"] + 1e-9
        assert a[f"eqtime_{key}"]["time_ms"] <= b["time_ms"] + 1e-9
        assert a[f"eqtime_{key}"]["kld_pred"] <= b["kld_pred"] + 1e-9
        assert a[f"ctrl_{key}"]["total_bytes"] <= b["total_bytes"] + 1
        for k in ("eqkld", "eqtime", "ctrl"):
            assert a[f"{k}_{key}"]["vram"] <= b["budget"]
    jobs = (tmp_path / "plan" / "jobs.txt").read_text().splitlines()
    assert any(
        j.startswith("bench a_base_Q6_K_0.5GB base_Q6_K_0.5GB -ngl ") for j in jobs
    )
    assert sum(j.startswith("quant ") for j in jobs) == len(
        {j.split()[1] for j in jobs if j.startswith("quant ")}
    )


def test_solve_ngl_matches_brute_force(monkeypatch):
    units = ["blk.0", "blk.1", "output"]
    monkeypatch.setattr(p2, "UNITS", units)
    monkeypatch.setattr(p2, "N_LAYER", 2)
    delta = {}
    for i, u in enumerate(units):
        for j, t in enumerate(p2.TYPES):
            delta[(u, t)] = j * (i + 1) * 1e-3 * (3 if u == "output" else 1)
    # the second budget holds everything: at the tightest time only -ngl 3 (all on the GPU) is feasible
    all_gpu = p2.time_ms(dict.fromkeys(units, "Q8_0"), units, RATES)
    for budget, time_max in [(0.25e9, x) for x in (8.0, 9.0, 10.0, 12.0)] + [
        (10e9, all_gpu)
    ]:
        best = None
        for n in range(4):
            gpu = p2.ngl_gpu_units(n)
            for ty in itertools.product(p2.TYPES, repeat=3):
                t = dict(zip(units, ty))
                if p2.vram(t, gpu) > budget or p2.time_ms(t, gpu, RATES) > time_max:
                    continue
                d = sum(delta[(u, t[u])] for u in units)
                best = d if best is None else min(best, d)
        ty, gpu, n = p2.solve_ngl(delta, RATES, budget, time_max=time_max)
        assert gpu == p2.ngl_gpu_units(n)
        assert sum(delta[(u, ty[u])] for u in units) == pytest.approx(best, abs=1e-12)


def test_timing(tmp_path):
    # base 20 tokens/s, eqkld 25 (time 0.8 of base), eqtime 20; one round with an outside slowdown on all three
    for r in range(5):
        slow = 0.5 if r == 2 else 1.0
        for key in p2.TIMING_KEYS:
            for k, ts in (("base", 20.0), ("eqkld", 25.0), ("eqtime", 20.0)):
                rec = {"samples_ts": [ts * slow] * 3}
                (tmp_path / f"bench_{k}_{key}_r{r}.jsonl").write_text(
                    json.dumps(rec) + "\n"
                )
    out = p2.timing(tmp_path)
    for key in p2.TIMING_KEYS:
        assert out[key]["eqkld"]["time_over_base"] == pytest.approx(0.8)
        assert out[key]["eqtime"]["time_over_base"] == pytest.approx(1.0)
        assert out[key]["base"]["n"] == 15
