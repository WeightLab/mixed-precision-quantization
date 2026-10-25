"""Tests of scripts/session_n.py (plan logic, synthetic records, no model).

Mutants (tests/MUTANTS.md, M-N1..M-N4):
- M-N1: ``plan_dict`` takes session G's tier table (no IQ4_XS, Q3_K); test_plan_dict fails.
- M-N2: ``linear_and_embedding_bits`` counts the F32 norms; test_linear_and_embedding_bits fails.
- M-N3: ``unit_matrices`` sizes the Q3_K tier at 4.5 bits; test_make_plan_is_brute_force_optimum fails.
- M-N4: ``make_plan`` gives the 4.00 size an emb60 control; test_make_plan_is_brute_force_optimum fails.
- M-N5: ``make_plan`` keeps an allocation that uses a forbidden tier; test_make_plan_marks_infeasible fails.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import session_k as sk
import session_l as sl
import session_n as sn

LIN = ["a", "b", "c"]
N = [4096, 2048, 8192]
N_EMB = 6000


def rec(v):
    return {"domains": {d: {"mean_kl_pos1": v} for d in sk.PROBE}}


def records():
    R = {sk.BASE: rec(0.001)}
    cost = {
        80: [1e-5, 2e-5, 5e-3],
        60: [1e-4, 3e-4, 1e-2],
        50: [4e-4, 1e-3, 2e-2],
        42: [9e-4, 2e-3, 3e-2],
        40: [2e-3, 4e-3, 8e-2],
        30: [9e-3, 2e-2, 0.3],
    }
    for t, c in cost.items():
        for m, x in zip(LIN, c, strict=True):
            R[sk.single_key(m, t)] = rec(0.001 + x)
    L = {sl.ALL_BF16: rec(1e-6)}
    for t, c in {80: 2e-4, 60: 9e-4, 50: 3e-3, 42: 6e-3, 40: 1.2e-2, 30: 5e-2}.items():
        L[sl.emb_key(t)] = rec(1e-6 + c)
    return R, L


def test_plan_dict(tmp_path):
    p = sn.plan_dict(LIN, [16, 42, 30], tmp_path)
    assert p["a"] == {"bits": 16, "group": 128}
    assert p["b"]["file"] == str(tmp_path / "IQ4_XS-imat-pure" / "b.npy")
    assert p["c"]["file"] == str(tmp_path / "Q3_K_S-imat-pure" / "c.npy")
    assert p[sn.EMB] == {"bits": 8, "group": 128}


def test_linear_and_embedding_bits():
    types = {
        "blk.0.attn_q.weight": {"type": "Q4_K", "n_bytes": 100},
        "blk.0.attn_norm.weight": {"type": "F32", "n_bytes": 7},
        "token_embd.weight": {"type": "Q6_K", "n_bytes": 50},
        "output_norm.weight": {"type": "F32", "n_bytes": 3},
    }
    assert sn.linear_and_embedding_bits(types) == 8 * 150


def brute(R, L, budget, emb_allowed):
    n = np.asarray(N, np.float64)
    best = None
    for c in itertools.product(sn.LIN_TIERS, repeat=len(LIN)):
        for e in emb_allowed:
            if sum(n[i] * sn.BITS[t] for i, t in enumerate(c)) + N_EMB * sn.BITS[e] > budget:
                continue
            v = sn.predict(R, L, LIN, list(c), e)
            if best is None or v < best:
                best = v
    return best


def test_make_plan_is_brute_force_optimum():
    R, L = records()
    budgets = {"X": 4.5 * (sum(N) + N_EMB), "4.00": 3.9 * (sum(N) + N_EMB)}
    P = sn.make_plan(R, L, LIN, N, N_EMB, budgets)
    assert set(P["arms"]) == {"n/X/k-only/emb", "n/X/k-only/emb60", "n/4.00/k-only/emb"}
    for key, v in P["arms"].items():
        size, tag = key.split("/")[1], key.split("/")[3]
        allowed = sn.LIN_TIERS if tag == "emb" else (60,)
        assert abs(v["predicted_pos1"] - brute(R, L, budgets[size], allowed)) < 1e-12, key
        assert v["total_bits"] <= budgets[size] + 1e-6
    assert P["arms"]["n/X/k-only/emb60"]["embedding_tier"] == 60
    assert 30 in P["arms"]["n/4.00/k-only/emb"]["tiers"] or 42 in P["arms"]["n/4.00/k-only/emb"]["tiers"]


def test_gguf_plan(tmp_path):
    P = {"arms": {"n/X/k-only/emb": {"tiers": [30], "embedding_tier": 42, "bpw": 3.4375}}}
    G = sn.gguf_plan(P, tmp_path / "w", tmp_path / "a")
    assert G["arms"]["n/X/k-only/emb"]["embedding_file"] == str(tmp_path / "w" / "emb" / "42" / f"{sn.EMB}.npy")
    assert "embedding_file" not in P["arms"]["n/X/k-only/emb"]


def test_make_plan_marks_infeasible():
    R, L = records()
    # linears at least 3.4375 bits, embedding fixed at 6.5625: 4.0 bits overall cannot hold it
    P = sn.make_plan(R, L, LIN, N, N_EMB, {"X": 4.0 * (sum(N) + N_EMB)})
    assert P["arms"]["n/X/k-only/emb60"] == {"infeasible": True, "budget_bits": 4.0 * (sum(N) + N_EMB), "same_as": None}
    assert not P["arms"]["n/X/k-only/emb"].get("infeasible")
    G = sn.gguf_plan(P, Path("w"), Path("a"))
    assert set(G["arms"]) == {"n/X/k-only/emb"}
