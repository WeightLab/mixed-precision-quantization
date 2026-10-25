"""Tests of scripts/session_l.py (plan logic, synthetic records, no model) and of session_h's embedding type.

Mutants (tests/MUTANTS.md, M-L1..M-L12):
- M-L1: ``restore`` ranks by |q| instead of |w|; test_restore fails.
- M-L2: ``emb_costs`` does not subtract the everything-BF16 arm; test_emb_costs_and_predict fails.
- M-L3: ``make_plan`` leaves the embedding's Q8_0 bits out of the budget; test_make_plan_is_brute_force_optimum fails.
- M-L4: ``unit_matrices`` lets a linear take a tier outside its set; test_unit_matrices fails.
- M-L5: ``gguf_plan`` moves the first linear instead of layer 2's down_proj; test_gguf_plan fails.
- M-L6: ``recipe_plan`` gives the stock file the RTN 8 embedding; test_recipe_plan fails.
- M-L7: ``session_h.embedding_type`` ignores ``embedding_tier``; test_session_h_embedding_type fails.
- M-L8: ``make_plan`` budgets the "-def" sizes with a Q8_0 embedding; test_make_plan_is_brute_force_optimum fails.
- M-L9: ``find_same`` ignores the embedding tier; test_find_same fails.
- M-L10: ``find_same`` matches a size by prefix ("Q6_K" in "Q6_K-def"); test_find_same fails.
- M-L11: ``analyze_session_l.run_minutes`` divides by 3600; test_run_minutes fails.
- M-L12: ``analyze_session_l.ratios_over`` divides the reference by the arm; test_ratios_over_and_chain_minutes fails.
- M-L13: ``make_plan`` keeps an allocation using a forbidden tier; test_make_plan_raises_when_nothing_fits fails.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import session_k as sk
import session_l as sl

LIN = ["a", sl.DOWN2, "c"]
N = [4096, 2048, 8192]
N_EMB = 6000


def rec(v: float) -> dict:
    return {"domains": {d: {"mean_kl_pos1": v} for d in sk.PROBE}}


def k_records() -> dict:
    R = {sk.BASE: rec(0.001)}
    cost = {80: [1e-5, 2e-5, 5e-3], 60: [1e-4, 3e-4, 1e-2], 50: [4e-4, 1e-3, 2e-2], 40: [2e-3, 4e-3, 8e-2]}
    for t, c in cost.items():
        for m, x in zip(LIN, c, strict=True):
            R[sk.single_key(m, t)] = rec(0.001 + x)
    return R


def l_records() -> dict:
    L = {sl.ALL_BF16: rec(1e-6)}
    for t, c in {80: 2e-4, 60: 9e-4, 50: 3e-3, 40: 1.2e-2}.items():
        L[sl.emb_key(t)] = rec(1e-6 + c)
    return L


def test_restore():
    w = np.array([[0.1, -5.0, 0.2, 3.0], [0.0, 0.5, -0.4, 1.0]], np.float32)
    q = np.array([[4.5, -4.0, 0.2, 3.0], [0.1, 0.5, -0.4, 1.5]], np.float32)
    v, n = sl.restore(w, q, 0.25, "mag")  # 2 weights: |w| = 5.0 and 3.0 (by |q|: 4.5 and 4.0)
    assert n == 2
    want = q.copy()
    want[0, 1], want[0, 3] = w[0, 1], w[0, 3]
    assert np.array_equal(v, want)
    v, n = sl.restore(w, q, 0.25, "err")  # |q - w| = 4.4 and 1.0 (then 0.5)
    want = q.copy()
    want[0, 0], want[0, 1] = w[0, 0], w[0, 1]
    assert n == 2 and np.array_equal(v, want)
    v, n = sl.restore(w, q, 0.0, "mag")
    assert n == 0 and np.array_equal(v, q)
    assert not np.shares_memory(v, q)


def test_emb_costs_and_predict():
    L, R = l_records(), k_records()
    c = sl.emb_costs(L)
    assert c[sl.EXACT] == 0.0
    assert abs(c[60] - 9e-4) < 1e-15 and abs(c[40] - 1.2e-2) < 1e-15
    p = sl.predict(R, L, LIN, [80, 60, 16], 50)
    assert abs(p - (1e-6 + 3e-3 + 1e-5 + 3e-4)) < 1e-15


def brute(R, L, lin_tiers, emb_allowed, budget):
    n = np.asarray(N, np.float64)
    best = None
    for c in itertools.product(lin_tiers, repeat=len(LIN)):
        for e in emb_allowed:
            size = sum(n[i] * sl.EMB_BITS[t] for i, t in enumerate(c)) + N_EMB * sl.EMB_BITS[e]
            if size > budget:
                continue
            v = sl.predict(R, L, LIN, list(c), e)
            if best is None or v < best[0] - 1e-15:
                best = (v, list(c), e)
    return best


def test_make_plan_is_brute_force_optimum():
    R, L = k_records(), l_records()
    n = np.asarray(N, np.float64)
    bpw = {"Q8_0": 8.5, "Q6_K": 6.5625, "Q4_K_M": 5.0, "T1": 9.0}
    P = sl.make_plan(R, L, LIN, N, N_EMB, bpw)
    want = {f"l/{s}/{name}/{t}" for s, name, e, _ in sl.PLAN_SIZES for t in ("emb", f"emb{e}")}
    assert set(P["arms"]) == want
    for s, name, e, ls in sl.PLAN_SIZES:
        B = bpw[ls] * n.sum() + sl.EMB_BITS[e] * N_EMB
        for tag, allowed in (("emb", sl.EMB_TIERS), (f"emb{e}", (e,))):
            v = P["arms"][f"l/{s}/{name}/{tag}"]
            best = brute(R, L, sl.LIN_SETS[name], allowed, B)
            assert abs(v["predicted_pos1"] - best[0]) < 1e-12, (s, name, tag)
            assert v["total_bits"] <= B + 1e-6 and v["budget_bits"] == B
            if tag != "emb":
                assert v["embedding_tier"] == e
            assert set(v["tiers"]) <= set(sl.LIN_SETS[name])
    # the embedding is demoted when that frees bits worth more for the linears
    assert P["arms"]["l/Q4_K_M/k-only/emb"]["embedding_tier"] != 80
    # same_as: an arm equal to an earlier one of its size points at it, others are None
    for k_, v in P["arms"].items():
        if v["same_as"]:
            w = P["arms"][v["same_as"]]
            assert w["tiers"] == v["tiers"] and w["embedding_tier"] == v["embedding_tier"]
            assert v["same_as"].split("/")[1] == k_.split("/")[1]
    assert P["arms"]["l/Q8_0/k-bf16/emb"]["same_as"] is None
    assert any(v["same_as"] for v in P["arms"].values())


def test_unit_matrices():
    R, L = k_records(), l_records()
    S, C = sl.unit_matrices(R, L, LIN, N, N_EMB, sl.TIERS, (80, 60))
    assert S.shape == C.shape == (4, len(sl.EMB_TIERS))
    j = {t: i for i, t in enumerate(sl.EMB_TIERS)}
    assert np.all(S[:3, j[sl.EXACT]] == sl.BIG)  # k-only: no BF16 linear
    assert abs(S[2, j[60]] - 1e-2) < 1e-15
    assert S[3, j[80]] == sl.emb_costs(L)[80] and S[3, j[40]] == sl.BIG and S[3, j[sl.EXACT]] == sl.BIG
    assert C[3, j[60]] == N_EMB * 6.5625 and C[1, j[sl.EXACT]] == 2048 * 16


def test_find_same():
    arms = {
        "l/Q6_K/k-only/emb": {"tiers": [60, 80], "embedding_tier": 60},
        "l/Q8_0/x/emb": {"tiers": [80, 80], "embedding_tier": 80},
    }
    assert sl.find_same(arms, "Q6_K", [60, 80], 60) == "l/Q6_K/k-only/emb"
    assert sl.find_same(arms, "Q6_K", [60, 80], 80) is None  # same linears, other embedding
    assert sl.find_same(arms, "Q6_K", [80, 80], 80) is None  # other size
    arms["l/Q6_K-def/k-only/emb"] = {"tiers": [50, 80], "embedding_tier": 50}
    assert sl.find_same(arms, "Q6_K", [50, 80], 50) is None  # "Q6_K" is a prefix of "Q6_K-def"


def test_gguf_plan(tmp_path):
    R, L = k_records(), l_records()
    P = sl.make_plan(R, L, LIN, N, N_EMB, {"Q8_0": 8.5, "Q6_K": 6.5625, "Q4_K_M": 5.0, "T1": 9.0})
    stock = {"Q8_0": [80, 80, 80], "Q6_K-imat": [60, 60, 60], "Q4_K_M-imat": [40, 60, 40]}
    G = sl.gguf_plan(P, stock, LIN, N, tmp_path, tmp_path / "arms")
    planned = {k_ for k_, v in P["arms"].items() if not v["same_as"] and not k_.endswith("/emb80")}
    assert set(G["arms"]) == planned | {sl.recipe_key(f, t) for f in sl.RECIPE_GGUF for t in sl.RECIPE_TIERS}
    assert any(k_.endswith("/emb60") for k_ in G["arms"]) or all(
        P["arms"][k_]["same_as"] for k_ in P["arms"] if k_.endswith("/emb60")
    )
    v = G["arms"][sl.recipe_key("Q6_K-imat", 80)]
    assert v["tiers"] == [60, 80, 60] and v["embedding_tier"] == 80
    assert abs(v["bpw"] - (4096 * 6.5625 + 2048 * 8.5 + 8192 * 6.5625) / 14336) < 1e-12
    assert G["arms"][sl.recipe_key("Q6_K-imat", 50)]["tiers"] == [60, 50, 60]
    assert stock["Q6_K-imat"] == [60, 60, 60]  # not modified in place
    for v in G["arms"].values():
        t = v["embedding_tier"]
        assert v["embedding_file"] == (None if t == sl.EXACT else str(sl.emb_file(tmp_path, tmp_path / "arms", t)))
    assert sl.emb_file(tmp_path, tmp_path / "arms", 80) == tmp_path / "arms" / "Q8_0" / f"{sl.EMB}.npy"


def test_stock_tiers():
    g = {m: f"t{i}" for i, m in enumerate(LIN)}
    types = {"t0": {"type": "Q4_K"}, "t1": {"type": "Q6_K"}, "t2": {"type": "BF16"}}
    assert sl.stock_tiers(types, LIN, g) == [40, 60, 16]


def test_recipe_plan(tmp_path):
    p = sl.recipe_plan(LIN, tmp_path, "Q4_K_M-imat", 50)
    assert p["a"]["file"] == str(tmp_path / "Q4_K_M-imat" / "a.npy")
    assert p[sl.DOWN2]["file"] == str(tmp_path / "Q5_K_S-imat-pure" / f"{sl.DOWN2}.npy")
    assert p[sl.EMB]["file"] == str(tmp_path / "Q4_K_M-imat" / f"{sl.EMB}.npy")


def test_arm_plan_embedding(tmp_path):
    v = {"tiers": [80, 16, 40], "embedding_tier": 16}
    p = sl.arm_plan(LIN, v, tmp_path / "w", tmp_path)
    assert sl.EMB not in p and p[sl.DOWN2] == {"bits": 16, "group": 128}
    p = sl.arm_plan(LIN, v | {"embedding_tier": 60}, tmp_path / "w", tmp_path)
    assert p[sl.EMB]["file"] == str(tmp_path / "w" / "emb" / "60" / f"{sl.EMB}.npy")


def test_session_h_embedding_type():
    import session_h as sh

    assert sh.embedding_type({}) == "q8_0"
    assert sh.embedding_type({"embedding_tier": 60}) == "q6_k"
    assert sh.embedding_type({"embedding_tier": 16}) == "bf16"


def test_run_minutes(tmp_path):
    import analyze_session_l as al

    c = tmp_path / "c.txt"
    c.write_text("Sat Oct 24 19:10:00 UTC 2026\ncommit x\nGPU, 1\nSat Oct 24 19:14:30 UTC 2026\nmore\n")
    log = tmp_path / "m.log"
    log.write_text("[x] === stage measure done in 1800 s\n")
    assert al.run_minutes(c, log) == {"prep": 4.5, "measure": 30.0}
    assert al.run_minutes(c, tmp_path / "none.log")["measure"] is None


def test_ratios_over_and_chain_minutes(tmp_path):
    import analyze_session_l as al

    arms = {
        "a": {s: {"mean_kld": [0.02, 0.0]} for s in al.SETS},
        "b": {s: {"mean_kld": [0.04, 0.0]} for s in al.SETS if s != "E3"},
    }
    r = al.ratios_over(arms, "a", "b")
    assert set(r) == set(al.SETS) - {"E3"} and all(abs(v - 0.5) < 1e-15 for v in r.values())
    assert al.ratios_over(arms, "a", "missing") == {}
    (tmp_path / "conditions_run2.txt").write_text("Sat Oct 24 20:10:00 UTC 2026\ncommit x\n")
    (tmp_path / "run2_chain.log").write_text("prep-stock done Sat Oct 24 20:16:00 UTC 2026\neval done ...\n")
    (tmp_path / "run_eval.log").write_text("[x] === stage eval done in 3000 s\n")
    assert al.chain_minutes(tmp_path) == {"prep_stock": 6.0, "eval": 50.0}


def test_make_plan_raises_when_nothing_fits():
    R, L = k_records(), l_records()
    try:  # 4.0 bits per linear weight: below every k-only tier
        sl.make_plan(R, L, LIN, N, N_EMB, {"Q8_0": 8.5, "Q6_K": 4.0, "Q4_K_M": 5.0, "T1": 9.0})
        raise AssertionError("an allocation outside the tier set was kept")
    except sl.alloc.Infeasible:
        pass
