"""Tests of scripts/session_k.py (plan logic, synthetic records, no model).

Mutants (tests/MUTANTS.md, M-K1..M-K4):
- M-K1: ``costs`` does not subtract the bg16 base; test_costs_and_prediction fails.
- M-K2: ``size_bits`` sizes the idx8 exact tier at 16 bits; test_size_bits fails.
- M-K3: ``make_plan`` sizes the k-bf16 exact tier at its idx8 size; test_plan_is_brute_force_optimum fails.
- M-K4: ``predict`` gives the exact tier the Q8_0 cost; test_costs_and_prediction fails.
- M-K5: ``stage_heldout`` keeps the previous block's reference; test_stage_heldout_blocks fails.
- M-K6: ``stage_heldout`` steps by one block too many (skips sequences); test_stage_heldout_blocks fails.
- M-K7: ``merge_heldout`` averages block means; test_merge_heldout fails.
- M-K8: ``heldout_plans`` keeps arms marked same_as; test_heldout_plans fails.
- M-K9: ``gguf_plan`` does not set exact_bits on k-bf16 arms; test_gguf_plan fails.
- M-K10: ``gguf_plan`` accepts an arm with idx8-counted exact matrices; test_gguf_plan fails.
- M-K11: ``iso_budget`` keeps the upper end without bisecting; test_iso_budget_is_minimal fails.
- M-K12: ``iso_budget`` moves the wrong end when the target is met; test_iso_budget_is_minimal fails.
- M-K13: ``iso_budget`` compares the objective without the base with the target; test_iso_budget_is_minimal fails.
- M-K14: ``ladder_plan`` moves the costliest matrices first; test_ladder_plan fails.
- M-K15: ``ladder_plan`` lets a Q8_0 matrix be promoted; test_ladder_plan fails.
- M-K16: ``ladder_plan`` sizes BF16 at the matrix's old tier; test_ladder_plan fails.
- M-K17: ``q4_gguf_keys`` keeps a k-exact arm with exact matrices; test_q4_gguf_keys fails.
- M-K18: ``q4_gguf_keys`` keeps arms marked same_as; test_q4_gguf_keys fails.
- M-K20: ``r7_plan_dict`` leaves the RTN 7 matrices at Q8_0; test_r7_plan_dict fails.
- M-K21: ``r7_plan`` counts the q7k arm's 7-bit tier at R7_BITS; test_r7_plan fails.
- M-K24: ``target_gap.measured`` divides the reference by our arm; test_target_gap fails.
- M-K25: ``target_gap.estimated`` sizes the exact tier at 16 bits for every set; test_target_gap fails.
- M-K19: a model stage missing from ``STAGES`` (q4-ref, the bug of a8e84dc); test_every_model_stage_dispatched fails.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import session_k as sk

LIN = ["a", "b", "c"]
N = [4096, 2048, 8192]
IDX8 = [4096 * 10.8, 2048 * 10.9, 8192 * 10.7]


def rec(v: float) -> dict:
    return {"domains": {d: {"mean_kl_pos1": v, "mean_kl": 10 * v} for d in sk.PROBE}}


def records() -> dict:
    R = {sk.BASE: rec(0.001)}
    cost = {80: [1e-5, 2e-5, 5e-3], 60: [1e-4, 3e-4, 1e-2], 50: [4e-4, 1e-3, 2e-2], 40: [2e-3, 4e-3, 8e-2]}
    for t, c in cost.items():
        for m, x in zip(LIN, c, strict=True):
            R[sk.single_key(m, t)] = rec(0.001 + x)
    return R


def test_costs_and_prediction():
    R = records()
    np.testing.assert_allclose(sk.costs(R, LIN, 60), [1e-4, 3e-4, 1e-2], rtol=1e-9)
    assert np.all(sk.costs(R, LIN, 16) == 0)
    assert abs(sk.predict(R, LIN, [16, 60, 40]) - (0.001 + 3e-4 + 8e-2)) < 1e-12


def test_size_bits():
    C = sk.size_bits(N, IDX8, (16, 80, 40), "idx8")
    np.testing.assert_allclose(C[:, 0], IDX8)
    np.testing.assert_allclose(C[:, 1], np.array(N) * 8.5)
    np.testing.assert_allclose(C[:, 2], np.array(N) * 4.5)
    np.testing.assert_allclose(sk.size_bits(N, IDX8, (16,), "bf16")[:, 0], np.array(N) * 16.0)


def test_plan_is_brute_force_optimum():
    R = records()
    budgets = {"Q8_0": 8.5, "Q6_K": 6.5625, "Q5_K_M": 5.641666666666667}
    P = sk.make_plan(R, LIN, N, IDX8, budgets)
    n = np.asarray(N, np.float64)
    for s, b in budgets.items():
        for name, tiers in sk.SETS.items():
            key = f"k/{s}/{name}"
            if key not in P["arms"]:
                assert name == "k-only" and s == "Q8_0"
                continue
            S = np.stack([sk.costs(R, LIN, t) for t in tiers], 1)
            C = sk.size_bits(N, IDX8, tiers, "idx8" if name == "k-exact" else "bf16")
            best = min(
                sum(S[i, j] for i, j in enumerate(c))
                for c in itertools.product(range(len(tiers)), repeat=len(LIN))
                if sum(C[i, j] for i, j in enumerate(c)) <= b * n.sum()
            )
            assert abs(P["arms"][key]["predicted_pos1"] - (0.001 + best)) < 1e-12, key
    # c (8192 weights, costly at Q8_0) fits exact at its idx8 size (10.7 bits) but not at 16 bits
    assert P["arms"]["k/Q8_0/k-exact"]["tiers"][2] == 16
    assert P["arms"]["k/Q8_0/k-bf16"]["tiers"][2] != 16


class FakeSession:
    """Stands in for session_a.Session: evaluate builds the reference of the current set when it is missing (as
    Session.evaluate does) and records which reference and sequences each evaluation used."""

    def __init__(self, out: Path, sets: dict):
        self.out, self.sets, self.ref_lp, self.calls = out, {"full": sets}, {}, []
        self.W = type("W", (), {"linears": LIN})()
        self.arms_dir = Path("arms")
        self.rec = type("Rec", (), {"done": set(), "has": lambda self, k: k in self.done})()

    def evaluate(self, key, stage, plan, which, extra=None, tokens=None):
        if which not in self.ref_lp:
            self.ref_lp[which] = self.sets[which]
        (dom,) = self.sets[which]
        assert self.ref_lp[which] is self.sets[which], "stale reference"
        self.calls.append((key, dom, self.sets[which][dom][:, 0].tolist(), extra["first_seq"], tokens))
        self.rec.done.add(key)


def k_plan() -> dict:
    return {
        "arms": {
            "k/Q8_0/k-exact": {"tiers": [16, 80, 60], "same_as": None},
            "k/Q8_0/k-bf16": {"tiers": [16, 80, 60], "same_as": "k/Q8_0/k-exact"},
        }
    }


def test_heldout_plans():
    P = sk.heldout_plans(k_plan(), LIN, Path("arms"))
    assert set(P) == {sk.BASE, *(sk.ref_key(s) for s in sk.step3.REFS), "k/Q8_0/k-exact"}
    assert P["k/Q8_0/k-exact"]["a"] == {"bits": 16, "group": 128}
    assert P["k/Q8_0/k-exact"]["b"]["file"] == str(Path("arms") / sk.sg.TIERS[80][0] / "b.npy")


def test_stage_heldout_blocks(tmp_path, monkeypatch):
    import json

    (tmp_path / "k_plan.json").write_text(json.dumps(k_plan()))
    monkeypatch.setattr(sk, "HELDOUT_BLOCK", 4)
    sets = {
        "E1": np.arange(10)[:, None] * np.ones((1, 3), int),
        "E3": 100 + np.arange(5)[:, None] * np.ones((1, 3), int),
    }
    S = FakeSession(tmp_path, sets)
    S.rec.done.add(sk.heldout_key(sk.BASE, "E1", 1))  # resumed run: this one is not repeated
    sk.stage_heldout(S)
    arms = sk.heldout_plans(k_plan(), LIN, S.arms_dir)
    for arm in arms:
        for dom, ids in sets.items():
            seen = [x for k, d, xs, _, _ in S.calls if k.startswith(f"kh/{arm}/{dom}/") for x in xs]
            if arm == sk.BASE and dom == "E1":
                assert seen == [0, 1, 2, 3, 8, 9]
            else:
                assert seen == ids[:, 0].tolist(), (arm, dom)
    assert all(tok is False for *_, tok in S.calls)
    assert "heldout" not in S.ref_lp


def test_merge_heldout():
    def r(dom, first, xs):
        return {"first_seq": first, "domains": {dom: {"kl_seq_pos1": xs}}}

    R = {"kh/a/E1/1": r("E1", 4, [5.0]), "kh/a/E1/0": r("E1", 0, [1.0, 1.0, 1.0, 1.0]), "kh/b/E1/0": r("E1", 0, [9.0])}
    m = sk.merge_heldout(R, "a", sets=("E1",))["E1"]
    assert m["n_seq"] == 5
    np.testing.assert_array_equal(m["kl_seq_pos1"], [1, 1, 1, 1, 5])
    assert abs(m["mean"] - 9 / 5) < 1e-12


def test_gguf_plan():
    import pytest

    arm = {"tiers": [80, 60, 60], "same_as": None, "bpw": 7.0}
    P = {"arms": {k: dict(arm) for k in sk.GGUF_ARMS}}
    P["arms"]["k/Q8_0/k-bf16"]["tiers"] = [16, 80, 60]
    G = sk.gguf_plan(P)
    assert set(G["arms"]) == set(sk.GGUF_ARMS)
    assert G["arms"]["k/Q8_0/k-bf16"]["exact_bits"] == 16
    assert "exact_bits" not in G["arms"]["k/Q6_K/k-only"]
    assert "exact_bits" not in P["arms"]["k/Q8_0/k-bf16"]  # the input plan is not changed
    P["arms"]["k/Q5_K_M/k-exact"]["tiers"] = [16, 60, 60]
    with pytest.raises(ValueError):
        sk.gguf_plan(P)


def test_iso_budget_is_minimal():
    R = records()
    n = np.asarray(N, np.float64)
    tiers = sk.SETS["k-only"]
    S = np.stack([sk.costs(R, LIN, t) for t in tiers], 1)
    C = sk.size_bits(N, IDX8, tiers, "bf16")
    combos = [
        (sum(C[i, j] for i, j in enumerate(c)) / n.sum(), 0.001 + sum(S[i, j] for i, j in enumerate(c)))
        for c in itertools.product(range(len(tiers)), repeat=len(LIN))
    ]
    for target in (0.0061, 0.007, 0.012, 0.03, 0.09):  # 0.09: all Q4_K meets it (the lower end)
        need = min(b for b, kl in combos if kl <= target)  # smallest size that meets the target
        b, a = sk.iso_budget(R, LIN, N, IDX8, tiers, "bf16", target, 4.5, 8.5, tol=1e-4)
        assert need <= b <= need + 1e-4, (target, need, b)
        assert 0.001 + a.objective <= target
        assert a.size_bits <= b * n.sum() + 1e-6
    assert sk.iso_budget(R, LIN, N, IDX8, tiers, "bf16", 0.006, 4.5, 8.5) is None  # below all-Q8_0 (0.00603)


def test_ladder_plan(monkeypatch):
    monkeypatch.setattr(sk, "LADDER_K", (1, 2))
    monkeypatch.setattr(sk, "LADDER_RANDOM", 2)
    monkeypatch.setattr(sk, "PROMOTE_LOW", 1)
    R = records()  # Q6_K - Q8_0 per weight: a 2.2e-8, b 1.4e-7, c 6.1e-7
    P = {"arms": {sk.PROMOTE_FROM: {"tiers": [60, 50, 80]}}}
    L = sk.ladder_plan(R, LIN, N, P)["arms"]
    assert L["kl/q8to6/1"]["tiers"] == [60, 80, 80]
    assert L["kl/q8to6/2"]["tiers"] == [60, 60, 80]
    assert sorted(L["kl/q8to6/2/random0"]["tiers"]).count(60) == 2
    # own costs in the Q6_K arm: a 1e-4 (Q6_K), b 1e-3 (Q5_K); c is at Q8_0 and is not a candidate
    assert L["kp/low/a"]["tiers"] == [16, 50, 80] and L["kp/high/b"]["tiers"] == [60, 16, 80]
    n = np.asarray(N, np.float64)
    assert abs(L["kp/low/a"]["bpw"] - (N[0] * 16 + N[1] * 5.5 + N[2] * 8.5) / n.sum()) < 1e-12
    assert abs(L["kp/low/a"]["predicted_pos1"] - (0.001 + 1e-3 + 5e-3)) < 1e-12


def test_q4_gguf_keys():
    q = sk.Q4
    P = {
        "arms": {
            f"k/{q}/k-exact": {"tiers": [16, 60, 40], "same_as": None},
            f"k/{q}/k-bf16": {"tiers": [60, 60, 40], "same_as": None},
            f"k/{q}/k-only": {"tiers": [60, 60, 40], "same_as": f"k/{q}/k-bf16"},
            "k/Q6_K/k-only": {"tiers": [60, 60, 60], "same_as": None},
        }
    }
    assert sk.q4_gguf_keys(P) == [f"k/{q}/k-bf16"]
    P["arms"][f"k/{q}/k-exact"]["tiers"] = [80, 60, 40]
    assert sk.q4_gguf_keys(P) == [f"k/{q}/k-exact", f"k/{q}/k-bf16"]
    assert sk.ref_key(q) == "k/ref/llama/Q4_K_M-imat"


def test_every_model_stage_dispatched():
    import re

    # every stage the docstring lists, minus the plan stages that main runs without the model
    named = set(re.findall(r"^  ([a-z0-9-]+) ", sk.__doc__, re.MULTILINE))
    no_model = {"plan", "gguf-plan", "iso-plan", "ladder-plan", "q4-plan", "r7-plan"}
    assert named - no_model == set(sk.STAGES), named
    assert all(callable(f) for f in sk.STAGES.values())


def test_r7_plan_dict():
    p = sk.r7_plan_dict(LIN, [sk.R7, 80, 16], Path("arms"))
    assert p["a"] == {"bits": 7, "group": 128}
    assert p["b"]["file"] == str(Path("arms") / sk.sg.TIERS[80][0] / "b.npy")
    assert p["c"] == {"bits": 16, "group": 128}


def test_r7_plan():
    R = records()
    for m, x in zip(LIN, [3e-5, 8e-5, 7e-3], strict=True):
        R[sk.single_key(m, sk.R7)] = rec(0.001 + x)
    budgets = {"Q8_0": 8.0, "Q6_K": 6.5625}
    P = sk.r7_plan(R, LIN, N, IDX8, budgets, {"Q8_0": 0.0062})["arms"]
    n = np.asarray(N, np.float64)
    tiers = sk.R7_SETS["k-only+7"]
    S = np.stack([sk.costs(R, LIN, t) for t in tiers], 1)
    for key, b7 in (("k7/Q8_0/k-only+7", sk.R7_BITS), ("k7/Q8_0/k-only+7/q7k", sk.Q7K_BITS)):
        C = sk.size_bits(N, IDX8, tiers, "bf16", {sk.R7: b7})
        best = min(
            sum(S[i, j] for i, j in enumerate(c))
            for c in itertools.product(range(len(tiers)), repeat=len(LIN))
            if sum(C[i, j] for i, j in enumerate(c)) <= budgets["Q8_0"] * n.sum()
        )
        assert abs(P[key]["predicted_pos1"] - (0.001 + best)) < 1e-12, key
    assert P["k7/Q8_0/k-only+7"]["tiers"] != P["k7/Q8_0/k-only+7/q7k"]["tiers"]


def test_r7_sensitivity():
    import r7_sensitivity as rs

    R = records()
    for m, x in zip(LIN, [3e-5, 8e-5, 7e-3], strict=True):
        R[sk.single_key(m, sk.R7)] = rec(0.001 + x)
    budgets = {"Q8_0": 8.0, "Q6_K": 6.5625}
    P = sk.r7_plan(R, LIN, N, IDX8, budgets, {"Q8_0": 0.0062})["arms"]
    rows = rs.sensitivity(R, LIN, N, IDX8, budgets, scales=(1.0, 0.1))["rows"]
    get = {(r["size"], r["r7_bits"], r["scale"]): r for r in rows}
    assert get[("Q8_0", sk.R7_BITS, 1.0)]["predicted_pos1"] == P["k7/Q8_0/k-only+7"]["predicted_pos1"]
    assert get[("Q6_K", sk.R7_BITS, 1.0)]["predicted_pos1"] == P["k7/Q6_K/k-only+7"]["predicted_pos1"]
    n = np.asarray(N, np.float64)
    tiers = sk.R7_SETS["k-only+7"]
    S = np.stack([sk.costs(R, LIN, t) * (0.1 if t == sk.R7 else 1.0) for t in tiers], 1)
    C = sk.size_bits(N, IDX8, tiers, "bf16", {sk.R7: sk.Q7K_BITS})
    best = min(
        sum(S[i, j] for i, j in enumerate(c))
        for c in itertools.product(range(len(tiers)), repeat=len(LIN))
        if sum(C[i, j] for i, j in enumerate(c)) <= budgets["Q6_K"] * n.sum()
    )
    r = get[("Q6_K", sk.Q7K_BITS, 0.1)]
    assert abs(r["predicted_pos1"] - (0.001 + best)) < 1e-12
    assert r["ratio"] == r["predicted_pos1"] / r["predicted_pos1_without_7"]


def test_target_gap():
    import target_gap as tg

    arms = {a: {s: {"mean_kld": [v, 0.0]} for s in tg.SETS} for a, v in (("llama/Q8_0", 0.002), ("llama/Q6_K", 0.016))}
    arms |= {"llama/Q6_K-imat": {s: {"mean_kld": [0.012 + 0.001 * i, 0.0]} for i, s in enumerate(tg.SETS)}}
    for a, v in (("k/Q8_0/k-bf16", 0.0018), ("k/Q6_K/k-bf16", 0.008), ("k/Q6_K/k-only", 0.009)):
        arms[a] = {s: {"mean_kld": [v, 0.0]} for s in tg.SETS}
    arms["k/Q4_K_M/k-exact"] = {s: {"mean_kld": [0.048, 0.0]} for s in tg.SETS}
    rows = tg.measured(arms)
    assert [(r["target"], r["arm"], r["ref"]) for r in rows] == list(tg.MEASURED)
    assert abs(rows[0]["ratio"]["E1"] - 0.9) < 1e-12
    assert abs(rows[1]["ratio"]["C2"] - 4.0) < 1e-12
    t3 = rows[3]["ratio"]
    assert abs(t3["C1p"] - 4.0) < 1e-12 and abs(t3["E3"] - 0.048 / 0.016) < 1e-12
    assert rows[3]["min"] == min(t3.values()) and rows[3]["max"] == t3["C1p"]

    R = records()
    for m, x in zip(LIN, [3e-5, 8e-5, 7e-3], strict=True):
        R[sk.single_key(m, sk.R7)] = rec(0.001 + x)
    R[sk.ref_key("Q8_0")] = rec(0.0062)
    R[sk.ref_key("Q6_K")] = rec(0.0115)
    n = np.asarray(N, np.float64)
    est = {r["tiers"]: r for r in tg.estimated(R, LIN, N, IDX8, at_bpw=8.5)}
    for name, tiers, exact, _ in tg.EST_SETS:
        S = np.stack([sk.costs(R, LIN, t) for t in tiers], 1)
        C = sk.size_bits(N, IDX8, tiers, exact)
        best = min(
            sum(S[i, j] for i, j in enumerate(c))
            for c in itertools.product(range(len(tiers)), repeat=len(LIN))
            if sum(C[i, j] for i, j in enumerate(c)) <= 8.5 * n.sum()
        )
        assert abs(est[name]["predicted_pos1_at_bpw"] - (0.001 + best)) < 1e-12
        assert abs(est[name]["over_Q8_0_at_bpw"] - (0.001 + best) / 0.0062) < 1e-9
        for ref, target in (("Q8_0", 0.0062), ("Q6_K-imat", 0.0115)):
            b = sk.iso_budget(R, LIN, N, IDX8, tiers, exact, target, sk.BITS[40], 16.0)
            assert est[name]["bpw_to_reach"][ref] == (None if b is None else b[0])
    assert est["k-exact"]["predicted_pos1_at_bpw"] < est["k-bf16"]["predicted_pos1_at_bpw"]
