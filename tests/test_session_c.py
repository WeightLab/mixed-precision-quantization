"""Tests of scripts/session_c.py helpers and scripts/idx8_sizes.py, on synthetic records (no model).

Mutants (tests/MUTANTS.md, M-C1..M-C4):
- M-C1: size_table ignores ``exact_bits`` (the exact tier keeps 16 bits per weight); test_exact_tier_size_override fails.
- M-C2: singles uses the session A base for 5/6-bit costs; test_singles_bases fails.
- M-C3: calibrate scales by estimated / measured (inverted); test_calibrate_sums_to_measured fails.
- M-C4: estimate_bits drops the index term; test_estimate_bits_by_hand fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import idx8_sizes as isz
import session_c as sc
import session_d as sd

from mpq import alloc

LIN = ["m0", "m1", "m2", "m3"]
N = np.array([128 * 64, 128 * 32, 128 * 64, 128 * 16], np.float64)


def rec(kl):
    return {"domains": {"C1p": {"mean_kl": kl}, "C2": {"mean_kl": kl}}}


def records():
    R = {"s2/bg16": rec(0.001), "b5/bg16": rec(0.002)}
    costs = {4: [0.04, 0.01, 0.02, 0.005], 5: [0.010, 0.0025, 0.005, 0.00125], 6: [0.0025, 0.0006, 0.0012, 0.0003]}
    for b, cs in costs.items():
        base, fmt = ("s2/bg16", "s2/bg16/{m}/{b}") if b == 4 else ("b5/bg16", "b5/bg16/{m}/{b}")
        z = R[base]["domains"]["C1p"]["mean_kl"]
        for m, c in zip(LIN, cs, strict=True):
            R[fmt.format(m=m, b=b)] = rec(z + c)
    return R, costs


def test_singles_bases():
    R, costs = records()
    for b in (4, 5, 6):
        np.testing.assert_allclose(sc.singles(R, LIN, b), costs[b], rtol=0, atol=1e-15)
    with pytest.raises(KeyError):
        sc.singles(R, LIN, 7)


def test_exact_tier_size_override():
    exact = N * 10.83
    C = sc.size_table(N, (16, 6, 5), exact)
    np.testing.assert_array_equal(C[:, 0], exact)
    np.testing.assert_array_equal(C[:, 1:], alloc.size_table(N, (6, 5)))
    np.testing.assert_array_equal(sc.size_table(N, (16, 6, 5))[:, 0], 16 * N)


def test_allocation_respects_budget_and_uses_cheaper_exact_tier():
    R, _ = records()
    idx8 = N * 10.83
    for bname in ("B5", "B6", "B7"):
        budget = sc.budget_bits(int(N.sum()), int(bname[1:]))
        a_idx8, _, C = sc.allocate_arm(R, LIN, N, idx8, bname, (16, 6, 5), "idx8")
        a_raw, _, _ = sc.allocate_arm(R, LIN, N, idx8, bname, (16, 6, 5), "raw")
        assert a_idx8.size_bits <= budget + 1e-6 and a_raw.size_bits <= budget + 1e-6
        assert a_idx8.size_bits == pytest.approx(C[np.arange(len(LIN)), a_idx8.tier_idx].sum())
        assert a_idx8.objective <= a_raw.objective + 1e-15  # a cheaper exact tier can only help
    a, _, _ = sc.allocate_arm(R, LIN, N, idx8, "B7", (16, 6, 5), "idx8")
    assert (a.bits == 16).any()  # at 7 bpw some matrix fits exact at 10.83 bits but not at 16


def test_plan_arms_predictions():
    R, costs = records()
    p = sc.plan_arms({**R, "b1/uniform5@probe": rec(0.01), "b1/uniform6@probe": rec(0.003)}, LIN, N, N * 10.83)
    for v in p["arms"].values():
        assert v["predicted_probe_kl"] == pytest.approx(p["base_probe_kl"] + v["objective"])
        assert v["size_bits"] <= v["budget_bits"] + 1e-6
    assert p["uniform6_predicted"] == pytest.approx(0.001 + sum(costs[6]))


def test_estimate_bits_by_hand():
    # 128 weights: exponents 120 (64 times) and 121 (64 times) -> 1-bit codes; sign/mantissa 8 bits
    w = np.concatenate([np.full(64, 120 << 7, np.uint16), np.full(64, (121 << 7) | 5, np.uint16)])
    assert isz.estimate_bits(w) == pytest.approx(8 * 128 + 128 + 2 * 8 + 2 / 32 * 32)


def test_calibrate_sums_to_measured():
    est = {"a": 100.0, "b": 300.0, "c": 50.0}
    layer = {"a": "L0", "b": "L0", "c": "L1"}
    cal = isz.calibrate(est, layer, {"L0": 440.0, "L1": 45.0})
    assert cal["a"] + cal["b"] == pytest.approx(440.0) and cal["c"] == pytest.approx(45.0)
    assert cal["b"] / cal["a"] == pytest.approx(3.0)


# ---------------------------------------------------------------------------------------------- session D helpers
# Mutants (tests/MUTANTS.md, M-D1..M-D2):
# - M-D1: d2_alloc ranks by the 6-bit cost alone (no division by the extra bits); test_d2_greedy_order fails.
# - M-D2: d2_predicted takes the share of the non-exact matrices instead of the exact ones; test_d2_prediction fails.


def records6(c6):
    R = {"s2/bg16": rec(0.001), "b5/bg16": rec(0.002)}
    for m, c in zip(LIN, c6, strict=True):
        R[f"b5/bg16/{m}/6"] = rec(0.002 + c)
    return R


def test_d2_greedy_order():
    # Room for m1 or m0 but not both. m0 has the larger 6-bit cost, m1 the larger cost per extra bit: the
    # heuristic must make m1 exact. Extra bits of exact over RTN 7: 3.6503 per weight (10.83 - 7.1797).
    R = records6([0.0030, 0.0025, 0.0001, 0.0001])
    n = np.array([128 * 48, 128 * 32, 128 * 240, 128 * 240], np.float64)
    idx8 = n * 10.83
    bits = sd.d2_alloc(R, LIN, n, idx8, "B7.5")
    assert bits.tolist() == [7, 16, 7, 7]
    assert sd.size_of(bits, n, idx8) <= sd.budget(n.sum(), "B7.5") + 1e-6


def test_d2_prediction():
    R, costs = records()
    R = {**R, "c1/uniform7@probe": rec(0.01)}
    bits = np.array([16, 7, 7, 7])
    share = costs[6][0] / sum(costs[6])
    assert sd.d2_predicted(R, LIN, bits) == pytest.approx(0.01 - (0.01 - 0.001) * share)


# ---------------------------------------------------------------------------------------------- session E helpers
# Mutant (tests/MUTANTS.md, M-E1): session_e.ranking orders by the 6-bit cost alone; test_e_ranking fails.
def test_e_ranking_and_plan():
    import session_e as se

    R = records6([0.0030, 0.0025, 0.0001, 0.0001])
    n = np.array([128 * 48, 128 * 32, 128 * 240, 128 * 240], np.float64)
    assert se.ranking(R, LIN, n, n * 10.83)[:2] == [1, 0]
    p = se.plan_e(LIN, 7, "m2")
    assert p["m2"]["bits"] == 16 and all(p[m]["bits"] == 7 for m in LIN if m != "m2")
    assert p[sc.sa.EMB]["bits"] == 8


# ---------------------------------------------------------------------------------------------- session F helpers
# Mutants (tests/MUTANTS.md, M-F1..M-F2):
# - M-F1: linear_bpw keeps the F32 norms in the numerator; test_f_linear_bpw fails.
# - M-F2: exact7_alloc ranks by the measured cost alone (no division by the extra bits); test_f_exact7_order fails.
def test_f_linear_bpw():
    import session_f as sf

    arm = {"bpw": {"bpw_nonemb": 8.5 + 64.0 / 1000, "n_nonemb": 1000, "by_type": {"F32": {"bytes": 8}}}}
    assert sf.linear_bpw(arm, 1000) == pytest.approx(8.5)


def test_f_exact7_order():
    import session_f as sf

    n = np.array([128 * 48, 128 * 32, 128 * 240, 128 * 240], np.float64)
    idx8 = n * 10.83
    cost7 = {"m0": 0.0030, "m1": 0.0025, "m2": 0.0001}  # m3 unmeasured: never exact
    budget = sd.budget(n.sum(), "B7.5")
    bits = sf.exact7_alloc(LIN, n, idx8, cost7, budget)
    assert bits.tolist() == [7, 16, 7, 7]
    assert sf.size_of(bits, n, idx8) <= budget + 1e-6
    big = sf.exact7_alloc(LIN, n, idx8, cost7, 1e12)
    assert big[3] == 7 and (big[:3] == 16).all()


# ---------------------------------------------------------------------------------------------- session E analysis
# Mutants (tests/MUTANTS.md, M-E2..M-E3):
# - M-E2: cost_ci resamples the two arms with independent indices; test_e_cost_ci_paired fails (CI too wide).
# - M-E3: spearman correlates the values instead of their ranks; test_e_spearman_ranks fails.
def test_e_cost_ci_paired():
    import analyze_session_e as ae

    rng = np.random.default_rng(1)
    base = {d: rng.uniform(0.005, 0.015, 16) for d in ("C1p", "C2")}
    r7 = {"domains": {d: {"kl_seq": base[d].tolist()} for d in base}}
    r = {"domains": {d: {"kl_seq": (base[d] - 0.001).tolist()} for d in base}}  # every sequence 0.001 lower
    lo, hi = ae.cost_ci(r7, r, n=2000)
    assert lo == pytest.approx(0.001, abs=1e-12) and hi == pytest.approx(0.001, abs=1e-12)


def test_e_spearman_ranks():
    import analyze_session_e as ae

    x = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    assert ae.spearman(x, np.arange(5.0)) == pytest.approx(1.0)  # Pearson of the values: 0.72
    assert ae.spearman(x, -x) == pytest.approx(-1.0)


# Mutant (tests/MUTANTS.md, M-F3): fill_alloc ranks by the 6-bit cost alone (no division by the extra bits);
# test_f_fill_order fails.
def test_f_fill_order():
    import session_f as sf

    n = np.array([128 * 48, 128 * 32, 128 * 240, 128 * 240], np.float64)
    idx8 = n * 10.83
    start = np.array([16, 7, 7, 7])
    c6 = np.array([0.0, 0.0010, 0.0040, 0.0001])  # per extra bit: m1 ahead of m2
    budget = sf.size_of(start, n, idx8) + (idx8[2] - sf.alloc.unit_bits(n[2], 7)) + 1.0  # room for m2 alone
    bits = sf.fill_alloc(start, LIN, n, idx8, c6, budget)
    assert bits.tolist() == [16, 16, 7, 7]
    assert sf.size_of(bits, n, idx8) <= budget
    assert start.tolist() == [16, 7, 7, 7]  # input left unchanged


# ---------------------------------------------------------------------------------------------- session G helpers
# Mutants (tests/MUTANTS.md, M-G1..M-G4):
# - M-G1: est_costs_linear always scales from the 6-bit cost; test_g_est_costs_linear fails.
# - M-G2: est_costs_linear scales by plain instead of weighted errors; test_g_est_costs_linear fails.
# - M-G5: est_costs interpolates the cost linearly instead of in log scale; test_g_est_costs_curve fails.
# - M-G6: rtn_cost_curve takes the 8-bit cost as c6 * u7 / u6 (the 7-bit ratio); test_g_est_costs_curve fails.
# - M-G3: kquant_errors.errors weights rows (sum over axis 1) instead of input columns; test_g_weighted_error fails.
# - M-G4: _plan_dict maps every non-exact tier to the Q8_0 file; test_g_plan_dict fails.
def errs(weighted: dict, plain: dict | None = None) -> dict:
    return {m: {"weighted": {k: v[i] for k, v in weighted.items()}, "plain": plain or {}} for i, m in enumerate(LIN)}


def test_g_est_costs_linear():
    import session_g as sg

    R, costs = records()
    w = {"rtn4": [16.0] * 4, "rtn5": [4.0] * 4, "rtn6": [1.0] * 4, "t": [0.5, 3.0, 12.0, 1.0]}
    plain = {"rtn4": 1.0, "rtn5": 1.0, "rtn6": 1.0, "t": 100.0}
    est = sg.est_costs_linear(R, LIN, errs(w, plain), "t")
    # m0: closest to rtn6 -> 0.5 x c6; m1: rtn5 (|log 3/4| < |log 3|) -> 0.75 x c5; m2: rtn4 -> 0.75 x c4; m3: rtn6
    want = [0.5 * costs[6][0], 0.75 * costs[5][1], 0.75 * costs[4][2], 1.0 * costs[6][3]]
    assert est == pytest.approx(want)


def test_g_weighted_error():
    import kquant_errors as ke

    w = np.zeros((2, 3))
    wq = np.array([[1.0, 0.0, 0.0], [1.0, 2.0, 0.0]])
    a = np.array([1.0, 10.0, 100.0])
    plain, weighted = ke.errors(wq, w, a)
    assert plain == pytest.approx(6.0) and weighted == pytest.approx(2.0 * 1 + 4.0 * 10)


def test_g_plan_dict(tmp_path):
    import session_g as sg

    p = sg._plan_dict(LIN, [16, 80, 60, 40], tmp_path)
    assert p["m0"] == {"bits": 16, "group": 128}
    assert p["m1"]["file"].endswith("Q8_0/m1.npy") and p["m2"]["file"].endswith("Q6_K-imat-pure/m2.npy")
    assert p["m3"]["file"].endswith("Q4_K_S-imat-pure/m3.npy") and p[sc.sa.EMB]["bits"] == 8


def test_g_est_costs_curve():
    import session_g as sg

    R, costs = records()
    for k, x in (("c0/uniform6@probe", 0.004), ("c1/uniform7@probe", 0.002), ("c1/uniform8@probe", 0.001)):
        R[k] = rec(0.001 + x)  # base s2/bg16 = 0.001: c7 = c6 / 2, c8 = c6 / 4
    w = {f"rtn{b}": [4.0 ** (8 - b)] * 4 for b in (4, 5, 6, 7, 8)}
    w["t"] = [8.0, 64.0, 0.25, 1024.0]  # equivalent widths 6.5, 5, 9 (extrapolated), 3 (extrapolated)
    est = sg.est_costs(R, LIN, errs(w), "t")
    c4, c5, c6 = (np.array(costs[b]) for b in (4, 5, 6))
    want = [c6[0] / np.sqrt(2), c5[1], c6[2] / 8, c4[3] ** 2 / c5[3]]
    assert est == pytest.approx(want, rel=1e-9)


# Mutants (tests/MUTANTS.md, M-H1..M-H2; M-H3 below):
# - M-H1: GGML_TYPE swaps q6_k and q5_k; test_h_type_lines fails. (Dropping the ^...$ anchors is an equivalent
#   mutant on Qwen3's names: the escaped name already matches only itself; see tests/MUTANTS.md.)
# - M-H2: parse_kld reads the median line as the mean; test_h_parse_kld fails.
def test_h_type_lines():
    import re

    import session_h as sh

    lin = ["model.layers.2.mlp.up_proj", "model.layers.27.mlp.up_proj"]
    gg = {lin[0]: "blk.2.ffn_up.weight", lin[1]: "blk.27.ffn_up.weight"}
    lines = sh.type_lines(lin, [16, 60], gg)
    assert [ln.split("=")[1] for ln in lines] == ["bf16", "q6_k"]
    pats = [re.compile(ln.split("=")[0]) for ln in lines]
    # llama-quantize takes the first pattern that matches (regex_search): each name must match only its own line
    for name in gg.values():
        assert sum(bool(p.search(name)) for p in pats) == 1


def test_h_parse_kld():
    import session_h as sh

    text = (
        "Mean PPL(Q)                   :  12.345678 ±   0.123456\n"
        "Mean PPL(base)                :  12.000000 ±   0.120000\n"
        "Mean    KLD:   0.012345 ±   0.000456\n"
        "Maximum KLD:   3.000000\n"
        "Median  KLD:   0.004000\n"
        "Same top p: 95.123 ± 0.321 %\n"
    )
    r = sh.parse_kld(text)
    assert r["mean_kld"] == [0.012345, 0.000456] and r["median_kld"] == 0.004
    assert r["same_top_p"] == [95.123, 0.321] and r["ppl_q"] == [12.345678, 0.123456]
    assert r["ppl_base"] == [12.0, 0.12]


# Mutants (tests/MUTANTS.md, M-H5..M-H7): backend(True) keeps the CPU binary, or drops ``-ngl 99``, or shares the CPU
# base-logits prefix; test_h_backend fails.
def test_h_backend():
    import session_h as sh

    cpu_bin, cpu_extra, cpu_prefix = sh.backend(False)
    gpu_bin, gpu_extra, gpu_prefix = sh.backend(True)
    assert cpu_bin.endswith("/build/bin/llama-perplexity") and cpu_extra == [] and cpu_prefix == "base_"
    assert gpu_bin.endswith("/build-cuda/bin/llama-perplexity") and gpu_extra == ["-ngl", "99"]
    assert gpu_prefix != cpu_prefix  # GPU logits never overwrite or reuse the CPU base files


# Mutant (tests/MUTANTS.md, M-H3): planned_bpw counts exact matrices at 16 bits; test_h_planned_bpw fails.
def test_h_planned_bpw():
    import session_h as sh

    n = {"m0": 100, "m1": 300}
    assert sh.planned_bpw(["m0", "m1"], n, [16, 60], {"m0": 1000.0, "m1": 0.0}) == (1000 + 300 * 6.5625) / 400
    assert sh.planned_bpw(["m0", "m1"], n, [16, 60], {"m0": 1000.0, "m1": 0.0}, 16) == (1600 + 300 * 6.5625) / 400


# Mutants (tests/MUTANTS.md, M-I1..M-I2):
# - M-I1: min_size passes the roles unswapped (minimises cost under a size budget); test_i_min_size fails.
# - M-I2: mark_duplicates does not mark the all-Q8_0 arm; test_i_mark_duplicates fails.
def test_i_min_size():
    import session_i as si

    # two units, tiers (16, 8): sizes C, costs S; cost budget 0.5 -> unit 0 must stay at 16 bits, unit 1 can drop
    S = np.array([[0.0, 1.0], [0.0, 0.25]])
    C = np.array([[160.0, 80.0], [160.0, 80.0]])
    a = si.min_size(S, C, 0.5, (16, 8))
    assert a.bits.tolist() == [16, 8] and a.size_bits == 240.0 and a.objective == 0.25


def test_i_mark_duplicates():
    import session_i as si

    arms = {"a": {"tiers": [80, 80]}, "b": {"tiers": [16, 60]}, "c": {"tiers": [16, 60]}, "d": {"infeasible": True}}
    si.mark_duplicates(arms)
    assert arms["a"]["same_as"] == "llama/Q8_0" and "same_as" not in arms["b"] and arms["c"]["same_as"] == "b"


# Mutant (tests/MUTANTS.md, M-H4): ref_of compares the Q8_0-size arm with a "Q8_0-imat" file; test_h_ref_of fails.
def test_h_ref_of():
    import analyze_llama_runs as al

    assert al.ref_of("g1/Q8_0/k-exact") == "llama/Q8_0" and al.ref_of("g1/Q6_K/k-only") == "llama/Q6_K-imat"
    assert al.ref_of("i1/Q5_K_M-imat/k-bf16") == "llama/Q5_K_M-imat" and al.ref_of("i1/Q8_0/k-bf16") == "llama/Q8_0"
    r, e = al.ratio([0.002, 0.0001], [0.004, 0.0002])
    assert r == 0.5 and abs(e - 0.5 * (2 * 0.05**2) ** 0.5) < 1e-12


def test_pos0_concentration():
    import pos0_sensitivity as p0

    c = p0.concentration({"a": 1.0, "b": 6.0, "c": 3.0}, ks=(1, 2))
    assert [m for m, _ in c["ranked"]] == ["b", "c", "a"]
    assert c["total"] == 10.0
    assert c["top_share"] == {1: 0.6, 2: 0.9}


def test_position_split_summary_path():
    import analyze_position_split as aps

    assert aps.summary_path("r/position_split.md") == Path("r/position_split_summary.json")


def test_step2_corrected_cost():
    import step2_costs as s2

    rng = np.random.default_rng(0)
    base, arm = rng.random((2, 4, 511))  # per-sequence, per-position KL of the base and of an arm
    arm[:, 0] += 50.0  # position 0 dominates the arm, as for 27.up_proj
    cost_all = arm.mean() - base.mean()
    cost_pos0 = arm[:, 0].mean() - base[:, 0].mean()
    assert s2.corrected(cost_all, cost_pos0) == pytest.approx(arm[:, 1:].mean() - base[:, 1:].mean(), rel=1e-12)


def test_step3_reproduces_session_g_without_correction(tmp_path):
    # With position-0 costs set to zero and the all-position values in place of positions 1-510, step 3's cost model
    # and MILP are session G's: its plan must come out again (ground truth: the committed g_plan.json).
    import json

    import session_c as sc_
    import step3 as s3

    root = Path(__file__).resolve().parents[1]
    res = root / "results"
    need = [res / "rtx3090/session_a/evals.jsonl", res / "desktop/session_g/g_plan.json"]
    if not all(p.exists() for p in need):
        pytest.fail(f"missing committed inputs: {need}")
    sizes = json.loads((res / "devbox/idx8_sizes/qwen3-0.6b-base.json").read_text())["matrices"]
    lin = list(sizes)
    prev = sc_.load_records([res / "rtx3090/session_a", res / "rtx3090/session_b", res / "desktop/session_c"])
    f_dir = res / "desktop/session_f"
    corr = {"linears": lin, "bits": {str(b): {"cost_pos1": sc_.singles(prev, lin, b).tolist()} for b in (4, 5, 6)}}
    f_evals = sc_.load_records([f_dir])
    summ = {arm: {"pos1_510": sc_.mean_probe(prev.get(k) or f_evals[k])} for k, arm in s3.SUMMARY_KEYS.items()}
    R = s3.pos1_records(prev, f_evals, corr, summ, {k: sc_.mean_probe(prev[k]) for k, _ in s3.BASES})
    man_f = json.loads((f_dir / "llamacpp.json").read_text())
    err = json.loads((res / "desktop/session_g/kquant_errors.json").read_text())["matrices"]
    cal = s3.sg.calibration(R, lin, err, {k: R[k] for k in s3.SUMMARY_KEYS if k.startswith("f0/")}, man_f)
    budgets = {"Q8_0": 8.5, "Q6_K": 6.5625, "Q5_K_M": 5.641666666666667}
    P = s3.make_plan(R, lin, [sizes[m]["n"] for m in lin], [sizes[m]["bits"] for m in lin], err, budgets, cal["factors"])
    G = json.loads((res / "desktop/session_g/g_plan.json").read_text())["arms"]
    for k, v in G.items():
        mine = P["arms"]["s3/" + k.split("/", 1)[1]]
        assert mine["tiers"] == v["tiers"], k
        assert mine["predicted_pos1_kl"] == pytest.approx(v["predicted_probe_kl"], rel=2e-3)
