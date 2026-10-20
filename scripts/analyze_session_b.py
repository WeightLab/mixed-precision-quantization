"""Analysis of session B (results/<machine>/session_b/) against PREDICTIONS.md § Session B.

Reads session B's evals.jsonl, b4_sets.json, b6_matrices.json, b7_matrices.json, b8_allocations.json, bpw.json,
llamacpp.json, gptq.json and session A's evals.jsonl, s4_allocations.json and bpw.json (read only); writes
analysis.json (full precision) and analysis.md (generated tables) into the session B directory. No GPU, no model.

    python scripts/analyze_session_b.py --dir results/rtx3090/session_b --prev results/rtx3090/session_a

Definitions (research/SESSION_B_PROTOCOL.md): full-set arms are scored on E1 and E2 (E3 informational); probe arms on
C1p and C2 (16 × 512 tokens each), "mean probe" = mean of the two domains; single-matrix ΔKL = KL(arm) − KL(background);
ratios are KL(arm) / KL(reference) with a paired percentile bootstrap over sequences (mpq.eval.paired_bootstrap).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mpq.eval import paired_bootstrap

FULL = ("E1", "E2")
PROBE = ("C1p", "C2")
NBOOT = 10000
MAT = r"(model\.layers\.\d+\.\w+\.\w+)"


def rho(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return None
    return float(spearmanr(a, b).statistic)


def load(d: Path) -> dict:
    E = {}
    for line in (d / "evals.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            E[r["key"]] = r
    return E


def mkl(r, doms) -> float:
    return float(np.mean([r["domains"][x]["mean_kl"] for x in doms]))


def ratio(ra, rb, doms=FULL) -> dict:
    """KL(ra) / KL(rb) per domain with a paired bootstrap CI; E3 added when both records have it."""
    out = {}
    extra = (
        ("E3",)
        if doms == FULL and "E3" in ra["domains"] and "E3" in rb["domains"]
        else ()
    )
    for x in doms + extra:
        bs = paired_bootstrap(
            ra["domains"][x]["kl_seq"], rb["domains"][x]["kl_seq"], n=NBOOT, seed=0
        )
        out[x] = {
            "kl": bs["mean_a"],
            "kl_ref": bs["mean_b"],
            "ratio": bs["ratio"],
            "ratio_ci": bs["ratio_ci"],
        }
    return out


def seq_diff(ra, rb) -> dict:
    """Per-sequence agreement of two records of the same arm (cross-process or cross-session)."""
    out = {}
    for x in ra["domains"]:
        a = np.asarray(ra["domains"][x]["kl_seq"])
        b = np.asarray(rb["domains"][x]["kl_seq"])
        out[x] = {
            "identical": bool(np.array_equal(a, b)),
            "max_abs_seq_diff": float(np.max(np.abs(a - b))),
            "max_rel_seq_diff": float(np.max(np.abs(a - b) / np.abs(b))),
            "mean_a": float(a.mean()),
            "mean_b": float(b.mean()),
            "rel_mean_diff": float((a.mean() - b.mean()) / b.mean()),
        }
    return out


def singles_from(E, base_key: str, pat: str) -> dict:
    """{bits: {matrix: {"C1p", "C2", "mean"}}} for keys matching pat (groups: matrix, bits) against base_key."""
    base = E[base_key]
    out: dict = {}
    for k, r in E.items():
        m = re.match(pat, k)
        if not m:
            continue
        mat, b = m.group(1), int(m.group(2))
        dd = {
            x: r["domains"][x]["mean_kl"] - base["domains"][x]["mean_kl"] for x in PROBE
        }
        dd["mean"] = float(np.mean([dd[x] for x in PROBE]))
        out.setdefault(b, {})[mat] = dd
    return out


def paired_se(ra, rb, doms=PROBE) -> float:
    """SE of mean(KL ra) − mean(KL rb) over the domains' sequences (paired per sequence; mean of the domain means)."""
    v = 0.0
    for x in doms:
        dd = np.asarray(ra["domains"][x]["kl_seq"]) - np.asarray(
            rb["domains"][x]["kl_seq"]
        )
        v += dd.var(ddof=1) / len(dd)
    return float(np.sqrt(v) / len(doms))


def se_summary(pairs, values) -> dict:
    """pairs: [(arm record, background record)], values: the ΔKL of each pair (same order)."""
    se = np.array([paired_se(a, b) for a, b in pairs])
    v = np.abs(np.asarray(values, float))
    return {
        "median_se": float(np.median(se)),
        "median_abs_value": float(np.median(v)),
        "frac_above_2se": float(np.mean(v > 2 * se)),
        "frac_above_1se": float(np.mean(v > se)),
    }


def within(a, b, tol: float) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.mean(np.abs(a / b - 1) <= tol))


def loglin_fit(x, y) -> dict:
    """ln y = c + s ln x, least squares."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    s, c = np.polyfit(lx, ly, 1)
    return {"slope": float(s), "intercept": float(c), "n": len(lx)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--prev", required=True, help="session A output dir (read only)")
    a = ap.parse_args()
    d, dA = Path(a.dir), Path(a.prev)
    E, EA = load(d), load(dA)
    A: dict = {"n_evals": len(E), "n_boot": NBOOT}
    SA = singles_from(
        EA, "s2/bg16", r"^s2/bg16/" + MAT + r"/(\d+)$"
    )  # session A bg16 singles at 2/3/4
    SB = singles_from(E, "b5/bg16", r"^b5/bg16/" + MAT + r"/(\d+)$")  # session B at 5/6
    lin = sorted(SA[3])
    bpwB = json.loads((d / "bpw.json").read_text())
    A["bpw_nonemb"] = {k: v["bpw_nonemb"] for k, v in bpwB.items()}
    A["bpw_total"] = {k: v["bpw_total"] for k, v in bpwB.items()}
    uni = {b: EA[f"s1/uniform{b}"] for b in (2, 3, 4, 8)} | {
        b: E[f"b1/uniform{b}"] for b in (5, 6)
    }
    unip = {b: EA[f"s1/uniform{b}@probe"] for b in (2, 3, 4, 8)} | {
        b: E[f"b1/uniform{b}@probe"] for b in (5, 6)
    }

    # ---- b0 and other cross-process repeats
    A["b0"] = {
        "uniform4_full": seq_diff(E["b0/uniform4"], EA["s1/uniform4"]),
        "uniform4_probe": seq_diff(E["b0/uniform4@probe"], EA["s1/uniform4@probe"]),
        "B4_t6-4-3_same_allocation_as_A": seq_diff(
            E["b8/B4/t6-4-3/sens"], EA["s4/B4/bg16/t6-4-3/sens"]
        ),
        "within_B_bg4_vs_b0_probe": seq_diff(E["b7/bg4"], E["b0/uniform4@probe"]),
        "within_B_bg16_b5_vs_b6_sets_differ": None,
        "bg16_probe_B_vs_A": seq_diff(E["b5/bg16"], EA["s2/bg16"]),
        "b5_repeats_minus_first": {
            k: mkl(E[k], PROBE) - mkl(E["b5/bg16"], PROBE)
            for k in E
            if k.startswith("b5/bg16/repeat")
        },
    }
    sA = json.loads((dA / "s4_allocations.json").read_text())
    sB = json.loads((d / "b8_allocations.json").read_text())
    A["b0"]["B4_t6-4-3_bits_identical_to_A"] = (
        sA["s4/B4/bg16/t6-4-3"]["bits"] == sB["b8/B4/t6-4-3"]["bits"]
    )

    # ---- b1: uniform curve
    base_probe = mkl(E["b5/bg16"], PROBE)
    sum4 = float(sum(v["mean"] for v in SA[4].values()))
    sum3 = float(sum(v["mean"] for v in SA[3].values()))
    A["b1"] = {
        "uniform": {
            str(b): {
                "bpw_nonemb": bpwB[f"uniform{b}"]["bpw_nonemb"],
                **{x: uni[b]["domains"][x]["mean_kl"] for x in uni[b]["domains"]},
                "probe_mean": mkl(unip[b], PROBE),
            }
            for b in (2, 3, 4, 5, 6, 8)
        },
        "probe_bf16_background": base_probe,
        "sum_singles4_probe": sum4,
        "sum_singles3_probe": sum3,
        "uniform6_minus_bf16_probe": mkl(unip[6], PROBE) - base_probe,
        "uniform6_over_rule_sum4_16": (mkl(unip[6], PROBE) - base_probe) / (sum4 / 16),
        "uniform5_minus_bf16_probe": mkl(unip[5], PROBE) - base_probe,
        "uniform5_over_rule_sum4_4": (mkl(unip[5], PROBE) - base_probe) / (sum4 / 4),
        "uniform5_over_sum_singles5": (mkl(unip[5], PROBE) - base_probe)
        / sum(v["mean"] for v in SB[5].values()),
        "uniform6_over_sum_singles6": (mkl(unip[6], PROBE) - base_probe)
        / sum(v["mean"] for v in SB[6].values()),
        "uniform4_over_sum_singles4": (mkl(unip[4], PROBE) - base_probe) / sum4,
        "uniform3_over_sum_singles3": (mkl(unip[3], PROBE) - base_probe) / sum3,
    }

    # ---- b2: GPTQ and llama.cpp
    gq = json.loads((d / "gptq.json").read_text())
    b2 = {
        "gptq_vs_rtn": {},
        "gptq_proxy_error_over_rtn_median": {},
        "llama": {},
        "llama_ratios": {},
    }
    for b in (2, 3, 4):
        b2["gptq_vs_rtn"][str(b)] = ratio(E[f"b2/gptq/uniform{b}"], uni[b])
        b2["gptq_vs_rtn"][str(b)]["probe"] = {
            x: E[f"b2/gptq/uniform{b}@probe"]["domains"][x]["mean_kl"]
            / unip[b]["domains"][x]["mean_kl"]
            for x in PROBE
        }
    for b in (2, 3, 4, 6, 8):
        b2["gptq_proxy_error_over_rtn_median"][str(b)] = float(
            np.median(
                [
                    v[f"b{b}"]["proxy_error"] / v[f"b{b}"]["rtn_proxy_error"]
                    for v in gq["matrices"].values()
                ]
            )
        )
    man = json.loads((d / "llamacpp.json").read_text())
    # uniform RTN curve, log-linear in bpw between measured widths (estimate), for a same-size reference
    ub = np.array([bpwB[f"uniform{b}"]["bpw_nonemb"] for b in (2, 3, 4, 5, 6, 8)])
    for arm, v in man["arms"].items():
        r = E[f"b2/llama/{arm}"]
        bpw = v["bpw"]["bpw_nonemb"]
        interp = {}
        for x in ("E1", "E2", "E3"):
            uk = np.log([uni[b]["domains"][x]["mean_kl"] for b in (2, 3, 4, 5, 6, 8)])
            interp[x] = float(np.exp(np.interp(bpw, ub, uk)))
        b2["llama"][arm] = {
            "bpw_nonemb": bpw,
            "bpw_total": v["bpw"]["bpw_total"],
            "bytes": v["bpw"]["bytes"],
            **{x: r["domains"][x]["mean_kl"] for x in ("E1", "E2", "E3")},
            "rtn_uniform_interp_same_bpw_estimate": interp,
            "ratio_to_rtn_interp_estimate": {
                x: r["domains"][x]["mean_kl"] / interp[x] for x in interp
            },
        }
    L = lambda s: E[f"b2/llama/{s}"]
    b2["llama_ratios"] = {
        "Q4_K_M-imat / Q4_K_M": ratio(L("Q4_K_M-imat"), L("Q4_K_M")),
        "Q4_K_M-imat / Q4_K_S-imat": ratio(L("Q4_K_M-imat"), L("Q4_K_S-imat")),
        "Q4_K_M-imat / Q4_K_M-imat-pure": ratio(
            L("Q4_K_M-imat"), L("Q4_K_M-imat-pure")
        ),
        "Q4_K_M / Q4_K_M-pure": ratio(L("Q4_K_M"), L("Q4_K_M-pure")),
        "Q4_K_M / Q4_K_S": ratio(L("Q4_K_M"), L("Q4_K_S")),
        "Q4_0-imat / Q4_0": ratio(L("Q4_0-imat"), L("Q4_0")),
        "Q4_K_M-imat-pure / Q4_0-imat (same bpw)": ratio(
            L("Q4_K_M-imat-pure"), L("Q4_0-imat")
        ),
        "Q4_K_M-imat / uniform RTN 4": ratio(L("Q4_K_M-imat"), uni[4]),
        "Q4_K_M / uniform RTN 4": ratio(L("Q4_K_M"), uni[4]),
        "Q3_K_M-imat / uniform RTN 3": ratio(L("Q3_K_M-imat"), uni[3]),
        "Q5_K_M-imat / uniform RTN 5": ratio(L("Q5_K_M-imat"), uni[5]),
        "Q4_K_M-imat / GPTQ uniform 4": ratio(L("Q4_K_M-imat"), E["b2/gptq/uniform4"]),
    }
    A["b2"] = b2

    # ---- H1b: our allocation at the Q4_K_M-imat size vs that file
    ours = E["b8/Q4_K_M-imat/t6-5-4-3/sens"]
    A["h1b"] = {
        "ours_bpw_nonemb_container": bpwB["b8/Q4_K_M-imat/t6-5-4-3"]["bpw_nonemb"],
        "ours_bpw_total_container": bpwB["b8/Q4_K_M-imat/t6-5-4-3"]["bpw_total"],
        "ours_bytes": bpwB["b8/Q4_K_M-imat/t6-5-4-3"]["bytes"],
        "llama_bpw_nonemb": man["arms"]["Q4_K_M-imat"]["bpw"]["bpw_nonemb"],
        "llama_bytes": man["arms"]["Q4_K_M-imat"]["bpw"]["bytes"],
        "ours / Q4_K_M-imat": ratio(ours, L("Q4_K_M-imat")),
        "ours / Q4_K_M (no imatrix)": ratio(ours, L("Q4_K_M")),
        "ours / Q4_K_S-imat": ratio(ours, L("Q4_K_S-imat")),
        "ours / Q4_K_M-imat-pure": ratio(ours, L("Q4_K_M-imat-pure")),
        "ours / uniform RTN 4 (smaller)": ratio(ours, uni[4]),
        "ours / uniform RTN 5 (larger)": ratio(ours, uni[5]),
        "ours_ratio_to_rtn_interp_estimate": {
            x: ours["domains"][x]["mean_kl"]
            / float(
                np.exp(
                    np.interp(
                        bpwB["b8/Q4_K_M-imat/t6-5-4-3"]["bpw_nonemb"],
                        ub,
                        np.log(
                            [
                                uni[b]["domains"][x]["mean_kl"]
                                for b in (2, 3, 4, 5, 6, 8)
                            ]
                        ),
                    )
                )
            )
            for x in ("E1", "E2", "E3")
        },
        "bits_hist": {
            str(k): int(v)
            for k, v in zip(
                *np.unique(sB["b8/Q4_K_M-imat/t6-5-4-3"]["bits"], return_counts=True)
            )
        },
    }

    # ---- b3: deciles at 3 bits
    b3 = {}
    for kind in ("row", "col", "hidden"):
        dk = [mkl(E[f"b3/{kind}/decile{i}"], PROBE) for i in range(10)]
        rk = [mkl(E[f"b3/{kind}/random10_{i}"], PROBE) for i in range(3)]
        b3[kind] = {
            "deciles": dk,
            "random10": rk,
            "top_decile_share_of_sum": dk[9] / sum(dk),
            "decile0_over_random_mean": dk[0] / float(np.mean(rk)),
            "decile0_below_random_min": dk[0] < min(rk),
            "spearman_decile_vs_kl": rho(range(10), dk),
            "sum_deciles_over_uniform3_probe": sum(dk) / mkl(unip[3], PROBE),
        }
    A["b3"] = {"U3_probe": mkl(unip[3], PROBE), **b3}

    # ---- b4: superadditivity vs Σ singles (3- and 2-bit sets; session A's 4/3/2 uniform and sets added)
    pts = []
    for k, r in E.items():
        m = re.match(r"^b4/b(\d)/k(\d+)_s(\d)$", k)
        if not m:
            continue
        meas = mkl(r, PROBE) - base_probe
        pts.append(
            {
                "key": k,
                "bits": int(m.group(1)),
                "k": int(m.group(2)),
                "sum_singles": r["sum_singles"],
                "measured": meas,
                "ratio": meas / r["sum_singles"],
            }
        )
    baseA = mkl(EA["s2/bg16"], PROBE)
    for b in (4, 3, 2):
        s = float(sum(v["mean"] for v in SA[b].values()))
        meas = mkl(unip[b], PROBE) - baseA
        pts.append(
            {
                "key": f"A:s1/uniform{b}@probe",
                "bits": b,
                "k": 196,
                "sum_singles": s,
                "measured": meas,
                "ratio": meas / s,
            }
        )
    for k, r in EA.items():
        m = re.match(r"^s2/add/set(\d+)/(\d+)$", k)
        if not m:
            continue
        b = int(m.group(2))
        s = float(sum(SA[b][x]["mean"] for x in r["members"]))
        meas = mkl(r, PROBE) - baseA
        pts.append(
            {
                "key": "A:" + k,
                "bits": b,
                "k": len(r["members"]),
                "sum_singles": s,
                "measured": meas,
                "ratio": meas / s,
            }
        )
    pts.sort(key=lambda p: p["sum_singles"])
    fits = {}
    for b in (2, 3):
        sel = [p for p in pts if p["bits"] == b and p["ratio"] > 0 and p["k"] < 196]
        fits[f"b{b}_ln_ratio_vs_ln_sum"] = loglin_fit(
            [p["sum_singles"] for p in sel], [p["ratio"] for p in sel]
        )
    # compare the two widths at a common Σ: the geometric mean of the overlap of the b4 ranges
    s2 = [
        p["sum_singles"] for p in pts if p["bits"] == 2 and p["key"].startswith("b4/")
    ]
    s3 = [
        p["sum_singles"] for p in pts if p["bits"] == 3 and p["key"].startswith("b4/")
    ]
    lo, hi = max(min(s2), min(s3)), min(max(s2), max(s3))
    common = float(np.sqrt(lo * hi)) if hi > lo else None
    at_common = {}
    if common:
        for b in (2, 3):
            f_ = fits[f"b{b}_ln_ratio_vs_ln_sum"]
            at_common[f"b{b}"] = float(
                np.exp(f_["intercept"] + f_["slope"] * np.log(common))
            )
    A["b4"] = {
        "points": pts,
        "fits": fits,
        "overlap_sum_range": [lo, hi],
        "common_sum": common,
        "ratio_at_common_sum": at_common,
        "ratio_2bit_over_3bit_at_common_sum": (at_common["b2"] / at_common["b3"])
        if at_common
        else None,
        "all_sets_sum_ge_0.6_have_ratio_ge_1.3": bool(
            all(
                p["ratio"] >= 1.3
                for p in pts
                if p["sum_singles"] >= 0.6 and p["key"].startswith("b4/")
            )
        ),
        "monotone_spearman_ratio_vs_sum_b4_only": rho(
            [p["sum_singles"] for p in pts if p["key"].startswith("b4/")],
            [p["ratio"] for p in pts if p["key"].startswith("b4/")],
        ),
    }

    # ---- b5: singles at 5 and 6 bits
    d2 = np.array([SA[2][m]["mean"] for m in lin])
    d3 = np.array([SA[3][m]["mean"] for m in lin])
    d4 = np.array([SA[4][m]["mean"] for m in lin])
    d5 = np.array([SB[5][m]["mean"] for m in lin])
    d6 = np.array([SB[6][m]["mean"] for m in lin])
    A["b5"] = {
        "n": len(lin),
        "median_dkl": {
            "2": float(np.median(d2)),
            "3": float(np.median(d3)),
            "4": float(np.median(d4)),
            "5": float(np.median(d5)),
            "6": float(np.median(d6)),
        },
        "sum_dkl": {
            "2": float(d2.sum()),
            "3": float(d3.sum()),
            "4": float(d4.sum()),
            "5": float(d5.sum()),
            "6": float(d6.sum()),
        },
        "median_ratio_6_over_4": float(np.median(d6 / d4)),
        "median_ratio_5_over_4": float(np.median(d5 / d4)),
        "median_ratio_6_over_5": float(np.median(d6 / d5)),
        "median_ratio_4_over_3": float(np.median(d4 / d3)),
        "median_ratio_3_over_2": float(np.median(d3 / d2)),
        "n_nonpositive_5": int((d5 <= 0).sum()),
        "n_nonpositive_6": int((d6 <= 0).sum()),
        "n_6_below_5": int((d6 >= d5).sum()),
        "spearman_5_vs_4": rho(d5, d4),
        "spearman_6_vs_4": rho(d6, d4),
        "spearman_6_vs_5": rho(d6, d5),
        "spearman_C1p_vs_C2": {
            "5": rho([SB[5][m]["C1p"] for m in lin], [SB[5][m]["C2"] for m in lin]),
            "6": rho([SB[6][m]["C1p"] for m in lin], [SB[6][m]["C2"] for m in lin]),
        },
        "top10_by_4_share_of_sum": {
            str(b): float(np.sort(x)[::-1][:10].sum() / x.sum())
            for b, x in ((4, d4), (5, d5), (6, d6))
        },
        "per_matrix": {
            m: {
                "2": SA[2][m]["mean"],
                "3": SA[3][m]["mean"],
                "4": SA[4][m]["mean"],
                "5": SB[5][m]["mean"],
                "6": SB[6][m]["mean"],
            }
            for m in lin
        },
        "noise": {
            **{
                f"A_bg16_{b}": se_summary(
                    [(EA[f"s2/bg16/{m}/{b}"], EA["s2/bg16"]) for m in lin],
                    [SA[b][m]["mean"] for m in lin],
                )
                for b in (3, 4)
            },
            **{
                f"B_bg16_{b}": se_summary(
                    [(E[f"b5/bg16/{m}/{b}"], E["b5/bg16"]) for m in lin],
                    [SB[b][m]["mean"] for m in lin],
                )
                for b in (5, 6)
            },
        },
    }

    # ---- b6: 64-sequence costs vs 16-sequence costs
    b6m = json.loads((d / "b6_matrices.json").read_text())
    S64 = singles_from(E, "b6/bg16", r"^b6/bg16/" + MAT + r"/(\d+)$")
    b6 = {
        "note": "the 64-sequence probe sets contain the 16-sequence ones (same files, first 64 vs first 16 rows)"
    }
    for grp in ("top30", "random30", "all60"):
        ms = b6m["top30"] + b6m["random30"] if grp == "all60" else b6m[grp]
        row = {}
        for b in (3, 4):
            c16 = np.array([SA[b][m]["mean"] for m in ms])
            c64 = np.array([S64[b][m]["mean"] for m in ms])
            row[str(b)] = {
                "n": len(ms),
                "frac_within_10pct": within(c16, c64, 0.10),
                "frac_within_20pct": within(c16, c64, 0.20),
                "spearman": rho(c16, c64),
                "median_ratio_16_over_64": float(np.median(c16 / c64)),
                "sum_16": float(c16.sum()),
                "sum_64": float(c64.sum()),
                "per_domain_frac_within_10pct": {
                    x: within(
                        [SA[b][m][x] for m in ms], [S64[b][m][x] for m in ms], 0.10
                    )
                    for x in PROBE
                },
                "spearman_per_domain": {
                    x: rho([SA[b][m][x] for m in ms], [S64[b][m][x] for m in ms])
                    for x in PROBE
                },
            }
        b6[grp] = row
    b6["noise"] = {
        f"{n}seq_{b}": se_summary(
            [(src[f"{pre}/{m}/{b}"], src[pre]) for m in b6m["top30"] + b6m["random30"]],
            [S_[b][m]["mean"] for m in b6m["top30"] + b6m["random30"]],
        )
        for n, b, src, pre, S_ in (
            (16, 3, EA, "s2/bg16", SA),
            (16, 4, EA, "s2/bg16", SA),
            (64, 3, E, "b6/bg16", S64),
            (64, 4, E, "b6/bg16", S64),
        )
    }
    A["b6"] = b6

    # ---- b7: costs from a 4-bit background
    b7m = json.loads((d / "b7_matrices.json").read_text())
    bg4 = mkl(E["b7/bg4"], PROBE)
    b7 = {"bg4_probe": bg4}
    for grp in ("top40", "random20", "all60"):
        ms = b7m["top40"] + b7m["random20"] if grp == "all60" else b7m[grp]
        c3_bg4 = np.array([mkl(E[f"b7/bg4/{m}/3"], PROBE) - bg4 for m in ms])
        c3_bg16 = np.array([SA[3][m]["mean"] - SA[4][m]["mean"] for m in ms])
        g6_bg4 = np.array([bg4 - mkl(E[f"b7/bg4/{m}/6"], PROBE) for m in ms])
        g6_bg16 = np.array([SA[4][m]["mean"] - SB[6][m]["mean"] for m in ms])
        b7[grp] = {
            "n": len(ms),
            "to3": {
                "frac_within_10pct": within(c3_bg4, c3_bg16, 0.10),
                "frac_within_20pct": within(c3_bg4, c3_bg16, 0.20),
                "spearman": rho(c3_bg4, c3_bg16),
                "median_ratio_bg4_over_bg16": float(np.median(c3_bg4 / c3_bg16)),
                "sum_bg4": float(c3_bg4.sum()),
                "sum_bg16": float(c3_bg16.sum()),
                "n_nonpositive_bg4": int((c3_bg4 <= 0).sum()),
            },
            "to6": {
                "frac_within_10pct": within(g6_bg4, g6_bg16, 0.10),
                "frac_within_20pct": within(g6_bg4, g6_bg16, 0.20),
                "spearman": rho(g6_bg4, g6_bg16),
                "median_ratio_bg4_over_bg16": float(np.median(g6_bg4 / g6_bg16)),
                "sum_bg4": float(g6_bg4.sum()),
                "sum_bg16": float(g6_bg16.sum()),
                "n_nonpositive_bg4": int((g6_bg4 <= 0).sum()),
            },
        }
    ms60 = b7m["top40"] + b7m["random20"]
    b7["noise"] = {
        "bg4_to3": se_summary(
            [(E[f"b7/bg4/{m}/3"], E["b7/bg4"]) for m in ms60],
            [mkl(E[f"b7/bg4/{m}/3"], PROBE) - bg4 for m in ms60],
        ),
        "bg4_to6": se_summary(
            [(E[f"b7/bg4/{m}/6"], E["b7/bg4"]) for m in ms60],
            [bg4 - mkl(E[f"b7/bg4/{m}/6"], PROBE) for m in ms60],
        ),
        "bg16_3_minus_4_same_matrices": se_summary(
            [(EA[f"s2/bg16/{m}/3"], EA[f"s2/bg16/{m}/4"]) for m in ms60],
            [SA[3][m]["mean"] - SA[4][m]["mean"] for m in ms60],
        ),
        "bg16_4_minus_6_same_matrices": se_summary(
            [(EA[f"s2/bg16/{m}/4"], E[f"b5/bg16/{m}/6"]) for m in ms60],
            [SA[4][m]["mean"] - SB[6][m]["mean"] for m in ms60],
        ),
    }
    b7["per_matrix"] = {
        m: {
            "bg4_to3": mkl(E[f"b7/bg4/{m}/3"], PROBE) - bg4,
            "bg16_3_minus_4": SA[3][m]["mean"] - SA[4][m]["mean"],
            "bg4_to6_gain": bg4 - mkl(E[f"b7/bg4/{m}/6"], PROBE),
            "bg16_4_minus_6": SA[4][m]["mean"] - SB[6][m]["mean"],
        }
        for m in b7m["top40"] + b7m["random20"]
    }
    A["b7"] = b7

    # ---- b8: allocations
    b8 = {}
    gptq_uni = {3: E["b2/gptq/uniform3"], 4: E["b2/gptq/uniform4"]}
    for k in sorted(E):
        if not k.startswith("b8/") or k.endswith("@probe"):
            continue
        p = k.split("/")
        B = p[1]
        arm = p[-1]
        cfg = "/".join(p[:-1])
        if B == "Q4_K_M-imat":
            ref = L("Q4_K_M-imat")
            refname = "llama Q4_K_M-imat"
        elif arm == "gptq":
            ref = gptq_uni[int(B[1])]
            refname = f"GPTQ uniform {B[1]}"
        else:
            ref = uni[int(B[1])]
            refname = f"RTN uniform {B[1]}"
        row = {
            "vs": refname,
            "size_bits": E[k].get("size_bits"),
            "bpw_nonemb": A["bpw_nonemb"].get(cfg if arm == "sens" else k),
            **ratio(E[k], ref),
        }
        if arm == "sens" and f"{cfg}/sens@probe" in E:
            rec = sB[cfg]
            mp = mkl(E[f"{cfg}/sens@probe"], PROBE)
            row["predicted_probe_kl"] = rec["predicted_probe_kl"]
            row["measured_probe_kl"] = mp
            row["measured_over_predicted"] = mp / rec["predicted_probe_kl"]
            if rec.get("uniform_predicted_probe_kl"):
                row["allocator_predicted_ratio"] = (
                    rec["predicted_probe_kl"] / rec["uniform_predicted_probe_kl"]
                )
                row["measured_probe_ratio"] = mp / mkl(unip[int(B[1])], PROBE)
            if "bits" in rec:
                row["bits_hist"] = {
                    str(a_): int(c)
                    for a_, c in zip(*np.unique(rec["bits"], return_counts=True))
                }
            elif "bits_hist" in rec.get(arm, {}):
                pass
        if arm == "gptq":
            row["vs_rtn_same_allocation"] = ratio(E[k], E[f"{cfg}/sens"])
        if arm.startswith("random"):
            row["vs_sens"] = ratio(E[k], E[f"{cfg}/sens"])
        if "units" in cfg:
            row["bits_hist"] = sB.get(k, {}).get("bits_hist")
        b8[k] = row
    b8["rtn_alloc_vs_gptq_uniform_same_size"] = {
        "b8/B4/t6-5-4-3/sens / GPTQ uniform 4": ratio(
            E["b8/B4/t6-5-4-3/sens"], gptq_uni[4]
        ),
        "b8/B4/t6-4-3/sens / GPTQ uniform 4": ratio(
            E["b8/B4/t6-4-3/sens"], gptq_uni[4]
        ),
        "b8/B3/t4-3-2/sens / GPTQ uniform 3": ratio(
            E["b8/B3/t4-3-2/sens"], gptq_uni[3]
        ),
    }
    b8["infeasible"] = {k: v for k, v in sB.items() if isinstance(v, str)}
    b8["sens_below_both_randoms"] = {}
    for cfg in sorted(
        {
            "/".join(k.split("/")[:-1])
            for k in E
            if k.startswith("b8/") and k.endswith("/random0")
        }
    ):
        s_ = E[f"{cfg}/sens"]
        rs = [E[f"{cfg}/random{i}"] for i in range(2) if f"{cfg}/random{i}" in E]
        b8["sens_below_both_randoms"][cfg] = {
            x: bool(
                all(
                    s_["domains"][x]["mean_kl"] < r["domains"][x]["mean_kl"] for r in rs
                )
            )
            for x in ("E1", "E2", "E3")
        }
    A["b8"] = b8

    # ---- the uniform curve: bpw at which uniform RTN would match each best arm (log-linear estimate)
    def bpw_at(kl, x):
        uk = np.array([uni[b]["domains"][x]["mean_kl"] for b in (2, 3, 4, 5, 6, 8)])
        return float(np.interp(-np.log(kl), -np.log(uk), ub))

    A["equivalent_uniform_bpw_estimate"] = {
        k: {x: bpw_at(E[k]["domains"][x]["mean_kl"], x) for x in ("E1", "E2")}
        for k in (
            "b8/B4/t6-5-4-3/sens",
            "b8/B4/t6-4-3/sens",
            "b8/B4/units/t5-4-3/sens",
            "b8/Q4_K_M-imat/t6-5-4-3/sens",
            "b2/llama/Q4_K_M-imat",
            "b2/gptq/uniform4",
        )
    }
    (d / "analysis.json").write_text(json.dumps(A, indent=1, default=float) + "\n")
    write_md(d, A)


def f(x, p=4):
    return "—" if x is None else (f"{x:.{p}g}" if isinstance(x, float) else str(x))


def rc(v, x):
    return (
        f"{v[x]['ratio']:.3f} [{v[x]['ratio_ci'][0]:.3f}, {v[x]['ratio_ci'][1]:.3f}]"
        if x in v
        else "—"
    )


def write_md(d: Path, A: dict):
    L = [
        "# Session B analysis (generated by scripts/analyze_session_b.py; numbers from analysis.json)",
        "",
    ]
    L += [
        "## b0: cross-process / cross-session agreement (per-sequence KL)",
        "",
        "| arms | domain | identical | max |Δ| per seq | max rel Δ | rel Δ of mean |",
        "|---|---|---|---|---|---|",
    ]
    for k, v in A["b0"].items():
        if not isinstance(v, dict) or "b5_repeats" in k:
            continue
        for x, w in v.items():
            L.append(
                f"| {k} | {x} | {w['identical']} | {f(w['max_abs_seq_diff'], 3)} | {f(w['max_rel_seq_diff'], 3)} | {f(w['rel_mean_diff'], 3)} |"
            )
    L.append(
        f"\nB4 {{6,4,3}} bits identical to session A: {A['b0']['B4_t6-4-3_bits_identical_to_A']}; b5 background repeats − first: "
        + ", ".join(f(x, 3) for x in A["b0"]["b5_repeats_minus_first"].values())
    )
    b1 = A["b1"]
    L += [
        "",
        "## b1: uniform RTN g128 curve",
        "",
        "| bits | bpw non-emb | E1 | E2 | E3 | probe mean |",
        "|---|---|---|---|---|---|",
    ]
    for b, v in b1["uniform"].items():
        L.append(
            f"| {b} | {f(v['bpw_nonemb'], 6)} | {f(v['E1'])} | {f(v['E2'])} | {f(v['E3'])} | {f(v['probe_mean'])} |"
        )
    L.append(
        f"\nprobes: U6 − BF16 = {f(b1['uniform6_minus_bf16_probe'])} = {f(b1['uniform6_over_rule_sum4_16'], 3)} × Σ ΔKL₄/16; "
        f"U5 − BF16 = {f(b1['uniform5_minus_bf16_probe'])} = {f(b1['uniform5_over_rule_sum4_4'], 3)} × Σ ΔKL₄/4. "
        f"Measured / Σ singles at the same width: U3 {f(b1['uniform3_over_sum_singles3'], 3)}, U4 {f(b1['uniform4_over_sum_singles4'], 3)}, "
        f"U5 {f(b1['uniform5_over_sum_singles5'], 3)}, U6 {f(b1['uniform6_over_sum_singles6'], 3)}."
    )
    b2 = A["b2"]
    L += [
        "",
        "## b2: GPTQ / RTN at the same width (ratio [CI])",
        "",
        "| bits | E1 | E2 | E3 | C1p / C2 | median proxy err GPTQ/RTN |",
        "|---|---|---|---|---|---|",
    ]
    for b, v in b2["gptq_vs_rtn"].items():
        L.append(
            f"| {b} | {rc(v, 'E1')} | {rc(v, 'E2')} | {rc(v, 'E3')} | {f(v['probe']['C1p'], 3)} / {f(v['probe']['C2'], 3)} | {f(b2['gptq_proxy_error_over_rtn_median'][b], 3)} |"
        )
    L += [
        "",
        "## b2: llama.cpp arms (q8_0 embedding; RTN-interp = uniform RTN KL at the same non-emb bpw, log-linear estimate)",
        "",
        "| arm | bpw non-emb | bpw total | E1 | E2 | E3 | E1 / RTN-interp | E2 / RTN-interp |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm, v in sorted(b2["llama"].items(), key=lambda kv: kv[1]["bpw_nonemb"]):
        r = v["ratio_to_rtn_interp_estimate"]
        L.append(
            f"| {arm} | {f(v['bpw_nonemb'], 5)} | {f(v['bpw_total'], 5)} | {f(v['E1'])} | {f(v['E2'])} | {f(v['E3'])} | {f(r['E1'], 3)} | {f(r['E2'], 3)} |"
        )
    L += ["", "| ratio | E1 | E2 | E3 |", "|---|---|---|---|"]
    for k, v in b2["llama_ratios"].items():
        L.append(f"| {k} | {rc(v, 'E1')} | {rc(v, 'E2')} | {rc(v, 'E3')} |")
    h = A["h1b"]
    L += [
        "",
        f"## H1b: our RTN allocation {{6,5,4,3}} at the Q4_K_M-imat size (ours {f(h['ours_bpw_nonemb_container'], 5)} bpw non-emb, {h['ours_bytes']} B; llama {f(h['llama_bpw_nonemb'], 5)}, {h['llama_bytes']} B); bits {h['bits_hist']}",
        "",
        "| ratio | E1 | E2 | E3 |",
        "|---|---|---|---|",
    ]
    for k, v in h.items():
        if isinstance(v, dict) and isinstance(v.get("E1"), dict) and "ratio" in v["E1"]:
            L.append(f"| {k} | {rc(v, 'E1')} | {rc(v, 'E2')} | {rc(v, 'E3')} |")
    L.append(
        "\nours / RTN-interp at its own bpw (estimate): "
        + ", ".join(
            f"{x} {f(v, 3)}" for x, v in h["ours_ratio_to_rtn_interp_estimate"].items()
        )
    )
    b3 = A["b3"]
    L += [
        "",
        f"## b3: one decile of units at 3 bits, rest BF16 (probe KL; U₃ probe = {f(b3['U3_probe'])})",
        "",
        "| kind | deciles 0..9 | random 10% | top decile share | decile 0 / random mean | Spearman |",
        "|---|---|---|---|---|---|",
    ]
    for kind in ("row", "col", "hidden"):
        v = b3[kind]
        L.append(
            f"| {kind} | {', '.join(f(x, 3) for x in v['deciles'])} | {', '.join(f(x, 3) for x in v['random10'])} | {f(v['top_decile_share_of_sum'], 3)} | {f(v['decile0_over_random_mean'], 3)} | {f(v['spearman_decile_vs_kl'], 3)} |"
        )
    b4 = A["b4"]
    L += [
        "",
        "## b4: superadditivity, measured ΔKL / Σ singles vs Σ singles (probes; A: = session A records)",
        "",
        "| set | bits | k | Σ singles | measured | ratio |",
        "|---|---|---|---|---|---|",
    ]
    for p in b4["points"]:
        L.append(
            f"| {p['key']} | {p['bits']} | {p['k']} | {f(p['sum_singles'])} | {f(p['measured'])} | {f(p['ratio'], 3)} |"
        )
    L.append(
        "\nfits ln ratio = c + s ln Σ (b4 and A sets, k < 196): "
        + "; ".join(
            f"{k}: slope {f(v['slope'], 3)}, n {v['n']}" for k, v in b4["fits"].items()
        )
        + f". At the common Σ {f(b4['common_sum'], 3)}: 2-bit {f(b4['ratio_at_common_sum'].get('b2'), 3)}, 3-bit {f(b4['ratio_at_common_sum'].get('b3'), 3)} (2/3 = {f(b4['ratio_2bit_over_3bit_at_common_sum'], 3)}). All b4 sets with Σ ≥ 0.6 have ratio ≥ 1.3: {b4['all_sets_sum_ge_0.6_have_ratio_ge_1.3']}; Spearman(Σ, ratio) over b4 sets {f(b4['monotone_spearman_ratio_vs_sum_b4_only'], 3)}."
    )
    b5 = A["b5"]
    L += [
        "",
        "## b5: single-matrix ΔKL from BF16 at 5 and 6 bits (196 matrices, probes)",
        "",
        "median ΔKL by width: "
        + ", ".join(f"{k}: {f(v, 3)}" for k, v in b5["median_dkl"].items()),
        "\nΣ ΔKL by width: "
        + ", ".join(f"{k}: {f(v, 4)}" for k, v in b5["sum_dkl"].items()),
        f"\nmedian ratios: 3/2 {f(b5['median_ratio_3_over_2'], 3)}, 4/3 {f(b5['median_ratio_4_over_3'], 3)}, 5/4 {f(b5['median_ratio_5_over_4'], 3)}, 6/5 {f(b5['median_ratio_6_over_5'], 3)}, 6/4 {f(b5['median_ratio_6_over_4'], 3)}; ΔKL ≤ 0: {b5['n_nonpositive_5']} at 5 bits, {b5['n_nonpositive_6']} at 6; ΔKL₆ ≥ ΔKL₅: {b5['n_6_below_5']}",
        f"\nSpearman 5 vs 4 {f(b5['spearman_5_vs_4'], 3)}, 6 vs 4 {f(b5['spearman_6_vs_4'], 3)}, 6 vs 5 {f(b5['spearman_6_vs_5'], 3)}; C1p vs C2 at 5 / 6: {f(b5['spearman_C1p_vs_C2']['5'], 3)} / {f(b5['spearman_C1p_vs_C2']['6'], 3)}; top-10 share of Σ at 4/5/6: "
        + ", ".join(f(v, 3) for v in b5["top10_by_4_share_of_sum"].values()),
    ]
    b5n = A["b5"]["noise"]
    L += [
        "",
        "paired SE of singles (median SE, median |ΔKL|, fraction > 2 SE): "
        + "; ".join(
            f"{k}: {f(v['median_se'], 3)}, {f(v['median_abs_value'], 3)}, {f(v['frac_above_2se'], 3)}"
            for k, v in b5n.items()
        ),
    ]
    b6 = A["b6"]
    L += [
        "",
        "## b6: 16-sequence vs 64-sequence single costs (bg16)",
        "",
        "| group | bits | n | within ±10% | within ±20% | Spearman | median 16/64 | Σ16 | Σ64 | per-domain within 10% (C1p, C2) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in ("top30", "random30", "all60"):
        for b, v in b6[g].items():
            L.append(
                f"| {g} | {b} | {v['n']} | {f(v['frac_within_10pct'], 3)} | {f(v['frac_within_20pct'], 3)} | {f(v['spearman'], 3)} | {f(v['median_ratio_16_over_64'], 3)} | {f(v['sum_16'], 4)} | {f(v['sum_64'], 4)} | {f(v['per_domain_frac_within_10pct']['C1p'], 2)}, {f(v['per_domain_frac_within_10pct']['C2'], 2)} |"
            )
    L += [
        "",
        "paired SE (median SE, median |ΔKL|, fraction > 2 SE): "
        + "; ".join(
            f"{k}: {f(v['median_se'], 3)}, {f(v['median_abs_value'], 3)}, {f(v['frac_above_2se'], 3)}"
            for k, v in b6["noise"].items()
        ),
    ]
    b7 = A["b7"]
    L += [
        "",
        f"## b7: costs from the uniform-4 background vs bg16 differences (probes; bg4 = {f(b7['bg4_probe'])})",
        "",
        "| group | change | n | within ±10% | within ±20% | Spearman | median bg4/bg16 | Σ bg4 | Σ bg16 | bg4 ≤ 0 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in ("top40", "random20", "all60"):
        for ch in ("to3", "to6"):
            v = b7[g][ch]
            L.append(
                f"| {g} | {ch} | {b7[g]['n']} | {f(v['frac_within_10pct'], 3)} | {f(v['frac_within_20pct'], 3)} | {f(v['spearman'], 3)} | {f(v['median_ratio_bg4_over_bg16'], 3)} | {f(v['sum_bg4'], 4)} | {f(v['sum_bg16'], 4)} | {v['n_nonpositive_bg4']} |"
            )
    L += [
        "",
        "paired SE (median SE, median |value|, fraction > 2 SE): "
        + "; ".join(
            f"{k}: {f(v['median_se'], 3)}, {f(v['median_abs_value'], 3)}, {f(v['frac_above_2se'], 3)}"
            for k, v in b7["noise"].items()
        ),
    ]
    b8 = A["b8"]
    L += [
        "",
        "## b8: allocations (ratio to the reference at the same budget [CI])",
        "",
        "| arm | vs | bpw non-emb | E1 | E2 | E3 | probe measured / predicted | allocator predicted ratio → measured probe ratio | bits |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k, v in b8.items():
        if not isinstance(v, dict) or "vs" not in v:
            continue
        mp = (
            f"{f(v.get('measured_over_predicted'), 3)}"
            if "measured_over_predicted" in v
            else "—"
        )
        ap = (
            f"{f(v['allocator_predicted_ratio'], 3)} → {f(v['measured_probe_ratio'], 3)}"
            if "allocator_predicted_ratio" in v
            else "—"
        )
        L.append(
            f"| {k} | {v['vs']} | {f(v.get('bpw_nonemb'), 6)} | {rc(v, 'E1')} | {rc(v, 'E2')} | {rc(v, 'E3')} | {mp} | {ap} | {v.get('bits_hist')} |"
        )
    L += [
        "",
        "GPTQ arms vs RTN with the same allocation: "
        + "; ".join(
            f"{k}: "
            + ", ".join(
                f"{x} {f(v['vs_rtn_same_allocation'][x]['ratio'], 3)}"
                for x in ("E1", "E2", "E3")
                if x in v["vs_rtn_same_allocation"]
            )
            for k, v in b8.items()
            if isinstance(v, dict) and "vs_rtn_same_allocation" in v
        ),
    ]
    L += [
        "",
        "sensitivity arm below both random controls: "
        + "; ".join(
            f"{k}: " + ", ".join(f"{x} {w}" for x, w in v.items())
            for k, v in b8["sens_below_both_randoms"].items()
        ),
    ]
    L += [
        "",
        "RTN allocation vs GPTQ uniform at the same size: "
        + "; ".join(
            f"{k}: " + ", ".join(f"{x} {rc(v, x)}" for x in ("E1", "E2", "E3"))
            for k, v in b8["rtn_alloc_vs_gptq_uniform_same_size"].items()
        ),
    ]
    L += [
        "",
        "infeasible: " + "; ".join(f"{k}: {v}" for k, v in b8["infeasible"].items()),
    ]
    L += [
        "",
        "## Equivalent uniform-RTN bpw of selected arms (log-linear interpolation on the uniform curve, estimate)",
        "",
        "| arm | E1 | E2 |",
        "|---|---|---|",
    ]
    for k, v in A["equivalent_uniform_bpw_estimate"].items():
        L.append(f"| {k} | {f(v['E1'], 4)} | {f(v['E2'], 4)} |")
    (d / "analysis.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
