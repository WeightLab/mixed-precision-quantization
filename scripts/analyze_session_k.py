"""Analysis of session K (PREDICTIONS.md § Session K). Phase 1: pure tier arms against the additive prediction, the
reference files against the GPU validation run, measured against step 3's estimated costs, the measured-cost model on
session G's and step 3's arms; checks SK-1 to SK-5. Phase 2 (when the planned arms are evaluated): each arm over
positions 1-510 against llama.cpp's file at the same size, paired bootstrap over the 16 sequences of each domain.
Phase 3 (held-out and llama.cpp runs): the same ratios on E1, E2, E3 (stage heldout), checks SKH-1 to SKH-3; with
--gguf-dir, the GGUF files of k_gguf_plan.json in llama.cpp (scripts/session_h.py), checks SKG-1 to SKG-3.

    python scripts/analyze_session_k.py --dir results/desktop/session_k --gpu-check results/desktop/gpu_check/step3 \
        [--gguf-dir results/desktop/session_k_gguf]
Writes analysis_phase1.{json,md}, then analysis_phase2.{json,md} and analysis_phase3.{json,md} when their records
exist, in --dir; phase 4 (stage iso, k_iso_plan.json): the iso-error arms on the probe and held-out sets against
llama.cpp's file of the size each targets, checks SKI-1 to SKI-5, analysis_phase4.{json,md}; phase 5 (stage ladder, k_ladder_plan.json): demotions from all-Q8_0 and single BF16
promotions, checks SKL-1, SKL-2, SKP-1 to SKP-3, analysis_phase5.{json,md}; phase 6 (stages q4-ref, r7-measure,
q4-eval, r7-eval; with --q4-gguf-dir the Q4_K_M-size GGUF file): checks SKQ-1 to SKQ-6, SKR-1 to SKR-9,
analysis_phase6.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import session_k as sk
import step3
from analyze_session_c import NBOOT

from mpq.eval import paired_bootstrap

DOWN2 = "model.layers.2.mlp.down_proj"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--gpu-check", required=True)
    ap.add_argument("--gguf-dir")
    ap.add_argument("--q4-gguf-dir")
    a = ap.parse_args()
    d = Path(a.dir)
    R = sk.load_records(d)
    P = json.loads((d / "k_plan.json").read_text())
    G = sk.load_records(Path(a.gpu_check))
    lin = list(json.loads(Path("results/devbox/idx8_sizes/qwen3-0.6b-base.json").read_text())["matrices"])
    A: dict = {"pure": {}, "refs": {}, "tiers": {}, "validation": P["validation"], "checks": {}}
    for t, v in P["pure"].items():
        A["pure"][t] = v | {"predicted_over_measured": v["predicted"] / v["measured"]}
    for s in step3.REFS:
        k = sk.ref_key(s)
        A["refs"][s] = {"pos1": sk.mean_probe(R[k]), "gpu_check": sk.mean_probe(G[f"s3ref/{step3.REFS[s]}"])}
    est = P["step3_estimates"]["costs"]
    for t in sk.TIERS:
        c = sk.costs(R, lin, t)
        e = np.array(est[str(t)])
        i = lin.index(DOWN2)
        order = np.argsort(-c)
        A["tiers"][str(t)] = {
            "measured_sum": float(c.sum()),
            "estimated_sum": float(e.sum()),
            "measured_over_estimated_sum": float(c.sum() / e.sum()),
            "down2_measured": float(c[i]),
            "down2_estimated": float(e[i]),
            "top10pct_share": float(c[order[: len(c) // 10]].sum() / c.sum()),
            "top5": [(lin[j], float(c[j]), float(e[j])) for j in order[:5]],
            "largest_ratio_measured_over_estimated": sorted(
                ((lin[j], float(c[j] / e[j]), float(c[j])) for j in range(len(lin)) if e[j] > 0 and c[j] > 1e-5),
                key=lambda x: -x[1],
            )[:5],
            "negative": int((c < 0).sum()),
        }
    ch = A["checks"]
    ch["SK-1"] = {
        t: (0.90 if t in ("80", "60") else 0.85)
        <= v["predicted_over_measured"]
        <= (1.10 if t in ("80", "60") else 1.15)
        for t, v in A["pure"].items()
    }
    ch["SK-2"] = {s: abs(v["pos1"] / v["gpu_check"] - 1) <= 1e-4 for s, v in A["refs"].items()}
    ch["SK-3"] = {
        "sums": {t: 0.8 <= v["measured_over_estimated_sum"] <= 1.25 for t, v in A["tiers"].items()},
        "down2_q4k_ratio": A["tiers"]["40"]["down2_measured"] / A["tiers"]["40"]["down2_estimated"],
    }
    ch["SK-3"]["down2_held"] = ch["SK-3"]["down2_q4k_ratio"] >= 3
    ch["SK-4"] = {k: 0.90 <= v["measured_over_predicted"] <= 1.15 for k, v in P["validation"].items()}
    sec = [R[sk.single_key(m, t)]["seconds"] for t in sk.TIERS for m in lin]
    log = (d / "run.log").read_text()
    m = re.search(r"=== stage measure done in (\d+) s", log)
    hours = int(m.group(1)) / 3600 if m else None
    ch["SK-5"] = {
        "seconds_min_median_max": [min(sec), float(np.median(sec)), max(sec)],
        "hours": hours,
        "held": all(13 <= s <= 25 for s in sec) and hours is not None and 3.5 <= hours <= 5.5,
    }
    (d / "analysis_phase1.json").write_text(json.dumps(A, indent=1) + "\n")
    L = ["# Session K phase 1 analysis (generated by scripts/analyze_session_k.py)", "", "KL over positions 1-510.", ""]
    L += ["| pure tier | measured | additive prediction | prediction / measured |", "|---|---|---|---|"]
    L += [
        f"| {t} | {v['measured']:.6f} | {v['predicted']:.6f} | {v['predicted_over_measured']:.3f} |"
        for t, v in A["pure"].items()
    ]
    L += ["", "| tier | summed measured cost | summed step-3 estimate | measured / estimated | top 10% share |"]
    L += ["|---|---|---|---|---|"]
    L += [
        f"| {t} | {v['measured_sum']:.6f} | {v['estimated_sum']:.6f} | {v['measured_over_estimated_sum']:.3f} | "
        f"{v['top10pct_share']:.3f} |"
        for t, v in A["tiers"].items()
    ]
    for t, v in A["tiers"].items():
        L.append(
            f"- tier {t}: {DOWN2} measured {v['down2_measured']:.6f}, estimated {v['down2_estimated']:.6f}; "
            "largest measured / estimated: "
            + ", ".join(f"{n} {r:.2f} ({c:.6f})" for n, r, c in v["largest_ratio_measured_over_estimated"][:3])
        )
    L += ["", "| arm | measured | predicted with measured costs | measured / predicted |", "|---|---|---|---|"]
    L += [
        f"| {k} | {v['measured']:.6f} | {v['predicted']:.6f} | {v['measured_over_predicted']:.3f} |"
        for k, v in P["validation"].items()
    ]
    L += ["", "Checks: " + json.dumps(ch)]
    (d / "analysis_phase1.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if any(k.startswith("k/Q") for k in R):
        phase2(d, R, P)
    if any(k.startswith("kh/") for k in R):
        phase3(d, R, P, Path(a.gguf_dir) if a.gguf_dir else None)
    if any(k.startswith("ki/") for k in R):
        phase4(d, R)
    if any(k.startswith("kp/") for k in R):
        phase5(d, R)
    if (d / "k_q4_plan.json").exists() and (d / "k_r7_plan.json").exists() and "k/rtn7" in R:
        phase6(d, R, Path(a.q4_gguf_dir) if a.q4_gguf_dir else None)


# SK-7 ranges of arm / llama.cpp (PREDICTIONS.md § Session K phase 2)
SK7 = {
    "k/Q8_0/k-exact": (0.68, 0.80),
    "k/Q8_0/k-bf16": (0.76, 0.88),
    "k/Q6_K/k-exact": (0.70, 0.84),
    "k/Q6_K/k-bf16": (0.72, 0.85),
    "k/Q6_K/k-only": (0.72, 0.85),
    "k/Q5_K_M/k-exact": (0.83, 0.95),
}


def phase2(d: Path, R: dict, P: dict):
    A: dict = {"arms": {}}
    for k, v in P["arms"].items():
        if v["same_as"] or k not in R:
            continue
        s = k.split("/")[1]
        r, ref = R[k], R[sk.ref_key(s)]
        bs = {
            x: paired_bootstrap(r["domains"][x]["kl_seq_pos1"], ref["domains"][x]["kl_seq_pos1"], n=NBOOT, seed=0)
            for x in sk.PROBE
        }
        A["arms"][k] = {
            "counts": v["counts"],
            "bpw": v["bpw"],
            "pos1": sk.mean_probe(r),
            "pos0": sk.mean_probe(r, "mean_kl_pos0"),
            "all": sk.mean_probe(r, "mean_kl"),
            "llama_pos0": sk.mean_probe(ref, "mean_kl_pos0"),
            "llama_all": sk.mean_probe(ref, "mean_kl"),
            "predicted": v["predicted_pos1"],
            "measured_over_predicted": sk.mean_probe(r) / v["predicted_pos1"],
            "over_llama": sk.mean_probe(r) / sk.mean_probe(ref),
            "over_llama_ci": {x: [bs[x]["ratio"], *bs[x]["ratio_ci"]] for x in sk.PROBE},
        }
    K = A["arms"]
    A["checks"] = {
        "SK-6": {k: 0.95 <= v["measured_over_predicted"] <= 1.10 for k, v in K.items()},
        "SK-7": {k: SK7[k][0] <= v["over_llama"] <= SK7[k][1] for k, v in K.items()},
        "SK-8": {
            k: (any if k.startswith("k/Q5_K_M/") else all)(v["over_llama_ci"][x][2] < 1 for x in sk.PROBE)
            for k, v in K.items()
        },
    }
    (d / "analysis_phase2.json").write_text(json.dumps(A, indent=1) + "\n")
    L = ["# Session K phase 2 analysis (generated by scripts/analyze_session_k.py)", ""]
    L += ["KL over positions 1-510, mean of C1p and C2; llama.cpp = its file at the same size, same run.", ""]
    L += ["| arm | exact / Q8_0 / Q6_K / Q5_K / Q4_K | bpw | KL 1-510 | predicted | measured / predicted |"]
    L[-1] += " / llama.cpp | C1p [95% CI] | C2 [95% CI] |"
    L += ["|---|---|---|---|---|---|---|---|---|"]
    for k, v in A["arms"].items():
        c = " / ".join(str(v["counts"].get(t, 0)) for t in ("16", "80", "60", "50", "40"))
        ci = " | ".join(
            f"{v['over_llama_ci'][x][0]:.3f} [{v['over_llama_ci'][x][1]:.3f}, {v['over_llama_ci'][x][2]:.3f}]"
            for x in sk.PROBE
        )
        L.append(
            f"| {k} | {c} | {v['bpw']:.4f} | {v['pos1']:.6f} | {v['predicted']:.6f} | "
            f"{v['measured_over_predicted']:.3f} | {v['over_llama']:.3f} | {ci} |"
        )
    L += ["", "| arm | position 0 | llama.cpp position 0 | all positions | llama.cpp all positions | all / llama.cpp |"]
    L += ["|---|---|---|---|---|---|"]
    L += [
        f"| {k} | {v['pos0']:.4f} | {v['llama_pos0']:.4f} | {v['all']:.6f} | {v['llama_all']:.6f} | "
        f"{v['all'] / v['llama_all']:.3f} |"
        for k, v in K.items()
    ]
    L += ["", "Checks: " + json.dumps(A["checks"])]
    (d / "analysis_phase2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


HELDOUT = ("E1", "E2", "E3")
# SKH-1 ranges of arm / llama.cpp (PREDICTIONS.md § Session K held-out): (E1 and E2, E3)
SKH1 = {
    "k/Q8_0/k-exact": ((0.70, 0.85), (0.70, 0.95)),
    "k/Q8_0/k-bf16": ((0.78, 0.92), (0.78, 1.00)),
    "k/Q6_K/k-exact": ((0.72, 0.88), (0.72, 0.98)),
    "k/Q6_K/k-bf16": ((0.72, 0.88), (0.72, 0.98)),
    "k/Q6_K/k-only": ((0.72, 0.88), (0.72, 0.98)),
    "k/Q5_K_M/k-exact": ((0.85, 1.00), (0.85, 1.08)),
}


def phase3(d: Path, R: dict, P: dict, gguf: Path | None):
    A: dict = {"heldout": {}, "checks": {}}
    for k in SKH1:
        s = k.split("/")[1]
        a, ref = sk.merge_heldout(R, k), sk.merge_heldout(R, sk.ref_key(s))
        A["heldout"][k] = {}
        for x in HELDOUT:
            bs = paired_bootstrap(a[x]["kl_seq_pos1"], ref[x]["kl_seq_pos1"], n=NBOOT, seed=0)
            A["heldout"][k][x] = {
                "n_seq": a[x]["n_seq"],
                "pos1": a[x]["mean"],
                "llama_pos1": ref[x]["mean"],
                "ratio": bs["ratio"],
                "ratio_ci": bs["ratio_ci"],
            }
    A["base_pos1"] = {x: v["mean"] for x, v in sk.merge_heldout(R, sk.BASE).items()}
    H, ch = A["heldout"], A["checks"]
    ch["SKH-1"] = {
        k: {x: SKH1[k][x == "E3"][0] <= H[k][x]["ratio"] <= SKH1[k][x == "E3"][1] for x in HELDOUT} for k in H
    }
    ch["SKH-2"] = {k: all(H[k][x]["ratio_ci"][1] < 1 for x in ("E1", "E2")) for k in H if "/Q5_K_M/" not in k}
    log = (d / "run_heldout.log").read_text() if (d / "run_heldout.log").exists() else ""
    m = re.search(r"=== stage heldout done in (\d+) s", log)
    ch["SKH-3"] = {"minutes": int(m.group(1)) / 60 if m else None, "held": bool(m) and 50 <= int(m.group(1)) / 60 <= 90}
    L = ["# Session K phase 3 analysis (generated by scripts/analyze_session_k.py)", ""]
    L += ["Harness KL over positions 1-510 on the held-out sets; ratio = arm / llama.cpp's file at the same size.", ""]
    L += ["| arm | " + " | ".join(f"{x} ratio [95% CI]" for x in HELDOUT) + " |", "|---|---|---|---|"]
    for k, v in H.items():
        L.append(
            f"| {k} | "
            + " | ".join(f"{v[x]['ratio']:.3f} [{v[x]['ratio_ci'][0]:.3f}, {v[x]['ratio_ci'][1]:.3f}]" for x in HELDOUT)
            + " |"
        )
    L += ["", "| set | sequences | bg16 base | " + " | ".join(f"llama.cpp {s}" for s in step3.REFS) + " |"]
    L += ["|---|---|---|---|---|---|"]
    n_seq = {x: H["k/Q6_K/k-only"][x]["n_seq"] for x in HELDOUT}
    llama = {s: sk.merge_heldout(R, sk.ref_key(s)) for s in step3.REFS}
    L += [
        f"| {x} | {n_seq[x]} | {A['base_pos1'][x]:.6f} | "
        + " | ".join(f"{llama[s][x]['mean']:.6f}" for s in step3.REFS)
        + " |"
        for x in HELDOUT
    ]
    if gguf is not None:
        A["gguf"] = gguf_analysis(gguf, R)
        ch.update(A["gguf"].pop("checks"))
        G = A["gguf"]
        L += [
            "",
            "llama.cpp b11727, `llama-perplexity --kl-divergence` (positions 256-510 of each chunk), mean KLD / llama.cpp's",
        ]
        L[-1] += " file at the same size; harness ratio over positions 256-510 in brackets (probe sets only)."
        L += [
            "",
            "| arm | file bpw (linears) | " + " | ".join(G["texts"]) + " |",
            "|---|---|" + "---|" * len(G["texts"]),
        ]
        for k, v in G["arms"].items():
            cells = []
            for x in G["texts"]:
                c = f"{v['ratio'][x]:.3f}"
                if x in v.get("harness_half2", {}):
                    c += f" ({v['harness_half2'][x]:.3f})"
                cells.append(c)
            L.append(f"| {k} | {v['linear_bpw']:.4f} | " + " | ".join(cells) + " |")
    (d / "analysis_phase3.json").write_text(json.dumps(A, indent=1) + "\n")
    L += ["", "Checks: " + json.dumps(ch)]
    (d / "analysis_phase3.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def gguf_analysis(g: Path, R: dict) -> dict:
    h0 = json.loads((g / "h0_files.json").read_text())
    h1 = json.loads((g / "h1_ground_truth.json").read_text())
    h2 = json.loads((g / "h2_kld.json").read_text())
    texts = list(h2["texts"])
    out: dict = {"texts": texts, "text_tokens": h2["texts"], "arms": {}}
    for k in sk.GGUF_ARMS:
        s = k.split("/")[1]
        ref = h2["arms"][step3.REFS[s]]
        v = {
            "linear_bpw": h0[k]["linear_bpw_exact_bf16"],
            "planned_bpw": h0[k]["planned_bpw"],
            "types_as_planned": h0[k]["types_as_planned"],
            "h1_equal": h1[k]["equal"],
            "kld": {x: h2["arms"][k][x]["mean_kld"] for x in texts},
            "llama_kld": {x: ref[x]["mean_kld"] for x in texts},
            "ratio": {x: h2["arms"][k][x]["mean_kld"][0] / ref[x]["mean_kld"][0] for x in texts},
            "harness_half2": {
                x: R[k]["domains"][x]["mean_kl_half2"] / R[sk.ref_key(s)]["domains"][x]["mean_kl_half2"]
                for x in sk.PROBE
                if x in texts
            },
        }
        out["arms"][k] = v
    A = out["arms"]
    out["checks"] = {
        "SKG-1": {
            k: v["h1_equal"] == 196 and v["types_as_planned"] and abs(v["linear_bpw"] - v["planned_bpw"]) <= 1e-6
            for k, v in A.items()
        },
        "SKG-2": {
            k: {
                x: abs(v["ratio"][x] - v["harness_half2"][x]) <= (0.15 if "/Q8_0/" in k else 0.06)
                for x in v["harness_half2"]
            }
            for k, v in A.items()
        },
        "SKG-3": {
            k: {x: v["ratio"][x] < 1 for x in HELDOUT if x in v["ratio"] and (x != "E3" or "/Q5_K_M/" not in k)}
            for k, v in A.items()
        },
    }
    return out


# SKI-1 probe ranges of arm / llama.cpp by f (PREDICTIONS.md § Session K iso-error)
SKI1 = {"0.90": (0.86, 0.99), "0.95": (0.90, 1.05), "1.00": (0.95, 1.10)}


def phase4(d: Path, R: dict):
    P = json.loads((d / "k_iso_plan.json").read_text())
    A: dict = {"arms": {}, "checks": {}}
    for k, v in P["arms"].items():
        if v.get("infeasible") or k not in R:
            continue
        s, f = k.split("/")[1], k.split("/")[3]
        ref = R[sk.ref_key(s)]
        a, h = sk.merge_heldout(R, k), sk.merge_heldout(R, sk.ref_key(s))
        e = {}
        for x in HELDOUT:
            bs = paired_bootstrap(a[x]["kl_seq_pos1"], h[x]["kl_seq_pos1"], n=NBOOT, seed=0)
            e[x] = {"ratio": bs["ratio"], "ratio_ci": bs["ratio_ci"]}
        bsp = {
            x: paired_bootstrap(R[k]["domains"][x]["kl_seq_pos1"], ref["domains"][x]["kl_seq_pos1"], n=NBOOT, seed=0)
            for x in sk.PROBE
        }
        A["arms"][k] = {
            "f": f,
            "counts": v["counts"],
            "bpw": v["bpw"],
            "bpw_over_llama": v["bpw_over_llama"],
            "pos1": sk.mean_probe(R[k]),
            "predicted": v["predicted_pos1"],
            "measured_over_predicted": sk.mean_probe(R[k]) / v["predicted_pos1"],
            "probe_over_llama": sk.mean_probe(R[k]) / sk.mean_probe(ref),
            "probe_ci": {x: [bsp[x]["ratio"], *bsp[x]["ratio_ci"]] for x in sk.PROBE},
            "heldout": e,
        }
    K, ch = A["arms"], A["checks"]
    ch["SKI-1"] = {
        k: 0.95 <= v["measured_over_predicted"] <= 1.10 and SKI1[v["f"]][0] <= v["probe_over_llama"] <= SKI1[v["f"]][1]
        for k, v in K.items()
    }
    ch["SKI-2"] = {
        k: v["heldout"]["E2"]["ratio"] <= v["probe_over_llama"] + 0.02
        and 0 <= v["heldout"]["E1"]["ratio"] - v["probe_over_llama"] <= 0.07
        for k, v in K.items()
    }
    ch["SKI-3"] = {
        k: (0.90 <= v["heldout"]["E3"]["ratio"] <= 1.10) if "/Q8_0/" in k else v["heldout"]["E3"]["ratio"] > 1
        for k, v in K.items()
    }
    ok = {k: all(v["heldout"][x]["ratio_ci"][1] < 1 for x in ("E1", "E2")) for k, v in K.items()}
    ch["SKI-4"] = {
        "below_1_on_E1_E2": ok,
        "held": all(ok[k] == (v["f"] == "0.90") for k, v in K.items() if v["f"] != "0.95"),
    }
    log = (d / "run_iso.log").read_text() if (d / "run_iso.log").exists() else ""
    m = re.search(r"=== stage iso done in (\d+) s", log)
    ch["SKI-5"] = {"minutes": int(m.group(1)) / 60 if m else None, "held": bool(m) and 30 <= int(m.group(1)) / 60 <= 60}
    (d / "analysis_phase4.json").write_text(json.dumps(A, indent=1) + "\n")
    L = ["# Session K phase 4 analysis (generated by scripts/analyze_session_k.py)", ""]
    L += ["Harness KL over positions 1-510; ratio = arm / llama.cpp's file of the size the arm targets.", ""]
    L += [
        "| arm | Q8_0 / Q6_K / Q5_K / Q4_K (exact) | linear size / llama.cpp | measured / predicted | probe | E1 [95% CI] |"
    ]
    L[-1] += " E2 [95% CI] | E3 [95% CI] |"
    L += ["|---|---|---|---|---|---|---|---|"]
    for k, v in K.items():
        c = " / ".join(str(v["counts"].get(t, 0)) for t in ("80", "60", "50", "40")) + f" ({v['counts'].get('16', 0)})"
        hs = " | ".join(
            f"{v['heldout'][x]['ratio']:.3f} [{v['heldout'][x]['ratio_ci'][0]:.3f}, {v['heldout'][x]['ratio_ci'][1]:.3f}]"
            for x in HELDOUT
        )
        L.append(
            f"| {k} | {c} | {v['bpw_over_llama']:.4f} | {v['measured_over_predicted']:.3f} | "
            f"{v['probe_over_llama']:.3f} | {hs} |"
        )
    L += ["", "Checks: " + json.dumps(ch)]
    (d / "analysis_phase4.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def _ratios(R: dict, a: str, b: str, probe_b: dict) -> dict:
    """a / b over positions 1-510 with a paired bootstrap: probe sets (records a, probe_b) and held-out sets."""
    out = {}
    for x in sk.PROBE:
        bs = paired_bootstrap(R[a]["domains"][x]["kl_seq_pos1"], probe_b["domains"][x]["kl_seq_pos1"], n=NBOOT, seed=0)
        out[x] = [bs["ratio"], *bs["ratio_ci"]]
    out["probe"] = sk.mean_probe(R[a]) / sk.mean_probe(probe_b)
    ha, hb = sk.merge_heldout(R, a), sk.merge_heldout(R, b)
    for x in HELDOUT:
        bs = paired_bootstrap(ha[x]["kl_seq_pos1"], hb[x]["kl_seq_pos1"], n=NBOOT, seed=0)
        out[x] = [bs["ratio"], *bs["ratio_ci"]]
    return out


def phase5(d: Path, R: dict):
    P = json.loads((d / "k_ladder_plan.json").read_text())
    q8 = R[sk.pure_key(80)]
    A: dict = {"ladder": {}, "promote": {}, "checks": {}}
    for k, v in P["arms"].items():
        if k not in R:
            continue
        m = sk.mean_probe(R[k])
        e = {"bpw": v["bpw"], "pos1": m, "measured_over_predicted": m / v["predicted_pos1"]}
        if k.startswith("kl/"):
            # held-out: llama.cpp's Q8_0 file (the same tensors as all-Q8_0, phase 1)
            A["ladder"][k] = e | {"predicted_over_q8": v["predicted_pos1"] / sk.mean_probe(q8)}
            A["ladder"][k]["over_q8"] = _ratios(R, k, sk.ref_key("Q8_0"), q8)
        else:
            A["promote"][k] = e | {"matrix": v["matrix"], "own_cost": v["own_cost"]}
            A["promote"][k]["over_base"] = _ratios(R, k, P["from_arm"], R[P["from_arm"]])
    Ld, Pr, ch = A["ladder"], A["promote"], A["checks"]
    ch["SKL-1"] = {
        k: 0.95 <= v["measured_over_predicted"] <= (1.15 if k.endswith("random0") else 1.10) for k, v in Ld.items()
    }
    ch["SKL-1"]["random_over_k49"] = Ld["kl/q8to6/49/random0"]["pos1"] / Ld["kl/q8to6/49"]["pos1"]
    ch["SKL-1"]["random_held"] = ch["SKL-1"]["random_over_k49"] >= 1.4
    ch["SKL-2"] = {
        k: all(0.85 <= v["over_q8"][x][0] / v["over_q8"]["probe"] <= 1.20 for x in ("E1", "E2")) for k, v in Ld.items()
    }
    low = {k: v for k, v in Pr.items() if k.startswith("kp/low/")}
    ch["SKP-1"] = {
        k: -0.010 <= v["over_base"]["probe"] - 1 <= 0.005
        and all(-0.015 <= v["over_base"][x][0] - 1 <= 0.010 for x in HELDOUT)
        for k, v in low.items()
    }
    ch["SKP-2"] = {k: 0.005 <= 1 - v["over_base"]["probe"] <= 0.030 for k, v in Pr.items() if k.startswith("kp/high/")}
    log = (d / "run_ladder.log").read_text() if (d / "run_ladder.log").exists() else ""
    mt = re.search(r"=== stage ladder done in (\d+) s", log)
    ch["SKP-3"] = {
        "minutes": int(mt.group(1)) / 60 if mt else None,
        "held": bool(mt) and 35 <= int(mt.group(1)) / 60 <= 70,
    }
    (d / "analysis_phase5.json").write_text(json.dumps(A, indent=1) + "\n")

    def cells(r):
        return " | ".join(f"{r[x][0]:.4f} [{r[x][1]:.4f}, {r[x][2]:.4f}]" for x in (*sk.PROBE, *HELDOUT))

    cols = " | ".join(f"{x} [95% CI]" for x in (*sk.PROBE, *HELDOUT))
    L = ["# Session K phase 5 analysis (generated by scripts/analyze_session_k.py)", ""]
    L += [
        "Harness KL over positions 1-510. Ladder: arm / all-Q8_0 (held-out: llama.cpp's Q8_0 file, same tensors).",
        "",
    ]
    L += [
        f"| arm | bpw | predicted / Q8_0 | measured / predicted | probe | {cols} |",
        "|---|---|---|---|---|" + "---|" * 5,
    ]
    for k, v in Ld.items():
        L.append(
            f"| {k} | {v['bpw']:.4f} | {v['predicted_over_q8']:.3f} | {v['measured_over_predicted']:.3f} | "
            f"{v['over_q8']['probe']:.3f} | {cells(v['over_q8'])} |"
        )
    L += ["", f"Promotions: arm / {P['from_arm']} (the same arm with the matrix at its tier).", ""]
    L += [f"| arm | own cost | bpw | probe | {cols} |", "|---|---|---|---|" + "---|" * 5]
    for k, v in Pr.items():
        L.append(
            f"| {k} | {v['own_cost']:.2e} | {v['bpw']:.4f} | {v['over_base']['probe']:.4f} | {cells(v['over_base'])} |"
        )
    L += ["", "Checks: " + json.dumps(ch)]
    (d / "analysis_phase5.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def _minutes(log: Path, stages) -> float | None:
    t = log.read_text() if log.exists() else ""
    m = [re.search(rf"=== stage {x} done in (\d+) s", t) for x in stages]
    return sum(int(x.group(1)) for x in m) / 60 if all(m) else None


def phase6(d: Path, R: dict, gguf: Path | None):
    """Q4_K_M size (k_q4_plan.json) and the 7-bit tier (k_r7_plan.json): checks SKQ-1 to SKQ-6, SKR-1 to SKR-9."""
    Q = json.loads((d / "k_q4_plan.json").read_text())
    S7 = json.loads((d / "k_r7_plan.json").read_text())
    ref4 = sk.ref_key(sk.Q4)
    A: dict = {"q4": {}, "r7": {}, "uniform": {}, "checks": {}}
    ch = A["checks"]
    A["q4_ref_pos1"] = sk.mean_probe(R[ref4])
    ch["SKQ-1"] = 0.035 <= A["q4_ref_pos1"] <= 0.060
    for k, v in Q["arms"].items():
        if v["same_as"] or k not in R:
            continue
        m = sk.mean_probe(R[k])
        A["q4"][k] = {
            "counts": v["counts"],
            "bpw": v["bpw"],
            "pos1": m,
            "measured_over_predicted": m / v["predicted_pos1"],
            "over_llama": _ratios(R, k, ref4, R[ref4]),
        }
    q = A["q4"]
    ch["SKQ-2"] = {k: 0.95 <= v["measured_over_predicted"] <= 1.10 for k, v in q.items()}
    ch["SKQ-3"] = {
        k: 0.70 <= v["over_llama"]["probe"] <= 0.86 and all(v["over_llama"][x][2] < 1 for x in sk.PROBE)
        for k, v in q.items()
    }
    rng = {"E1": (0.74, 0.88), "E2": (0.68, 0.84), "E3": (0.78, 1.00)}
    ch["SKQ-4"] = {k: {x: rng[x][0] <= v["over_llama"][x][0] <= rng[x][1] for x in HELDOUT} for k, v in q.items()}
    if gguf is not None and (gguf / "h2_kld.json").exists():
        h0 = json.loads((gguf / "h0_files.json").read_text())
        h1 = json.loads((gguf / "h1_ground_truth.json").read_text())
        h2 = json.loads((gguf / "h2_kld.json").read_text())
        stock = json.loads((d / "q4_prep" / "llamacpp.json").read_text())["arms"][sk.REF_DIRS[sk.Q4]]["bpw"]["bytes"]
        G = {}
        for k in h0:
            ref = h2["arms"][sk.REFS[sk.Q4]]
            texts = [x for x in h2["arms"][k] if x in ref]
            G[k] = {
                "file_bytes": h0[k]["file_bytes"],
                "stock_bytes": stock,
                "linear_bpw": h0[k]["linear_bpw_exact_bf16"],
                "types_as_planned": h0[k]["types_as_planned"],
                "h1_equal": h1[k]["equal"],
                "ratio": {x: h2["arms"][k][x]["mean_kld"][0] / ref[x]["mean_kld"][0] for x in texts},
                "kld": {x: h2["arms"][k][x]["mean_kld"] for x in texts},
                "llama_kld": {x: ref[x]["mean_kld"] for x in texts},
            }
        A["gguf"] = G
        ch["SKQ-5"] = {
            k: v["h1_equal"] == 196
            and v["types_as_planned"]
            and v["file_bytes"] <= v["stock_bytes"]
            and all((0.75 <= r <= 1.05) if x == "E3" else (0.68 <= r <= 0.90) for x, r in v["ratio"].items())
            for k, v in G.items()
        }
    for b in (6, sk.R7, 8):
        A["uniform"][f"rtn{b}"] = sk.mean_probe(R[f"k/rtn{b}"])
    u, q8, q6 = A["uniform"], sk.mean_probe(R[sk.ref_key("Q8_0")]), sk.mean_probe(R[sk.ref_key("Q6_K")])
    base = sk.mean_probe(R[sk.BASE])
    lin = list(json.loads(Path("results/devbox/idx8_sizes/qwen3-0.6b-base.json").read_text())["matrices"])
    add7 = base + float(sk.costs(R, lin, sk.R7).sum())
    A["r7_ratios"] = {
        "rtn8_over_q8": u["rtn8"] / q8,
        "rtn6_over_q6": u["rtn6"] / q6,
        "rtn7_over_q8": u["rtn7"] / q8,
        "q6_over_rtn7": q6 / u["rtn7"],
        "additive7_over_rtn7": add7 / u["rtn7"],
    }
    r = A["r7_ratios"]
    ch["SKR-1"] = {"rtn8": 0.8 <= r["rtn8_over_q8"] <= 1.6, "rtn6": 1.3 <= r["rtn6_over_q6"] <= 2.5}
    ch["SKR-2"] = {"rtn7_over_q8": 2 <= r["rtn7_over_q8"] <= 4, "q6_over_rtn7": 1.5 <= r["q6_over_rtn7"] <= 3.5}
    ch["SKR-3"] = 0.90 <= r["additive7_over_rtn7"] <= 1.10
    mt = _minutes(d / "run_q4ref_r7.log", ("q4-ref", "r7-measure"))
    ch["SKR-4"] = {"minutes": mt, "held": mt is not None and 60 <= mt <= 100}
    for k, v in S7["arms"].items():
        if v["same_as"] or k not in R:
            continue
        m = sk.mean_probe(R[k])
        A["r7"][k] = {
            "counts": v["counts"],
            "bpw": v["bpw"],
            "pos1": m,
            "measured_over_predicted": m / v["predicted_pos1"],
        }
    s7 = A["r7"]
    ch["SKR-5"] = {k: 0.95 <= v["measured_over_predicted"] <= 1.05 for k, v in s7.items()}
    pairs = {
        "SKR-6": ("k7/Q6_K/k-only+7", "k/Q6_K/k-only"),
        "SKR-7": ("k7/Q8_0/k-bf16+7", "k/Q8_0/k-bf16"),
        "SKR-8": ("k7i/Q8_0/k-only+7/1.00", sk.ref_key("Q8_0")),
    }
    A["r7_pairs"] = {c: {"arms": [a, b], "ratio": _ratios(R, a, b, R[b])} for c, (a, b) in pairs.items() if a in R}
    rp = A["r7_pairs"]
    if "SKR-6" in rp:
        x6 = rp["SKR-6"]["ratio"]
        ch["SKR-6"] = 0.95 <= x6["probe"] <= 1.01 and all(0.93 <= x6[x][0] <= 1.03 for x in HELDOUT)
    if "SKR-7" in rp:
        ch["SKR-7"] = 0.97 <= rp["SKR-7"]["ratio"]["probe"] <= 1.02
    if "SKR-8" in rp:
        x8 = rp["SKR-8"]["ratio"]
        ch["SKR-8"] = 0.97 <= x8["probe"] <= 1.06 and all(0.95 <= x8[x][0] <= 1.10 for x in HELDOUT)
    k9 = "k7/Q8_0/k-only+7"
    if k9 in R:
        a9, b9 = sk.merge_heldout(R, k9), sk.merge_heldout(R, sk.ref_key("Q8_0"))
        rel = [
            abs(R[k9]["domains"][x]["mean_kl_pos1"] / R[sk.ref_key("Q8_0")]["domains"][x]["mean_kl_pos1"] - 1)
            for x in sk.PROBE
        ]
        rel += [abs(a9[x]["mean"] / b9[x]["mean"] - 1) for x in HELDOUT]
        A["skr9_max_rel_diff"] = max(rel)
        ch["SKR-9"] = max(rel) < 5e-6
    mt = _minutes(d / "run_q4_r7_eval.log", ("q4-eval", "r7-eval"))
    ch["SKQ-6"] = {"minutes": mt, "held": mt is not None and 25 <= mt <= 50}
    (d / "analysis_phase6.json").write_text(json.dumps(A, indent=1) + "\n")

    def cells(x):
        return " | ".join(f"{x[y][0]:.3f} [{x[y][1]:.3f}, {x[y][2]:.3f}]" for y in (*sk.PROBE, *HELDOUT))

    cols = " | ".join(f"{x} [95% CI]" for x in (*sk.PROBE, *HELDOUT))
    L = ["# Session K phase 6 analysis (generated by scripts/analyze_session_k.py)", ""]
    L += [f"Harness KL over positions 1-510. Q4_K_M-imat probe {A['q4_ref_pos1']:.6f}.", ""]
    L += [
        f"| Q4_K_M-size arm | bpw | measured / predicted | / Q4_K_M-imat, probe | {cols} |",
        "|---|---|---|---|" + "---|" * 5,
    ]
    for k, v in q.items():
        L.append(
            f"| {k} | {v['bpw']:.4f} | {v['measured_over_predicted']:.3f} | {v['over_llama']['probe']:.3f} | "
            f"{cells(v['over_llama'])} |"
        )
    if "gguf" in A:
        L += [
            "",
            "| GGUF arm | file bytes / stock | linear bpw | h1 equal | "
            + " | ".join(next(iter(A["gguf"].values()))["ratio"])
            + " |",
        ]
        L += ["|---|---|---|---|" + "---|" * len(next(iter(A["gguf"].values()))["ratio"])]
        for k, v in A["gguf"].items():
            L.append(
                f"| {k} | {v['file_bytes'] / v['stock_bytes']:.4f} | {v['linear_bpw']:.4f} | {v['h1_equal']} | "
                + " | ".join(f"{x:.3f}" for x in v["ratio"].values())
                + " |"
            )
    L += ["", "| uniform / reference | ratio |", "|---|---|"] + [f"| {k} | {x:.4f} |" for k, x in r.items()]
    L += ["", "| 7-bit arm | bpw | measured / predicted |", "|---|---|---|"]
    L += [f"| {k} | {v['bpw']:.4f} | {v['measured_over_predicted']:.3f} |" for k, v in s7.items()]
    L += ["", f"| check | arm / other | probe | {cols} |", "|---|---|---|" + "---|" * 5]
    for c, v in rp.items():
        L.append(f"| {c} | {v['arms'][0]} / {v['arms'][1]} | {v['ratio']['probe']:.4f} | {cells(v['ratio'])} |")
    L += ["", "Checks: " + json.dumps(ch)]
    (d / "analysis_phase6.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
