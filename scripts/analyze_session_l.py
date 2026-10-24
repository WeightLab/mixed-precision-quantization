"""Analysis of session L (research/SESSION_L_PLAN.md), harness KL over positions 1-510.

phase 1  run 1: embedding costs, the down_proj variants, llama.cpp's files with their own embedding, the recipes;
         checks SL-1 to SL-9 of PREDICTIONS.md. Writes ``analysis_phase1.{json,md}``.
phase 2  run 2 in the harness: the default-embedding files and the allocated arms against the reference file at the
         same size; checks SL2-1 to SL2-4 and SL2-8. ``analysis_phase2.{json,md}``.
phase 3  run 2 in llama.cpp (``--gguf-dir``, scripts/session_h.py on l_gguf_plan.json; the q8_0-embedding stock files
         from session K's GGUF directories): checks SL2-5 to SL2-7. ``analysis_phase3.{json,md}``.

  python scripts/analyze_session_l.py --dir results/desktop/session_l --k-dir results/desktop/session_k \
      [--phases 1 2 3] [--gguf-dir results/desktop/session_l_gguf]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_session_k as ak
import session_k as k
import session_l as sl


def run_minutes(conditions: Path, log: Path) -> dict:
    """prep: from the first to the second date in the run's conditions file; measure: the stage's 'done in'."""
    dates = []
    for line in conditions.read_text().splitlines():
        try:
            dates.append(datetime.strptime(line.strip(), "%a %b %d %H:%M:%S UTC %Y"))
        except ValueError:
            continue
    prep = (dates[1] - dates[0]).total_seconds() / 60 if len(dates) >= 2 else None
    return {"prep": prep, "measure": ak._minutes(log, ["measure"])}


def phase1(d: Path, kd: Path) -> dict:
    L, K = k.load_records(d), k.load_records(kd)
    prep = json.loads((d / "prep.json").read_text())
    mp = k.mean_probe
    A: dict = {"checks": {}}
    ch = A["checks"]
    z = mp(L[sl.ALL_BF16])
    A["all_bf16_pos1"] = z
    ch["SL-1"] = z < 1e-6
    ce = sl.emb_costs(L)
    A["emb_costs"] = {str(t): c for t, c in ce.items()}
    rtn8 = mp(K[k.BASE]) - z
    A["rtn8_emb_cost"] = rtn8
    A["emb80_over_rtn8"] = ce[80] / rtn8
    ch["SL-2"] = 0.6 <= A["emb80_over_rtn8"] <= 1.6
    r = {"60/80": ce[60] / ce[80], "50/60": ce[50] / ce[60], "40/50": ce[40] / ce[50]}
    A["emb_ratios"] = r
    ch["SL-3"] = {
        "60/80": 3.2 <= r["60/80"] <= 12.8,
        "50/60": 1.5 <= r["50/60"] <= 5.8,
        "40/50": 2.0 <= r["40/50"] <= 7.8,
    }
    A["refs"] = {}
    tol = {"Q8_0": 0.15, "Q6_K-imat": 0.03, "Q4_K_M-imat": 0.03}
    kref = {"Q8_0": "Q8_0", "Q6_K-imat": "Q6_K", "Q4_K_M-imat": k.Q4}
    ch["SL-4"] = {}
    for f in sl.STOCK:
        own, kr = mp(L[sl.ref_key(f)]), mp(K[k.ref_key(kref[f])])
        A["refs"][f] = {"own_embedding": own, "session_k_rtn8": kr, "ratio": own / kr}
        ch["SL-4"][f] = abs(own / kr - 1) <= tol[f]
    m = sl.DOWN2
    kc = {t: mp(K[k.single_key(m, t)]) - mp(K[k.BASE]) for t in k.TIERS}
    A["down2_session_k"] = {str(t): c for t, c in kc.items()}
    dc = {n: mp(L[f"l/down2/{n}"]) - mp(K[k.BASE]) for n in [*sl.DOWN2_PLAIN, *(v[0] for v in sl.DOWN2_VARIANTS)]}
    A["down2"] = dc
    ch["SL-5"] = dc["q6pure"] > kc[50]
    ch["SL-6"] = {
        "mag_0.001_below_q5i": dc["q6i_mag_0.001"] < kc[50],
        "mag_0.01_below_2x_q8": dc["q6i_mag_0.01"] < 2 * kc[80],
        "err_le_mag": dc["q6i_err_0.001"] <= dc["q6i_mag_0.001"],
    }
    ch["SL-7"] = prep["down2"]["q6i"]["share_of_sq_error_top_1e-3"] > prep["down2"]["q5i"]["share_of_sq_error_top_1e-3"]
    A["weight_space"] = {x: prep["down2"][x] for x in ("q6i", "q5i", "q8", "weight")}
    rng = {
        ("Q6_K-imat", 80): (0.85, 0.93),
        ("Q6_K-imat", 50): (0.93, 0.99),
        ("Q4_K_M-imat", 80): (0.97, 1.00),
        ("Q4_K_M-imat", 50): (0.98, 1.01),
    }
    A["recipes"] = {}
    ch["SL-8"] = {}
    for (f, t), (lo, hi) in rng.items():
        key, ref = sl.recipe_key(f, t), sl.ref_key(f)
        rr = ak._ratios(L, key, ref, L[ref])
        A["recipes"][key] = rr
        ch["SL-8"][key] = lo <= rr["probe"] <= hi
    held = A["recipes"][sl.recipe_key("Q6_K-imat", 80)]
    ch["SL-8"]["heldout_Q6_K-imat_down2-80"] = all(0.80 <= held[x][0] <= 0.97 for x in ak.HELDOUT)
    A["minutes"] = run_minutes(d / "conditions_run1.txt", d / "run_measure.log")
    mn = A["minutes"]
    ch["SL-9"] = {
        "prep": mn["prep"] is not None and mn["prep"] <= 20,
        "measure": mn["measure"] is not None and mn["measure"] <= 75,
    }
    return A


def write_phase1(d: Path, A: dict):
    (d / "analysis_phase1.json").write_text(json.dumps(A, indent=1) + "\n")
    f = lambda x: f"{x:.3g}"
    L = ["# Session L run 1 (positions 1-510)", ""]
    L += [
        f"Everything BF16: {A['all_bf16_pos1']:.3g}. RTN 8 embedding cost (session K base): {f(A['rtn8_emb_cost'])}.",
        "",
    ]
    L += ["| embedding tier | cost |", "|---|---|"] + [f"| {t} | {f(c)} |" for t, c in A["emb_costs"].items()]
    L += ["", f"Ratios: {json.dumps({x: round(v, 3) for x, v in A['emb_ratios'].items()})}", ""]
    L += ["| llama.cpp file | own Q8_0 embedding | session K (RTN 8 embedding) | ratio |", "|---|---|---|---|"]
    L += [
        f"| {x} | {f(v['own_embedding'])} | {f(v['session_k_rtn8'])} | {v['ratio']:.4f} |" for x, v in A["refs"].items()
    ]
    L += ["", "layers.2.mlp.down_proj, bg16 single-matrix cost:", "", "| variant | cost |", "|---|---|"]
    L += [f"| session K tier {t} | {f(c)} |" for t, c in A["down2_session_k"].items()]
    L += [f"| {x} | {f(c)} |" for x, c in A["down2"].items()]
    L += ["", "| recipe / stock file | probe | C1p [95% CI] | C2 | E1 | E2 | E3 |", "|---|---|---|---|---|---|---|"]
    for key, r in A["recipes"].items():
        cells = " | ".join(f"{r[x][0]:.3f} [{r[x][1]:.3f}, {r[x][2]:.3f}]" for x in (*k.PROBE, *ak.HELDOUT))
        L.append(f"| {key} | {r['probe']:.3f} | {cells} |")
    L += ["", f"Minutes: {json.dumps(A['minutes'])}", "", "Checks: " + json.dumps(A["checks"])]
    (d / "analysis_phase1.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# size of an allocated arm -> the reference file at that size (harness key suffix; llama.cpp h2 key)
REF_OF = {
    "Q8_0": "Q8_0",
    "T1": "Q8_0",
    "Q6_K": "Q6_K-imat",
    "Q4_K_M": "Q4_K_M-imat",
    "Q6_K-def": "Q6_K-imat-defemb",
    "Q4_K_M-def": "Q4_K_M-imat-defemb",
}
SL2_3 = {
    "l/Q8_0/k-bf16/emb": (0.75, 0.85),
    "l/Q6_K/k-only/emb": (0.58, 0.72),
    "l/Q4_K_M/k-only/emb": (0.28, 0.40),
    "l/Q6_K-def/k-only/emb": (0.74, 0.88),
    "l/Q4_K_M-def/k-only/emb": (0.50, 0.66),
    "l/T1/k-bf16/emb": (0.55, 0.70),
}
UTC = "%a %b %d %H:%M:%S UTC %Y"


def chain_minutes(d: Path) -> dict:
    """prep-stock: run 2 start (conditions_run2.txt) to 'prep-stock done' (run2_chain.log); eval: its 'done in'."""
    start = None
    for line in (d / "conditions_run2.txt").read_text().splitlines():
        try:
            start = datetime.strptime(line.strip(), UTC)
            break
        except ValueError:
            continue
    prep = None
    log = d / "run2_chain.log"
    for line in log.read_text().splitlines() if log.exists() else []:
        if line.startswith("prep-stock done ") and start:
            prep = (datetime.strptime(line.removeprefix("prep-stock done ").strip(), UTC) - start).total_seconds() / 60
    return {"prep_stock": prep, "eval": ak._minutes(d / "run_eval.log", ["eval"])}


def phase2(d: Path) -> dict:
    L = k.load_records(d)
    P = json.loads((d / "l_plan.json").read_text())
    st = json.loads((d / "prep_stock.json").read_text())
    mp = k.mean_probe
    A: dict = {"checks": {}, "stock": {}, "arms": {}}
    ch = A["checks"]
    rng = {"Q6_K-imat-defemb": (1.15, 1.35), "Q4_K_M-imat-defemb": (1.01, 1.06)}
    ch["SL2-1"] = {}
    for f, v in st.items():
        r = mp(L[sl.ref_key(f)]) / mp(L[sl.ref_key(f.replace("-defemb", ""))])
        A["stock"][f] = {x: v[x] for x in v if x != "tiers"} | {"probe_over_q8_0_embedding": r}
        ok = v["linears_as_q8_0_embedding_file"] and v["embedding_type"] == "Q6_K"
        ch["SL2-1"][f] = ok and rng[f][0] <= r <= rng[f][1]
    ch["SL2-2"], ch["SL2-3"], ch["SL2-4"] = {}, {}, {}
    for key, v in P["arms"].items():
        if v["same_as"] or key not in L:
            continue
        ref = sl.ref_key(REF_OF[key.split("/")[1]])
        m = mp(L[key])
        rr = ak._ratios(L, key, ref, L[ref])
        A["arms"][key] = {
            "embedding_tier": v["embedding_tier"],
            "bpw": v["bpw"],
            "pos1": m,
            "measured_over_predicted": m / v["predicted_pos1"],
            "ref": ref,
            "ratios": rr,
        }
        ch["SL2-2"][key] = 0.90 <= m / v["predicted_pos1"] <= 1.15
        if key in SL2_3:
            lo, hi = SL2_3[key]
            ch["SL2-3"][key] = lo <= rr["probe"] <= hi
            ch["SL2-4"][key] = (
                abs(rr["E1"][0] - rr["probe"]) <= 0.10
                and abs(rr["E2"][0] - rr["probe"]) <= 0.10
                and rr["E3"][0] <= rr["probe"] + 0.15
            )
    A["minutes"] = mn = chain_minutes(d)
    ch["SL2-8"] = {
        "prep_stock": mn["prep_stock"] is not None and mn["prep_stock"] <= 15,
        "eval": mn["eval"] is not None and mn["eval"] <= 90,
    }
    return A


def write_phase2(d: Path, A: dict):
    (d / "analysis_phase2.json").write_text(json.dumps(A, indent=1) + "\n")
    L = ["# Session L run 2, harness (positions 1-510)", ""]
    L += ["| default-embedding file | bytes | embedding | probe / q8_0-embedding file |", "|---|---|---|---|"]
    for f, v in A["stock"].items():
        L.append(f"| {f} | {v['file_bytes']} | {v['embedding_type']} | {v['probe_over_q8_0_embedding']:.3f} |")
    L += ["", "| arm | embedding | linear bpw | measured / predicted | reference | probe | C1p | C2 | E1 | E2 | E3 |"]
    L += ["|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, v in A["arms"].items():
        r = v["ratios"]
        cells = " | ".join(f"{r[x][0]:.3f} [{r[x][1]:.3f}, {r[x][2]:.3f}]" for x in (*k.PROBE, *ak.HELDOUT))
        L.append(
            f"| {key} | {v['embedding_tier']} | {v['bpw']:.4f} | {v['measured_over_predicted']:.3f} | "
            f"{v['ref'].removeprefix('l/ref/')} | {r['probe']:.3f} | {cells} |"
        )
    L += ["", f"Minutes: {json.dumps(A['minutes'])}", "", "Checks: " + json.dumps(A["checks"])]
    (d / "analysis_phase2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


SETS = ("C1p", "C2", "E1", "E2", "E3")


def ratios_over(arms: dict, a: str, b: str) -> dict:
    """llama.cpp mean KLD a / b on each set both have."""
    return {
        s: arms[a][s]["mean_kld"][0] / arms[b][s]["mean_kld"][0]
        for s in SETS
        if s in arms.get(a, {}) and s in arms.get(b, {})
    }


def phase3(d: Path, g: Path, k_gguf: list[Path]) -> dict:
    """llama.cpp KLD ratios, our file / the reference at the same size, per set."""
    arms = {}
    for x in k_gguf:
        arms |= json.loads((x / "h2_kld.json").read_text())["arms"]
    arms |= json.loads((g / "h2_kld.json").read_text())["arms"]
    h1 = json.loads((g / "h1_ground_truth.json").read_text())
    h0 = json.loads((g / "h0_files.json").read_text())
    G = json.loads((d / "l_gguf_plan.json").read_text())
    A: dict = {"checks": {}, "ratios": {}, "files": h0, "h1": h1}
    ch = A["checks"]
    ch["SL2-5"] = all(not v["differ"] and v.get("embedding_equal", True) for v in h1.values()) and set(h1) == set(
        G["arms"]
    )
    ch["SL2-6"] = {}
    for key in G["arms"]:
        ref = "llama/" + (key.split("/")[2] if key.startswith("l/recipe/") else REF_OF[key.split("/")[1]])
        r = ratios_over(arms, key, ref)
        A["ratios"][key] = {"ref": ref, **r}
        if key.startswith("l/recipe/") and key.endswith("down2-80"):
            ch["SL2-6"][key] = len(r) == 5 and all(0.80 <= x <= 0.95 for x in r.values())
        elif key.endswith("/emb"):
            ch["SL2-6"][key] = len(r) == 5 and all(x < 1.0 for x in r.values())
    t = {
        "T1": ratios_over(arms, "l/T1/k-bf16/emb", "llama/Q8_0"),
        "T2": ratios_over(arms, "l/Q6_K-def/k-only/emb", "llama/Q8_0"),
        "T3_q8_0_embedding_size": ratios_over(arms, "l/Q4_K_M/k-only/emb", "llama/Q6_K-imat-defemb"),
        "T3_default_size": ratios_over(arms, "l/Q4_K_M-def/k-only/emb", "llama/Q6_K-imat-defemb"),
    }
    A["targets"] = t
    bounds = {"T1": (0, 0.75), "T2": (2.5, 1e9), "T3_q8_0_embedding_size": (1.5, 2.8), "T3_default_size": (3.0, 5.0)}
    ch["SL2-7"] = {x: len(t[x]) == 5 and all(lo <= v <= hi for v in t[x].values()) for x, (lo, hi) in bounds.items()}
    return A


def write_phase3(d: Path, A: dict):
    (d / "analysis_phase3.json").write_text(json.dumps(A, indent=1) + "\n")
    L = ["# Session L run 2, llama.cpp (llama-perplexity KLD, positions 256-510)", ""]
    L += ["| file | bytes | linear bpw | h1 linears equal | embedding equal |", "|---|---|---|---|---|"]
    for key, v in A["files"].items():
        h = A["h1"].get(key, {})
        L.append(
            f"| {key} | {v['file_bytes']} | {v['linear_bpw_exact_bf16']:.4f} | {h.get('equal')} / {h.get('linears')} "
            f"| {h.get('embedding_equal')} |"
        )
    head = "| " + " | ".join(SETS) + " |"
    L += ["", "| file / reference " + head, "|---|" + "---|" * len(SETS)]
    for key, r in A["ratios"].items():
        L.append(f"| {key} / {r['ref']} | " + " | ".join(f"{r[s]:.3f}" if s in r else "" for s in SETS) + " |")
    L += ["", "Targets (research/TARGETS.md):", "", "| target " + head, "|---|" + "---|" * len(SETS)]
    for x, r in A["targets"].items():
        L.append(f"| {x} | " + " | ".join(f"{r[s]:.3f}" if s in r else "" for s in SETS) + " |")
    L += ["", "Checks: " + json.dumps(A["checks"])]
    (d / "analysis_phase3.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--k-dir", type=Path, default=Path("results/desktop/session_k"))
    ap.add_argument("--gguf-dir", type=Path, default=Path("results/desktop/session_l_gguf"))
    ap.add_argument(
        "--k-gguf-dirs",
        type=Path,
        nargs="+",
        default=[Path("results/desktop/session_k_gguf"), Path("results/desktop/session_k_gguf_q4")],
    )
    ap.add_argument("--phases", nargs="+", type=int, default=[1])
    a = ap.parse_args()
    if 1 in a.phases:
        write_phase1(a.dir, phase1(a.dir, a.k_dir))
    if 2 in a.phases:
        write_phase2(a.dir, phase2(a.dir))
    if 3 in a.phases:
        write_phase3(a.dir, phase3(a.dir, a.gguf_dir, a.k_gguf_dirs))


if __name__ == "__main__":
    main()
