"""Analysis of session L (research/SESSION_L_PLAN.md), harness KL over positions 1-510.

phase 1  run 1: embedding costs, the down_proj variants, llama.cpp's files with their own embedding, the recipes;
         checks SL-1 to SL-9 of PREDICTIONS.md. Writes ``analysis_phase1.{json,md}``.

  python scripts/analyze_session_l.py --dir results/desktop/session_l --k-dir results/desktop/session_k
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--k-dir", type=Path, default=Path("results/desktop/session_k"))
    a = ap.parse_args()
    write_phase1(a.dir, phase1(a.dir, a.k_dir))


if __name__ == "__main__":
    main()
