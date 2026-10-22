"""Analysis of session C (research/SESSION_C_PROTOCOL.md): ratios to uniform RTN at the same budget with a paired
bootstrap over the 16 probe sequences of each domain, additive-model checks, and the check of predictions C1-C10.

    python scripts/analyze_session_c.py --dir results/desktop/session_c --prev results/rtx3090/session_b
Writes analysis.json and analysis.md in --dir.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mpq.eval import paired_bootstrap

PROBE = ("C1p", "C2")
NBOOT = 10000
REF = {"B5": "b1/uniform5@probe", "B6": "c0/uniform6@probe", "B7": "c1/uniform7@probe"}


def load(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["key"]] = r
    return out


def mkl(r) -> float:
    return float(np.mean([r["domains"][d]["mean_kl"] for d in PROBE]))


def ratio(ra, rb) -> dict:
    out = {}
    for d in PROBE:
        bs = paired_bootstrap(ra["domains"][d]["kl_seq"], rb["domains"][d]["kl_seq"], n=NBOOT, seed=0)
        out[d] = {"kl": bs["mean_a"], "kl_ref": bs["mean_b"], "ratio": bs["ratio"], "ratio_ci": bs["ratio_ci"]}
    return out


def inside(x, lo, hi) -> bool:
    return bool(lo <= x <= hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--prev", required=True, help="session B dir (uniform 5 and 6 GPU records)")
    a = ap.parse_args()
    d = Path(a.dir)
    E = {**load(Path(a.prev) / "evals.jsonl"), **load(d / "evals.jsonl")}
    plan = json.loads((d / "c_plan.json").read_text())
    A: dict = {"kl": {}, "ratios": {}, "additive": {}, "checks": {}}
    keys = [k for k in E if k.startswith(("c0/", "c1/", "c2/", "c3/"))]
    for k in keys:
        A["kl"][k] = {dd: E[k]["domains"][dd]["mean_kl"] for dd in PROBE} | {"mean": mkl(E[k])}
        if "bpw" in E[k]:
            A["kl"][k]["bpw"] = E[k]["bpw"]
    for k in keys:
        if k.startswith(("c2/", "c3/")):
            b = k.split("/")[1]
            A["ratios"][k] = {"ref": REF[b], **ratio(E[k], E[REF[b]])}
            if E[k].get("predicted_probe_kl"):
                A["additive"][k] = {
                    "predicted": E[k]["predicted_probe_kl"],
                    "measured_over_predicted": mkl(E[k]) / E[k]["predicted_probe_kl"],
                }
    for b in (5, 6):
        k = "c0/uniform6@probe" if b == 6 else "b1/uniform5@probe"
        A["additive"][k] = {
            "predicted": plan[f"uniform{b}_predicted"],
            "measured_over_predicted": mkl(E[k]) / plan[f"uniform{b}_predicted"],
        }
    # pairwise comparisons named in the predictions
    pairs = {
        "B5_idx8_over_B5_raw654": ("c2/B5/t16-6-5-4/idx8", "c2/B5/t6-5-4/raw"),
        "B6_idx8_over_B6_raw": ("c2/B6/t16-6-5/idx8", "c2/B6/t16-6-5/raw"),
        "B6_random_over_B6_idx8": ("c3/B6/t16-6-5/idx8/random0", "c2/B6/t16-6-5/idx8"),
    }
    A["pairs"] = {n: ratio(E[x], E[y]) for n, (x, y) in pairs.items() if x in E and y in E}
    c0 = json.loads((d / "c0_cross_device.json").read_text()) if (d / "c0_cross_device.json").exists() else None
    A["c0"] = c0
    R, P, K = A["ratios"], A["pairs"], A["kl"]

    def r(k, dd):
        return R[k][dd]["ratio"]

    ch = A["checks"]
    if c0:
        ch["C1"] = all(abs(c0[dd]["relative_difference"]) < 1e-4 for dd in PROBE)
    if "c1/uniform7@probe" in K:
        ch["C2_u7"] = inside(K["c1/uniform7@probe"]["mean"], 0.0042, 0.0065)
    if "c1/uniform8@probe" in K:
        ch["C2_u8"] = inside(K["c1/uniform8@probe"]["mean"], 0.0011, 0.0020)
    k = "c2/B5/t6-5-4/raw"
    if k in K:
        ch["C3"] = inside(K[k]["mean"], 0.047, 0.056) and all(
            r(k, dd) <= 0.80 and R[k][dd]["ratio_ci"][1] < 0.85 for dd in PROBE
        )
    if "B5_idx8_over_B5_raw654" in P:
        x = mkl(E["c2/B5/t16-6-5-4/idx8"]) / mkl(E["c2/B5/t6-5-4/raw"])
        ch["C4"] = inside(x, 0.90, 1.00)
        A["C4_mean_ratio"] = x
    k = "c2/B6/t16-6-5/idx8"
    if k in K:
        ch["C5"] = inside(K[k]["mean"], 0.0115, 0.0140) and all(inside(r(k, dd), 0.55, 0.70) for dd in PROBE)
    if "B6_idx8_over_B6_raw" in P:
        x = mkl(E["c2/B6/t16-6-5/idx8"]) / mkl(E["c2/B6/t16-6-5/raw"])
        ch["C6"] = inside(K["c2/B6/t16-6-5/raw"]["mean"], 0.0140, 0.0167) and inside(x, 0.80, 0.90)
        A["C6_mean_ratio"] = x
    k = "c2/B7/t16-6-5/idx8"
    if k in K and k in R:
        ch["C7"] = inside(K[k]["mean"], 0.0055, 0.0067) and all(r(k, dd) > 1 for dd in PROBE)
    if "B6_random_over_B6_idx8" in P:
        x = mkl(E["c3/B6/t16-6-5/idx8/random0"]) / mkl(E["c2/B6/t16-6-5/idx8"])
        ch["C8"] = x >= 1.8 and mkl(E["c3/B6/t16-6-5/idx8/random0"]) > mkl(E["c0/uniform6@probe"])
        A["C8_mean_ratio"] = x
    c2 = [k for k in A["additive"] if k.startswith("c2/")]
    if c2:
        ch["C9"] = all(inside(A["additive"][k]["measured_over_predicted"], 0.85, 1.00) for k in c2)
    ks = [k for k in ("c2/B5/t6-5-4/raw", "c2/B6/t16-6-5/idx8", "c2/B7/t16-6-5/idx8") if k in R]
    if ks:
        ch["C10"] = all(abs(r(k, "C1p") - r(k, "C2")) < 0.10 for k in ks)
    # uniform-equivalent size: the bpw at which the uniform curve (log-linear between measured nodes) has the arm's KL
    nodes = [(5 + 21 / 128, mkl(E["b1/uniform5@probe"])), (6 + 22 / 128, mkl(E["c0/uniform6@probe"]))]
    nodes += [(b + (16 + b) / 128, mkl(E[f"c1/uniform{b}@probe"])) for b in (7, 8) if f"c1/uniform{b}@probe" in E]
    A["uniform_equivalent_bpw"] = {}
    for k in keys:
        if k.startswith("c2/") and "bpw" in E[k]:
            y = mkl(E[k])
            for (x0, y0), (x1, y1) in itertools.pairwise(nodes):
                if y1 <= y <= y0:
                    x = x0 + (np.log(y0) - np.log(y)) / (np.log(y0) - np.log(y1)) * (x1 - x0)
                    A["uniform_equivalent_bpw"][k] = {
                        "bpw": E[k]["bpw"],
                        "uniform_equivalent": float(x),
                        "saved": float(x - E[k]["bpw"]),
                    }
    (d / "analysis.json").write_text(json.dumps(A, indent=1) + "\n")
    write_md(d, A)
    print(json.dumps(ch, indent=1))


def write_md(d: Path, A: dict) -> None:
    L = ["# Session C analysis (generated by scripts/analyze_session_c.py)", ""]
    L += [
        "| arm | bpw | KL C1p | KL C2 | ratio C1p [95% CI] | ratio C2 [95% CI] | reference |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, v in A["kl"].items():
        rr = A["ratios"].get(k)
        if rr:
            cells = [
                f"{rr[dd]['ratio']:.3f} [{rr[dd]['ratio_ci'][0]:.3f}, {rr[dd]['ratio_ci'][1]:.3f}]" for dd in PROBE
            ]
            ref = rr["ref"]
        else:
            cells, ref = ["", ""], ""
        bpw = f"{v['bpw']:.4f}" if "bpw" in v else ""
        L.append(f"| {k} | {bpw} | {v['C1p']:.6f} | {v['C2']:.6f} | {cells[0]} | {cells[1]} | {ref} |")
    L += ["", "| pair | ratio C1p [95% CI] | ratio C2 [95% CI] |", "|---|---|---|"]
    for n, rr in A["pairs"].items():
        L.append(
            f"| {n} | "
            + " | ".join(
                f"{rr[dd]['ratio']:.3f} [{rr[dd]['ratio_ci'][0]:.3f}, {rr[dd]['ratio_ci'][1]:.3f}]" for dd in PROBE
            )
            + " |"
        )
    L += ["", "| arm | additive prediction | measured / predicted |", "|---|---|---|"]
    for k, v in A["additive"].items():
        L.append(f"| {k} | {v['predicted']:.6f} | {v['measured_over_predicted']:.3f} |")
    L += [
        "",
        "| arm | bpw | uniform-equivalent bpw (log-linear between uniform nodes; estimated) | saved |",
        "|---|---|---|---|",
    ]
    for k, v in A.get("uniform_equivalent_bpw", {}).items():
        L.append(f"| {k} | {v['bpw']:.4f} | {v['uniform_equivalent']:.3f} | {v['saved']:.3f} |")
    L += ["", "Prediction checks: " + ", ".join(f"{k} {'held' if v else 'missed'}" for k, v in A["checks"].items()), ""]
    (d / "analysis.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
