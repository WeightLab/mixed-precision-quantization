"""Analysis of the review 2026-10-28 cheap checks (PREDICTIONS.md § Review 2026-10-28 cheap checks 1, 2 and 4, and
§ cheap check 3): llama.cpp KLD ratios (positions 256-510) from the desktop runs of 2026-11-03 against the CPU runs they
repeat. Writes ``analysis.{json,md}`` in ``--dir``.

  a1  GPU / CPU KLD of the same files (QAT run 4, session M's B arm), and T2, T3 and the tuned Q8_0-size ratio on each.
  a2  session M's pure Q4_K tuning repeated with seeds 0 and 1: codes against session M's, harness and llama.cpp ratios.
  a4  llama.cpp's Q3_K_S, Q3_K_M, IQ4_XS with the C3 imatrix against the C1 ones, and session N's arms against both.
  a3  (when present) session N's 4.00 arm re-planned with C3 costs, against the C3 references and the old arm.

    python scripts/analyze_review_checks.py --dir results/desktop/review_checks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SETS = ("C1p", "C2", "E1", "E2", "E3")
R = Path("results/desktop")
Q8, Q6 = "llama/Q8_0", "llama/Q6_K-imat-defemb"
Q6T, Q8T = "q/m/l/Q6_K-def/k-only/emb-qat", "q/m/l/Q8_0/k-bf16/emb-qat"
Q4M, BT = "llama/Q4_K_M-imat-defemb", "q/m/l/Q4_K_M-def/k-only/emb-qat"
Q4S, Q4T = "llama/Q4_K_S-imat-pure", "q/pure/40-qat"
REFS = ("Q3_K_S", "Q3_K_M", "IQ4_XS")
OLD_ARM, NEW_ARM = "n/4.00/k-only/emb", "c3/4.00/k-only/emb"


def arms(*paths: Path) -> dict:
    out = {}
    for p in paths:
        out |= json.loads(p.read_text())["arms"]
    return out


def kld(A: dict, key: str) -> dict[str, float]:
    return {s: A[key][s]["mean_kld"][0] for s in SETS}


def ratio(A: dict, a: str, B: dict, b: str) -> dict[str, float]:
    x, y = kld(A, a), kld(B, b)
    return {s: x[s] / y[s] for s in SETS}


def a1(d: Path) -> dict:
    gpu = arms(d / "a1/r4/h2_kld.json", d / "a1/m/h2_kld.json")
    cpu = arms(
        R / "qat/run4/src/h2_kld.json",
        R / "qat/run4/Q6_gguf/h2_kld.json",
        R / "qat/run4/Q8_gguf/h2_kld.json",
        R / "session_m/B_src/h2_kld.json",
        R / "session_m/B_gguf/h2_kld.json",
    )
    same = sorted(set(gpu) & set(cpu))
    pairs = {
        "T2 (Q6_K-size tuned / Q8_0)": (Q6T, Q8),
        "Q8_0-size tuned / Q8_0": (Q8T, Q8),
        "T3 (B tuned / Q6_K-imat)": (BT, Q6),
        "B tuned / Q4_K_M-imat": (BT, Q4M),
    }
    return {
        "gpu_over_cpu": {k: ratio(gpu, k, cpu, k) for k in same},
        "gpu": {n: ratio(gpu, a, gpu, b) for n, (a, b) in pairs.items()},
        "cpu": {n: ratio(cpu, a, cpu, b) for n, (a, b) in pairs.items()},
        "gpu_kld": {k: kld(gpu, k) for k in same},
    }


def a2(d: Path) -> dict:
    old = arms(R / "session_m/q4_gguf/h2_kld.json")
    out = {
        "codes": json.loads((d / "a2/codes_compare.json").read_text()),
        "session_m_llama": ratio(old, Q4T, old, Q4S),
        "session_m_harness": json.loads((R / "session_m/q4/analysis.json").read_text())["ratios"],
    }
    for s in (0, 1):
        h = json.loads((d / f"a2/s{s}/analysis.json").read_text())
        out[f"s{s}_harness"] = h["ratios"]
        out[f"s{s}_codes_changed_share"] = h["blocks"]["codes_changed_share"]
        g = d / f"a2/s{s}_gguf/h2_kld.json"
        if g.exists():
            A = arms(g)
            if all(s_ in A.get(Q4T + f"-s{s}", {}) for s_ in SETS):
                out[f"s{s}_llama"] = ratio(A, Q4T + f"-s{s}", A, Q4S)
                out[f"s{s}_stock_over_session_m_stock"] = ratio(A, Q4S, old, Q4S)
    return out


def a4(d: Path) -> dict:
    c3 = arms(d / "a4/h2_kld.json")
    n2 = arms(R / "session_n/run2/gguf/h2_kld.json")
    out = {"c3_over_c1": {t: ratio(c3, f"llama/{t}-imat-defemb", n2, f"llama/{t}-imat-defemb") for t in REFS}}
    vs = {}
    for t in REFS:
        for e in ("emb", "emb60"):
            a = f"n/{t}-imat-defemb/k-only/{e}"
            vs[f"{a} / C3 {t}"] = ratio(n2, a, c3, f"llama/{t}-imat-defemb")
            vs[f"{a} / C1 {t}"] = ratio(n2, a, n2, f"llama/{t}-imat-defemb")
    vs[f"{OLD_ARM} / C3 Q3_K_S"] = ratio(n2, OLD_ARM, c3, "llama/Q3_K_S-imat-defemb")
    vs[f"{OLD_ARM} / C1 Q3_K_S"] = ratio(n2, OLD_ARM, n2, "llama/Q3_K_S-imat-defemb")
    out["arms"] = vs
    return out


def a3(d: Path) -> dict | None:
    p, g = d / "a3/c3_plan.json", d / "a3/gguf/h2_kld.json"
    if not p.exists():
        return None
    out = {"plan": json.loads(p.read_text())}
    if g.exists():
        A = arms(g)
        n2 = arms(R / "session_n/run2/gguf/h2_kld.json")
        if NEW_ARM in A and all(s in A[NEW_ARM] for s in SETS):
            out["new_over_c3"] = {t: ratio(A, NEW_ARM, A, f"llama/{t}-imat-defemb") for t in REFS}
            out["new_over_old"] = ratio(A, NEW_ARM, n2, OLD_ARM)
    return out


def table(title: str, rows: dict[str, dict[str, float]]) -> list[str]:
    md = [f"### {title}", "", "| | " + " | ".join(SETS) + " |", "|---" * (len(SETS) + 1) + "|"]
    md += [f"| {k} | " + " | ".join(f"{v[s]:.3f}" for s in SETS) + " |" for k, v in rows.items()]
    return md + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=R / "review_checks")
    a = ap.parse_args()
    A = {"a1": a1(a.dir), "a2": a2(a.dir), "a4": a4(a.dir), "a3": a3(a.dir)}
    (a.dir / "analysis.json").write_text(json.dumps(A, indent=1) + "\n")
    md = [
        "# Review 2026-10-28 cheap checks: tables",
        "",
        (
            "Generated by `scripts/analyze_review_checks.py` from the files in this directory and the CPU runs they"
            " repeat. llama.cpp mean KLD, positions 256-510."
        ),
        "",
    ]
    md += table("A1: GPU KLD / CPU KLD, same file", A["a1"]["gpu_over_cpu"])
    md += table("A1: ratios on the GPU", A["a1"]["gpu"])
    md += table("A1: the same ratios on the CPU", A["a1"]["cpu"])
    two = {k: v for k, v in A["a2"].items() if k.endswith("_llama")}
    md += table("A2: llama.cpp, tuned / Q4_K_S-imat-pure (CPU)", two)
    hs = {
        k: {s: (v[s][0] if isinstance(v[s], list) else v[s]) for s in SETS}
        for k, v in A["a2"].items()
        if k.endswith("_harness")
    }
    md += table("A2: harness KL (positions 1-510), tuned / untuned", hs)
    md += table("A4: C3-imatrix reference / C1-imatrix reference (CPU)", A["a4"]["c3_over_c1"])
    md += table("A4: session N's arms (run 2) over each reference", A["a4"]["arms"])
    if A["a3"] and "new_over_c3" in A["a3"]:
        md += table("A3: re-planned arm over the C3 references", A["a3"]["new_over_c3"])
        md += table("A3: re-planned arm / session N's 4.00 arm", {"new / old": A["a3"]["new_over_old"]})
    (a.dir / "analysis.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
