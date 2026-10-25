"""Analysis of session M (research/SESSION_M_PLAN.md; predictions PREDICTIONS.md § Session M): llama.cpp KLD ratios
(positions 256-510) of the C3-tuned files against llama.cpp's files with the C3 imatrix, the C3 / C1 imatrix change of
llama.cpp's own files, the C3-tuned arm against QAT run 3's, and the long-context ratios (``-c 2048`` against
``-c 512`` on L1-L3). Writes ``analysis_m.{json,md}`` in ``--dir``.

    python scripts/analyze_session_m.py --dir results/desktop/session_m
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SETS = ("C1p", "C2", "E1", "E2", "E3")
LONG = ("L1", "L2", "L3")
B_KEY = "q/m/l/Q4_K_M-def/k-only/emb-qat"
B3_KEY = "q/l/Q4_K_M-def/k-only/emb-qat"
Q4K, Q6K = "llama/Q4_K_M-imat-defemb", "llama/Q6_K-imat-defemb"
# (ours, llama.cpp reference) in long_ctx.json; T1 (9 bpw) is larger than Q8_0, so not a same-size pair
LONG_PAIRS = {
    "l/T1": "llama/Q8_0",
    "l/Q8_0": "llama/Q8_0",
    "l/Q6_K-def": "llama/Q6_K-imat-defemb",
    "l/Q4_K_M-def": "llama/Q4_K_M-imat-defemb",
    "qat3/B": "llama/Q4_K_M-imat-defemb",
    "m/B-qat": "llama3/Q4_K_M-imat-defemb",
}
SAME_SIZE = [k for k in LONG_PAIRS if k != "l/T1"]


def kld(arms: dict, key: str) -> dict[str, float]:
    return {s: arms[key][s]["mean_kld"][0] for s in SETS}


def ratios(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    return {s: a[s] / b[s] for s in a}


def load(d: Path, sub: str) -> dict:
    return json.loads((d / sub / "h2_kld.json").read_text())["arms"]


def long_ratios(runs: dict) -> dict:
    out = {}
    for ours, ref in LONG_PAIRS.items():
        out[ours] = {
            f"{t}/c{c}": runs[ours][f"{t}/c{c}"]["mean_kld"][0] / runs[ref][f"{t}/c{c}"]["mean_kld"][0]
            for t in LONG
            for c in (2048, 512)
        }
    return out


def check(A: dict) -> dict:
    """Outcome of each prediction M-1..M-6 (M-7, times, from chain.log by hand in the results doc)."""
    c = {}
    m1 = A["imatrix_c3_over_c1"]
    c["M-1"] = all(0.80 <= m1[f][s] <= 0.97 for f in (Q4K, Q6K) for s in ("E2", "E3")) and all(
        0.95 <= m1[f]["E1"] <= 1.10 for f in (Q4K, Q6K)
    )
    q4 = A["q4_over_llama"]
    c["M-2"] = 0.50 <= q4["E1"] <= 0.75 and 0.60 <= q4["E2"] <= 0.85 and 0.60 <= q4["E3"] <= 0.88
    q5 = A["q5_over_llama"]
    c["M-3"] = (
        all(v < 1 for v in q5.values())
        and 0.60 <= q5["E1"] <= 0.88
        and 0.70 <= q5["E2"] <= 0.97
        and 0.75 <= q5["E3"] <= 0.99
    )
    c["M-4"] = all(0.40 <= v <= 0.70 for v in A["B_over_llama_c3"].values())
    m5 = A["B_over_run3_B"]
    c["M-5"] = m5["E2"] < 1 and m5["E3"] < 1 and all(1 < m5[s] <= 1.25 for s in ("E1", "C1p"))
    L = A["long_ratios"]
    c["M-6"] = all(
        abs(L[k][f"{t}/c2048"] - L[k][f"{t}/c512"]) <= 0.10 and L[k][f"{t}/c2048"] < 1 and L[k][f"{t}/c512"] < 1
        for k in SAME_SIZE
        for t in LONG
    )
    return c


def analyse(d: Path, run3: Path, c1: Path) -> dict:
    src, q4, q5, B = (load(d, x) for x in ("B_src", "q4_gguf", "q5_gguf", "B_gguf"))
    c1arms, r3 = load(c1, "."), load(run3, ".")
    A = {
        "kld": {
            "c3": {k: kld(src, k) for k in src} | {k: kld(B, k) for k in B},
            "c1": {k: kld(c1arms, k) for k in (Q4K, Q6K)},
            "q4": {k: kld(q4, k) for k in q4},
            "q5": {k: kld(q5, k) for k in q5},
            "run3_B": kld(r3, B3_KEY),
        },
        "imatrix_c3_over_c1": {k: ratios(kld(src, k), kld(c1arms, k)) for k in (Q4K, Q6K)},
        "q4_over_llama": ratios(kld(q4, "q/pure/40-qat"), kld(q4, "llama/Q4_K_S-imat-pure")),
        "q5_over_llama": ratios(kld(q5, "q/pure/50-qat"), kld(q5, "llama/Q5_K_S-imat-pure")),
        "q5_over_llama_Q6_K_c3": ratios(kld(q5, "q/pure/50-qat"), kld(src, Q6K)),
        "Bsrc_over_llama_c3": ratios(kld(src, "m/l/Q4_K_M-def/k-only/emb"), kld(src, Q4K)),
        "B_over_llama_c3": ratios(kld(B, B_KEY), kld(B, Q4K)),
        "B_over_llama_Q6_K_c3": ratios(kld(B, B_KEY), kld(src, Q6K)),
        "B_over_run3_B": ratios(kld(B, B_KEY), kld(r3, B3_KEY)),
    }
    runs = json.loads((d / "long_ctx" / "long_ctx.json").read_text())["runs"]
    A["long_kld"] = {k: {t: v["mean_kld"][0] for t, v in r.items()} for k, r in runs.items()}
    A["long_ratios"] = long_ratios(runs)
    A["predictions"] = check(A)
    return A


def row(name: str, r: dict, keys) -> str:
    return f"| {name} | " + " | ".join(f"{r[k]:.3f}" for k in keys) + " |"


def report(A: dict) -> str:
    h = "| ratio (llama.cpp mean KLD, positions 256-510) | " + " | ".join(SETS) + " |\n|---|" + "---|" * len(SETS)
    L = [
        "# Session M analysis",
        "",
        "From `scripts/analyze_session_m.py`; KLD in `*/h2_kld.json` and `long_ctx/long_ctx.json`.",
        "",
        h,
        row("llama.cpp Q4_K_M, C3 / C1 imatrix", A["imatrix_c3_over_c1"][Q4K], SETS),
        row("llama.cpp Q6_K, C3 / C1 imatrix", A["imatrix_c3_over_c1"][Q6K], SETS),
        row("Q4_K C3-tuned / Q4_K_S-imat-pure (C3)", A["q4_over_llama"], SETS),
        row("Q5_K C3-tuned / Q5_K_S-imat-pure (C3)", A["q5_over_llama"], SETS),
        row("Q5_K C3-tuned / llama.cpp Q6_K (C3)", A["q5_over_llama_Q6_K_c3"], SETS),
        row("arm B untuned (C3 tiers) / Q4_K_M (C3)", A["Bsrc_over_llama_c3"], SETS),
        row("arm B C3-tuned / Q4_K_M (C3)", A["B_over_llama_c3"], SETS),
        row("arm B C3-tuned / Q6_K (C3)", A["B_over_llama_Q6_K_c3"], SETS),
        row("arm B C3-tuned / run 3 arm B", A["B_over_run3_B"], SETS),
        "",
        "Long context, ours / llama.cpp reference (mean KLD; c2048: positions 1024-2047, c512: 256-511):",
        "",
    ]
    cols = [f"{t}/c{c}" for t in LONG for c in (2048, 512)]
    L += ["| file / reference | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, ref in LONG_PAIRS.items():
        L.append(row(f"{k} / {ref}", A["long_ratios"][k], cols))
    L += [
        "",
        "Predictions (automatic check): "
        + ", ".join(f"{k} {'hit' if v else 'miss'}" for k, v in A["predictions"].items()),
    ]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default="results/desktop/session_m")
    ap.add_argument("--run3", default="results/desktop/qat/run3/B_gguf")
    ap.add_argument("--c1", default="results/desktop/session_l_gguf")
    a = ap.parse_args()
    d = Path(a.dir)
    A = analyse(d, Path(a.run3), Path(a.c1))
    (d / "analysis_m.json").write_text(json.dumps(A, indent=1) + "\n")
    md = report(A)
    (d / "analysis_m.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
