"""Analysis of QAT run 4 (research/QAT_PLAN.md § Run 4; predictions PREDICTIONS.md § QAT run 4): llama.cpp KLD ratios
(positions 256-510) of the tuned Q6_K-size and Q8_0-size arms against the same arms untuned, against llama.cpp's file
of the same size (C3 imatrix) and against llama.cpp's Q8_0 (target T2). Writes ``analysis_r4.{json,md}`` in ``--dir``.

    python scripts/analyze_qat_run4.py --dir results/desktop/qat/run4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SETS = ("C1p", "C2", "E1", "E2", "E3")
Q8 = "llama/Q8_0"
# arm -> (untuned key in src/, tuned key in <arm>_gguf/, llama.cpp file of the same size)
ARMS = {
    "Q6": ("m/l/Q6_K-def/k-only/emb", "q/m/l/Q6_K-def/k-only/emb-qat", "llama/Q6_K-imat-defemb"),
    "Q8": ("m/l/Q8_0/k-bf16/emb", "q/m/l/Q8_0/k-bf16/emb-qat", Q8),
}


def kld(arms: dict, key: str) -> dict[str, float]:
    return {s: arms[key][s]["mean_kld"][0] for s in SETS}


def ratios(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    return {s: a[s] / b[s] for s in SETS}


def analyse(d: Path) -> dict:
    src = json.loads((d / "src" / "h2_kld.json").read_text())["arms"]
    A = {"kld": {k: kld(src, k) for k in src}, "arms": {}}
    for x, (base, tuned, ref) in ARMS.items():
        t = kld(json.loads((d / f"{x}_gguf" / "h2_kld.json").read_text())["arms"], tuned)
        A["kld"][tuned] = t
        A["arms"][x] = {
            "tuned_over_untuned": ratios(t, kld(src, base)),
            "tuned_over_llama_same_size": ratios(t, kld(src, ref)),
            "untuned_over_llama_same_size": ratios(kld(src, base), kld(src, ref)),
            "tuned_over_llama_Q8_0": ratios(t, kld(src, Q8)),
            "untuned_over_llama_Q8_0": ratios(kld(src, base), kld(src, Q8)),
        }
    return A


def report(A: dict) -> str:
    L = [
        "# QAT run 4 analysis",
        "",
        "From `scripts/analyze_qat_run4.py`; KLD in `src/`, `Q6_gguf/`, `Q8_gguf/` (`h2_kld.json`).",
        "",
        "| ratio (llama.cpp mean KLD, positions 256-510) | " + " | ".join(SETS) + " |",
        "|---|" + "---|" * len(SETS),
    ]
    for x, r in A["arms"].items():
        for name, v in r.items():
            L.append(f"| {x}: {name} | " + " | ".join(f"{v[s]:.3f}" for s in SETS) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default="results/desktop/qat/run4")
    d = Path(ap.parse_args().dir)
    A = analyse(d)
    (d / "analysis_r4.json").write_text(json.dumps(A, indent=1) + "\n")
    md = report(A)
    (d / "analysis_r4.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
