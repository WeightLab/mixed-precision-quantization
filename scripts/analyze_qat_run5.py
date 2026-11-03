"""Analysis of QAT run 5 (research/QAT_PLAN.md § Run 5; predictions PREDICTIONS.md § QAT run 5): for arms R5-E and
R5-S, the blocks that kept a tuned epoch, the harness KL tuned / untuned (``analysis.json`` of scripts/analyze_qat.py in
each arm's directory), and on the GPU the T2 ratio (arm / llama.cpp Q8_0, llama.cpp KLD over positions 256-510) against
run 4's tuned arm, re-scored on the GPU on 2026-11-03 (its KLDs are copied into each ``<v>_gguf/h2_kld.json``).
Writes ``analysis_r5.{json,md}`` in ``--dir``.

    python scripts/analyze_qat.py --dir results/desktop/qat/run5/E   (and S), then
    python scripts/analyze_qat_run5.py --dir results/desktop/qat/run5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SETS = ("C1p", "C2", "E1", "E2", "E3")
Q8 = "llama/Q8_0"
R4 = "q/m/l/Q6_K-def/k-only/emb-qat"
ARMS = {"E": R4 + "-r5e", "S": R4 + "-r5s"}


def kld(arms: dict, key: str) -> dict[str, float]:
    return {s: arms[key][s]["mean_kld"][0] for s in SETS}


def ratios(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    return {s: a[s] / b[s] for s in SETS}


def kept_tuned(rows: list[dict]) -> int:
    """Blocks whose kept epoch is a tuned one (keep-best numbers epochs from 1; 0 is the untuned start)."""
    return sum(r["kept_epoch"] > 0 for r in rows)


def analyse(d: Path) -> dict:
    A = {}
    for v, key in ARMS.items():
        rows = [json.loads(x) for x in (d / v / "blocks.jsonl").read_text().splitlines() if x.strip()]
        H = json.loads((d / f"{v}_gguf" / "h2_kld.json").read_text())["arms"]
        q8 = kld(H, Q8)
        t2 = ratios(kld(H, key), q8)
        t2_r4 = ratios(kld(H, R4), q8)
        h = json.loads((d / v / "analysis.json").read_text())["ratios"]
        A[v] = {
            "blocks": len(rows),
            "kept_tuned_epoch": kept_tuned(rows),
            "kept_epochs": [r["kept_epoch"] for r in rows],
            "harness_tuned_over_untuned": {s: h[s][0] for s in SETS} | {"probe": h["probe"]},
            "t2_gpu": t2,
            "t2_gpu_run4": t2_r4,
            "t2_over_run4": ratios(t2, t2_r4),
        }
    A["S_over_E_t2"] = ratios(A["S"]["t2_gpu"], A["E"]["t2_gpu"])
    return A


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args()
    A = analyse(a.dir)
    (a.dir / "analysis_r5.json").write_text(json.dumps(A, indent=1) + "\n")
    L = [
        "# QAT run 5: tables",
        "",
        "From `scripts/analyze_qat_run5.py`. T2 = arm / llama.cpp Q8_0, GPU, positions 256-510.",
        "",
    ]
    L += ["| | " + " | ".join(SETS) + " |", "|---" * (len(SETS) + 1) + "|"]
    rows = [("run 4 tuned, T2 (GPU)", A["E"]["t2_gpu_run4"])]
    for v in ARMS:
        rows += [
            (f"R5-{v} T2 (GPU)", A[v]["t2_gpu"]),
            (f"R5-{v} / run 4", A[v]["t2_over_run4"]),
            (f"R5-{v} harness tuned / untuned", A[v]["harness_tuned_over_untuned"]),
        ]
    rows.append(("R5-S / R5-E, T2", A["S_over_E_t2"]))
    L += [f"| {n} | " + " | ".join(f"{r[s]:.3f}" for s in SETS) + " |" for n, r in rows]
    L += ["", *(f"R5-{v}: {A[v]['kept_tuned_epoch']} of {A[v]['blocks']} blocks kept a tuned epoch" for v in ARMS)]
    (a.dir / "analysis_r5.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
