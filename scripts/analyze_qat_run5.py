"""Analysis of QAT run 5 (research/QAT_PLAN.md § Run 5; predictions PREDICTIONS.md § QAT run 5): for arms R5-E and
R5-S, the blocks that kept a tuned epoch, the harness KL tuned / untuned (``analysis.json`` of scripts/analyze_qat.py in
each arm's directory), and on the GPU the T2 ratio (arm / llama.cpp Q8_0, llama.cpp KLD over positions 256-510) against
run 4's tuned arm, re-scored on the GPU on 2026-11-03 (its KLDs are copied into each ``<v>_gguf/h2_kld.json``).
Writes ``analysis_r5.{json,md}`` in ``--dir``. Run 5b (§ Run 5b: arms S3 and S10, the integer scales at --lr-s 3e-3
and 1e-2) is read the same way, with R5-E from run 5's directory (``--e-dir``), into ``analysis_r5b.{json,md}``.

    python scripts/analyze_qat.py --dir results/desktop/qat/run5/E   (and S), then
    python scripts/analyze_qat_run5.py --dir results/desktop/qat/run5
    python scripts/analyze_qat_run5.py --dir results/desktop/qat/run5b --arms S3 S10 \\
        --e-dir results/desktop/qat/run5 --name analysis_r5b
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SETS = ("C1p", "C2", "E1", "E2", "E3")
Q8 = "llama/Q8_0"
R4 = "q/m/l/Q6_K-def/k-only/emb-qat"
ARMS = ("E", "S")


def key(v: str) -> str:
    """The h2_kld.json arm of R5-<v>: run 4's key with -r5<v> (lower case)."""
    return R4 + "-r5" + v.lower()


def kld(arms: dict, k: str) -> dict[str, float]:
    return {s: arms[k][s]["mean_kld"][0] for s in SETS}


def ratios(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    return {s: a[s] / b[s] for s in SETS}


def kept_tuned(rows: list[dict]) -> int:
    """Blocks whose kept epoch is a tuned one (keep-best numbers epochs from 1; 0 is the untuned start)."""
    return sum(r["kept_epoch"] > 0 for r in rows)


def gpu_t2(d: Path, v: str) -> tuple[dict, dict]:
    """T2 of R5-<v> and of run 4's tuned arm, from ``<v>_gguf/h2_kld.json`` in d."""
    H = json.loads((d / f"{v}_gguf" / "h2_kld.json").read_text())["arms"]
    q8 = kld(H, Q8)
    return ratios(kld(H, key(v)), q8), ratios(kld(H, R4), q8)


def analyse(d: Path, arms=ARMS, e_dir: Path | None = None) -> dict:
    A = {}
    for v in arms:
        rows = [json.loads(x) for x in (d / v / "blocks.jsonl").read_text().splitlines() if x.strip()]
        t2, t2_r4 = gpu_t2(d, v)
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
    e = A["E"]["t2_gpu"] if "E" in A else gpu_t2(e_dir or d, "E")[0]
    A["over_E_t2"] = {v: ratios(A[v]["t2_gpu"], e) for v in arms if v != "E"}
    return A


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--e-dir", type=Path, help="run 5's directory, for R5-E when it is not among --arms")
    ap.add_argument("--name", default="analysis_r5")
    a = ap.parse_args()
    A = analyse(a.dir, a.arms, a.e_dir)
    (a.dir / f"{a.name}.json").write_text(json.dumps(A, indent=1) + "\n")
    L = [
        f"# QAT run 5: tables (arms {', '.join(a.arms)})",
        "",
        "From `scripts/analyze_qat_run5.py`. T2 = arm / llama.cpp Q8_0, GPU, positions 256-510.",
        "",
    ]
    L += ["| | " + " | ".join(SETS) + " |", "|---" * (len(SETS) + 1) + "|"]
    rows = [("run 4 tuned, T2 (GPU)", A[a.arms[0]]["t2_gpu_run4"])]
    for v in a.arms:
        rows += [
            (f"R5-{v} T2 (GPU)", A[v]["t2_gpu"]),
            (f"R5-{v} / run 4", A[v]["t2_over_run4"]),
            (f"R5-{v} harness tuned / untuned", A[v]["harness_tuned_over_untuned"]),
        ]
    rows += [(f"R5-{v} / R5-E, T2", r) for v, r in A["over_E_t2"].items()]
    L += [f"| {n} | " + " | ".join(f"{r[s]:.3f}" for s in SETS) + " |" for n, r in rows]
    L += ["", *(f"R5-{v}: {A[v]['kept_tuned_epoch']} of {A[v]['blocks']} blocks kept a tuned epoch" for v in a.arms)]
    (a.dir / f"{a.name}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
