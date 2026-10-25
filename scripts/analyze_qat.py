"""Analysis of a QAT run (research/QAT_PLAN.md): the per-block record of scripts/qat_blockwise.py and the harness KL
(positions 1-510) of scripts/qat_eval.py, tuned / llama.cpp's Q4_K_S-imat-pure, on the probe sets (paired bootstrap)
and on E1, E2, E3. Writes ``analysis.{json,md}`` in the run directory.

    python scripts/analyze_qat.py --dir results/desktop/qat/run1
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_session_k as ak
import qat_eval as qe
import session_k as k


def block_summary(rows: list[dict]) -> dict:
    r = [x["val_mse_after"] / x["val_mse_before"] for x in rows]
    return {
        "blocks": len(rows),
        "ratios": r,
        "below_1": sum(v < 1 for v in r),
        "at_most_1": sum(v <= 1 for v in r),
        "median": statistics.median(r),
        "minutes": sum(x["seconds"] for x in rows) / 60,
        "codes_changed_share": sum(x["codes_changed"] for x in rows) / sum(x["codes_total"] for x in rows),
    }


def analyse(d: Path) -> dict:
    rows = [json.loads(x) for x in (d / "blocks.jsonl").read_text().splitlines() if x.strip()]
    A = {"blocks": block_summary(rows)}
    R = k.load_records(d)
    if qe.QAT_KEY in R:
        A["ratios"] = ak._ratios(R, qe.QAT_KEY, qe.BASE_KEY, R[qe.BASE_KEY])
        A["pos1"] = {key: k.mean_probe(R[key]) for key in (qe.BASE_KEY, qe.QAT_KEY)}
    return A


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args()
    A = analyse(a.dir)
    (a.dir / "analysis.json").write_text(json.dumps(A, indent=1) + "\n")
    b = A["blocks"]
    L = [f"# QAT {a.dir.name}", ""]
    L += [
        (
            f"Blocks: {b['blocks']}; held-out block MSE after / before below 1 in {b['below_1']}, "
            f"median {b['median']:.3f}; {b['minutes']:.1f} min; {100 * b['codes_changed_share']:.1f}% of codes changed."
        ),
        "",
        "Per block: " + ", ".join(f"{v:.3f}" for v in b["ratios"]),
    ]
    if "ratios" in A:
        r = A["ratios"]
        L += ["", "| tuned / Q4_K_S-imat-pure | probe | C1p | C2 | E1 | E2 | E3 |", "|---|---|---|---|---|---|---|"]
        cells = " | ".join(f"{r[x][0]:.3f} [{r[x][1]:.3f}, {r[x][2]:.3f}]" for x in (*k.PROBE, *ak.HELDOUT))
        L.append(f"| harness KL, positions 1-510 | {r['probe']:.3f} | {cells} |")
    (a.dir / "analysis.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
