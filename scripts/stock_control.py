"""Stock-build control (PREDICTIONS.md § Stock-build control): analysis of scripts/stock_control.sh's logs. KLD stock /
patched per file and text; arm / mix KLD per build; time per token per build (median of the 5 rounds), arm / ref time
per build (median of the per-round ratios), and stock / patched time per file.

    python scripts/stock_control.py <run dir>       # analysis_sc.json, printed summary
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement_step2 as p2
from autoquant import bench_ms  # median over the repetitions, as sessions AQ and PT

BUILDS = ("patched", "stock")
KLD_FILES = (
    "Q4_K_M-C3",
    "Q5_K_M-C3",
    "Q6_K-C3",
    "pa_00",
    "pa_04",
    "pa_08",
    "pa_00-tuned",
    "pa_08-tuned",
)
TEXTS = ("C1p", "E1")
# arm -> its ref, each with session PT's -ngl
PAIRS = {
    ("pa_00", 10): ("Q4_K_M-C3", 8),
    ("pa_02", 26): ("Q4_K_M-C3", 25),
    ("pa_04", 9): ("Q5_K_M-C3", 7),
    ("pa_06", 22): ("Q5_K_M-C3", 21),
    ("pa_08", 7): ("Q6_K-C3", 6),
    ("pa_10", 20): ("Q6_K-C3", 19),
}
KLD_PAIRS = {"pa_00": "Q4_K_M-C3", "pa_04": "Q5_K_M-C3", "pa_08": "Q6_K-C3"}
PURE = ("pure_Q8_0", "pure_Q6_K", "pure_Q5_K", "pure_Q4_K")
ROUNDS = 5


def analyze(d: Path) -> dict:
    kld = {
        b: {
            f: {t: p2.parse_kld(d / f"kld_{b}_{f}_{t}.log") for t in TEXTS}
            for f in KLD_FILES
        }
        for b in BUILDS
    }
    res = {
        "kld": kld,
        "kld_stock_over_patched": {
            f: {t: kld["stock"][f][t] / kld["patched"][f][t] for t in TEXTS}
            for f in KLD_FILES
        },
        "arm_over_mix_kld": {
            b: {
                a: {t: kld[b][a][t] / kld[b][m][t] for t in TEXTS}
                for a, m in KLD_PAIRS.items()
            }
            for b in BUILDS
        },
    }
    ms = lambda b, f, n, r: bench_ms(d / f"bench_{b}_{f}_n{n}_r{r}.jsonl")
    files = {k for kv in PAIRS.items() for k in kv} | {(f, 99) for f in PURE}
    res["ms"] = {
        b: {
            f"{f}@{n}": statistics.median(ms(b, f, n, r) for r in range(ROUNDS))
            for f, n in sorted(files)
        }
        for b in BUILDS
    }
    res["time_stock_over_patched"] = {
        f"{f}@{n}": statistics.median(
            ms("stock", f, n, r) / ms("patched", f, n, r) for r in range(ROUNDS)
        )
        for f, n in sorted(files)
    }
    res["arm_over_ref_time"] = {
        b: {
            f"{a}@{na}": statistics.median(
                ms(b, a, na, r) / ms(b, m, nm, r) for r in range(ROUNDS)
            )
            for (a, na), (m, nm) in PAIRS.items()
        }
        for b in BUILDS
    }
    (d / "analysis_sc.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    r = analyze(Path(sys.argv[1]))
    for f, v in r["kld_stock_over_patched"].items():
        print(
            f"KLD stock / patched {f:12s} "
            + "  ".join(f"{t} {x:.4f}" for t, x in v.items())
        )
    for b in BUILDS:
        for a, v in r["arm_over_mix_kld"][b].items():
            print(
                f"{b:7s} KLD {a} / mix "
                + "  ".join(f"{t} {x:.4f}" for t, x in v.items())
            )
    for k, v in r["time_stock_over_patched"].items():
        print(f"time stock / patched {k:16s} {v:.3f}")
    for k in r["arm_over_ref_time"]["patched"]:
        print(
            f"arm / ref time {k:9s} patched {r['arm_over_ref_time']['patched'][k]:.3f}"
            f"  stock {r['arm_over_ref_time']['stock'][k]:.3f}"
        )


if __name__ == "__main__":
    main()
