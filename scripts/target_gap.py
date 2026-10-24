"""Where session K stands against the author's targets of 2026-10-24 (`research/TARGETS.md`). No model, no new
measurement.

Measured: llama.cpp KLD (llama-perplexity, positions 256-510) of our GGUF files over llama.cpp's stock files, per set,
from session K's h2_kld.json files:
- T1: our Q8_0-size file / llama.cpp Q8_0 (target <= 1);
- T2: our Q6_K-size files / llama.cpp Q8_0 (target as close to 1 as possible);
- T3: our Q4_K_M-size file / llama.cpp Q6_K-imat and Q6_K (target near 1).
Estimated (additive model, harness KL over positions 1-510): the smallest linear budget whose allocation reaches the
harness KL of llama.cpp's Q8_0 and Q6_K-imat files, and the prediction at 9 bits per weight.

    python scripts/target_gap.py --dir results/desktop/session_k --gguf-dir results/desktop/session_k_gguf \
        --q4-gguf-dir results/desktop/session_k_gguf_q4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_g as sg
import session_k as k

from mpq import alloc

SETS = ("C1p", "C2", "E1", "E2", "E3")
# (target, our arm, llama.cpp reference)
MEASURED = (
    ("T1", "k/Q8_0/k-bf16", "llama/Q8_0"),
    ("T2", "k/Q6_K/k-bf16", "llama/Q8_0"),
    ("T2", "k/Q6_K/k-only", "llama/Q8_0"),
    ("T3", "k/Q4_K_M/k-exact", "llama/Q6_K-imat"),
    ("T3", "k/Q4_K_M/k-exact", "llama/Q6_K"),
)
# tier sets for the estimate; "runs in llama.cpp" is False where a tier is not a ggml type (idx8, RTN 7)
EST_SETS = (
    ("k-bf16", k.SETS["k-bf16"], "bf16", True),
    ("k-bf16+7", k.R7_SETS["k-bf16+7"], "bf16", False),
    ("k-exact", k.SETS["k-exact"], "idx8", False),
)


def measured(arms: dict) -> list[dict]:
    """Ratio of mean KLD, our arm / reference, per set; ``arms`` is the merged "arms" of the h2_kld.json files."""
    rows = []
    for t, ours, ref in MEASURED:
        r = {s: arms[ours][s]["mean_kld"][0] / arms[ref][s]["mean_kld"][0] for s in SETS}
        rows.append({"target": t, "arm": ours, "ref": ref, "ratio": r, "min": min(r.values()), "max": max(r.values())})
    return rows


def estimated(R: dict, lin, n, idx8, at_bpw: float = 9.0, lo: float = k.BITS[40], hi: float = 16.0) -> list[dict]:
    n = np.asarray(n, np.float64)
    base = k.mean_probe(R[k.BASE])
    refs = {"Q8_0": k.mean_probe(R[k.ref_key("Q8_0")]), "Q6_K-imat": k.mean_probe(R[k.ref_key("Q6_K")])}
    rows = []
    for name, tiers, exact, runs in EST_SETS:
        row = {"tiers": name, "runs_in_llamacpp": runs, "bpw_to_reach": {}}
        for ref, target in refs.items():
            b = k.iso_budget(R, lin, n, idx8, tiers, exact, target, lo, hi)
            row["bpw_to_reach"][ref] = None if b is None else b[0]
        S = np.stack([k.costs(R, lin, t) for t in tiers], 1)
        a = alloc.allocate(S, k.size_bits(n, idx8, tiers, exact), at_bpw * n.sum(), tiers)
        row["at_bpw"] = at_bpw
        row["predicted_pos1_at_bpw"] = base + a.objective
        row["over_Q8_0_at_bpw"] = (base + a.objective) / refs["Q8_0"]
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--gguf-dir", type=Path, required=True)
    ap.add_argument("--q4-gguf-dir", type=Path, required=True)
    ap.add_argument("--idx8-sizes", default="results/devbox/idx8_sizes/qwen3-0.6b-base.json")
    a = ap.parse_args()
    arms = {}
    for d in (a.gguf_dir, a.q4_gguf_dir):
        arms |= json.loads((d / "h2_kld.json").read_text())["arms"]
    sizes = json.loads(Path(a.idx8_sizes).read_text())["matrices"]
    lin = list(sizes)
    R = k.load_records(a.dir)
    out = {
        "measured_metric": "llama.cpp mean KLD, positions 256-510, our file / llama.cpp file",
        "estimated_metric": "harness KL positions 1-510, additive model (estimate)",
        "reference_bpw": {t: sg.TIERS[t][1] for t in k.TIERS},
        "measured": measured(arms),
        "estimated": estimated(R, lin, [sizes[m]["n"] for m in lin], [sizes[m]["bits"] for m in lin]),
    }
    (a.dir / "target_gap.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in out["measured"]:
        print(r["target"], r["arm"], "/", r["ref"], {s: round(v, 3) for s, v in r["ratio"].items()})
    for r in out["estimated"]:
        print(r)


if __name__ == "__main__":
    main()
