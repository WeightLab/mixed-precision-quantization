"""Estimate (no model, no measurement): how much a better 7-bit type than the harness's RTN 7 g128 would change the
session K allocations. The measured RTN 7 single costs are multiplied by a factor s (s = 1: measured; s < 1: a
hypothetical 7-bit type whose cost per matrix is s times RTN 7's), the 7-bit tier is counted at R7_BITS or at
Q7K_BITS, and the MILP is solved at the Q8_0 and Q6_K sizes with llama.cpp's tiers plus the 7-bit tier (k-only+7).
Predicted KL over positions 1-510 (additive model), against the same allocation without the 7-bit tier.

    python scripts/r7_sensitivity.py --out results/desktop/session_k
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

SCALES = (1.0, 0.5, 0.25)


def sensitivity(R: dict, lin, n, idx8, budgets: dict, scales=SCALES) -> dict:
    n = np.asarray(n, np.float64)
    base = k.mean_probe(R[k.BASE])
    tiers = k.R7_SETS["k-only+7"]
    no7 = tuple(t for t in tiers if t != k.R7)
    S0 = np.stack([k.costs(R, lin, t) for t in no7], 1)
    out = {"metric": "positions 1-510", "estimate": True, "rows": []}
    for size in ("Q8_0", "Q6_K"):
        B = budgets[size] * n.sum()
        ref = alloc.allocate(S0, k.size_bits(n, idx8, no7, "bf16"), B, no7)
        for bits in (k.R7_BITS, k.Q7K_BITS):
            for s in scales:
                S = np.stack([k.costs(R, lin, t) * (s if t == k.R7 else 1.0) for t in tiers], 1)
                a = alloc.allocate(S, k.size_bits(n, idx8, tiers, "bf16", {k.R7: bits}), B, tiers)
                out["rows"].append(
                    {
                        "size": size,
                        "r7_bits": bits,
                        "scale": s,
                        "n_at_7": int(np.sum(a.bits == k.R7)),
                        "predicted_pos1": base + a.objective,
                        "predicted_pos1_without_7": base + ref.objective,
                        "ratio": (base + a.objective) / (base + ref.objective),
                    }
                )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--idx8-sizes", default="results/devbox/idx8_sizes/qwen3-0.6b-base.json")
    ap.add_argument("--f-dir", default="results/desktop/session_f")
    a = ap.parse_args()
    sizes = json.loads(Path(a.idx8_sizes).read_text())["matrices"]
    lin = list(sizes)
    fplan = json.loads((Path(a.f_dir) / "f_plan.json").read_text())
    budgets = {t: fplan["llama"][t]["linear_bpw"] for t in sg.SIZES}
    P = sensitivity(k.load_records(a.out), lin, [sizes[m]["n"] for m in lin], [sizes[m]["bits"] for m in lin], budgets)
    (a.out / "r7_sensitivity.json").write_text(json.dumps(P, indent=1) + "\n")
    for r in P["rows"]:
        print(r)


if __name__ == "__main__":
    main()
