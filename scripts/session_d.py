"""Session D (predictions in PREDICTIONS.md § Session D): the frontier between 7 and 8.2 bits per weight, above
session C's B7 arm, with exact matrices counted at their idx8 size. Same harness and CPU as session C; probe sets only.

Budgets (bits per non-embedding weight): B7.5 = 7.6836 (the midpoint of uniform 7 and 8) and B8 = 8.1875 (uniform RTN 8 g128).

  d1  measured-cost allocations, tiers {exact, 6, 5}, at B7.5 and B8 (mpq.alloc, MILP), as session C's c2.
  d2  "exact + rest at 7 bits" at B7.5 and B8. No 7-bit single costs were measured, so this is a heuristic: matrices
      are made exact in decreasing order of (6-bit single cost) / (extra bits of exact over 7-bit), until the
      budget is spent. Its prediction is an estimate: KL(uniform 7) - (KL(uniform 7) - KL(s2/bg16)) x (share of the
      summed 6-bit costs carried by the exact matrices).

``--plan-only`` writes the allocations and predictions to ``--out``/d_plan.json without loading the model.

    python scripts/session_d.py --prev results/rtx3090/session_a results/rtx3090/session_b results/desktop/session_c \
        --idx8-sizes results/devbox/idx8_sizes/qwen3-0.6b-base.json --out results/desktop/session_d \
        --machine desktop --device cpu --workers 1 [--plan-only]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_a as sa
import session_c as sc

from mpq import alloc

BUDGETS = {"B7.5": 7.5 + 23.5 / 128, "B8": 8 + 24 / 128}  # bits per weight; B7.5 is the midpoint of B7 and B8


def budget(n_total: float, name: str) -> float:
    return n_total * BUDGETS[name]


def d1_alloc(R, lin, n, idx8, name):
    n = np.asarray(n, np.float64)
    tiers = (16, 6, 5)
    Cs = sc.cost_table(R, lin, tiers)
    C = sc.size_table(n, tiers, idx8)
    return alloc.allocate(Cs, C, budget(n.sum(), name), tiers)


def d2_alloc(R, lin, n, idx8, name) -> np.ndarray:
    """Bits per matrix (16 or 7): greedy by 6-bit cost per extra bit of the exact tier over RTN 7."""
    n = np.asarray(n, np.float64)
    c6 = sc.singles(R, lin, 6)
    s7 = alloc.unit_bits(n, 7)
    extra = np.asarray(idx8, np.float64) - s7
    order = np.argsort(-(c6 / extra), kind="stable")
    bits = np.full(len(lin), 7)
    size = s7.sum()
    for i in order:
        if size + extra[i] <= budget(n.sum(), name):
            bits[i] = 16
            size += extra[i]
    return bits


def size_of(bits, n, idx8) -> float:
    n = np.asarray(n, np.float64)
    return float(sum(idx8[i] if b == 16 else alloc.unit_bits(n[i], int(b)) for i, b in enumerate(bits)))


def d2_predicted(R, lin, bits) -> float:
    c6 = sc.singles(R, lin, 6)
    u7, base = sc.mean_probe(R["c1/uniform7@probe"]), sc.mean_probe(R["s2/bg16"])
    share = float(c6[np.asarray(bits) == 16].sum() / c6.sum())
    return u7 - (u7 - base) * share


def plan(R, lin, n, idx8) -> dict:
    n = np.asarray(n, np.float64)
    base = sc.mean_probe(R["s2/bg16"])
    out = {
        "budgets_bpw": BUDGETS,
        "uniform7_kl": sc.mean_probe(R["c1/uniform7@probe"]),
        "uniform8_kl": sc.mean_probe(R["c1/uniform8@probe"]),
        "arms": {},
    }
    for name in BUDGETS:
        a = d1_alloc(R, lin, n, idx8, name)
        out["arms"][f"d1/{name}/t16-6-5/idx8"] = {
            "bits": a.bits.tolist(),
            "matrices_per_tier": {str(t): int((a.bits == t).sum()) for t in (16, 6, 5)},
            "exact_weight_share": float(n[a.bits == 16].sum() / n.sum()),
            "bpw": a.size_bits / n.sum(),
            "predicted_probe_kl": base + a.objective,
            "prediction": "additive model (measured costs)",
        }
        b = d2_alloc(R, lin, n, idx8, name)
        out["arms"][f"d2/{name}/t16-7/idx8"] = {
            "bits": b.tolist(),
            "matrices_per_tier": {"16": int((b == 16).sum()), "7": int((b == 7).sum())},
            "exact_weight_share": float(n[b == 16].sum() / n.sum()),
            "bpw": size_of(b, n, idx8) / n.sum(),
            "predicted_probe_kl": d2_predicted(R, lin, b),
            "prediction": "estimate: uniform 7 minus its excess times the exact matrices' share of the 6-bit costs",
        }
    return out


def _plan_dict(S, bits) -> dict:
    p = {m: {"bits": int(b), "group": 128} for m, b in zip(S.W.linears, bits, strict=True)}
    p[sa.EMB] = {"bits": 8, "group": 128}
    return p


def stage_d(S):
    n = np.array([S.W.n[m] for m in S.W.linears], np.float64)
    P = plan(S.prev, S.W.linears, n, S.idx8)
    for key, v in P["arms"].items():
        ex = {
            "bpw": v["bpw"],
            "predicted_probe_kl": v["predicted_probe_kl"],
            "exact_weight_share": v["exact_weight_share"],
        }
        S.evaluate(key, key.split("/")[0], _plan_dict(S, v["bits"]), "probe", extra=ex)
    (S.out / "d_allocations.json").write_text(json.dumps(P, indent=1) + "\n")


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="d")
    ap.add_argument("--prev", nargs="+", required=True)
    ap.add_argument("--idx8-sizes", required=True)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    prev = sc.load_records(args.prev)
    sizes = json.loads(Path(args.idx8_sizes).read_text())["matrices"]
    if args.plan_only:
        lin = list(sizes)
        P = plan(prev, lin, [sizes[m]["n"] for m in lin], np.array([sizes[m]["bits"] for m in lin]))
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "d_plan.json").write_text(json.dumps(P, indent=1) + "\n")
        for k, v in P["arms"].items():
            print(
                f"{k:22s} bpw {v['bpw']:.4f} {v['matrices_per_tier']} exact share {v['exact_weight_share']:.3f} predicted {v['predicted_probe_kl']:.5f}"
            )
        print("uniform7", P["uniform7_kl"], "uniform8", P["uniform8_kl"])
        return
    orig_init = sa.Session.__init__

    def init(self, a):
        orig_init(self, a)
        self.prev = prev
        self.idx8 = np.array([sizes[m]["bits"] for m in self.W.linears])

    sa.Session.__init__ = init
    sa.run(args, {"d": stage_d}, "SESSION D DONE")


if __name__ == "__main__":
    main()
