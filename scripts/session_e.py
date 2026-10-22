"""Session E (predictions in PREDICTIONS.md § Session E): 7-bit costs in a uniform-7 background, for the matrices that
session D's heuristic ranks first. Same harness and CPU as sessions C and D; probe sets only.

For each of the first K matrices in session D's d2 order (6-bit single cost per extra bit of the exact tier over RTN 7),
evaluate uniform RTN 7 with that one matrix left exact. Its 7-bit cost in this background is
KL(uniform 7) - KL(uniform 7 with m exact). Arms run in rank order, so an interrupted run keeps the most useful ones
(the harness resumes by key).

    python scripts/session_e.py --prev results/rtx3090/session_a results/rtx3090/session_b results/desktop/session_c \
        --idx8-sizes results/devbox/idx8_sizes/qwen3-0.6b-base.json --out results/desktop/session_e \
        --machine desktop --device cpu --workers 1 [--k 48] [--plan-only]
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


def ranking(R, lin, n, idx8) -> list[int]:
    """Session D's d2 order: 6-bit single cost per extra bit of the exact tier over RTN 7, decreasing."""
    n = np.asarray(n, np.float64)
    c6 = sc.singles(R, lin, 6)
    extra = np.asarray(idx8, np.float64) - alloc.unit_bits(n, 7)
    return [int(i) for i in np.argsort(-(c6 / extra), kind="stable")]


def key_of(m: str) -> str:
    return f"e1/bg7/{m}/exact"


def plan_e(lin, bits_bg: int, m_exact: str) -> dict:
    p = {x: {"bits": 16 if x == m_exact else bits_bg, "group": 128} for x in lin}
    p[sa.EMB] = {"bits": 8, "group": 128}
    return p


def stage_e1(S):
    lin = S.W.linears
    n = np.array([S.W.n[m] for m in lin], np.float64)
    order = ranking(S.prev, lin, n, S.idx8)[: S.a.k]
    u7 = sc.mean_probe(S.prev["c1/uniform7@probe"])
    out = []
    for rank, i in enumerate(order):
        m = lin[i]
        r = S.evaluate(key_of(m), "e1", plan_e(lin, 7, m), "probe", extra={"rank": rank})
        out.append({"rank": rank, "matrix": m, "cost7_bg7": u7 - sc.mean_probe(r)})
        (S.out / "e1_costs.json").write_text(json.dumps(out, indent=1) + "\n")


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="e1")
    ap.add_argument("--prev", nargs="+", required=True)
    ap.add_argument("--idx8-sizes", required=True)
    ap.add_argument("--k", type=int, default=48)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    prev = sc.load_records(args.prev)
    sizes = json.loads(Path(args.idx8_sizes).read_text())["matrices"]
    if args.plan_only:
        lin = list(sizes)
        n = np.array([sizes[m]["n"] for m in lin], np.float64)
        idx8 = np.array([sizes[m]["bits"] for m in lin])
        order = ranking(prev, lin, n, idx8)[: args.k]
        c6 = sc.singles(prev, lin, 6)
        rows = [{"rank": r, "matrix": lin[i], "cost6": float(c6[i]), "n": int(n[i])} for r, i in enumerate(order)]
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "e_plan.json").write_text(json.dumps({"k": args.k, "order": rows}, indent=1) + "\n")
        for row in rows[:12]:
            print(row)
        return
    orig_init = sa.Session.__init__

    def init(self, a):
        orig_init(self, a)
        self.prev = prev
        self.idx8 = np.array([sizes[m]["bits"] for m in self.W.linears])

    sa.Session.__init__ = init
    sa.run(args, {"e1": stage_e1}, "SESSION E DONE")


if __name__ == "__main__":
    main()
