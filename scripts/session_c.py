"""Session C (protocol research/SESSION_C_PROTOCOL.md, predictions in PREDICTIONS.md § Session C): allocations between
5 and 7 bits per weight, where some matrices stay exact. Same harness as sessions A and B (scripts/session_a.py: two
fp32 copies, evals.jsonl, resumable by key), run on a CPU; probe sets only.

The exact tier is code 16 (the matrix is left in BF16). Its size is counted two ways:
  raw   16 bits per weight, as in session B;
  idx8  the matrix's lossless idx8 size (results/devbox/idx8_sizes/, estimated per matrix and scaled to the measured
        per-layer sizes; about 10.83 bits per weight).
Costs are session A's and B's measured bg16 single-matrix ΔKL (2-6 bits); 16 costs 0. Nothing is extrapolated.

Stages (``--stages``, in this order):
  c0  cross-device check: uniform RTN 6 on the probe sets against session B's GPU record (relative difference).
  c1  uniform RTN 7 and 8 (reference points of the uniform curve above 6 bits).
  c2  the allocations listed in ARMS, each with its additive-model prediction.
  c3  random controls (RANDOM_FOR): same tiers, size within 0.01 bpw, random placement.

``--plan-only`` computes the allocations and their predictions from the records alone (no model) and writes them to
``--out``/c_plan.json: the numbers committed with the predictions before the run.

    python scripts/session_c.py --prev results/rtx3090/session_a results/rtx3090/session_b \
        --idx8-sizes results/devbox/idx8_sizes/qwen3-0.6b-base.json --out results/desktop/session_c \
        --machine desktop --device cpu --workers 1 [--plan-only]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_a as sa

from mpq import alloc

PROBE = ("C1p", "C2")
log = sa.log
EXACT = 16

# (budget, tiers, accounting of the exact tier)
ARMS = [
    ("B5", (6, 5, 4), "raw"),
    ("B5", (16, 6, 5, 4), "idx8"),
    ("B6", (16, 6, 5), "raw"),
    ("B6", (16, 6, 5), "idx8"),
    ("B7", (16, 6, 5), "idx8"),
]
RANDOM_FOR = [("B6", (16, 6, 5), "idx8")]


def load_records(dirs) -> dict:
    out = {}
    for d in dirs:
        for line in (Path(d) / "evals.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


def mean_probe(r, metric: str = "mean_kl") -> float:
    """Mean of the two probe domains; ``metric`` "mean_kl" (all positions, sessions A-H) or, in records written after
    2026-10-23, "mean_kl_pos1" (positions 1-510), "mean_kl_pos0", "mean_kl_half2"."""
    return float(np.mean([r["domains"][d][metric] for d in PROBE]))


def singles(R: dict, lin, b: int) -> np.ndarray:
    """bg16 single-matrix ΔKL (mean of the two probe domains): session A at 2/3/4 bits, session B (b5) at 5/6."""
    if b in (2, 3, 4):
        base, fmt = "s2/bg16", "s2/bg16/{m}/{b}"
    elif b in (5, 6):
        base, fmt = "b5/bg16", "b5/bg16/{m}/{b}"
    else:
        raise KeyError(f"width {b} has no measured bg16 cost")
    z = mean_probe(R[base])
    return np.array([mean_probe(R[fmt.format(m=m, b=b)]) - z for m in lin])


def cost_table(R: dict, lin, tiers) -> np.ndarray:
    return np.stack([np.zeros(len(lin)) if b == EXACT else singles(R, lin, b) for b in tiers], axis=1)


def size_table(n, tiers, exact_bits=None) -> np.ndarray:
    """Session B's size model; with ``exact_bits`` the exact tier costs those bits instead of 16 per weight."""
    C = alloc.size_table(n, tiers)
    if exact_bits is not None and EXACT in tiers:
        C[:, list(tiers).index(EXACT)] = exact_bits
    return C


def budget_bits(n_lin: int, b: int) -> float:
    return n_lin * (b + (16 + b) / 128)


def arm_key(bname, tiers, acc) -> str:
    return f"c2/{bname}/t{'-'.join(map(str, tiers))}/{acc}"


def allocate_arm(R: dict, lin, n, idx8_bits, bname, tiers, acc) -> tuple[alloc.Allocation, np.ndarray, np.ndarray]:
    n = np.asarray(n, np.float64)
    Cs = cost_table(R, lin, tiers)
    C = size_table(n, tiers, idx8_bits if acc == "idx8" else None)
    return alloc.allocate(Cs, C, budget_bits(int(n.sum()), int(bname[1:])), tiers), Cs, C


def plan_arms(R: dict, lin, n, idx8_bits) -> dict:
    """Allocations of ARMS and their predictions (additive model: KL(s2/bg16) + Σ single costs)."""
    n = np.asarray(n, np.float64)
    base = mean_probe(R["s2/bg16"])
    out = {"base_probe_kl": base, "arms": {}}
    for b in (5, 6):
        out[f"uniform{b}_probe_kl_gpu"] = mean_probe(R[f"b1/uniform{b}@probe"])
        out[f"uniform{b}_predicted"] = base + float(singles(R, lin, b).sum())
    for bname, tiers, acc in ARMS:
        a, _, _ = allocate_arm(R, lin, n, idx8_bits, bname, tiers, acc)
        out["arms"][arm_key(bname, tiers, acc)] = {
            "bits": a.bits.tolist(),
            "matrices_per_tier": {str(t): int((a.bits == t).sum()) for t in tiers},
            "weight_share_per_tier": {str(t): float(n[a.bits == t].sum() / n.sum()) for t in tiers},
            "size_bits": a.size_bits,
            "budget_bits": budget_bits(int(n.sum()), int(bname[1:])),
            "bpw": a.size_bits / n.sum(),
            "objective": a.objective,
            "predicted_probe_kl": base + a.objective,
            "method": a.method,
        }
    return out


def stage_c0(S):
    r = S.evaluate("c0/uniform6@probe", "c0", sa.uniform_plan(S.W.linears, 6), "probe")
    g = S.prev["b1/uniform6@probe"]
    res = {d: {"cpu": r["domains"][d]["mean_kl"], "gpu": g["domains"][d]["mean_kl"]} for d in PROBE}
    for d in PROBE:
        res[d]["relative_difference"] = res[d]["cpu"] / res[d]["gpu"] - 1
    (S.out / "c0_cross_device.json").write_text(json.dumps(res, indent=1) + "\n")
    log(f"c0: {res}")


def stage_c1(S):
    for b in (7, 8):
        S.evaluate(f"c1/uniform{b}@probe", "c1", sa.uniform_plan(S.W.linears, b), "probe")


def _plan(S, bits) -> dict:
    p = {m: {"bits": int(b), "group": 128} for m, b in zip(S.W.linears, bits, strict=True)}
    p[sa.EMB] = {"bits": 8, "group": 128}
    return p


def _n(S) -> np.ndarray:
    return np.array([S.W.n[m] for m in S.W.linears], np.float64)


def stage_c2(S):
    record = {}
    base = mean_probe(S.prev["s2/bg16"])
    n = _n(S)
    for bname, tiers, acc in ARMS:
        a, _, _ = allocate_arm(S.prev, S.W.linears, n, S.idx8, bname, tiers, acc)
        key = arm_key(bname, tiers, acc)
        ex = {"size_bits": a.size_bits, "bpw": a.size_bits / n.sum(), "predicted_probe_kl": base + a.objective}
        record[key] = {"bits": a.bits.tolist(), **ex}
        S.evaluate(key, "c2", _plan(S, a.bits), "probe", extra=ex)
    (S.out / "c2_allocations.json").write_text(json.dumps(record, indent=1) + "\n")


def stage_c3(S):
    record = {}
    base = mean_probe(S.prev["s2/bg16"])
    n = _n(S)
    for bname, tiers, acc in RANDOM_FOR:
        a, Cs, C = allocate_arm(S.prev, S.W.linears, n, S.idx8, bname, tiers, acc)
        ra = alloc.random_alloc(a, C, n, 0, alloc.bpw_tolerance(int(n.sum()), 0.01), S=Cs)
        key = arm_key(bname, tiers, acc).replace("c2/", "c3/", 1) + "/random0"
        ex = {"size_bits": ra.size_bits, "bpw": ra.size_bits / n.sum(), "predicted_probe_kl": base + ra.objective}
        record[key] = {"bits": ra.bits.tolist(), **ex}
        S.evaluate(key, "c3", _plan(S, ra.bits), "probe", extra=ex)
    (S.out / "c3_random.json").write_text(json.dumps(record, indent=1) + "\n")


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="c0,c1,c2,c3")
    ap.add_argument("--prev", nargs="+", required=True, help="session A and B output dirs (read only)")
    ap.add_argument("--idx8-sizes", required=True)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    prev = load_records(args.prev)
    sizes = json.loads(Path(args.idx8_sizes).read_text())["matrices"]
    if args.plan_only:
        lin = list(sizes)
        plan = plan_arms(prev, lin, [sizes[m]["n"] for m in lin], np.array([sizes[m]["bits"] for m in lin]))
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "c_plan.json").write_text(json.dumps(plan, indent=1) + "\n")
        for k, v in plan["arms"].items():
            print(
                f"{k:24s} bpw {v['bpw']:.4f}  tiers {v['matrices_per_tier']}  predicted {v['predicted_probe_kl']:.5f}"
            )
        print({k: v for k, v in plan.items() if k != "arms"})
        return
    orig_init = sa.Session.__init__

    def init(self, a):
        orig_init(self, a)
        self.prev = prev
        self.idx8 = np.array([sizes[m]["bits"] for m in self.W.linears])

    sa.Session.__init__ = init
    sa.run(args, {"c0": stage_c0, "c1": stage_c1, "c2": stage_c2, "c3": stage_c3}, "SESSION C DONE")


if __name__ == "__main__":
    main()
