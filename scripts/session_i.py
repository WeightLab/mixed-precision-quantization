"""Session I (predictions in PREDICTIONS.md § Session I): the smallest allocation over llama.cpp's tiers whose
predicted probe KL is not above llama.cpp's own file, at three accuracy targets: Q8_0, Q6_K-imat, Q5_K_M-imat (their
harness KL measured in sessions F and G). Same tier costs as session G (estimated, x per-type factors from session F).

The MILP is session G's with size and cost swapped: minimise the size subject to sum of costs <= target - base.
Two tier sets, both files llama.cpp runs at their true size today:
  k-bf16  {exact, Q8_0, Q6_K, Q5_K, Q4_K}, exact matrices stored as BF16 (16 bits per weight)
  k-only  {Q8_0, Q6_K, Q5_K, Q4_K}
For reference only (not evaluated), ``info`` gives the same with exact matrices at their idx8 size (a size reached
after the idx8 container, research/STEP3_RUNTIME.md).

  i1  the arms in our harness (probe sets, RTN 8 g128 embedding), as session G.
Then scripts/session_h.py --plan i_plan.json builds the GGUF files and measures them in llama.cpp.

    python scripts/session_i.py --prev results/rtx3090/session_a results/rtx3090/session_b results/desktop/session_c \
        --f-dir results/desktop/session_f --g-dir results/desktop/session_g \
        --errors results/desktop/session_g/kquant_errors.json --arms-dir work/llamacpp_f \
        --idx8-sizes results/devbox/idx8_sizes/qwen3-0.6b-base.json \
        --out results/desktop/session_i --machine desktop --device cpu --workers 1 [--plan-only]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_a as sa
import session_c as sc
import session_g as sg

from mpq import alloc

EXACT = sg.EXACT
TARGETS = {"Q8_0": ("f", "f0/llama/Q8_0/emb-rtn8"), "Q6_K-imat": ("g", "g0/llama/Q6_K-imat/emb-rtn8")}
TARGETS["Q5_K_M-imat"] = ("g", "g0/llama/Q5_K_M-imat/emb-rtn8")
SETS = {"k-bf16": (EXACT, 80, 60, 50, 40), "k-only": (80, 60, 50, 40)}


def min_size(S, C, max_cost: float, tiers) -> alloc.Allocation:
    """Smallest total size with total cost <= max_cost: ``alloc.allocate`` with the two roles swapped."""
    a = alloc.allocate(C, S, max_cost, tiers)  # objective = total size, size_bits = total cost
    return alloc.Allocation(a.tiers, a.tier_idx, a.size_bits, a.objective, 0.0, a.method)


def plan(R, lin, n, idx8, err, targets: dict, factors: dict) -> dict:
    n = np.asarray(n, np.float64)
    N = n.sum()
    base = sc.mean_probe(R["s2/bg16"])
    curve = sg.rtn_cost_curve(R, lin)
    S_all = {EXACT: np.zeros(len(lin))} | {
        t: factors[sg.TYPE_OF[t]] * sg.est_costs(R, lin, err, a, curve) for t, (a, _) in sg.TIERS.items()
    }
    C_tier = {t: n * b for t, (_, b) in sg.TIERS.items()}
    out = {"targets": targets, "factors": factors, "arms": {}, "info": {}}
    for tgt, kl in targets.items():
        for name, tiers in SETS.items():
            for exact_cost, dest in (("bf16", "arms"), ("idx8", "info")):
                if dest == "info" and EXACT not in tiers:
                    continue
                C_all = C_tier | {EXACT: 16 * n if exact_cost == "bf16" else np.asarray(idx8, np.float64)}
                S = np.stack([S_all[t] for t in tiers], axis=1)
                C = np.stack([C_all[t] for t in tiers], axis=1)
                try:
                    a = min_size(S, C, kl - base, tiers)
                except alloc.Infeasible:
                    out[dest][f"i1/{tgt}/{name}"] = {"infeasible": True}
                    continue
                bits = a.bits.tolist()
                key = f"i1/{tgt}/{name}" if dest == "arms" else f"i1/{tgt}/k-idx8"
                out[dest][key] = {
                    "tiers": bits,
                    "counts": {str(t): bits.count(t) for t in tiers},
                    "bpw": a.size_bits / N,
                    "predicted_probe_kl": base + a.objective,
                    "target_kl": kl,
                } | ({"exact_bits": 16} if exact_cost == "bf16" and EXACT in tiers else {})
    mark_duplicates(out["arms"])
    return out


def mark_duplicates(arms: dict) -> None:
    """An arm whose tier list equals an earlier arm's, or that is all Q8_0 (llama.cpp's own Q8_0 file), is not
    evaluated again: it gets ``same_as``."""
    seen = {}
    for k, v in arms.items():
        if v.get("infeasible"):
            continue
        t = tuple(v["tiers"])
        if set(t) == {80}:
            v["same_as"] = "llama/Q8_0"
        elif t in seen:
            v["same_as"] = seen[t]
        else:
            seen[t] = k


def stage_i1(S):
    P = S.plan
    for key, v in P["arms"].items():
        if v.get("infeasible") or v.get("same_as"):
            continue
        ex = {"bpw": v["bpw"], "predicted_probe_kl": v["predicted_probe_kl"]}
        S.evaluate(key, "i1", sg._plan_dict(S.W.linears, v["tiers"], S.arms_dir), "probe", extra=ex)


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="i1")
    ap.add_argument("--prev", nargs="+", required=True)
    ap.add_argument("--f-dir", required=True)
    ap.add_argument("--g-dir", required=True)
    ap.add_argument("--errors", required=True)
    ap.add_argument("--arms-dir", required=True)
    ap.add_argument("--idx8-sizes", required=True)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    prev = sc.load_records(args.prev)
    sizes = json.loads(Path(args.idx8_sizes).read_text())["matrices"]
    err = json.loads(Path(args.errors).read_text())["matrices"]
    f_evals = sc.load_records([args.f_dir])
    g_evals = sc.load_records([args.g_dir])
    man_f = json.loads((Path(args.f_dir) / "llamacpp.json").read_text())
    lin = list(sizes)  # model order (session G's g_plan.json was built on the same list and matched the run)
    cal = sg.calibration(prev, lin, err, f_evals, man_f)
    ev = {"f": f_evals, "g": g_evals}
    targets = {t: sc.mean_probe(ev[s][k]) for t, (s, k) in TARGETS.items()}
    n = [sizes[m]["n"] for m in lin]
    P = plan(prev, lin, n, np.array([sizes[m]["bits"] for m in lin]), err, targets, cal["factors"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.plan_only:
        (out / "i_plan.json").write_text(json.dumps(P, indent=1) + "\n")
        for d in ("arms", "info"):
            for k, v in P[d].items():
                if v.get("infeasible"):
                    print(f"{d} {k:24s} infeasible")
                else:
                    print(
                        f"{d} {k:24s} bpw {v['bpw']:.4f} {v['counts']} predicted {v['predicted_probe_kl']:.5f} "
                        f"target {v['target_kl']:.5f}"
                    )
        return
    old = out / "i_plan.json"
    if old.exists():  # the committed plan (written before the predictions) must be what this run evaluates
        prev_arms = json.loads(old.read_text())["arms"]
        if {k: v.get("tiers") for k, v in prev_arms.items()} != {k: v.get("tiers") for k, v in P["arms"].items()}:
            raise SystemExit("recomputed plan differs from the committed i_plan.json")
    orig_init = sa.Session.__init__

    def init(self, a):
        orig_init(self, a)
        if list(self.W.linears) != lin:
            raise SystemExit("model order differs from the idx8 sizes order the plan used")
        self.plan = P
        self.arms_dir = Path(a.arms_dir)

    sa.Session.__init__ = init
    sa.run(args, {"i1": stage_i1}, "SESSION I DONE")


if __name__ == "__main__":
    main()
