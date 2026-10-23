"""Step 3 (research/REVIEW_2026-10-23.md § 4; predictions in PREDICTIONS.md § Step 3): session G's allocation redone
for the KL over positions 1-510, the metric that excludes the prediction after one token (RESULTS.md § Session H).

Costs: session G's estimate (``session_g.est_costs``: each k-quant tier placed on the matrix's own RTN cost curve,
scaled by one factor per GGUF type fitted on session F's llama.cpp arms), with every input taken over positions 1-510:
the RTN 4/5/6 single costs from step 2 (``corrected_costs.json``), the uniform RTN 6/7/8 and llama.cpp arms from the
position split (``position_split_summary.json``). This is done by building records that carry the positions 1-510
values under "mean_kl" (``pos1_records``) and passing them to session G's unchanged functions.

  plan  check the estimate against the five session G arms (measured over positions 1-510), then the MILP at the
        sizes of Q8_0, Q6_K and Q5_K_M over three tier sets: k-exact (exact matrices at their idx8 size, an
        accounting), k-bf16 (exact matrices at 16 bits, a file llama.cpp runs today) and k-only (llama.cpp tiers).
  eval  evaluate the planned arms and llama.cpp's reference files in the harness (records carry the position split).

    python scripts/step3.py --stages plan --out results/desktop/step3 ...   (see main for the inputs)
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_a as sa
import session_b as sb
import session_c as sc
import session_g as sg

from mpq import alloc

N_POS = 511
SUMMARY_KEYS = {  # record key read by session_g -> position split arm
    "c0/uniform6@probe": "uniform:6",
    "c1/uniform7@probe": "uniform:7",
    "c1/uniform8@probe": "uniform:8",
    "f0/llama/Q8_0/emb-rtn8": "llama/Q8_0",
    "f0/llama/Q6_K/emb-rtn8": "llama/Q6_K",
    "f0/llama/Q5_K_M/emb-rtn8": "llama/Q5_K_M",
}
REFS = {"Q8_0": "llama/Q8_0", "Q6_K": "llama/Q6_K-imat", "Q5_K_M": "llama/Q5_K_M-imat"}
REF_DIRS = {"Q8_0": "Q8_0", "Q6_K": "Q6_K-imat", "Q5_K_M": "Q5_K_M-imat"}


def _set(r: dict, v: float) -> dict:
    """A copy of record ``r`` whose probe domains both hold ``v`` as "mean_kl" (so ``sc.mean_probe`` returns ``v``)."""
    r = copy.deepcopy(r)
    for d in sc.PROBE:
        r["domains"][d]["mean_kl"] = v
    return r


BASES = (("s2/bg16", (4,)), ("b5/bg16", (5, 6)))


def base_pos1(prev: dict, e0: float) -> dict:
    """Positions 1-510 KL of the bg16 bases of sessions A and B; their position 0 is step 0's BF16-linears arm."""
    return {k: (N_POS * sc.mean_probe(prev[k]) - e0) / (N_POS - 1) for k, _ in BASES}


def pos1_records(prev: dict, f_evals: dict, corr: dict, summary: dict, bases: dict) -> dict:
    """Records with the positions 1-510 value as "mean_kl", for the keys session G's cost functions read."""
    lin = corr["linears"]
    R = {}
    for base_key, bits in BASES:
        b1 = bases[base_key]
        R[base_key] = _set(prev[base_key], b1)
        for b in bits:
            c1 = corr["bits"][str(b)]["cost_pos1"]
            for i, m in enumerate(lin):
                k = f"{base_key}/{m}/{b}"
                R[k] = _set(prev[k], b1 + c1[i])
    for k, arm in SUMMARY_KEYS.items():
        src = prev.get(k) or f_evals[k]
        R[k] = _set(src, summary[arm]["pos1_510"])
    return R


def tier_costs(R, lin, err, factors) -> dict:
    curve = sg.rtn_cost_curve(R, lin)
    return {t: factors[sg.TYPE_OF[t]] * sg.est_costs(R, lin, err, a, curve) for t, (a, _) in sg.TIERS.items()}


def predict(base: float, S: dict, lin, tiers) -> float:
    return base + float(sum(0.0 if t == sg.EXACT else S[t][i] for i, t in enumerate(tiers)))


def make_plan(R, lin, n, idx8, err, budgets, factors) -> dict:
    n = np.asarray(n, np.float64)
    N = n.sum()
    base = sc.mean_probe(R["s2/bg16"])
    S_all = {sg.EXACT: np.zeros(len(lin))} | tier_costs(R, lin, err, factors)
    C_k = {t: n * b for t, (_, b) in sg.TIERS.items()}
    sets = {
        "k-exact": ((sg.EXACT, 80, 60, 50, 40), {sg.EXACT: np.asarray(idx8, np.float64)} | C_k),
        "k-bf16": ((sg.EXACT, 80, 60, 50, 40), {sg.EXACT: n * 16.0} | C_k),
        "k-only": ((80, 60, 50, 40), C_k),
    }
    out = {"metric": "positions 1-510", "factors": factors, "arms": {}}
    for s in sg.SIZES:
        B = budgets[s] * N
        for name, (tiers, C_all) in sets.items():
            if name == "k-only" and s == "Q8_0":
                continue  # only Q8_0 fits
            a = alloc.allocate(np.stack([S_all[t] for t in tiers], 1), np.stack([C_all[t] for t in tiers], 1), B, tiers)
            bits = a.bits.tolist()
            same = next((k for k, v in out["arms"].items() if k.startswith(f"s3/{s}/") and v["tiers"] == bits), None)
            out["arms"][f"s3/{s}/{name}"] = {
                "tiers": bits,
                "counts": {str(t): bits.count(t) for t in tiers},
                "bpw": a.size_bits / N,
                "predicted_pos1_kl": base + a.objective,
                "same_as": same,
            }
    return out


def validate(R, lin, err, factors, g_plan: dict, summary: dict) -> dict:
    """Predicted (this cost model) against measured positions 1-510 KL for session G's five arms."""
    base = sc.mean_probe(R["s2/bg16"])
    S = tier_costs(R, lin, err, factors)
    out = {}
    for k, v in g_plan["arms"].items():
        p = predict(base, S, lin, v["tiers"])
        m = summary[k]["pos1_510"]
        out[k] = {"predicted": p, "measured": m, "measured_over_predicted": m / p}
    return out


def stage_s3(S):
    P = json.loads((S.out / "s3_plan.json").read_text())
    for s, d in REF_DIRS.items():
        S.evaluate(f"s3ref/{REFS[s]}", "s3ref", sb.file_plan(S.W.linears, S.arms_dir / d, d, None), "probe")
    for key, v in P["arms"].items():
        if v["same_as"]:
            continue
        ex = {"bpw": v["bpw"], "predicted_pos1_kl": v["predicted_pos1_kl"]}
        S.evaluate(key, "s3", sg._plan_dict(S.W.linears, v["tiers"], S.arms_dir), "probe", extra=ex)


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="plan")
    ap.add_argument("--prev", nargs="+", required=True)
    ap.add_argument("--f-dir", required=True)
    ap.add_argument("--corrected", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--pos0", required=True)
    ap.add_argument("--g-plan", required=True)
    ap.add_argument("--errors", required=True)
    ap.add_argument("--idx8-sizes", required=True)
    ap.add_argument("--arms-dir", required=True)
    args = ap.parse_args()
    prev = sc.load_records(args.prev)
    f_evals = sc.load_records([args.f_dir])
    corr = json.loads(Path(args.corrected).read_text())
    summary = json.loads(Path(args.summary).read_text())
    e0 = json.loads(Path(args.pos0).read_text())["emb_only"]["probe32"]
    sizes = json.loads(Path(args.idx8_sizes).read_text())["matrices"]
    err = json.loads(Path(args.errors).read_text())["matrices"]
    man_f = json.loads((Path(args.f_dir) / "llamacpp.json").read_text())
    budgets = {
        t: json.loads((Path(args.f_dir) / "f_plan.json").read_text())["llama"][t]["linear_bpw"] for t in sg.SIZES
    }
    lin = list(sizes)
    assert lin == corr["linears"], "linear order differs between the idx8 sizes and the corrected costs"
    R = pos1_records(prev, f_evals, corr, summary, base_pos1(prev, e0))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.stages == "plan":
        R_f = {k: R[k] for k in SUMMARY_KEYS if k.startswith("f0/")}
        cal = sg.calibration(R, lin, err, R_f, man_f)
        V = validate(R, lin, err, cal["factors"], json.loads(Path(args.g_plan).read_text()), summary)
        P = make_plan(
            R, lin, [sizes[m]["n"] for m in lin], [sizes[m]["bits"] for m in lin], err, budgets, cal["factors"]
        )
        P["calibration"] = cal
        P["validation_session_g"] = V
        (out / "s3_plan.json").write_text(json.dumps(P, indent=1) + "\n")
        print("factors", cal["factors"])
        for k, v in V.items():
            print(f"validate {k:20s} predicted {v['predicted']:.6f} measured {v['measured']:.6f}")
        for k, v in P["arms"].items():
            print(
                f"{k:20s} bpw {v['bpw']:.4f} {v['counts']} predicted {v['predicted_pos1_kl']:.6f} same_as {v['same_as']}"
            )
        return
    orig_init = sa.Session.__init__

    def init(self, a):
        orig_init(self, a)
        self.arms_dir = Path(a.arms_dir)

    sa.Session.__init__ = init
    # stage "eval", not "s3": session_a.run skips a stage named s3 when --proxies is not given
    sa.run(args, {"eval": stage_s3}, "STEP 3 DONE")


if __name__ == "__main__":
    main()
