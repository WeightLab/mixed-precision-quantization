"""Session K (plan research/SESSION_K_PLAN.md; predictions in PREDICTIONS.md § Session K): step 3 redone with measured
k-quant costs instead of session G's estimates (RESULTS.md § Step 3: the Q6_K-size arms came out 1.33 times their
estimated prediction; § Session S: with measured costs the additive model predicted allocations to 0.97-1.04).
Qwen3-0.6B-Base on the desktop GPU (``--ref-cache --pos-chunk``, RESULTS.md § GPU validation); probe sets; every cost
and comparison over positions 1-510 (``mean_kl_pos1``). k-quant tiers are llama.cpp's dequantized tensors of session G
(``--arms-dir``: Q8_0, and Q6_K, Q5_K_S, Q4_K_S "pure" files with the imatrix), as in step 3.

  measure  bg16 base, the four pure tier arms (all linears at one tier), llama.cpp's reference files at the three
           sizes, and the bg16 single-matrix cost of every linear at every tier (one linear at the tier, the rest BF16).
  plan     (no model) MILP over the measured costs at the sizes of Q8_0, Q6_K and Q5_K_M with the tier sets of step 3
           (k-exact: exact matrices at their idx8 size; k-bf16: at 16 bits; k-only: no exact tier); the same cost model
           applied to the arms of session G and step 3, whose KL is measured; and step 3's estimated costs per matrix
           (``--step3-inputs``) for comparison. Writes ``k_plan.json``.
  eval     evaluate the planned arms.
  gguf-plan (no model) ``k_gguf_plan.json``: the planned arms llama.cpp can run at their planned size (GGUF_ARMS: no
           exact matrix, or exact matrices counted at 16 bits), for scripts/session_h.py (``exact_bits`` 16 on the
           k-bf16 arms, as session I's BF16 arms).
  iso-plan (no model) ``k_iso_plan.json``: the reverse question, the smallest size at which the allocation matches
           llama.cpp's error. For each llama.cpp file and a tier set llama.cpp runs (ISO_SETS), the smallest budget
           (bisection, 1e-4 bits per weight) whose MILP allocation has a predicted KL over positions 1-510 at most
           ISO_FRACTIONS times the file's measured probe KL.
  iso      evaluate the iso arms on the probe sets and, as stage heldout does, on E1, E2, E3.
  ladder-plan (no model) ``k_ladder_plan.json``: (1) from every linear at Q8_0, the k matrices with the lowest
           measured cost increase per weight from Q8_0 to Q6_K moved to Q6_K (LADDER_K), and LADDER_RANDOM matrices
           drawn at random (seed 0) as a control; (2) in the Q6_K-size k-only arm, one matrix at a time set to BF16:
           the PROMOTE_LOW matrices with the lowest measured cost at their tier, and as a control the one with the
           highest among those not at Q8_0. Predictions from the additive model.
  ladder   evaluate the ladder arms on the probe sets and on E1, E2, E3.
  q4-ref   llama.cpp's Q4_K_M file with the imatrix (``Q4_K_M-imat`` in --arms-dir, scripts/prep_baselines.py
           llamacpp --types Q4_K_M) on the probe sets and on E1, E2, E3.
  q4-plan  (no model) ``k_q4_plan.json``: the plan stage at the size of that file (linear bpw from --q4-manifest),
           and ``k_q4_gguf_plan.json`` with its runnable arms.
  q4-eval  the Q4_K_M-size arms on the probe sets and on E1, E2, E3.
  r7-measure  uniform RTN 6, 7, 8 g128 (``k/rtn{b}``, to compare the harness quantizer with llama.cpp's types at the
           same bits) and the bg16 single-matrix cost of every linear at RTN 7 (``k/bg16/{m}/7``).
  r7-plan  (no model) ``k_r7_plan.json``: allocations with an RTN 7 tier added to llama.cpp's (a stand-in for a 7-bit
           type llama.cpp does not have), at the Q8_0 and Q6_K sizes, and the smallest sizes at f = 0.90 and 1.00 of
           Q8_0's probe KL; the 7-bit tier at its real size (R7_BITS) and, for one arm, at 7.5625 bits per weight
           (Q6_K's overhead on 7-bit codes).
  r7-eval  the r7 arms on the probe sets and on E1, E2, E3.
  heldout  the planned arms, llama.cpp's three files and the bg16 base on the held-out sets E1, E2, E3 (128 + 128 + 64
           sequences, none used for the costs or the imatrix), in blocks of 32 sequences: one block's reference
           log-probs (9.94 GB) are built, every arm is scored on it, and the next block replaces it. Records
           ``kh/{arm}/{set}/{block}``; ``merge_heldout`` joins the blocks.

    python scripts/session_k.py --stages measure --out results/desktop/session_k --arms-dir work/llamacpp_f \
        --machine desktop --device cuda --ref-cache --pos-chunk 128 --batch 1 --workers 1
    python scripts/session_k.py --stages plan --out results/desktop/session_k --step3-inputs (see main)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_a as sa
import session_b as sb
import session_g as sg
import step3

from mpq import alloc

PROBE = ("C1p", "C2")
METRIC = "mean_kl_pos1"
EXACT = sg.EXACT
TIERS = tuple(sg.TIERS)  # 80, 60, 50, 40
BASE = "k/bg16"
SETS = {
    "k-exact": (EXACT, *TIERS),
    "k-bf16": (EXACT, *TIERS),
    "k-only": TIERS,
}


def mean_probe(r, metric: str = METRIC) -> float:
    return float(np.mean([r["domains"][d][metric] for d in PROBE]))


def single_key(m: str, t: int) -> str:
    return f"{BASE}/{m}/{t}"


def pure_key(t: int) -> str:
    return f"k/pure/{t}"


Q4 = "Q4_K_M"
REFS = step3.REFS | {Q4: "llama/Q4_K_M-imat"}
REF_DIRS = step3.REF_DIRS | {Q4: "Q4_K_M-imat"}


def ref_key(size: str) -> str:
    return f"k/ref/{REFS[size]}"


def costs(R: dict, lin, t: int) -> np.ndarray:
    """Measured increase over the bg16 base when one matrix is at tier t and the rest BF16; 0 for the exact tier."""
    if t == EXACT:
        return np.zeros(len(lin))
    z = mean_probe(R[BASE])
    return np.array([mean_probe(R[single_key(m, t)]) - z for m in lin])


R7 = 7  # RTN 7 g128 asymmetric (harness quantizer): 7 bits + fp16 scale and 7-bit zero per 128 weights
R7_BITS = 7 + (16 + 7) / 128
BITS = {t: sg.TIERS[t][1] for t in TIERS} | {R7: R7_BITS}


def size_bits(n, idx8, tiers, exact: str, bits: dict | None = None) -> np.ndarray:
    """Bits per matrix and tier: k-quants at their llama.cpp bits per weight (RTN 7 at R7_BITS), exact at idx8 size
    or 16 bits; ``bits`` overrides the bits per weight of a tier."""
    n = np.asarray(n, np.float64)
    b = BITS | (bits or {})
    cols = []
    for t in tiers:
        if t == EXACT:
            cols.append(np.asarray(idx8, np.float64) if exact == "idx8" else 16.0 * n)
        else:
            cols.append(n * b[t])
    return np.stack(cols, 1)


def predict(R: dict, lin, tiers_per_matrix) -> float:
    """Additive prediction: bg16 base + the measured cost of each matrix at its tier."""
    C = {t: costs(R, lin, t) for t in {int(t) for t in tiers_per_matrix}}
    return mean_probe(R[BASE]) + float(sum(C[int(t)][i] for i, t in enumerate(tiers_per_matrix)))


def make_plan(R: dict, lin, n, idx8, budgets: dict, sizes=sg.SIZES) -> dict:
    n = np.asarray(n, np.float64)
    base = mean_probe(R[BASE])
    out = {"metric": "positions 1-510", "base_pos1": base, "arms": {}}
    for s in sizes:
        for name, tiers in SETS.items():
            if name == "k-only" and s == "Q8_0":
                continue  # only Q8_0 fits
            S = np.stack([costs(R, lin, t) for t in tiers], 1)
            C = size_bits(n, idx8, tiers, "idx8" if name == "k-exact" else "bf16")
            a = alloc.allocate(S, C, budgets[s] * n.sum(), tiers)
            bits = a.bits.tolist()
            same = next((k for k, v in out["arms"].items() if k.startswith(f"k/{s}/") and v["tiers"] == bits), None)
            out["arms"][f"k/{s}/{name}"] = {
                "tiers": bits,
                "counts": {str(t): bits.count(t) for t in tiers},
                "bpw": a.size_bits / n.sum(),
                "predicted_pos1": base + a.objective,
                "same_as": same,
            }
    return out


def stage_measure(S):
    lin = S.W.linears
    emb = {sa.EMB: {"bits": 8, "group": 128}}
    S.evaluate(BASE, "measure", emb, "probe")
    for t in TIERS:
        S.evaluate(pure_key(t), "measure", sg._plan_dict(lin, [t] * len(lin), S.arms_dir), "probe")
    for s, d in step3.REF_DIRS.items():
        S.evaluate(ref_key(s), "measure", sb.file_plan(lin, S.arms_dir / d, d, None), "probe")
    for t in TIERS:
        a = sg.TIERS[t][0]
        for m in lin:
            S.evaluate(single_key(m, t), "measure", emb | {m: {"file": str(S.arms_dir / a / f"{m}.npy"), "label": a}})


def stage_eval(S):
    P = json.loads((S.out / "k_plan.json").read_text())
    for k, v in P["arms"].items():
        if v["same_as"]:
            continue
        ex = {"bpw": v["bpw"], "predicted_pos1": v["predicted_pos1"]}
        S.evaluate(k, "eval", sg._plan_dict(S.W.linears, v["tiers"], S.arms_dir), "probe", extra=ex)


GGUF_ARMS = ("k/Q8_0/k-bf16", "k/Q6_K/k-bf16", "k/Q6_K/k-only", "k/Q5_K_M/k-exact")


def gguf_plan(P: dict, keys=GGUF_ARMS) -> dict:
    arms = {}
    for k in keys:
        v = dict(P["arms"][k])
        assert not v["same_as"], k
        if k.endswith("/k-bf16"):
            v["exact_bits"] = 16
        elif EXACT in v["tiers"]:
            raise ValueError(f"{k}: exact matrices counted at their idx8 size; the GGUF would be larger than planned")
        arms[k] = v
    return {"source": "k_plan.json", "arms": arms}


ISO_SETS = {"Q8_0": "k-bf16", "Q6_K": "k-only", "Q5_K_M": "k-only"}  # k-only cannot go below Q8_0's KL under 8.5 bits
ISO_FRACTIONS = (0.90, 0.95, 1.00)


def iso_budget(
    R: dict, lin, n, idx8, tiers, exact: str, target: float, lo: float, hi: float, tol: float = 1e-4, bits=None
):
    """Smallest budget in bits per linear weight, within ``tol``, in [lo, hi] whose allocation's predicted KL
    (base + objective) is at most ``target``; None when even ``hi`` misses it. Returns (bpw budget, allocation)."""
    n = np.asarray(n, np.float64)
    S = np.stack([costs(R, lin, t) for t in tiers], 1)
    C = size_bits(n, idx8, tiers, exact, bits)
    base = mean_probe(R[BASE])

    def fit(b):
        a = alloc.allocate(S, C, b * n.sum(), tiers)
        return a, base + a.objective <= target

    best = fit(hi)
    if not best[1]:
        return None
    best = (hi, best[0])
    a, ok = fit(lo)
    if ok:
        return lo, a
    while hi - lo > tol:
        mid = (lo + hi) / 2
        a, ok = fit(mid)
        if ok:
            hi, best = mid, (mid, a)
        else:
            lo = mid
    return best


def iso_plan(R: dict, lin, n, idx8, budgets: dict, refs: dict) -> dict:
    """``refs``: measured probe KL (positions 1-510) of llama.cpp's file at each size."""
    n = np.asarray(n, np.float64)
    base = mean_probe(R[BASE])
    out = {"metric": "positions 1-510", "fractions": list(ISO_FRACTIONS), "arms": {}}
    for s, name in ISO_SETS.items():
        tiers = SETS[name]
        lo = min(sg.TIERS[t][1] for t in TIERS)
        for f in ISO_FRACTIONS:
            r = iso_budget(R, lin, n, idx8, tiers, "idx8" if name == "k-exact" else "bf16", f * refs[s], lo, budgets[s])
            key = f"ki/{s}/{name}/{f:.2f}"
            if r is None:
                out["arms"][key] = {"infeasible": True, "target": f * refs[s]}
                continue
            b, a = r
            bits = a.bits.tolist()
            out["arms"][key] = {
                "tiers": bits,
                "counts": {str(t): bits.count(t) for t in tiers},
                "budget_bpw": b,
                "bpw": a.size_bits / n.sum(),
                "llama_bpw": budgets[s],
                "bpw_over_llama": a.size_bits / n.sum() / budgets[s],
                "target": f * refs[s],
                "llama_pos1": refs[s],
                "predicted_pos1": base + a.objective,
                "same_as": None,
            }
            if name == "k-bf16":
                out["arms"][key]["exact_bits"] = 16
    return out


LADDER_K = (20, 49, 98)
LADDER_RANDOM = 49
PROMOTE_FROM = "k/Q6_K/k-only"
PROMOTE_LOW = 3


def ladder_plan(R: dict, lin, n, P: dict) -> dict:
    n = np.asarray(n, np.float64)
    c = {t: costs(R, lin, t) for t in (EXACT, *TIERS)}
    d = (c[60] - c[80]) / n
    order = np.argsort(d, kind="stable")
    arms = {}

    def arm(key, tiers, **extra):
        size = sum(n[i] * (16.0 if t == EXACT else sg.TIERS[t][1]) for i, t in enumerate(tiers))
        arms[key] = {"tiers": list(map(int, tiers)), "bpw": size / n.sum(), "predicted_pos1": predict(R, lin, tiers)}
        arms[key] |= extra

    for k in LADDER_K:
        t = [80] * len(lin)
        for i in order[:k]:
            t[i] = 60
        arm(f"kl/q8to6/{k}", t, moved=[lin[i] for i in order[:k]])
    rnd = np.random.default_rng(0).choice(len(lin), LADDER_RANDOM, replace=False)
    t = [80] * len(lin)
    for i in rnd:
        t[i] = 60
    arm(f"kl/q8to6/{LADDER_RANDOM}/random0", t, moved=[lin[i] for i in sorted(rnd)])
    base = P["arms"][PROMOTE_FROM]["tiers"]
    own = np.array([c[t][i] for i, t in enumerate(base)])
    cand = [i for i, t in enumerate(base) if t not in (EXACT, 80)]
    low = sorted(cand, key=lambda i: own[i])[:PROMOTE_LOW]
    high = max(cand, key=lambda i: own[i])
    for role, i in [*(("low", i) for i in low), ("high", high)]:
        t = list(base)
        t[i] = EXACT
        arm(f"kp/{role}/{lin[i]}", t, matrix=lin[i], from_tier=int(base[i]), own_cost=float(own[i]))
    return {
        "from_arm": PROMOTE_FROM,
        "from_tiers": list(base),
        "from_predicted_pos1": predict(R, lin, base),
        "arms": arms,
    }


def stage_ladder(S):
    P = json.loads((S.out / "k_ladder_plan.json").read_text())
    plans = {k: sg._plan_dict(S.W.linears, v["tiers"], S.arms_dir) for k, v in P["arms"].items()}
    for k, p in plans.items():
        v = P["arms"][k]
        S.evaluate(k, "ladder", p, "probe", extra={"bpw": v["bpw"], "predicted_pos1": v["predicted_pos1"]})
    heldout(S, plans | {PROMOTE_FROM: sg._plan_dict(S.W.linears, P["from_tiers"], S.arms_dir)})


R7_SETS = {"k-bf16+7": (EXACT, 80, R7, 60, 50, 40), "k-only+7": (80, R7, 60, 50, 40)}
Q7K_BITS = 7.5625


def r7_plan(R: dict, lin, n, idx8, budgets: dict, refs: dict) -> dict:
    n = np.asarray(n, np.float64)
    base = mean_probe(R[BASE])
    out = {"metric": "positions 1-510", "r7_bits": R7_BITS, "arms": {}}

    def put(key, a, tiers, budget, **extra):
        bits = a.bits.tolist()
        out["arms"][key] = {
            "tiers": bits,
            "counts": {str(t): bits.count(t) for t in tiers},
            "budget_bpw": budget,
            "bpw": a.size_bits / n.sum(),
            "predicted_pos1": base + a.objective,
            "same_as": next((k for k, v in out["arms"].items() if v["tiers"] == bits), None),
        } | extra

    for s, sets in (("Q8_0", R7_SETS), ("Q6_K", {"k-only+7": R7_SETS["k-only+7"]})):
        for name, tiers in sets.items():
            S = np.stack([costs(R, lin, t) for t in tiers], 1)
            C = size_bits(n, idx8, tiers, "bf16")
            put(f"k7/{s}/{name}", alloc.allocate(S, C, budgets[s] * n.sum(), tiers), tiers, budgets[s])
    tiers = R7_SETS["k-only+7"]
    S = np.stack([costs(R, lin, t) for t in tiers], 1)
    # the 7-bit tier counted at Q7K_BITS: bpw is the size with that accounting
    C = size_bits(n, idx8, tiers, "bf16", {R7: Q7K_BITS})
    put("k7/Q8_0/k-only+7/q7k", alloc.allocate(S, C, budgets["Q8_0"] * n.sum(), tiers), tiers, budgets["Q8_0"])
    out["arms"]["k7/Q8_0/k-only+7/q7k"]["r7_bits"] = Q7K_BITS
    for f in (0.90, 1.00):
        r = iso_budget(R, lin, n, idx8, tiers, "bf16", f * refs["Q8_0"], min(BITS[t] for t in tiers), budgets["Q8_0"])
        if r is not None:
            k = f"k7i/Q8_0/k-only+7/{f:.2f}"
            put(k, r[1], tiers, r[0], target=f * refs["Q8_0"])
            out["arms"][k]["bpw_over_llama"] = out["arms"][k]["bpw"] / budgets["Q8_0"]
    return out


def r7_plan_dict(lin, tiers, arms_dir: Path) -> dict:
    p = sg._plan_dict(lin, [80 if t == R7 else t for t in tiers], arms_dir)
    for m, t in zip(lin, tiers, strict=True):
        if t == R7:
            p[m] = {"bits": R7, "group": 128}
    return p


def stage_r7_measure(S):
    for b in (6, R7, 8):
        S.evaluate(f"k/rtn{b}", "r7-measure", sa.uniform_plan(S.W.linears, b), "probe")
    for m in S.W.linears:
        S.evaluate(single_key(m, R7), "r7-measure", {sa.EMB: {"bits": 8, "group": 128}, m: {"bits": R7, "group": 128}})


def stage_r7_eval(S):
    P = json.loads((S.out / "k_r7_plan.json").read_text())
    plans = {}
    for k, v in P["arms"].items():
        if v["same_as"]:
            continue
        plans[k] = r7_plan_dict(S.W.linears, v["tiers"], S.arms_dir)
        S.evaluate(k, "r7-eval", plans[k], "probe", extra={"bpw": v["bpw"], "predicted_pos1": v["predicted_pos1"]})
    heldout(S, plans)


HELDOUT_BLOCK = 32


def heldout_key(arm: str, dom: str, i: int) -> str:
    return f"kh/{arm}/{dom}/{i}"


def heldout_plans(P: dict, lin, arms_dir: Path) -> dict:
    """Arm key -> plan: the bg16 base, llama.cpp's files at the three sizes, the distinct planned arms."""
    plans = {BASE: {sa.EMB: {"bits": 8, "group": 128}}}
    for s, d in step3.REF_DIRS.items():
        plans[ref_key(s)] = sb.file_plan(lin, arms_dir / d, d, None)
    for k, v in P["arms"].items():
        if not v["same_as"]:
            plans[k] = sg._plan_dict(lin, v["tiers"], arms_dir)
    return plans


def stage_q4_ref(S):
    lin = S.W.linears
    p = sb.file_plan(lin, S.arms_dir / REF_DIRS[Q4], REF_DIRS[Q4], None)
    S.evaluate(ref_key(Q4), "q4-ref", p, "probe")
    heldout(S, {ref_key(Q4): p})


def q4_gguf_keys(P: dict) -> list[str]:
    """The Q4_K_M-size arms llama.cpp runs at their planned size: k-bf16 and k-only, and k-exact when it has no exact
    matrix; arms equal to another are left out."""
    keys = []
    for k, v in P["arms"].items():
        if v["same_as"] or not k.startswith(f"k/{Q4}/"):
            continue
        if k.endswith("/k-exact") and EXACT in v["tiers"]:
            continue
        keys.append(k)
    return keys


def stage_q4_eval(S):
    P = json.loads((S.out / "k_q4_plan.json").read_text())
    plans = {}
    for k, v in P["arms"].items():
        if v["same_as"]:
            continue
        plans[k] = sg._plan_dict(S.W.linears, v["tiers"], S.arms_dir)
        S.evaluate(k, "q4-eval", plans[k], "probe", extra={"bpw": v["bpw"], "predicted_pos1": v["predicted_pos1"]})
    heldout(S, plans)


def stage_heldout(S):
    heldout(S, heldout_plans(json.loads((S.out / "k_plan.json").read_text()), S.W.linears, S.arms_dir))


def iso_plans(P: dict, lin, arms_dir: Path) -> dict:
    return {k: sg._plan_dict(lin, v["tiers"], arms_dir) for k, v in P["arms"].items() if not v.get("infeasible")}


def stage_iso(S):
    P = json.loads((S.out / "k_iso_plan.json").read_text())
    plans = iso_plans(P, S.W.linears, S.arms_dir)
    for k, p in plans.items():
        v = P["arms"][k]
        S.evaluate(k, "iso", p, "probe", extra={"bpw": v["bpw"], "predicted_pos1": v["predicted_pos1"]})
    heldout(S, plans)


def heldout(S, plans: dict):
    for dom, ids in S.sets["full"].items():
        for i, s in enumerate(range(0, len(ids), HELDOUT_BLOCK)):
            todo = [k for k in plans if not S.rec.has(heldout_key(k, dom, i))]
            if not todo:
                continue
            S.ref_lp.pop("heldout", None)  # the previous block's reference; evaluate builds this block's
            S.sets["heldout"] = {dom: ids[s : s + HELDOUT_BLOCK]}
            for k in todo:
                S.evaluate(heldout_key(k, dom, i), "heldout", plans[k], "heldout", extra={"first_seq": s}, tokens=False)
    S.ref_lp.pop("heldout", None)


def merge_heldout(R: dict, arm: str, sets=("E1", "E2", "E3"), metric: str = "kl_seq_pos1") -> dict:
    """Per set: the per-sequence values of ``metric`` over all blocks in sequence order, and their mean."""
    out = {}
    for dom in sets:
        blocks = sorted((r for k, r in R.items() if k.startswith(f"kh/{arm}/{dom}/")), key=lambda r: r["first_seq"])
        x = np.concatenate([r["domains"][dom][metric] for r in blocks])
        out[dom] = {"n_seq": len(x), metric: x, "mean": float(x.mean())}
    return out


def load_records(d: Path) -> dict:
    R = {}
    for line in (d / "evals.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            R[r["key"]] = r
    return R


def step3_estimates(a, lin) -> dict:
    """Step 3's estimated cost per matrix and tier (positions 1-510), rebuilt from step 3's inputs."""
    prev = sa_load(a.prev)
    f_evals = sa_load([a.f_dir])
    corr = json.loads(Path(a.corrected).read_text())
    summary = json.loads(Path(a.summary).read_text())
    e0 = json.loads(Path(a.pos0).read_text())["emb_only"]["probe32"]
    err = json.loads(Path(a.errors).read_text())["matrices"]
    factors = json.loads(Path(a.step3_plan).read_text())["factors"]
    R = step3.pos1_records(prev, f_evals, corr, summary, step3.base_pos1(prev, e0))
    S = step3.tier_costs(R, lin, err, factors)
    return {"base_pos1": step3.sc.mean_probe(R["s2/bg16"]), "costs": {str(t): S[t].tolist() for t in TIERS}}


def sa_load(dirs) -> dict:
    return step3.sc.load_records(dirs)


# the stages that load the model (the others run inside main without it)
STAGES = {
    "measure": stage_measure,
    "eval": stage_eval,
    "heldout": stage_heldout,
    "iso": stage_iso,
    "ladder": stage_ladder,
    "q4-ref": stage_q4_ref,
    "q4-eval": stage_q4_eval,
    "r7-measure": stage_r7_measure,
    "r7-eval": stage_r7_eval,
}


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="measure")
    ap.add_argument("--arms-dir")
    ap.add_argument("--idx8-sizes", default="results/devbox/idx8_sizes/qwen3-0.6b-base.json")
    ap.add_argument("--f-dir", default="results/desktop/session_f")
    ap.add_argument("--g-plan", default="results/desktop/session_g/g_plan.json")
    ap.add_argument("--step3-plan", default="results/desktop/step3/s3_plan.json")
    ap.add_argument("--summary", default="results/desktop/session_h/position_split_summary.json")
    ap.add_argument(
        "--prev",
        nargs="+",
        default=["results/rtx3090/session_a", "results/rtx3090/session_b", "results/desktop/session_c"],
    )
    ap.add_argument("--corrected", default="results/desktop/step2/corrected_costs.json")
    ap.add_argument("--pos0", default="results/desktop/step0/pos0_tiers.json")
    ap.add_argument("--q4-manifest", default="results/desktop/session_k/q4_prep/llamacpp.json")
    ap.add_argument("--errors", default="results/desktop/session_g/kquant_errors.json")
    args = ap.parse_args()
    out = Path(args.out)
    if args.stages == "iso-plan":
        sizes = json.loads(Path(args.idx8_sizes).read_text())["matrices"]
        lin = list(sizes)
        R = load_records(out)
        fplan = json.loads((Path(args.f_dir) / "f_plan.json").read_text())
        budgets = {t: fplan["llama"][t]["linear_bpw"] for t in sg.SIZES}
        refs = {s: mean_probe(R[ref_key(s)]) for s in step3.REFS}
        n = [sizes[m]["n"] for m in lin]
        I = iso_plan(R, lin, n, [sizes[m]["bits"] for m in lin], budgets, refs)
        (out / "k_iso_plan.json").write_text(json.dumps(I, indent=1) + "\n")
        for k, v in I["arms"].items():
            print(k, {x: v[x] for x in ("counts", "bpw", "bpw_over_llama", "predicted_pos1", "target") if x in v})
        return
    if args.stages == "r7-plan":
        sizes = json.loads(Path(args.idx8_sizes).read_text())["matrices"]
        lin = list(sizes)
        R = load_records(out)
        fplan = json.loads((Path(args.f_dir) / "f_plan.json").read_text())
        budgets = {t: fplan["llama"][t]["linear_bpw"] for t in sg.SIZES}
        refs = {s: mean_probe(R[ref_key(s)]) for s in step3.REFS}
        P = r7_plan(R, lin, [sizes[m]["n"] for m in lin], [sizes[m]["bits"] for m in lin], budgets, refs)
        (out / "k_r7_plan.json").write_text(json.dumps(P, indent=1) + "\n")
        for k, v in P["arms"].items():
            print(k, v["counts"], v["bpw"], v["predicted_pos1"], v["same_as"], v.get("bpw_over_llama", ""))
        return
    if args.stages == "q4-plan":
        sizes = json.loads(Path(args.idx8_sizes).read_text())["matrices"]
        lin = list(sizes)
        n = [sizes[m]["n"] for m in lin]
        man = json.loads(Path(args.q4_manifest).read_text())["arms"][REF_DIRS[Q4]]
        b = man["bpw"]
        f32 = b["by_type"].get("F32", {}).get("bytes", 0) * 8
        budget = (b["bpw_nonemb"] * b["n_nonemb"] - f32) / sum(n)  # as session_f.linear_bpw
        R = load_records(out)
        P = make_plan(R, lin, n, [sizes[m]["bits"] for m in lin], {Q4: budget}, sizes=(Q4,))
        P["llama_linear_bpw"] = budget
        P["llama_pos1"] = mean_probe(R[ref_key(Q4)])
        (out / "k_q4_plan.json").write_text(json.dumps(P, indent=1) + "\n")
        G = gguf_plan(P, q4_gguf_keys(P))
        (out / "k_q4_gguf_plan.json").write_text(json.dumps(G, indent=1) + "\n")
        print("budget", budget, "llama pos1", P["llama_pos1"])
        for k, v in P["arms"].items():
            print(
                k,
                v["counts"],
                round(v["bpw"], 4),
                v["predicted_pos1"],
                v["predicted_pos1"] / P["llama_pos1"],
                v["same_as"],
            )
        print("gguf", list(G["arms"]))
        return
    if args.stages == "ladder-plan":
        sizes = json.loads(Path(args.idx8_sizes).read_text())["matrices"]
        lin = list(sizes)
        L = ladder_plan(
            load_records(out), lin, [sizes[m]["n"] for m in lin], json.loads((out / "k_plan.json").read_text())
        )
        (out / "k_ladder_plan.json").write_text(json.dumps(L, indent=1) + "\n")
        for k, v in L["arms"].items():
            print(k, round(v["bpw"], 4), v["predicted_pos1"], v.get("from_tier", ""), v.get("own_cost", ""))
        return
    if args.stages == "gguf-plan":
        G = gguf_plan(json.loads((out / "k_plan.json").read_text()))
        (out / "k_gguf_plan.json").write_text(json.dumps(G, indent=1) + "\n")
        print({k: (v["counts"], v["bpw"]) for k, v in G["arms"].items()})
        return
    if args.stages == "plan":
        R = load_records(out)
        sizes = json.loads(Path(args.idx8_sizes).read_text())["matrices"]
        lin = list(sizes)
        n = [sizes[m]["n"] for m in lin]
        fplan = json.loads((Path(args.f_dir) / "f_plan.json").read_text())
        budgets = {t: fplan["llama"][t]["linear_bpw"] for t in sg.SIZES}
        P = make_plan(R, lin, n, [sizes[m]["bits"] for m in lin], budgets)
        summary = json.loads(Path(args.summary).read_text())
        step3_dir = Path(args.step3_plan).parent
        s3m = load_records(step3_dir)
        P["validation"] = {}
        for k, v in json.loads(Path(args.g_plan).read_text())["arms"].items():
            p = predict(R, lin, v["tiers"])
            P["validation"][k] = {"predicted": p, "measured": summary[k]["pos1_510"]}
        for k, v in json.loads(Path(args.step3_plan).read_text())["arms"].items():
            if v["same_as"]:
                continue
            P["validation"][k] = {"predicted": predict(R, lin, v["tiers"]), "measured": mean_probe(s3m[k])}
        for v in P["validation"].values():
            v["measured_over_predicted"] = v["measured"] / v["predicted"]
        P["pure"] = {
            str(t): {"measured": mean_probe(R[pure_key(t)]), "predicted": predict(R, lin, [t] * len(lin))}
            for t in TIERS
        }
        P["step3_estimates"] = step3_estimates(args, lin)
        (out / "k_plan.json").write_text(json.dumps(P, indent=1) + "\n")
        for k, v in P["pure"].items():
            print(f"pure {k}: measured {v['measured']:.6f} predicted {v['predicted']:.6f}")
        for k, v in P["validation"].items():
            print(f"validate {k:22s} measured / predicted {v['measured_over_predicted']:.3f}")
        for k, v in P["arms"].items():
            print(
                f"{k:20s} bpw {v['bpw']:.4f} {v['counts']} predicted {v['predicted_pos1']:.6f} same_as {v['same_as']}"
            )
        return
    orig_init = sa.Session.__init__

    def init(self, a):
        orig_init(self, a)
        self.arms_dir = Path(a.arms_dir)

    sa.Session.__init__ = init
    sa.run(args, STAGES, "SESSION K DONE")


if __name__ == "__main__":
    main()
