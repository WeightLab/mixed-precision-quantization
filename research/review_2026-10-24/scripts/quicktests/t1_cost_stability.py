"""T1: agreement of single-matrix costs between C1p and C2; T2: allocations from one domain's costs (or half the
sequences) scored on the other; reproduces k_plan.json first as a check."""
import json
import time

import numpy as np
from scipy.stats import spearmanr, pearsonr

from common import *  # noqa: F401,F403

out = {}
# check: reproduce the committed Q6_K k-only and Q5_K_M arms
P = json.loads((D / "k_plan.json").read_text())["arms"]
M = {t: mean_cost(t) for t in TIERS}
for key, b, ex in [("k/Q6_K/k-only", "Q6_K", None), ("k/Q5_K_M/k-only", "Q5_K_M", None), ("k/Q6_K/k-exact", "Q6_K", "idx8")]:
    t0 = time.time()
    bits, a = solve(M, TIERS, BUDGETS[b], ex)
    same = int(sum(int(x) == int(y) for x, y in zip(bits, P[key]["tiers"])))
    print(f"reproduce {key}: {same}/196 equal tiers, predicted {predict(M, bits, base()):.7f} vs plan {P[key]['predicted_pos1']:.7f}  ({time.time()-t0:.2f}s)")
    out.setdefault("reproduce", {})[key] = {"equal": same, "pred": predict(M, bits, base()), "plan": P[key]["predicted_pos1"]}

# T1
print("\nT1 cost agreement C1p vs C2 per tier")
t1 = {}
for t in ALLT:
    a, b = dom_cost(t, "C1p"), dom_cost(t, "C2")
    rho = spearmanr(a, b).statistic
    lr = pearsonr(np.log(np.clip(a, 1e-9, None)), np.log(np.clip(b, 1e-9, None))).statistic
    neg = int((a <= 0).sum() + (b <= 0).sum())
    ratio = b / a
    top_a, top_b = set(np.argsort(-a / n)[:20]), set(np.argsort(-b / n)[:20])
    # noise: per-sequence std error of a cost within a domain (paired with base)
    se = np.array([seq_cost(t, d).std(axis=1, ddof=1) / 4 for d in ("C1p", "C2")])  # sqrt(16)=4
    rel_se = np.median(se / np.abs(np.stack([a, b])))
    t1[NAMES[t]] = {
        "spearman": rho, "pearson_log": lr, "nonpositive_costs": neg,
        "sum_C1p": a.sum(), "sum_C2": b.sum(), "median_C2_over_C1p": float(np.median(ratio)),
        "p10_p90_C2_over_C1p": [float(np.percentile(ratio, 10)), float(np.percentile(ratio, 90))],
        "top20_per_weight_overlap": len(top_a & top_b),
        "median_rel_stderr_within_domain": float(rel_se),
    }
    print(NAMES[t], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in t1[NAMES[t]].items()})
out["T1"] = t1

# T2: choose on one source, score on another
print("\nT2 allocation from one domain's costs, scored with the other's (additive model)")
C1 = {t: dom_cost(t, "C1p") for t in TIERS}
C2 = {t: dom_cost(t, "C2") for t in TIERS}
t2 = {}
for size in ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"):
    ex = "bf16" if size == "Q8_0" else None
    bm, _ = solve(M, TIERS, BUDGETS[size], ex)
    b1, _ = solve(C1, TIERS, BUDGETS[size], ex)
    b2, _ = solve(C2, TIERS, BUDGETS[size], ex)
    r = {
        "changed_C1p_vs_mean": int((b1 != bm).sum()), "changed_C2_vs_mean": int((b2 != bm).sum()),
        "changed_C1p_vs_C2": int((b1 != b2).sum()),
        # score on C2: allocation chosen on C1p vs chosen on C2 (in-sample optimum)
        "C2score_choseC1p_over_choseC2": predict(C2, b1, base("C2")) / predict(C2, b2, base("C2")),
        "C1pscore_choseC2_over_choseC1p": predict(C1, b2, base("C1p")) / predict(C1, b1, base("C1p")),
        "C2score_chosemean_over_choseC2": predict(C2, bm, base("C2")) / predict(C2, b2, base("C2")),
        "C1pscore_chosemean_over_choseC1p": predict(C1, bm, base("C1p")) / predict(C1, b1, base("C1p")),
    }
    # versus llama.cpp's file on the held-out domain
    for d, bb in (("C2", b1), ("C1p", b2)):
        Cd = C2 if d == "C2" else C1
        r[f"{d}score_other_domain_alloc_over_llama"] = predict(Cd, bb, base(d)) / R[sk.ref_key(size)]["domains"][d]["mean_kl_pos1"]
        r[f"{d}score_own_alloc_over_llama"] = predict(Cd, b2 if d == "C2" else b1, base(d)) / R[sk.ref_key(size)]["domains"][d]["mean_kl_pos1"]
    t2[size] = r
    print(size, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
out["T2"] = t2

# T2b: split by sequence halves within each domain (8 + 8), choose on one half, score on the other
print("\nT2b split-half by sequences (both domains), choose on half A, score on half B, 20 random splits")
seqc = {t: {d: seq_cost(t, d) for d in ("C1p", "C2")} for t in TIERS}
seqb = {d: np.array(R[sk.BASE]["domains"][d]["kl_seq_pos1"]) for d in ("C1p", "C2")}
rng = np.random.default_rng(0)
t2b = {}
for size in ("Q6_K", "Q5_K_M", "Q4_K_M", "Q8_0"):
    ex = "bf16" if size == "Q8_0" else None
    ratios, changed, ll = [], [], []
    for _ in range(20):
        A = {d: rng.permutation(16)[:8] for d in ("C1p", "C2")}
        B = {d: np.setdiff1d(np.arange(16), A[d]) for d in A}
        CA = {t: np.mean([seqc[t][d][:, A[d]].mean(1) for d in A], 0) for t in TIERS}
        CB = {t: np.mean([seqc[t][d][:, B[d]].mean(1) for d in B], 0) for t in TIERS}
        zA = np.mean([seqb[d][A[d]].mean() for d in A]); zB = np.mean([seqb[d][B[d]].mean() for d in B])
        bA, _ = solve(CA, TIERS, BUDGETS[size], ex)
        bB, _ = solve(CB, TIERS, BUDGETS[size], ex)
        ratios.append(predict(CB, bA, zB) / predict(CB, bB, zB))
        changed.append(int((bA != bB).sum()))
        ref = {d: np.array(R[sk.ref_key(size)]["domains"][d]["kl_seq_pos1"]) for d in B}
        refB = np.mean([ref[d][B[d]].mean() for d in B])
        ll.append((predict(CB, bA, zB) / refB, predict(CB, bB, zB) / refB))
    ll = np.array(ll)
    t2b[size] = {"out_of_half_over_in_half_mean": float(np.mean(ratios)), "range": [float(min(ratios)), float(max(ratios))],
                 "tiers_changed_mean": float(np.mean(changed)),
                 "over_llama_out_of_half_mean": float(ll[:, 0].mean()), "over_llama_in_half_mean": float(ll[:, 1].mean())}
    print(size, {k: (np.round(v, 4).tolist() if not isinstance(v, int) else v) for k, v in t2b[size].items()})
out["T2b"] = t2b
(Path(__file__).parent / "t1_t2.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
