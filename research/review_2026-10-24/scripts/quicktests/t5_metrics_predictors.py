"""T5: position-0 vs positions 1-510 costs, flip rate vs KL; T6: what predicts the measured cost (size, type, layer,
cost at another tier); T7: RTN 7 cost against Q6_K and Q8_0 per matrix."""
import json
import re

import numpy as np
from scipy.stats import spearmanr

from common import *  # noqa: F401,F403

out = {}
# ---------- T5
print("T5 single-matrix costs: positions 1-510 vs position 0, vs flip rate (mean of C1p, C2)")
t5 = {}
for t in ALLT:
    c1 = mean_cost(t)
    c0 = mean_cost(t, "mean_kl_pos0")
    fl = mean_cost(t, "flip_rate")
    top0 = np.argsort(-c0)[:2]
    t5[NAMES[t]] = {
        "spearman_pos1_pos0": float(spearmanr(c1, c0).statistic),
        "spearman_pos1_flip": float(spearmanr(c1, fl).statistic),
        "top2_pos0_share": float(c0[top0].sum() / c0.sum()),
        "top2_pos0": [short(lin[i]) for i in top0],
        "flip_nonpositive": int((fl <= 0).sum()),
        "pos0_nonpositive": int((c0 <= 0).sum()),
    }
    print(NAMES[t], t5[NAMES[t]])
# arm-level: flip-rate ratio vs KL ratio for the allocated arms vs llama.cpp
print("\nArm level: ours / llama.cpp, KL (pos 1-510) and flip rate (all positions), probe mean")
arm = {}
for a, ref in (("k/Q8_0/k-bf16", "k/ref/llama/Q8_0"), ("k/Q6_K/k-only", "k/ref/llama/Q6_K-imat"),
               ("k/Q5_K_M/k-exact", "k/ref/llama/Q5_K_M-imat"), ("k/Q4_K_M/k-exact", "k/ref/llama/Q4_K_M-imat")):
    kl = sk.mean_probe(R[a]) / sk.mean_probe(R[ref])
    fr = sk.mean_probe(R[a], "flip_rate") / sk.mean_probe(R[ref], "flip_rate")
    frz = (sk.mean_probe(R[a], "flip_rate") - sk.mean_probe(R[sk.BASE], "flip_rate")) / (
        sk.mean_probe(R[ref], "flip_rate") - sk.mean_probe(R[sk.BASE], "flip_rate"))
    arm[a] = {"kl_ratio": kl, "flip_ratio": fr, "flip_ratio_above_bg16": frz}
    print(f"  {a:18s} KL {kl:.3f}  flip {fr:.3f}  flip above bg16 base {frz:.3f}")
t5["arms"] = arm
out["T5"] = t5

# ---------- T6
print("\nT6 predictors of the measured cost (log cost, mean of C1p, C2)")
typ = [re.search(r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)", m).group(1) for m in lin]
layer = np.array([int(re.search(r"layers\.(\d+)\.", m).group(1)) for m in lin])
types = sorted(set(typ))
X_type = np.array([[1.0 if x == u else 0.0 for u in types] for x in typ])
t6 = {}


def r2(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    return 1 - res.var() / y.var(), beta


Lc = {t: np.log(mean_cost(t)) for t in ALLT}
for t in ALLT:
    y = Lc[t]
    one = np.ones((len(y), 1))
    r_n, _ = r2(y, np.c_[one, np.log(n)])
    r_type, _ = r2(y, X_type)
    lay = np.stack([np.eye(28)[l] for l in layer])
    r_tl, _ = r2(y, np.c_[X_type, lay])
    rr = {"log_n": r_n, "type": r_type, "type+layer(additive)": r_tl}
    # predict from another tier's cost (one tier measured, others scaled by a constant per type)
    for t2 in ALLT:
        if t2 == t:
            continue
        rr[f"from {NAMES[t2]} + type"] = r2(y, np.c_[X_type, Lc[t2]])[0]
    t6[NAMES[t]] = rr
    print(NAMES[t], {k: round(v, 3) for k, v in rr.items()})

# cost ratios between adjacent tiers: how constant per matrix
print("\nper-matrix cost ratios between tiers (mean cost): median [p10, p90]; uniform-noise theory 4x per bit")
rat = {}
for a, b in ((60, 80), (50, 60), (40, 50), (7, 80), (60, 7)):
    q = mean_cost(a) / mean_cost(b)
    rat[f"{NAMES[a]}/{NAMES[b]}"] = [float(np.median(q)), float(np.percentile(q, 10)), float(np.percentile(q, 90)),
                                     float(q.min()), float(q.max())]
    print(f"  {NAMES[a]}/{NAMES[b]}: median {np.median(q):.2f} p10 {np.percentile(q,10):.2f} p90 {np.percentile(q,90):.2f} "
          f"min {q.min():.2f} ({short(lin[int(np.argmin(q))])}) max {q.max():.2f} ({short(lin[int(np.argmax(q))])})")
t6["ratios"] = rat
# cheap measurement scheme: measure Q6_K only, predict others as cost_Q6 * median type ratio; allocate and score
print("\nCheap scheme: measure one tier only, others = that tier x median per-type ratio; MILP; score with real costs")
M = {t: mean_cost(t) for t in TIERS}
cheap = {}
for src in (60, 50):
    est = {}
    for t in TIERS:
        q = M[t] / M[src]
        f = {u: np.median(q[np.array(typ) == u]) for u in types}
        est[t] = M[src] * np.array([f[x] for x in typ])
    cheap[NAMES[src]] = {}
    for size in ("Q6_K", "Q5_K_M", "Q4_K_M"):
        be, _ = solve(est, TIERS, BUDGETS[size])
        bt, _ = solve(M, TIERS, BUDGETS[size])
        v = predict(M, be, base()) / predict(M, bt, base())
        cheap[NAMES[src]][size] = {"over_full_measurement": v, "tiers_changed": int((be != bt).sum()),
                                   "over_llama": predict(M, be, base()) / REFS[size]}
        print(f"  from {NAMES[src]} only, {size}: {v:.4f} of the full-measurement plan ({int((be != bt).sum())} tiers differ), "
              f"{predict(M, be, base())/REFS[size]:.4f} of llama.cpp")
t6["cheap_one_tier"] = cheap
out["T6"] = t6

# ---------- T7
print("\nT7 RTN 7 g128 (7.1797 bpw) cost vs Q6_K (6.5625) and Q8_0 (8.5)")
c7, c6, c8 = mean_cost(7), mean_cost(60), mean_cost(80)
b7, b6, b8 = sk.R7_BITS, 6.5625, 8.5
# where does RTN7 lie on the log-linear line between Q6_K and Q8_0 in bits? interpolated cost at 7.1797:
interp = np.exp(np.log(c6) + (np.log(c8) - np.log(c6)) * (b7 - b6) / (b8 - b6))
q = c7 / interp
dom = c7 >= c6  # RTN7 dominated by Q6_K (more bits, no less cost)
t7 = {
    "median_c7_over_c6": float(np.median(c7 / c6)), "median_c7_over_c8": float(np.median(c7 / c8)),
    "n_c7_ge_c6": int(dom.sum()), "n_c7_ge_c6_list": [short(lin[i]) for i in np.where(dom)[0]],
    "median_c7_over_loglinear_interp": float(np.median(q)),
    "p10_p90": [float(np.percentile(q, 10)), float(np.percentile(q, 90))],
    "n_below_interp": int((q < 1).sum()),
}
by_type = {u: float(np.median(q[np.array(typ) == u])) for u in types}
t7["median_over_interp_by_type"] = by_type
print({k: v for k, v in t7.items() if k != "n_c7_ge_c6_list"}, "\n  dominated by Q6_K:", t7["n_c7_ge_c6_list"])
# which matrices does the r7 plan put at 7 bits, and why (their position on the line)
P7 = json.loads((D / "k_r7_plan.json").read_text())["arms"]
for k, v in P7.items():
    at7 = [i for i, t in enumerate(v["tiers"]) if int(t) == 7]
    if at7:
        print(f"  {k}: {len(at7)} at RTN7; types {sorted({typ[i] for i in at7})}; median c7/interp {np.median(q[at7]):.3f}; "
              f"median c7/c6 {np.median(c7[at7]/c6[at7]):.3f}")
t7["plan_at7"] = {k: [short(lin[i]) for i, t in enumerate(v["tiers"]) if int(t) == 7] for k, v in P7.items()}
out["T7"] = t7
(Path(__file__).parent / "t5_t6_t7.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
