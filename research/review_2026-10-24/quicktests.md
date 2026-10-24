# Quick tests on session K's existing data (review, 2026-10-24)

Reviewer: an independent agent that did not write the work. Every number below was **computed by the reviewer** from
`results/desktop/session_k/evals.jsonl` (single-matrix records `k/bg16/{m}/{t}`, base `k/bg16`, arms, held-out
`kh/...`), the plan files in the same directory, `results/devbox/idx8_sizes/qwen3-0.6b-base.json`,
`results/desktop/session_f/f_plan.json` (budgets) and, for T9, `results/desktop/session_g/kquant_errors.json`.
Metric: harness KL over positions 1-510 (`mean_kl_pos1` / `kl_seq_pos1`) unless stated. Allocations are
`mpq.alloc.allocate` (MILP) on costs from `common.py`; any KL of an arm that was not run on the GPU is an **additive-model
prediction**, not a measurement. Nothing in the repository was modified.

Scripts and raw outputs (logs + JSON): `review_quicktests/`
(`common.py`, `t1_cost_stability.py` → `t1_t2.{log,json}`, `t3_per_sequence.py` → `t3.*`, `t4_budget_curve.py` → `t4.*`,
`t5_metrics_predictors.py` → `t5_t6_t7.*`, `t8_anomalies.py` → `t8.*`, `t9_domain_drivers.py` → `t9.*`,
`t10_outlier_matrix.py` → `t10.*`). Total CPU time under 3 minutes; no model loaded.

**Check of the loader**: re-running the MILP on the mean costs reproduces `k_plan.json` for `k/Q6_K/k-only`,
`k/Q5_K_M/k-only` and `k/Q6_K/k-exact`: 196/196 equal tiers and the same predicted KL to 7 digits (`t1_t2.log`).

---

## T1. Are single-matrix costs stable between the two probe domains (C1p, C2)?

Script `t1_cost_stability.py`. Per tier: Spearman of the 196 costs C1p vs C2, Pearson of log costs, ratio C2/C1p, overlap
of the 20 highest costs per weight, and the within-domain standard error of a cost (per-sequence, n = 16, paired with the
base).

| tier | Spearman | Pearson (log) | sum C1p | sum C2 | median C2/C1p [p10, p90] | top-20 overlap | median rel. s.e. within domain |
|---|---|---|---|---|---|---|---|
| Q8_0 | 0.724 | 0.787 | 0.00078 | 0.00088 | 0.92 [0.50, 2.32] | 13/20 | 13.2% |
| Q6_K | 0.853 | 0.852 | 0.0057 | 0.0072 | 1.01 [0.66, 2.16] | 11/20 | 6.2% |
| Q5_K | 0.880 | 0.871 | 0.0159 | 0.0223 | 1.04 [0.70, 2.11] | 9/20 | 5.3% |
| Q4_K | 0.876 | 0.860 | 0.0591 | 0.0867 | 1.04 [0.74, 2.19] | 9/20 | 4.8% |
| RTN 7 | 0.836 | 0.863 | 0.0044 | 0.0047 | 0.94 [0.63, 1.94] | 12/20 | 7.0% |

No cost is ≤ 0 at any tier. **The disagreement between domains (p10-p90 of the ratio 0.5-2.3) is far larger than the
sampling error within a domain (5-13%)**: costs are domain-dependent, not noisy. C2 (Catalan) sums are 1.4-1.47x
C1p's at Q5_K/Q4_K while the median ratio is 1.04; T9 shows which matrices carry that.

## T2. How much would the allocation change if costs came from one domain only?

Same script. MILP at llama.cpp's sizes (k-only; Q8_0 with k-bf16) on C1p-only, C2-only and mean costs; each allocation
scored with the other domain's costs (additive prediction).

| size | tiers differing C1p-only vs C2-only | C2 score: chosen on C1p / chosen on C2 | C1p score: chosen on C2 / chosen on C1p | C2 score: chosen on mean / on C2 | / llama.cpp on C2: own-domain alloc, other-domain alloc |
|---|---|---|---|---|---|
| Q8_0 | 9 | 1.016 | 1.024 | 1.003 | 0.822, 0.834 |
| Q6_K | 51 | 1.104 | 1.121 | 1.017 | 0.727, 0.803 |
| Q5_K_M | 48 | 1.131 | 1.107 | 1.027 | 0.837, 0.946 |
| Q4_K_M | 46 | 1.129 | 1.073 | 1.015 | 0.706, 0.798 |

**T2b, split-half by sequences** (both domains, 8 + 8 sequences each, 20 random splits; choose on half A, score on half B):
out-of-half / in-half predicted KL = 1.004 (Q6_K, range 1.002-1.008), 1.005 (Q5_K_M), 1.002 (Q4_K_M), 1.003 (Q8_0);
4-12 tiers differ on average; out-of-half / llama.cpp 0.768 (Q6_K), 0.874 (Q5_K_M), 0.760 (Q4_K_M), 0.809 (Q8_0).

Implications:
- **The in-sample bias from re-using the same 32 sequences is small: about 0.2-0.5% of the KL** (estimate from the
  additive model, split-half). This is consistent with E1/E2 held-out ratios matching the probe ratios.
- **Domain shift costs 2-13%** (Q6_K-Q4_K_M sizes): an allocation tuned on one domain loses 7-13% on the other, and
  about a quarter of the matrices change tier. Averaging the two domains costs only 1.5-4.6% against each
  domain's own optimum. This is a quantitative account of why E3 (code, a third domain) shrinks the gain at Q6_K/Q5_K_M
  (0.94-0.96): expected, not anomalous. A cost set including code would likely recover part of it (needs GPU, below).

## T3. Is the held-out gain uniform across sequences or driven by a few?

Script `t3_per_sequence.py`. Per sequence: arm KL / llama.cpp's KL at the same size.

| arm | set | n | ratio of means | median per-seq ratio | p10-p90 | fraction < 1 | max | top-10% share of gain |
|---|---|---|---|---|---|---|---|---|
| Q8_0 k-bf16 | E1 | 128 | 0.821 | 0.821 | 0.774-0.864 | 1.000 | 0.994 | 0.15 |
| Q8_0 k-bf16 | E3 | 64 | 0.853 | 0.875 | 0.762-0.986 | 0.922 | 1.188 | 0.32 |
| Q6_K k-only | E1 | 128 | 0.783 | 0.792 | 0.714-0.870 | 1.000 | 0.990 | 0.19 |
| Q6_K k-only | E2 | 128 | 0.715 | 0.723 | 0.650-0.822 | 1.000 | 0.891 | 0.20 |
| Q6_K k-only | E3 | 64 | 0.956 | 0.922 | 0.823-1.082 | 0.781 | 1.753 | 0.55 |
| Q5_K_M k-exact | E1 | 128 | 0.922 | 0.919 | 0.859-0.989 | 0.914 | 1.200 | 0.25 |
| Q5_K_M k-exact | E3 | 64 | 0.960 | 0.973 | 0.866-1.045 | 0.719 | 1.172 | 0.47 |
| Q4_K_M k-exact | E1 | 128 | 0.803 | 0.804 | 0.739-0.863 | 1.000 | 0.937 | 0.16 |
| Q4_K_M k-exact | E3 | 64 | 0.841 | 0.841 | 0.760-0.931 | 0.969 | 1.007 | 0.20 |

(Full table, all five sets and also Q8_0 k-exact, in `t3.log`.) On C1p, C2, E1, E2 **every one of the 16/128
sequences is below 1** for all arms except Q5_K_M (91-98% below 1 on E1/E2); the median matches the ratio of means and
the top 10% of sequences carry 15-29% of the gain (a uniform effect would give 10%; the top 10% of llama.cpp's KL is
12-16%). **The gain is broad, not carried by a few sequences.** On E3 it is not: at Q6_K, 22% of code sequences are
worse than llama.cpp (one 1.75x) and the top 10% carry 55% of the gain. Spearman(ratio, llama.cpp KL) is mostly
negative (-0.2 to -0.6): the harder sequences gain more.

## T4. Predicted KL against the size budget: where is the knee, what does 1% of size cost?

Script `t4_budget_curve.py` (no plot: matplotlib is not installed in the venv). MILP, mean costs, grid 4.50-8.50
bpw in 0.05 steps (`t4.json`). Predictions (additive), not measurements.

| bpw | 4.50 | 5.00 | 5.50 | 6.00 | 6.50 | 7.00 | 7.50 | 8.00 | 8.50 |
|---|---|---|---|---|---|---|---|---|---|
| k-only | 0.0731 | 0.0312 | 0.0167 | 0.0090 | 0.0054 | 0.0033 | 0.0021 | 0.0014 | 0.0010 |
| k-bf16 | same | same | same | same | same | 0.0033 | 0.0021 | 0.0013 | 0.00084 |

Local factor of KL per bit (exp of -d ln KL / d bpw, k-only): 6.6 at 4.6, 3.6-3.7 from 5.0 to 5.65, 3.1 at 6.0,
2.8 at 6.5, 2.5 at 7.0, 2.1 from 8.0 to 8.3. **There is no knee: the curve is smooth and flattens monotonically**
(the exact tier only enters above about 7.1 bpw).

KL of the allocation at a fraction of llama.cpp's linear size, relative to the allocation at the same size, and to
llama.cpp's file:

| size | 0.95 | 0.97 | 0.99 | 1.00 | 1.01 | 1.03 |
|---|---|---|---|---|---|---|
| Q8_0 (k-bf16) | 1.475 / 1.195 | 1.263 / 1.023 | 1.078 / 0.873 | 1 / 0.810 | 0.937 / 0.759 | 0.863 / 0.699 |
| Q6_K | 1.394 / 1.068 | 1.223 / 0.937 | 1.069 / 0.820 | 1 / 0.766 | 0.935 / 0.717 | 0.820 / 0.629 |
| Q5_K_M | 1.440 / 1.254 | 1.248 / 1.086 | 1.077 / 0.937 | 1 / 0.871 | 0.931 / 0.811 | 0.813 / 0.708 |
| Q4_K_M | 1.510 / 1.148 | 1.245 / 0.946 | 1.072 / 0.815 | 1 / 0.760 | 0.932 / 0.709 | 0.813 / 0.618 |

**A 1% size cut costs 7-8% more KL at every size** (a 1% increase buys 6.5-7%). It agrees with the measured iso-error
stage (2.7-4.0% smaller matches llama.cpp on the probe sets): by this curve 1.00 of llama.cpp's KL is reached at about
0.97-0.98 of its size. Since T2 shows the out-of-domain penalty is 7-13%, about 1-2% of size of margin is what a
domain shift eats; the iso-error arms that sat at 1.00 on the probe sets were bound to exceed llama.cpp on E1/E3.

## T5. Position-0 vs positions 1-510 costs; flip rate vs KL

Script `t5_metrics_predictors.py`.

- Spearman(single cost pos 1-510, pos 0): 0.38-0.47 at every tier; L27 up_proj + gate_proj carry 0.90-0.99 of the summed
  position-0 cost at every tier (consistent with RESULTS § Session H). 79-92 matrices have a position-0 cost ≤ 0
  (noise level). Position 0 and positions 1-510 rank matrices differently, as the correction says.
- Spearman(cost, flip-rate increase) rises with the cost level: 0.16 (Q8_0), 0.63 (Q6_K), 0.81 (Q5_K), 0.92 (Q4_K);
  137 of 196 Q8_0 single flip increases are ≤ 0. **Flip rate cannot rank matrices at 8 bits with 16+16 sequences.**
- At arm level, ours / llama.cpp: KL 0.810 / 0.743 / 0.878 / 0.792 (Q8_0 / Q6_K / Q5_K_M / Q4_K_M), flip rate (field
  `flip_rate`, all 511 positions per `mpq/lowmem.py`; position 0 is at most 1/511 of it) 0.953 / 0.805 / 0.969 / 0.900, and 0.913 / 0.756 /
  0.964 / 0.891 after subtracting the bg16 base's flip rate. **The top-1 agreement gain is smaller than the KL gain,
  most at the Q8_0 and Q5_K_M sizes**; any public claim should quote the KL ratio as KL, not as "accuracy".

## T6. What predicts the measured cost? (for a cheaper measurement)

Same script; R² of log cost.

| target tier | log n | matrix type (7) | type + layer | another tier's cost + type (best) |
|---|---|---|---|---|
| Q8_0 | 0.07 | 0.40 | 0.57 | 0.91 (RTN 7), 0.90 (Q6_K) |
| Q6_K | 0.06 | 0.42 | 0.66 | 0.94 (RTN 7), 0.93 (Q5_K) |
| Q5_K | 0.13 | 0.46 | 0.76 | 0.985 (Q4_K) |
| Q4_K | 0.16 | 0.45 | 0.76 | 0.985 (Q5_K) |

Size, type and layer do not predict the cost well enough (R² ≤ 0.76). One measured tier predicts the others to
R² 0.90-0.985. Per-matrix ratios: Q6_K/Q8_0 median 8.7 [p10 6.6, p90 11.8, max 40.7]; Q5_K/Q6_K 3.5 [2.5, 4.1];
Q4_K/Q5_K 3.9 [3.5, 4.4].

**Cheap scheme tested** (measure one tier, others = that tier x the per-type median ratio, MILP, score with the real
costs): from Q6_K only, 1.010 / 1.021 / 1.028 of the full-measurement plan at the Q6_K / Q5_K_M / Q4_K_M sizes (0.774 /
0.889 / 0.781 of llama.cpp); from Q5_K only, 1.006 / 1.037 / 1.024. **Measuring one tier (196 evaluations instead of
784, about 55 min instead of 3.8 h on the GTX 1050 Ti) gives up 1-4% of the KL**, less than the domain effect of T2.
Useful for a second model.

## T7. RTN 7 against Q6_K and Q8_0; which matrices a Q7 type would serve

Same script. Per matrix: RTN 7 cost / Q6_K median 0.59, / Q8_0 median 5.4. Against the log-linear interpolation in bits
between Q6_K (6.5625) and Q8_0 (8.5) at 7.1797 bpw, RTN 7's cost is median 1.22x [p10 0.97, p90 1.60]: **RTN 7 g128 is
about 20% worse than a k-quant-quality 7-bit point would be**; only 32 of 196 matrices fall below the line.
By type, median vs the line: o_proj 1.02, down_proj 1.10, q/k/up 1.23-1.28, gate 1.30, v_proj 1.51.
Four matrices cost more at RTN 7 than at Q6_K (L2.down_proj, L8.k_proj, L15.v_proj, L24.v_proj).
The matrices the r7 plans put at 7 bits are the ones near the line (median 1.01-1.04 of it, c7/c6 about 0.50), mostly
down/gate/o/q. Implication: the measured 0-5% (Q6_K size) is a lower bound for a Q7 type; a 7-bit type at
k-quant quality would put RTN 7 at about 0.82 of its cost, between the 1.0 and 0.5 cases of `r7_sensitivity.json`.

## T8. Tier inversions (fewer bits, lower cost)

Script `t8_anomalies.py`. Five inversions in the 196 x 5 costs; the largest:

**`layers.2.mlp.down_proj` costs less at Q5_K (6.66e-4) than at Q6_K (9.05e-4)**, on both domains (C1p 4.84e-4 vs
8.33e-4, 15.9 s.e.; C2 8.48e-4 vs 9.77e-4, 2.8 s.e.). Its RTN 7 cost (9.99e-4) is also above its Q6_K cost. The other
four (L8.k_proj, L15.v_proj, L24.v_proj RTN 7 > Q6_K) are 0.7-4 s.e. and small. The MILP exploits the inversion: the
Q4_K_M-size plans put this matrix at Q5_K, the Q5_K_M and Q6_K-size plans at Q8_0 or exact.

## T9. What drives the C2 > C1p cost excess, and the proxy for the inverted matrix

Script `t9_domain_drivers.py`.
- The C2 − C1p excess at Q4_K/Q5_K is carried by late-layer `down_proj` (L23, L25, L26: 21-23% of it; C2 costs 3-6x
  C1p's) plus L2.down_proj and L0.v_proj. Catalan text loads the last MLP outputs more.
- In `kquant_errors.json` (session G), `layers.2.mlp.down_proj`'s activation-weighted error is **5.73 at Q6_K-imat
  against 1.50 at Q5_K_S-imat and 1.54 at Q4_K_S-imat** (Q8_0 0.998; Q6_K without imatrix 10.8), and its plain MSE at
  Q6_K-imat (1.18) is twice that at Q6_K without imatrix (0.62). For the same-shaped L3.down_proj the weighted errors
  are 0.0147 / 0.0598 / 0.2325 (normal ordering) and Q8_0 0.0016, 600x less than L2's. Hypothesis: L2.down_proj holds a
  few weights that meet a very large activation (a "super weight"-type outlier), and llama.cpp's Q6_K quantizer with
  the imatrix handles that block worse than Q5_K/Q4_K do. Not tested beyond the proxy.

## T10. How much of everything is that one matrix?

Script `t10_outlier_matrix.py`. `layers.2.mlp.down_proj` (1.6% of the linear weights) carries **19.9% of the summed
Q8_0 cost, 13.9% of Q6_K's, 21.9% of RTN 7's**, 3.5% of Q5_K's, 2.4% of Q4_K's; it costs 43.7x L3.down_proj at Q8_0,
20.8x at Q6_K. By the additive model it is about 20% of llama.cpp's uniform Q8_0 KL above the base and 14% of Q6_K's.
Estimate (hypothesis, additive model): if a per-matrix outlier fix brought it to L3.down_proj's costs, the allocation
would improve by 3.8% (Q8_0 size; 0.810 → 0.779 of llama.cpp), 3.9% (Q6_K; → 0.737), 2.7% (Q5_K_M), 1.1% (Q4_K_M). The
allocation already pays to protect it (exact or Q8_0 in every Q6_K-Q8_0 arm), which is part of where the gain over
llama.cpp comes from. **For llama.cpp's uniform files that one matrix is a large share of the error**; this is worth stating
(scoped: one model, probe sets) because part of "0.74 of llama.cpp" is "llama.cpp mishandles one matrix".

---

## Issues found for the authors

1. RESULTS § Session K says "Step 3's estimates were right in total and wrong for one matrix"; the inversion of T8
   (Q5_K < Q6_K for that matrix, 16 s.e. on C1p) and its proxy errors (T9) are not reported in `RESULTS.md` or `PREDICTIONS.md` (grep for the matrix name and "inversion"). Worth a
   line: it explains the 9.4x estimate miss (the estimate assumed tier-monotone behaviour).
2. The flip-rate gain is smaller than the KL gain (T5); if any doc quotes top-1 agreement or uses "accuracy", scope it.
3. The cost sets are two domains; the T2 numbers give a measured-data argument for adding code (or a third domain) to
   the costs before claiming domain-general gains.

## Further quick tests that need a short GPU run (desktop GTX 1050 Ti, about 17 s per probe evaluation, estimated from
`run.log`: 792 evaluations in 3.78 h)

| test | what | evaluations | estimated time (cost) |
|---|---|---|---|
| G1 | measured, not additive, version of T2: allocations chosen on C1p-only and C2-only costs at the Q6_K and Q4_K_M sizes, scored on probe + E1-E3 | 4 arms (probe 4 x 17 s, held-out about 4 x 3 min) | about 15 min (own machine, no rental cost) |
| G2 | single costs on code: 196 matrices at Q6_K on 16 E3-like sequences disjoint from E3 (or on a C3 code probe set), then a 3-domain allocation at Q6_K/Q5_K_M scored on E3 | 196 + 3 arms | about 1 h |
| G3 | L2.down_proj outlier: Q6_K / Q8_0 with the top-k (k = 1, 8, 64) weights by abs(w) x activation norm kept in BF16, single-matrix cost; and the same in llama.cpp's uniform Q8_0/Q6_K-imat file | about 8 evaluations + a short script to patch one tensor | about 10 min of GPU plus coding |
| G4 | cheap-measurement scheme (T6) validated on SmolLM2-360M (session S data model): measure Q6_K only, allocate, compare measured KL with the full-measurement arm | about 150-200 evals | about 1 h |
| G5 | size-cut curve check (T4): k-only arms at 0.99 and 0.97 of the Q6_K and Q4_K_M sizes, probe + E1 | 4 arms | about 10 min |
