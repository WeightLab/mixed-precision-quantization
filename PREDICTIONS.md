# Predictions, round 1

Written 2026-10-19, before any experiment of this repository has run (only literature reading and planning so far),
committed on their own (NORMS 3.1). Never edited after a result; the check goes below each section, dated, misses kept.
Plan and hypothesis definitions: `research/PLAN_ROUND1.md` §1.

## Decisions taken before the predictions (2026-10-19)
- The author fixed the H1 effect size at **0.75** ("clearly lower" = KL at most 0.75 × uniform at equal size); "if needed,
  we measure later".
- The author asked to start everything and work unattended. The other open decisions were taken by Claude Code with the
  defaults the plan proposed: second evaluation domain **Catalan** (code as an informational third domain); fixed
  allocation quantizer **RTN g128, asymmetric**; evaluation sets of **128 sequences × 512 tokens**; track B (variable rate)
  **runs in round 1**; the Fisher proxy runs **only if** the laptop is reachable (otherwise recorded as not run);
  a rented GPU is used only when the author rents one (Claude Code does not rent, pay or create accounts); until then the
  experiments run on the CPU of the development box, at the scale it allows, stated with each result.

## Predictions (hypotheses; Qwen3-0.6B-Base; budgets in non-embedding bpw; embedding fixed at 8-bit RTN g128)
- **H1** (tiers vs uniform RTN at equal bpw). At B₃ = 3.148 bpw with tiers {8,4,2}: refuted (ratio KL(alloc)/KL(uniform)
  ≥ 0.90). At B₃ with {8,4,3} and at B₄ = 4.156 bpw: mixed, ratio between 0.80 and 0.95. Not confirmed (≤ 0.75) anywhere.
- **H1b** (vs llama.cpp imatrix mix at its measured bpw): refuted on both domains.
- **H1c** (three tiers are the right number): refuted; 2 tiers or the continuous allocation within 10% of 3 tiers.
- **H2** (inverted > random > sensitivity): confirmed.
- **H3** (proxy ranks matrices): Spearman between the activation-weighted proxy and single-matrix ΔKL ≈ 0.75 at 3 bits
  (between 0.6 and 0.9), lower at 2 bits; above the size-only control.
- **H4** (additivity at 4 bits; BF16 vs 3-bit-background rankings agree): set/Σ singles in [0.7, 1.3] at 4 bits, above 1.3 at
  2 bits; Spearman between the two rankings ≥ 0.7.
- **H5** (2-bit tier usable): refuted; the least sensitive decile at 2 bits costs about U₄ (between 0.5 and 2 × U₄).
- **H6** (heavy tail, not three clusters): confirmed; top 5% of weights by matrix carry ≥ 50% of Σ single-matrix ΔKL at
  4 bits; dip test p > 0.05.
- **H7** (top tier needs no BF16): confirmed; Q8 and m4 within 10% of BF16 on the top 5%.
- **H8** (English ranking holds for Catalan): confirmed; Spearman ≈ 0.8 (between 0.7 and 0.95).
- **H9** (variable rate beats fixed rate): confirmed on per-matrix weighted error: ECSQ ≥ 0.2 bpw cheaper than fixed-rate
  RTN of the same scale granularity at equal activation-weighted error, on ≥ 90% of matrices at 3–5 bpw (estimate behind
  it: 0.16–0.43 bpw, `research/review_2026-10-19/hypotheses_alternatives.md` 2A). Against llama.cpp's Q4_K (which has its
  own scale structure) the margin is smaller, 0.1–0.3 bpw.
- **Noise floor:** KL between fp32 and bf16 compute of the BF16 model ≤ 1e-4 nat per token, at least 10× below the KL of
  uniform 4-bit RTN g128.

### Note, 2026-10-19 (after the CPU noise-floor run on SmolLM2-135M; predictions above unchanged)
The noise-floor prediction is about Qwen3-0.6B-Base and is still untested. On SmolLM2-135M, CPU, the fp32-vs-bf16-compute
KL measured 1.153e-3 nat/token (`results/devbox/noise_floor_smollm2/summary.md`), above 1e-4 and 46× the plan review's
2.5e-5. All arms are scored in fp32 compute, so this term does not enter the comparisons.

### Check, 2026-10-19 (session A, RTX 3090; numbers in `RESULTS.md` § Session A, from `results/rtx3090/session_a/analysis.json`; predictions above unchanged)
| prediction | result | verdict |
|---|---|---|
| H1, B₃ {8,4,2}: ratio ≥ 0.90 | 2.52 / 2.63 (E1 / E2, bg3 costs) | holds |
| H1, B₃ {8,4,3}: 0.80–0.95 | the allocator returned uniform 3 bits (ratio 1 by construction) | **miss** |
| H1, B₄: 0.80–0.95 | bg3 costs (primary): 1.12–1.58, **miss**; bg16 costs: 0.789–1.106; units: 0.834–0.862 | **miss** for the primary arm; in range on E1 and E2 for the 2 unit-level arms, on one domain each for bg16 {8,4,3} and {6,4,3} |
| H1: ≤ 0.75 nowhere | lowest 0.789 (B₄, bg16, {6,4,3}, E2) | holds |
| H1b (vs llama.cpp imatrix) | not run (baseline module ready, no Qwen3 run) | untested |
| H1c: k = 2 or continuous within 10% of k = 3 | B₃: k2 +5.4%, continuous −0.1% (E1); B₄: k2 +20.5%, continuous +37.5% (E1); k2 below budget at both | **miss** at B₄, holds at B₃ |
| H2: inverted > random > sensitivity | holds in all 7 groups with controls, E1 and E2 | holds |
| H3: Spearman P1 vs ΔKL ≈ 0.75 (0.6–0.9) at 3 bits, lower at 2, above size control | 0.270 over all 196, median 0.416 within type; size-only control 0.496 and unweighted P3 0.468 over all | **miss** (below the range and below the control) |
| H4: additivity at 4 bits in [0.7, 1.3] | pairs 0.963–1.02, sets of 10 0.942–1.00 | holds |
| H4: above 1.3 at 2 bits | pairs median 1.00 (max 1.09), sets median 1.11 (max 1.20) | **miss** (more additive than predicted) |
| H4: Spearman bg16 vs bg3 ≥ 0.7 | 0.704 at 2 bits, 0.428 at 4 bits | holds at 2 bits, **miss** at 4 |
| H5: least sensitive decile at 2 bits within 0.5–2 × U₄ | row 1.16, col 0.657, hidden 0.571, KV 0.707 (KV not a real decile: 8 groups) | holds |
| H6: top 5% of weights ≥ 50% of Σ ΔKL at 4 bits | 36.5% | **miss** |
| H6: dip test p > 0.05 | 0.98 | holds |
| H7: RTN8 and m4 within 10% of BF16 on the top 5% | −0.20% to +2.45% | holds |
| H8: Spearman C1p vs C2 in 0.7–0.95 | 0.861–0.869 (bg16); bg3 0.524–0.680 | holds for bg16 |
| Noise floor ≤ 1e-4, ≥ 10× below U₄ | 9.510e-4; U₄ is 299× larger | **miss** on the bound, holds on the ratio |
| H9 | track B, weighted run in progress | untested |

#### Corrections to the check above, 2026-10-19 (after the independent review, `results/devbox/review_session_a/REPORT.md`)
- H1, B₃ {8,4,3}: "not testable (design)", not a miss: at the uniform-3 size a tier set whose smallest width is 3 cannot
  differ from uniform (the protocol says so).
- H1c: untested with a valid cost model. The k-tier and continuous arms used only the bg3 costs, which are noisy and
  biased (`RESULTS.md`); the B₄ "miss" stands as measured for those costs only.
- H4 at 2 bits: the "more additive than predicted" verdict holds for sets of up to 10 matrices (Σ singles ≤ 0.81 nat).
  For all 196 matrices at 2 bits the ratio is 1.99, and at 3 bits 1.58.
- H4 rankings at 4 bits: the like-for-like Spearman (bg16 ΔKL₃ − ΔKL₄ vs the bg3 4-bit gain) is 0.416; verdict unchanged.
- H6 dip test: "does not reject unimodality" (n = 196, low power), not "confirmed".

## Session B predictions (written 2026-10-19 before session B runs; committed on their own; plan from the session A review, `results/devbox/review_session_a/REPORT.md` §D)
Same model, quantizer (RTN g128 asymmetric unless named), sets and metric as session A. "Ratio" = KL(arm) / KL(uniform at
the same size), E1 and E2 unless stated.
- **b0** uniform RTN 4 re-evaluated in a new process: per-sequence KL identical to session A (bit-exact).
- **b1** uniform RTN 5 / 6 bits: E1 KL 0.04–0.09 / 0.008–0.025. On the probe sets, uniform 6 − BF16 > 2 × Σ ΔKL₄/16 (the
  extrapolation rule under-prices 6 bits) and uniform 5 − BF16 within 1.5 × Σ ΔKL₄/4.
- **b2** GPTQ (teacher-forced H on C1, no act-order) / RTN at the same width: 0.45–0.80 at 4 bits, 0.30–0.70 at 3 bits;
  GPTQ 2 bits still > 2 nat on E1. llama.cpp: Q4_K_M with imatrix has a lower KL than without (by 20–50%) and a lower KL
  than Q4_K_S with imatrix; Q4_K_M with imatrix is below uniform RTN 4 on E1 and E2.
- **H1b** (our best RTN allocation at the size of llama.cpp Q4_K_M with imatrix, vs that file): refuted; ours ≥ 1.3 ×.
- **b3** deciles at 3 bits, rest BF16, ranked by P1: the most sensitive decile carries ≥ 50% of the sum over the ten
  deciles for rows and for cols; the least sensitive decile ≤ 0.5 × the mean of the random 10% controls.
- **b4** superadditivity (measured ΔKL / Σ single ΔKL): increases with Σ singles; ≥ 1.3 where Σ ≥ 0.6 nat; 2-bit and
  3-bit sets with similar Σ within ±15% of each other (no 2-bit-specific term).
- **b5** singles at 5 and 6 bits from BF16: median ΔKL₆/ΔKL₄ ≥ 0.125 (2 × the 1/16 of the rule); median ΔKL₅/ΔKL₄ in
  0.25–0.40.
- **b6** 64-sequence costs at 3 and 4 bits within ±10% of the 16-sequence costs for ≥ 80% of the 60 matrices; Spearman
  ≥ 0.95.
- **b7** from uniform RTN 4: the 3-bit cost equals bg16 ΔKL₃ − ΔKL₄ within ±10% for ≥ 80% of the 60 matrices.
- **b8** (allocations with measured bg16 costs):
  - no arm reaches 0.75 on E1 and E2 (H1 stays not reached);
  - B₃ {4,3,2}, {5,4,3,2}, {16,4,3,2}: 0.85–1.00, and > 1.00 on E3;
  - B₄ {6,4,3} with measured 6-bit costs: 0.80–0.90 on E1;
  - measured / predicted (additive model) probe KL: 1.05–1.20 at B₄, ≥ 1.3 at B₃;
  - units B₃ {4,3}: 0.80–0.95; units B₄ {5,4,3}: ≤ 0.85;
  - GPTQ with the same allocation / GPTQ uniform at the same size: 0.85–1.00 (a smaller gain than with RTN);
  - every sensitivity arm below both of its random controls.

### Check of H9, 2026-10-19 (track B weighted run, `results/devbox/ecsq/qwen3-0.6b-base-weighted/summary.md`)
| prediction | result | verdict |
|---|---|---|
| ECSQ ≥ 0.2 bpw below RTN of the same granularity at equal weighted error on ≥ 90% of matrices at 3–5 bpw | 196/196; median 0.466–0.511, minimum 0.365 | holds |
| size of the saving 0.16–0.43 bpw | medians 0.466–0.511 | **miss** (larger) |
| vs Q4_K 0.1–0.3 bpw | median 0.276 | holds |

### Check of the session B predictions, 2026-10-20 (`results/rtx3090/session_b/analysis.json`, written up in `RESULTS.md` § Session B; predictions above unchanged)
Ratios E1 / E2 unless stated; "miss" is any part of the prediction outside its range.
| prediction | result | verdict |
|---|---|---|
| b0: bit-exact across processes | not identical: per-sequence KL differs by up to 0.31%, 6e-5 on the E1 mean; within-process repeats identical | **miss** |
| b1: U5 E1 0.04–0.09, U6 0.008–0.025 | 0.0669, 0.0184 | holds |
| b1: U6 − BF16 > 2 × Σ ΔKL₄/16 | 1.12 × | **miss** |
| b1: U5 − BF16 within 1.5 × Σ ΔKL₄/4 | 1.01 × | holds |
| b2: GPTQ / RTN 0.45–0.80 at 4 bits, 0.30–0.70 at 3 | 4 bits 0.365 / 0.823, 3 bits 0.287 / 0.787: below the range on E1, above it on E2 (E3 0.97 / 0.93) | **miss** (domain-dependent) |
| b2: GPTQ 2 bits > 2 nat on E1 | 12.4 (1.125 × RTN 2) | holds |
| b2: Q4_K_M imatrix vs none −20…−50% | −32% / −28% | holds |
| b2: Q4_K_M-imat below Q4_K_S-imat and below uniform RTN 4 | 0.865 / 0.818 and 0.271 / 0.266 | holds |
| H1b refuted, ours ≥ 1.3 × Q4_K_M-imat | ours / Q4_K_M-imat 1.157 / 1.065 (E3 1.007): refuted, but by less than 1.3 | holds / **miss** on the size |
| b3: top decile ≥ 50% of the sum (rows, cols) | rows 26.2%, cols 68.4% (hidden 34.2%) | **miss** for rows |
| b3: least decile ≤ 0.5 × random mean | row 0.573, col 0.283, hidden 0.383 | **miss** for rows |
| b4: ratio increases with Σ; ≥ 1.3 where Σ ≥ 0.6 | Spearman 0.878 over the 18 sets; 5 of 6 sets with Σ ≥ 0.6 are ≥ 1.3 (one 1.28); session A's set of 10 at Σ 0.81 is 1.04 | holds / **miss** (Σ alone does not fix the ratio) |
| b4: 2- and 3-bit sets within ±15% at equal Σ | fits at Σ 0.51: 1.36 vs 1.30 | holds |
| b5: median ΔKL₆/ΔKL₄ ≥ 0.125 | 0.0581 (the 4^-Δb rule holds: 5/4 0.236, 6/5 0.247) | **miss** |
| b5: median ΔKL₅/ΔKL₄ in 0.25–0.40 | 0.236 | **miss** (just below) |
| b6: ≥ 80% within ±10%, Spearman ≥ 0.95 | 96.7–100%, 0.991–0.998 (nested sets) | holds |
| b7: bg4 3-bit cost = bg16 ΔKL₃ − ΔKL₄ within ±10% for ≥ 80% | 23% within 10%; median bg4 / bg16 1.25, Spearman 0.89 | **miss** |
| b8: no arm ≤ 0.75 on E1 and E2 | lowest E1 0.831 ({6,5,4,3}); its E2 0.743 [0.734, 0.753] | holds (E2 alone at the threshold) |
| b8: B₃ {4,3,2}, {5,4,3,2}, {16,4,3,2} 0.85–1.00, > 1 on E3 | {4,3,2} = {16,4,3,2}: 0.997 / 0.955, E3 1.105; {5,4,3,2}: 1.075 / 1.017, E3 1.252 | holds for two, **miss** for {5,4,3,2} |
| b8: B₄ {6,4,3} 0.80–0.90 on E1 | 0.879 | holds |
| b8: measured / predicted 1.05–1.20 at B₄, ≥ 1.3 at B₃ | 1.08–1.10; 1.74–1.91 | holds |
| b8: units B₃ {4,3} 0.80–0.95 | not run: infeasible (unit budget below the all-3-bit size, a protocol defect) | untested |
| b8: units B₄ {5,4,3} ≤ 0.85 | 0.922 / 0.778 | **miss** on E1 |
| b8: GPTQ allocation / GPTQ uniform 0.85–1.00 | B₄ 0.967 / 0.828; B₃ 1.066 / 0.906 | **miss** (E2 below at B₄, E1 above at B₃) |
| b8: every sensitivity arm below both random controls | 3 of 3 groups, E1, E2 and E3 | holds |

## Adapter study predictions (written 2026-10-20 before the run; committed on their own; protocol `research/ADAPTER_PROTOCOL.md`)
Qwen3-0.6B-Base, RTN g128 at 3/4 bits + low-rank fp16 adapter per matrix fitted on the C1 Hessians; KL on the probe
sets C1p[:16], C2[:16] against the BF16 reference (fp16 store, CPU dev box). "Ratio" = KL(arm) / KL(uniform of the
same bits, this run), both probe sets unless stated. Uniform curve for same-bpw comparisons: probe values of
sessions A/B, log-linear in bpw.
- **A1 captured weighted error.** Median over the 196 matrices of the share of tr(E H' Eᵀ) removed by the weighted
  adapter: r 8 / 16 / 32 / 64 = 4–10% / 8–18% / 15–30% / 25–45% at 4 bits; at 3 bits within 1.3× of the 4-bit
  values (the RTN error is close to white in both). The plain (H = I) rank-16 fit, scored on the weighted error,
  captures 0.5–0.8 of what the weighted fit captures.
- **A2 KL reduction.** Ratio at 4 bits: r 8 / 16 / 32 / 64 = 0.85–0.97 / 0.72–0.92 / 0.55–0.85 / 0.40–0.75. Same
  ranges at 3 bits. The KL reduction tracks the captured fraction: 1 − ratio within 0.5–1.5 × the median captured
  fraction.
- **A3 against the uniform curve at equal bpw (the main question).** The adapter loses: KL(arm) / KL(uniform at the
  same bpw) = 1.2–2.0 at r 16 (+0.367 bpw, where the uniform curve falls by about 4^−0.367 = 0.60) and 1.5–3.0 at
  r 64 (+1.47 bpw). No adapter arm beats the uniform curve; none beats the B₄ allocation at its size either.
- **A4 plain vs weighted.** KL(plain r16) / KL(w r16) = 1.05–1.30 (plain reduces less).
- **A5 alternating.** KL(alt16) / KL(w r16) = 0.85–1.00; final weighted error 0.85–0.98 of the single fit's.
- **A6 fp16 rounding of A, B** changes the weighted error by less than 2% of the RTN error on every matrix; no overflow.
- **A7 cross-machine base.** u4 and u3 here within 1% (relative) of `s1/uniform4@probe` / `s1/uniform3@probe` of
  session A on each set (different CPU/GPU kernels, fp16 store floor).
- **A8 cost.** Fit 5–40 s per matrix (SVD of up to 1024 × 3072 on this CPU); one arm 24–32 minutes; no stage exceeds
  2.6 GB RSS.

**Check (2026-10-21, `results/devbox/adapter/analysis.md`, generated by `scripts/adapter_analysis.py`; all 14 arms
evaluated; RESULTS.md § Adapter study):**
- A1 **missed**: median captured fraction of the weighted fit at 4 bits r8/16/32/64 = 0.551 / 0.614 / 0.679 / 0.747
  (predicted 4–10% / 8–18% / 15–30% / 25–45%); at 3 bits 0.93–0.96 of the 4-bit values (within 1.3×: held). The
  plain rank-16 fit scored on the weighted error captures 0.055, i.e. 0.11 of the weighted fit (predicted 0.5–0.8).
- A2 **missed**: ratios at 4 bits r8/16/32/64 = 0.38/0.32/0.28/0.23 on C1p and 0.60/0.55/0.51/0.44 on C2 (predicted
  0.85–0.97 … 0.40–0.75); 3 bits 0.34/0.29/0.24/0.19 and 0.58/0.52/0.48/0.41. 1 − ratio is 0.7–1.2 × the median
  captured fraction on C1p and 0.4–0.9 × on C2 (the "within 0.5–1.5 ×" part held on C1p, partly on C2).
- A3 **missed at r8/r16, held at r64**: KL / uniform curve at the same bpw = 0.49 / 0.78 (r8), 0.54 / 0.91 (r16),
  0.77 / 1.38 (r32), 1.63 / 3.19 (r64) at 4 bits (C1p / C2); the adapter beats the curve at r8 and r16 on both sets,
  by little on C2. "None beats the B₄ allocation" not checked (different probe sets, see RESULTS.md).
- A4 **missed**: KL(plain r16)/KL(w r16) = 2.93 / 1.70 at 4 bits, 3.30 / 1.80 at 3 bits (predicted 1.05–1.30).
- A5 **missed on the KL, held on the error**: KL(alt16)/KL(w r16) = 1.25 / 1.12 (4 bits), 1.27 / 1.09 (3 bits),
  predicted 0.85–1.00; final weighted error 0.964 of the single fit's (predicted 0.85–0.98). Checked against the
  one-round variant (protocol deviation).
- A6 **held**: max change 9.2e-8 of the RTN error; max |A16|, |B16| = 3.6, no overflow.
- A7 **held**: u4 within 2.5e-5 and u3 within 2.1e-5 (relative) of session A on both sets.
- A8 **missed**: 30 s per matrix median (max 70 s), 95 min per weighted configuration; arms 30–31 min (held); peak
  RSS 2.99 GB in the evaluation stage (bound of 2.6 GB missed).

## Session C predictions (written 2026-10-22 before the run; committed on their own; protocol `research/SESSION_C_PROTOCOL.md`)

Additive-model values (KL of s2/bg16 + the summed single costs; mean of the two probe domains) are in
`results/desktop/session_c/c_plan.json`, computed before the run by `scripts/session_c.py --plan-only`. The model
overpredicts the uniform arms: measured / predicted is 0.921 for uniform 5 (0.0730 / 0.0792) and 0.866 for uniform 6
(0.0205 / 0.0237), so the ranges below are the additive values times 0.85-1.00 unless stated. KL is the mean of the
two probe domains; ratios are per domain against uniform RTN at the same budget.

- C1. c0: uniform 6 on the CPU within 1e-4 relative of session B's GPU record in each domain (a check on 2026-10-22,
  before this file, gave 1.8e-5 and 4.1e-5).
- C2. Uniform 7: KL 0.0042-0.0065; uniform 8: 0.0011-0.0020 (from uniform 6 times the measured median single ratio
  per bit, 0.236-0.247, plus the 0.0002 of the BF16 + RTN8-embedding base; estimated).
- C3. B5 {6,5,4} (41 / 128 / 27 matrices at 6 / 5 / 4): KL 0.047-0.056 (additive 0.0555); ratio to uniform 5 at most
  0.80 in both domains, upper end of the 95% interval below 0.85.
- C4. B5 with an exact tier counted at idx8 size (2 exact, 34 / 125 / 35 at 6 / 5 / 4): at most the B5 {6,5,4} arm's
  KL; idx8 arm / {6,5,4} arm 0.90-1.00 (additive 0.944); the difference may sit inside the intervals.
- C5. B6 with idx8 accounting (5 exact, 165 at 6, 26 at 5): KL 0.0115-0.0140 (additive 0.0139); ratio to uniform 6
  (CPU, c0) 0.55-0.70 in both domains.
- C6. B6 with the exact tier at 16 bits (4 exact, 141 at 6, 51 at 5): KL 0.0140-0.0167 (additive 0.0166); idx8 arm /
  raw arm 0.80-0.90 (additive 0.841): counting the exact matrices at their idx8 size is worth 10-20% of the KL at
  this size.
- C7. B7 with idx8 accounting (52 exact = 21.7% of the weights, 144 at 6): KL 0.0055-0.0067 (additive 0.0067); it is
  **worse** than uniform 7 (ratio above 1 in both domains): with no 7- or 8-bit tier, keeping matrices exact does
  not pay at 7 bits per weight. Main hypothesis of the session.
- C8. Random control at B6 (same tiers, seed 0: 7 exact, 159 at 6, 30 at 5; additive 0.0345): at least 1.8 times the
  B6 idx8 arm's KL, and above uniform 6.
- C9. For every c2 arm, measured / additive prediction in 0.85-1.00.
- C10. Per-domain ratios to uniform (C3, C5, C7) differ between C1p and C2 by less than 0.10.

### Check of the session C predictions, 2026-10-22 (`results/desktop/session_c/analysis.json`, written up in `RESULTS.md` § Session C; predictions above unchanged)

- C1 held: uniform 6 CPU vs GPU 1.8e-5 / 4.1e-5 relative.
- C2 missed: uniform 7 KL 0.00922 (predicted 0.0042-0.0065), uniform 8 0.00434 (predicted 0.0011-0.0020). Cause: the
  4^-Δb extrapolation from 6 bits; session A's uniform 8 record (0.00434) already contradicted it and was not checked.
- C3 held: B5 {6,5,4} KL 0.0538, ratios 0.759 / 0.718, upper ends 0.783 / 0.751.
- C4 held: idx8 arm / {6,5,4} arm 0.996 (mean of the domains).
- C5 held: B6 idx8 KL 0.0139, ratios 0.681 / 0.670.
- C6 held: B6 raw KL 0.0166, idx8 / raw 0.835.
- C7 missed: B7 is better than uniform 7 (0.719 / 0.693), not worse; same cause as C2.
- C8 held: random control 2.42 × the B6 idx8 arm (mean), above uniform 6.
- C9 missed: measured / additive 0.969-1.022; two arms above 1.00 (1.002, 1.022).
- C10 held: per-domain ratios differ by 0.041 (B5), 0.011 (B6), 0.026 (B7).

## Session D predictions (written 2026-10-22 before the run; committed on their own; script `scripts/session_d.py`)

Same harness, CPU, probe sets and idx8 accounting as session C. Budgets B7.5 = 7.6797 and B8 = 8.1875 bits per
non-embedding weight (B8 = the size of uniform RTN 8, measured KL 0.004341). Plan with the allocations and the values
below: `results/desktop/session_d/d_plan.json` (`--plan-only`, before the run).

- d1 arms: measured-cost allocations {exact, 6, 5}. B7.5: 75 exact (32.4% of the weights), 121 at 6, additive 0.00509.
  B8: 95 exact (43.3%), 101 at 6, additive 0.00385.
- d2 arms: exact + rest at RTN 7, a heuristic (no 7-bit single costs measured; exact chosen by 6-bit cost per extra
  bit). B7.5: 39 exact (13.8%), 157 at 7; B8: 65 exact (27.6%), 131 at 7. Estimated values (uniform 7 minus its excess
  times the exact matrices' share of the 6-bit costs): 0.00329 and 0.00232.

- D1. d1 B7.5: KL 0.0048-0.0054 (additive ± 5%, as session C's allocations, 0.97-1.02); above uniform 8's 0.00434.
- D2. d1 B8: KL 0.0037-0.0040; ratio to uniform 8 0.85-0.93 in both domains.
- D3. d2 arms: KL within 0.7-1.5 times the estimate (0.0023-0.0049 at B7.5, 0.0016-0.0035 at B8); this is the
  weakest prediction, because 7-bit costs are assumed proportional to 6-bit costs (session C showed uniform RTN's KL
  falls only 2.1-2.2 × per bit above 6 bits, and which matrices cause that is not known).
- D4. At each budget the d2 arm (rest at 7) has a lower KL than the d1 arm (rest at 6).
- D5. d2 at B8 beats uniform 8: ratio below 0.80 in both domains.
- D6. Both families improve from B7.5 to B8 (lower KL at B8).

### Check of the session D predictions, 2026-10-22 (`results/desktop/session_d/analysis.json`, written up in `RESULTS.md` § Session D; predictions above unchanged)

Note: the budget B7.5 is 7.6836 in the code that ran; "7.6797" above was a typing error (the arms and values in
`d_plan.json` are those of 7.6836).
- D1 held: d1 B7.5 KL 0.00504, above uniform 8.
- D2 missed: d1 B8 KL 0.00379 (inside 0.0037-0.0040), ratios 0.925 (C1p) and 0.819 (C2); C2 below 0.85.
- D3 missed: d2 measured / estimate 0.637 (B7.5) and 0.646 (B8), below 0.7.
- D4 held: d2 below d1 at both budgets (0.0021 vs 0.0050; 0.0015 vs 0.0038).
- D5 held: d2 B8 / uniform 8 0.344 in both domains.
- D6 held: both families lower at B8 than at B7.5.

## Session E predictions (written 2026-10-22 before the run; committed on their own; script `scripts/session_e.py`)

Uniform RTN 7 with one matrix left exact, for the first 48 matrices of session D's d2 order (`e_plan.json`); the
matrix's 7-bit cost in this background is KL(uniform 7) - KL(arm), uniform 7 = 0.009222 (session C). Arms run in rank
order; if the run stops early, the checks below apply to the arms that finished.

- E1. The first four (layers.2 down_proj, layers.27 up/gate/down_proj; 6-bit costs 0.0112 of the 0.0235 total, 48%)
  carry together at least 0.0045 (half of uniform 7's excess over the 0.0002 base).
- E2. The summed 7-bit costs of ranks 0-38 are within 15% of the joint removal measured in session D (0.009222 -
  0.002095 = 0.00713): additivity holds inside the uniform-7 background.
- E3. Spearman between 7-bit and 6-bit costs over the measured matrices: at least 0.6.
- E4. The largest single 7-bit cost belongs to layers.2.mlp.down_proj or layers.27.mlp.up_proj and is at least 0.0015.

### Check of the session E predictions, 2026-10-22 (`results/desktop/session_e/analysis.json`, written up in `RESULTS.md` § Session E; predictions above unchanged)

48 of 48 arms ran.

- E1 held: the first four carry 0.00507 (≥ 0.0045).
- E2 held: ranks 0-38 sum 0.00631, 0.885 of the joint removal 0.00713 (inside ±15%; the sum is below the joint).
- E3 held: Spearman 0.82 (≥ 0.6).
- E4 held: the largest is layers.27.mlp.up_proj, 0.00223 (≥ 0.0015).

## Session F predictions (written 2026-10-23 before the run; committed on their own; script `scripts/session_f.py`)

llama.cpp b11727 Q8_0, Q6_K and Q5_K_M without imatrix (`results/desktop/session_f/llamacpp.json`), dequantized,
with our RTN 8 g128 embedding so that only the linears differ (f0), against our arms at the same linear size
(`f_plan.json`: 8.5, 6.5625 and 5.6417 bits per linear weight, norms excluded). Mean probe KL (C1p, C2). Estimates for
llama.cpp are interpolated on our uniform RTN g128 curve (log-linear between uniform 5, 6, 7 and 8 of sessions B and
C), then lowered because k-quants use 16- or 32-weight sub-blocks where our RTN uses 128-weight groups.

- F1. llama.cpp KL: Q8_0 0.0015-0.0040, Q6_K 0.006-0.015, Q5_K_M 0.015-0.040.
- F2. Our arms within 5% of the additive prediction for the MILP arms (t16-6-5: 0.00321, 0.00979, 0.02685), as in
  sessions C and D. For the exact + 7 arms the measured KL is below the additive prediction (session E: the joint
  removal is 1.13 times the sum of single costs): t16-7 at 7.86 bpw 0.0016-0.0024, t16-7-fill at 8.50 bpw
  0.0009-0.0016.
- F3. At Q8_0's size, t16-7-fill has lower KL than Q8_0 on both probe domains, and so has t16-7 at 0.64 bits per
  weight less.
- F4. At Q6_K's and Q5_K_M's sizes llama.cpp is lower than our MILP arm: ours / llama.cpp between 1.0 and 1.8 for
  both. Reason: at 5-7 bits the group size (RTN g128 against 16-32-weight sub-blocks) matters more than the
  allocation; the two are independent, and an allocation over k-quant tiers was not tested here.
- F5. Q8_0 with its own q8_0 embedding differs from Q8_0 with our RTN 8 g128 embedding by less than 10% of KL.

### Check of the session F predictions, 2026-10-23 (`results/desktop/session_f/analysis.json`, written up in `RESULTS.md` § Session F; predictions above unchanged)

- F1 missed (Q5_K_M): Q8_0 0.00376 and Q6_K 0.01335 inside their ranges; Q5_K_M 0.0498, above 0.015-0.040.
- F2 held: MILP arms 0.985, 0.993, 0.990 of the prediction; t16-7 0.00184 (0.0016-0.0024), t16-7-fill 0.00125
  (0.0009-0.0016).
- F3 held: ours / Q8_0 0.322 / 0.345 (fill) and 0.451 / 0.534 (t16-7) on C1p / C2.
- F4 missed: ours / llama.cpp 0.689 / 0.768 at Q6_K and 0.533 / 0.536 at Q5_K_M, below the predicted 1.0-1.8.
- F5 held: own embedding / RTN 8 embedding 0.992.

## Session G predictions (written 2026-10-23 before the run; committed on their own; script `scripts/session_g.py`)

llama.cpp b11727 with an imatrix (calibration set C1, 128 × 512 tokens; the probe sets are not in it), and our MILP
over llama.cpp's own tiers (`g_plan.json`): exact (idx8 size), Q8_0, and Q6_K / Q5_K / Q4_K quantized with the
imatrix, at session F's sizes. Tier costs are estimated (`scripts/session_g.py` docstring) and scaled by per-type
factors fitted on session F's llama.cpp arms without imatrix (Q8_0 0.88, Q6_K 0.82, Q5_K 1.63; Q4_K assumed equal to
Q5_K); `g_validation.json` records the pre-run checks, including the first estimate that failed. Mean probe KL.
Plan predictions: Q8_0 size k-exact 0.00159; Q6_K size k-exact 0.00666, k-only 0.00776; Q5_K_M size k-exact 0.02277,
k-only 0.02286.

- G1. The imatrix lowers llama.cpp's KL: Q6_K-imat 0.0100-0.0125 (plain 0.01335), Q5_K_M-imat 0.028-0.042 (plain
  0.0498). From the weighted-error drop (0.72 for Q6_K, 0.66 for Q5_K) with KL falling slower than the error, as
  measured for RTN.
- G2. Each g1 arm within 0.75-1.25 of its plan prediction.
- G3. At the Q6_K and Q5_K_M sizes our k-exact arm is below llama.cpp with the imatrix on both probe domains (ours /
  llama.cpp below 1).
- G4. At the Q6_K and Q5_K_M sizes the k-quant arms are below session F's RTN g128 arms at the same size (0.00972 and
  0.02660). At the Q8_0 size k-exact (0.00159 predicted) is not below session F's exact + RTN 7 arm (0.00125): this
  tier set has no 7-bit tier.
- G5. At the Q5_K_M size k-exact and k-only are within 5% of each other (the plan makes one matrix exact).

### Check of the session G predictions, 2026-10-23 (`results/desktop/session_g/analysis.json`, written up in `RESULTS.md` § Session G; predictions above unchanged)

- G1 held: Q6_K-imat 0.01087 (0.0100-0.0125), Q5_K_M-imat 0.03958 (0.028-0.042).
- G2 missed (one arm): measured / predicted 0.622 for Q8_0-size k-exact, outside 0.75-1.25; Q6_K k-exact 0.794,
  k-only 1.015; Q5_K_M k-exact 0.774, k-only 0.829.
- G3 held: k-exact / llama.cpp-imatrix 0.449 / 0.521 at Q6_K and 0.448 / 0.443 at Q5_K_M (C1p / C2).
- G4 missed (second part): the k arms at Q6_K and Q5_K_M sizes are below session F's arms (0.50-0.81, both domains),
  as predicted; at Q8_0's size k-exact (0.000989) is below session F's exact + RTN 7 arm (0.00125), against the
  prediction.
- G5 missed: k-exact / k-only 0.930 at Q5_K_M's size, outside 5%.

## Session H predictions (written 2026-10-23 before the run; committed on their own; script `scripts/session_h.py`, plan `research/STEP3_RUNTIME.md`)

Session G's five allocations built as GGUF files by llama-quantize b11727 (exact matrices as BF16, tiers with the
C1 imatrix, token embedding q8_0) and run in stock llama.cpp on the desktop CPU (4 threads). KL is llama-perplexity's
(`--kl-divergence` against the BF16 GGUF's logits, probe texts C1p and C2, 16 chunks of 512 tokens, second half of
each chunk scored); it is llama.cpp's arithmetic, so it is compared with llama.cpp's own files under the same measure,
not with the harness numbers of sessions F and G.

- H1. Every file has the planned type on all 196 linears, and all 196 dequantized linears equal, bit for bit, the
  tensors session G evaluated.
- H2. Linear bits per weight of the files (exact matrices at 16 bits; computed from the plan in model order):
  Q8_0 size k-exact 9.7189, Q6_K size k-exact 6.7110 and k-only 6.5624, Q5_K_M size k-exact 5.6787 and k-only 5.6417.
  The k-only files are the size of llama.cpp's own file at their size; the k-exact files are larger until the exact
  matrices are stored as idx8 (stage I).
- H3. In llama.cpp's measure our files have lower mean KLD than llama.cpp's file of the same size (Q8_0; Q6_K-imat;
  Q5_K_M-imat) on both probe texts, for all five arms.
- H4. Each ratio ours / llama.cpp (mean of the two texts) is within 0.75-1.33 of session G's harness ratio for the
  same pair (0.264, 0.485, 0.725, 0.446, 0.481 in the order of H2).
- H5. Speed (llama-bench, pp512 and tg128): the k-only files within 15% of llama.cpp's file at the same size on both;
  the Q8_0-size k-exact file (56 BF16 matrices) has lower tg128 than Q8_0.

## Session I predictions (written 2026-10-23 before the run; committed on their own; plan `results/desktop/session_i/i_plan.json`, script `scripts/session_i.py`)

The smallest allocation over llama.cpp's tiers whose predicted probe KL is not above llama.cpp's file at three
accuracy targets (harness KL: Q8_0 0.003756, Q6_K-imat 0.010869, Q5_K_M-imat 0.039576), tier costs as in session G.
Files llama.cpp runs at their true size today (exact matrices as BF16). Planned linear bits per weight (estimated):
Q8_0 target 7.3436 (5 exact, 61 Q8_0, 130 Q6_K), Q6_K-imat target 6.2607 (5 Q8_0, 129 Q6_K, 62 Q5_K; the k-bf16 and
k-only solutions are the same list), Q5_K_M-imat target 5.2085 (k-bf16: 1 Q8_0, 16 Q6_K, 110 Q5_K, 69 Q4_K; k-only:
1, 18, 108, 69; no exact matrix in either). The Q8_0 target's k-only solution is llama.cpp's Q8_0 itself and is not
run. Written after session H's first KL line was seen (llama.cpp Q8_0 on C1p, 0.0025 in llama-perplexity's measure)
and before any other session H result.

- I1. Harness KL measured / predicted: Q8_0-target arm 0.55-0.90 (session G's k-exact arm at that size was 0.62);
  the other three arms 0.75-1.10.
- I2. Harness, both probe domains: the Q8_0-target and both Q5_K_M-imat-target arms have lower KL than llama.cpp's
  file (ours / llama.cpp below 1); the Q6_K-imat-target arm is within ±10% of llama.cpp's mean KL (no claim of
  lower).
- I3. The same relations as I2 in llama.cpp's own measure (llama-perplexity KLD, as session H).
- I4. Files: linear bits per weight as planned; file size against llama.cpp's file at the same accuracy (computed):
  Q8_0 target 575.8 MB vs 639.4 MB (−10.0%), Q6_K-imat target 516.2 vs 532.8 MB (−3.1%), Q5_K_M-imat target 458.2 vs
  482.1 MB (−4.9%).
- I5. Speed (llama-bench tg128, 4 threads): the Q6_K-imat- and Q5_K_M-imat-target files at least 0.97 of the
  generation speed of llama.cpp's file at the same target; the Q8_0-target file within ±10% of Q8_0 (fewer bytes,
  but Q6_K and BF16 matrices cost more compute per weight than Q8_0 on this CPU). pp512 not predicted.

### Check of the session H predictions, 2026-10-23 (`results/desktop/session_h/`, written up in `RESULTS.md` § Session H; predictions above unchanged)

The "stage I" of H2 is stage J in `research/STEP3_RUNTIME.md` since 2026-10-23 (renamed when session I was added).

- H1 held: all five files have the planned type on 196 / 196 linears, and 196 / 196 dequantized linears equal the
  tensors session G evaluated (`h0_files.json`, `h1_ground_truth.json`).
- H2 held: linear bits per weight 9.7189, 6.7110, 6.5624, 5.6787, 5.6417 as computed.
- H3 missed (Q5_K_M size, C2): ours / llama.cpp KLD 0.965 / 0.818 (Q8_0 size, C1p / C2), 0.765 / 0.829 and 0.754 /
  0.794 (Q6_K size), 0.950 / 1.013 and 0.965 / 1.015 (Q5_K_M size): above 1 on C2 at the Q5_K_M size.
- H4 missed for four of five arms: ratio of means 0.890, 0.798, 0.775, 0.985, 0.992 against the harness's 0.264,
  0.485, 0.725, 0.446, 0.481 (only Q6_K-size k-only inside 0.75-1.33 of it). Cause located: the harness averages all
  511 positions and position 0 dominates it for llama.cpp's files (`RESULTS.md` § Session H).
- H5 missed (Q6_K-size k-only tg128 0.81 of Q6_K-imat; Q5_K_M-size k-only pp512 0.91, tg128 1.13 inside; Q8_0-size
  k-exact tg128 0.88 of Q8_0, lower as predicted). The llama-bench runs have standard deviations up to 25% of the mean
  (`h3_bench.json`): the speed comparisons are not resolved by this protocol.

### Session I status, 2026-10-23

Not run. Its plan targets the all-position harness KL, which session H found to be dominated by position 0 for
llama.cpp's files; the plan and the predictions above stay as committed, unchecked.

## Position-0 sensitivity predictions (written 2026-10-23 before the run; committed on their own; script `scripts/pos0_sensitivity.py`)

Harness KL at position 0 only (2-token inputs: the first two tokens of each probe sequence), per linear, at two tiers:
RTN 8 g128 and llama.cpp's Q8_0 tensors; single_on = one linear at the tier, the rest BF16 (cost = increase over the
BF16-linears arm); leave_one_out = all linears at the tier but one BF16. "probe32" = the first tokens of the 16 + 16
probe sequences of C1p and C2. Written without looking at which matrices sessions C-G left exact. Known before: the
all-position runs give position-0 KL 1.5662 (uniform RTN 8) and 1.3905 (Q8_0) on probe32 (`position_split.md`), and
an allocation with one exact matrix (session G, Q5_K_M size) halves its k-only twin's position-0 KL (0.788 vs 1.516).

- P1. Full-tier arms on probe32 equal the position_split values within 1% (RTN 8 1.5662, Q8_0 1.3905).
- P2. For both tiers, at least one leave_one_out arm has position-0 KL below 50% of the full-tier value (probe32).
- P3. Single_on, RTN 8, probe32: the top 5 linears hold at least 80% of the summed single-matrix cost of the 196.
- P4. The top single_on linear (RTN 8, probe32) is in layers 0-3 (hypothesis: the large first-token activations).
- P5. The top single_on linear and the lowest leave_one_out linear are the same matrix, for both tiers, and the same
  for probe32 and all256.

### Check of the position-0 sensitivity predictions, 2026-10-23 (`results/desktop/session_h/pos0_sensitivity.json`; `RESULTS.md` § Session H; predictions above unchanged)

- P1 held: full-tier arms 1.566160 (RTN 8) and 1.390495 (Q8_0) on probe32, equal to position_split's values.
- P2 missed: the lowest leave_one_out arm is 0.627 (RTN 8) and 0.671 (Q8_0) of the full-tier value, not below 0.5.
- P3 held: top 5 hold 0.9994 (RTN 8; top 3 0.9974).
- P4 missed: the top linear is `model.layers.27.mlp.up_proj` (layer 27 of 28).
- P5 held: `model.layers.27.mlp.up_proj` is the top single_on and the lowest leave_one_out linear for both tiers, on
  probe32 and all256.


## Step 0 predictions: position-0 costs at more tiers (written 2026-10-23 before the run; committed on their own; plan `research/REVIEW_2026-10-23.md` § 4; script `scripts/pos0_sensitivity.py --probe-only`)

Single_on position-0 cost (probe32, increase over the BF16-linears arm) at RTN 4, 5, 6, 7, 8 g128, Q8_0, and the pure
imatrix k-quant tiers Q6_K, Q5_K_S, Q4_K_S; pair = `model.layers.27.mlp.up_proj` + `.gate_proj`.

- S0-1. The RTN 8 and Q8_0 single_on values equal those of the first position-0 run (same tokens, same code path)
  within 1e-6 absolute.
- S0-2. At every tier the two pair matrices are the top two single_on costs. Their share of the summed single_on
  cost is at least 0.9 at 6 bits and above (RTN 6-8, Q8_0, Q6_K), and at least 0.5 at RTN 4, RTN 5, Q5_K_S, Q4_K_S.
- S0-3. pair_bf16 (all linears at the tier but the pair BF16) has position-0 KL below 0.05 at RTN 8 and Q8_0, and below
  0.3 at RTN 6 and Q6_K.
- S0-4. pair_only (the pair at the tier, the rest BF16) is within 0.75-1.25 of the all-linears value at RTN 8 and Q8_0.
- S0-5. For the bg16 single costs of sessions A and B at 4, 5 and 6 bits (all positions), the position-0 term
  (single_on cost / 511) is below 5% of the single cost for at least 90% of the 196 matrices at each width.

## Step 2 predictions: corrected costs (written 2026-10-23 before the run; committed on their own; script `scripts/step2_costs.py`)

Corrected bg16 single costs over positions 1-510, (511 x cost_all − cost_pos0) / 510, from sessions A/B (RTX 3090)
and step 0's position-0 costs (desktop CPU), checked against direct measurements on the desktop CPU with the harness's
new position split: `model.layers.27.mlp.up_proj` at 6 bits, `model.layers.2.mlp.down_proj` at 5,
`model.layers.13.self_attn.o_proj` at 4, and the bg16 base.

- S2-1. For each of the three, corrected / direct is within 0.85-1.15, or the two differ by less than 2e-5 absolute
  (the A/B base and a CPU base differ by about 5e-6; the GPU and CPU runs are not bit-identical).
- S2-2. The direct all-position costs equal sessions A/B's within the same tolerance (same plans, other device).
- S2-3. `model.layers.27.mlp.up_proj`'s corrected 6-bit cost is below 25% of its all-position cost (the position-0
  term dominates it).

### Check of the step 0 predictions, 2026-10-23 (`results/desktop/step0/pos0_tiers.json`; `RESULTS.md` § Step 0; predictions above unchanged)

- S0-1 held: RTN 8 and Q8_0 single_on values equal the first run's (maximum absolute difference 0).
- S0-2 missed: the pair are the top two at seven tiers but not at RTN 5 and RTN 4, where `layers.2.mlp.down_proj`
  enters; their share is 0.985, 0.973, 0.946 at RTN 8, Q8_0, Q6_K but 0.897 at RTN 7 and 0.815 at RTN 6 (predicted at
  least 0.9); 0.643 and 0.488 at RTN 5 and 4 (predicted at least 0.5: RTN 4 misses), 0.995 and 0.989 at Q5_K_S and
  Q4_K_S. The wrong assumption: that the pair dominates at every width; an early down_proj grows below 7 bits.
- S0-3 missed in part: pair_bf16 0.0376 (RTN 8, held), 0.0520 (Q8_0, above 0.05), 0.5095 (RTN 6, above 0.3), 0.1233
  (Q6_K, held).
- S0-4 held: pair_only / all-linears 0.949 (RTN 8) and 0.911 (Q8_0).
- S0-5 held: 0.98 of the matrices at each of 4, 5 and 6 bits.

### Check of the step 2 predictions, 2026-10-23 (`results/desktop/step2/corrected_costs.json`, field `check`; predictions above unchanged)

- S2-1 held: corrected / direct 0.99999, 0.99998, 0.99881.
- S2-2 held: direct all-position costs equal sessions A/B's to 1.2e-3 relative (largest difference 8.5e-7 absolute).
- S2-3 held: 0.000318 / 0.003748 = 0.085.

## Step 3 predictions: allocation for positions 1-510 (written 2026-10-23 before the run; committed on their own with the plan; plan `results/desktop/step3/s3_plan.json`, script `scripts/step3.py`)

The plan's cost model (session G's estimate with every input over positions 1-510, step 2's corrected costs) predicts
session G's measured positions 1-510 KL at 0.98-1.01 of the measurement for its Q8_0 and Q6_K arms, and 1.18-1.19 for
its Q5_K_M arms (`s3_plan.json`, `validation_session_g`). Planned arms (exact / Q8_0 / Q6_K / Q5_K / Q4_K): Q8_0 size
k-exact 17 / 167 / 12 / 0 / 0 (predicted 0.000805), k-bf16 3 / 182 / 11 / 0 / 0 (0.000895); Q6_K size 0 / 32 / 133 /
30 / 1 for all three sets (0.004884; k-exact and k-bf16 differ from k-only in two matrices); Q5_K_M size 0 / 2 / 46 /
137 / 11 (0.013033). References over positions 1-510 (§ Session H): Q8_0 0.001037, Q6_K-imat 0.006618, Q5_K_M-imat
0.015908. All harness, mean of C1p and C2.

- S3-1. Measured / predicted: 0.85-1.15 for the Q8_0- and Q6_K-size arms; 1.05-1.30 for the Q5_K_M-size arm.
- S3-2. Ours / llama.cpp at the same size: Q8_0 k-exact 0.70-0.90, Q8_0 k-bf16 0.78-0.95, Q6_K-size arms 0.68-0.82,
  Q5_K_M-size arm 0.90-1.05 (no gain claimed there).
- S3-3. The Q6_K-size k-only arm is 0.90-0.99 of session G's Q6_K k-only arm (0.005086 over positions 1-510).
- S3-4. The Q6_K- and Q5_K_M-size arms have position-0 KL above 0.5 (the plan leaves the last-layer pair quantized).
- S3-5. The three reference files re-evaluated in this run equal the position split's values within 1%.

### Check of the step 3 predictions, 2026-10-23 (`results/desktop/step3/analysis.json`; `RESULTS.md` § Step 3; predictions above unchanged)

- S3-1 held for the Q8_0 arms (measured / predicted 0.954, 0.941) and the Q5_K_M arm (1.180); missed for the three Q6_K
  arms (1.342, 1.336, 1.332; predicted 0.85-1.15).
- S3-2 held for Q8_0 k-exact (0.740), Q8_0 k-bf16 (0.812) and Q5_K_M (0.967); missed for the Q6_K arms (0.983-0.990;
  predicted 0.68-0.82).
- S3-3 missed: 1.280 of session G's Q6_K k-only arm (predicted 0.90-0.99).
- S3-4 held: position-0 KL 1.66 (Q6_K arms) and 2.10 (Q5_K_M).
- S3-5 held: equal to 1e-15 relative.
- The wrong assumption behind the misses: that the cost model's accuracy on session G's arms carries over to arms the
  MILP chose with that model (`RESULTS.md` § Step 3, Failures).

## GPU validation predictions: desktop GTX 1050 Ti against the desktop CPU (written 2026-10-23 before the run; committed on their own; harness commit 4343639)

Runs, both with `--device cuda --ref-cache --pos-chunk 128 --batch 1` in a separate venv with torch 2.14.1+cu126 (the
CPU runs used torch 2.14.1+cpu, live reference, whole-sequence head, batch 4):
G1 = `scripts/step3.py --stages eval` (the 9 evaluations of step 3, same plan `s3_plan.json`);
G2 = `scripts/step2_costs.py --stages check` (bg16 base and the 3 bg16 singles of step 2).
Output `results/desktop/gpu_check/`. Harness KL over positions 1-510, mean of C1p and C2.

- GV-1. G1: GPU / CPU KL within 0.995-1.005 for each of the 9 evaluations.
- GV-2. G2: the three single costs over positions 1-510 (arm − bg16 base) within 0.99-1.01 of the CPU's.
- GV-3. The order of the 9 G1 evaluations by KL is the CPU's, except where two CPU values differ by under 1%.
- GV-4. Time per evaluation 20-90 s (CPU: 454-492 s), so 5-24 times faster; building the probe reference takes under
  3 minutes. Peak allocated GPU memory under 3.3 GB (the card has 4 GB; Windows used 0.77 GB on 2026-10-23); no
  out-of-memory error.

### Check of the GPU validation predictions, 2026-10-23 (`results/desktop/gpu_check/analysis.json`; `RESULTS.md` § GPU validation; predictions above unchanged)

- GV-1 held: GPU / CPU 0.999959-1.000053 for the 9 evaluations.
- GV-2 held: 0.999974-1.000297.
- GV-3 held: the same order.
- GV-4 held in part: 15.3-102.8 s per evaluation (predicted 20-90 s: two single-matrix evaluations were faster, the two
  k-quant llama.cpp files slower); reference build 29-33 s; peak allocated 2.78 GB, no out-of-memory error.

## Session S phase 1 predictions: SmolLM2-360M, uniform arms and single-matrix costs (written 2026-10-23 before the run; committed on their own; plan `research/SESSION_S_PLAN.md`)

Harness KL, mean of C1p and C2; "cost" = increase over the bg16 base (linears BF16, embedding RTN 8). Qwen3-0.6B-Base
values for comparison are measured (`position_split_summary.json`, `step2/corrected_costs.json`).

- SS-1. Position 0 term (KL at position 0 / 511) is more than 30% of the all-position mean for uniform RTN 8, and less
  than 30% for uniform RTN 4 (Qwen3: 71% at RTN 8, 17% at RTN 6).
- SS-2. At RTN 8 and at RTN 6, the 3 matrices with the largest position-0 single cost hold at least 80% of the summed
  position-0 single cost (Qwen3: 99.7% at 8-bit tiers for 2 matrices). The largest is a `down_proj` in layers 0-3 (the
  super-weight location the literature reports for Llama models; on Qwen3 it was the last layer's MLP instead).
- SS-3. The top 10% of matrices (22 of 224) hold 30-60% of the summed positions 1-510 single cost at each of RTN 4, 5,
  6 (Qwen3: 42-45%).
- SS-4. Additive prediction (base + summed single costs) / measured uniform KL over positions 1-510: 0.85-1.15 at RTN
  5, 6 and 8; 0.65-1.0 at RTN 4 (interactions larger at low width).
- SS-5. Uniform curve: KL(b − 1) / KL(b) over positions 1-510 between 2.5 and 5 for b = 5, 6, 7, 8 (Qwen3: 3.6-3.9).
- SS-6. Single-matrix evaluations take 5-15 s each on the desktop GPU; phase 1 (902 evaluations) takes 1.5-4 h.

## Session S phase 2 predictions: allocations on SmolLM2-360M (written 2026-10-23 before the run, after phase 1, unchecked; committed on their own with the plan `results/desktop/session_s/s_plan.json`)

The plan (measured phase-1 single costs over positions 1-510, additive model) predicts, as a ratio to the measured
uniform RTN b at the same size (uniform positions 1-510 KL: RTN 5 0.060034, 6 0.017990, 7 0.004726, 8 0.001707):
B5 t6-5-4 0.68, B5 t16-6-5-4 raw 0.68 / idx8 0.64, B6 t16-6-5 raw 0.73 / idx8 0.60, B6 t16-8-6-5 raw 0.53 / idx8
0.53, B7 t16-8-6-5 raw 0.79 / idx8 0.75, B8 t16-8-6 raw 0.85 / idx8 0.72; random control (B6 t16-6-5 raw tiers,
random placement) 1.70.

- SS-7. Measured / predicted between 0.90 and 1.20 for every planned arm (phase 1: the additive model gives 0.97-1.01
  of the uniform arms).
- SS-8. Measured / uniform at the same size: B5 arms at most 0.80; B6 t16-6-5 at most 0.85 (raw) and 0.75 (idx8); B6
  t16-8-6-5 at most 0.70; B7 at most 0.90; B8 at most 0.95 (raw) and 0.85 (idx8). The carry-over criterion of the
  plan (B5 or B6 with the idx8 exact tier at most 0.85; Qwen3 0.78-0.81) holds.
- SS-9. The random control's KL is at least 1.5 times the B6 t16-6-5 raw arm's.

### Check of the session S predictions, 2026-10-23 (`results/desktop/session_s/analysis_phase1.json`, `analysis_phase2.json`; `RESULTS.md` § Session S; predictions above unchanged)

- SS-1 missed in part: the position-0 term is 0.184 of the all-position mean at RTN 8 (predicted more than 0.30;
  Qwen3 0.71) and 0.027 at RTN 4 (held). The wrong assumption: that position 0's share is a property of quantization
  in general; on SmolLM2-360M position 0 diverges less (KL 0.20 at RTN 8 against 1.57 on Qwen3).
- SS-2 held at RTN 8 (top 3 share 0.835; largest `model.layers.3.mlp.down_proj`, an early down_proj), missed in part
  at RTN 6 (top 3 share 0.690, below 0.8; largest the same matrix).
- SS-3 held: 0.473, 0.442, 0.534 at RTN 4, 5, 6.
- SS-4 held: 0.968, 0.976, 1.009, 0.981 at RTN 4, 5, 6, 8.
- SS-5 held: 4.22, 3.34, 3.81, 2.77 for b = 5, 6, 7, 8.
- SS-6 held: 8.78-12.49 s per single-matrix evaluation (median 8.85); phase 1 2.47 h.
- SS-7 held: 0.970-1.012 for the 11 planned arms.
- SS-8 held for every arm (0.529-0.847); the carry-over criterion held (B5 idx8 0.646, B6 idx8 0.594).
- SS-9 held: random control / B6 t16-6-5 raw 2.47.

## Session K phase 1 predictions: measured k-quant costs on Qwen3-0.6B-Base (written 2026-10-23 before the run; committed on their own; plan `research/SESSION_K_PLAN.md`)

Harness KL over positions 1-510, mean of C1p and C2; cost = increase over the bg16 base.

- SK-1. Pure tier arms, additive prediction (base + summed single costs) / measured: 0.90-1.10 for Q8_0 and Q6_K,
  0.85-1.15 for Q5_K_S and Q4_K_S (RTN on Qwen3 0.98-1.01 at 5-6 bits, SmolLM2 0.97-1.01).
- SK-2. llama.cpp's three reference files equal the GPU validation run's values within 1e-4 relative.
- SK-3. Summed measured cost / summed step-3 estimate per tier: 0.8-1.25 at each of the four tiers; for
  `model.layers.2.mlp.down_proj` at Q4_K the measured cost is at least 3 times the estimate (the hypothesis of
  `RESULTS.md` § Step 3).
- SK-4. With measured costs, measured / predicted is 0.90-1.15 for each of session G's 5 arms and step 3's 6 arms
  (step 3's estimate: 1.33-1.34 for its Q6_K-size arms).
- SK-5. Single-matrix evaluations take 13-25 s each; phase 1 takes 3.5-5.5 h.

## Session K phase 2 predictions: the planned arms (written 2026-10-24 after the plan, before the arms run; committed on their own with `results/desktop/session_k/k_plan.json`)

Harness KL over positions 1-510, mean of C1p and C2, on the probe sets that also gave the costs (in-sample: the
allocation is chosen on the same 32 sequences it is scored on, llama.cpp's files are not, so the ratios below favour
the allocation by an amount this session does not measure). llama.cpp's files at the same sizes measured
0.0010373 (Q8_0), 0.0066176 (Q6_K), 0.0159080 (Q5_K_M) in phase 1. 6 distinct arms (k_plan.json: the Q5_K_M k-bf16
and k-only arms equal k-exact; the Q6_K k-bf16 and k-only arms differ in 2 matrices).

- SK-6. Measured / predicted is 0.95-1.10 for each arm (phase 1: 0.970-1.024 on 11 arms not chosen on these costs;
  an arm chosen on the costs can come out above its prediction, as on SmolLM2: 0.970-1.039).
- SK-7. Arm / llama.cpp at the same size (prediction / llama.cpp from k_plan.json in brackets): Q8_0 k-exact
  0.68-0.80 (0.726), Q8_0 k-bf16 0.76-0.88 (0.810), Q6_K k-exact 0.70-0.84 (0.754), Q6_K k-bf16 and k-only
  0.72-0.85 (0.766), Q5_K_M 0.83-0.95 (0.871).
- SK-8. Per domain, the upper end of the 95% bootstrap interval of arm / llama.cpp is below 1 for every arm at the
  Q8_0 and Q6_K sizes; at Q5_K_M below 1 in at least one domain.
- The plan's decision rule (`research/SESSION_K_PLAN.md`): if the Q6_K- and Q5_K_M-size arms come out at 0.95 or
  more of llama.cpp, the allocation does not beat llama.cpp's imatrix k-quants on this model except at the Q8_0 size.
  Predicted: it does at all three sizes, on these in-sample probe sets.

### Check of the session K predictions, 2026-10-24 (`results/desktop/session_k/analysis_phase1.json`, `analysis_phase2.json`; `RESULTS.md` § Session K; predictions above unchanged)

- SK-1 held: additive / measured 0.985, 1.010, 0.993, 0.968 for the pure Q8_0, Q6_K, Q5_K_S, Q4_K_S arms.
- SK-2 held: the three references equal the GPU validation run's values (relative difference 0).
- SK-3 held: measured / estimated 0.986, 1.057, 1.071, 1.093; `model.layers.2.mlp.down_proj` at Q4_K 9.41 times the
  estimate.
- SK-4 held: 0.970-1.024 for the 11 arms.
- SK-5 held: 14.86-19.34 s per single-matrix evaluation (median 15.76); phase 1 3.78 h.
- SK-6 held: 0.969-1.008 for the 6 arms.
- SK-7 held: 0.725, 0.810 (Q8_0 k-exact, k-bf16), 0.738, 0.743, 0.743 (Q6_K k-exact, k-bf16, k-only), 0.878
  (Q5_K_M).
- SK-8 held: the upper end of every interval is below 1, in both domains for every arm (Q5_K_M: 0.940, 0.871).
- Decision rule: not met; as predicted, the allocation is below 0.95 of llama.cpp at all three sizes, in-sample.

## Session K held-out and llama.cpp predictions (written 2026-10-24 before the runs; committed on their own; code 41a8fe1)

Two runs on the desktop, one after the other. (a) Harness, GPU: stage `heldout` of `scripts/session_k.py` scores the
6 distinct planned arms, llama.cpp's three files and the bg16 base on the held-out sets E1 (WikiText-2 test, 128
sequences), E2 (Catalan, articles disjoint from C2, 128) and E3 (code, 64), none used for the costs or for the
imatrix (C1); KL over positions 1-510, ratio = arm / llama.cpp's file at the same size, per set, paired bootstrap
over the sequences. (b) llama.cpp b11727, CPU: `scripts/session_h.py --plan k_gguf_plan.json` builds the 4 arms
llama.cpp can run at their planned size (Q8_0 k-bf16, Q6_K k-bf16, Q6_K k-only, Q5_K_M), checks them, and scores
them and llama.cpp's files with `llama-perplexity --kl-divergence` (positions 256-510 of each 512-token chunk) on
C1p and C2 (16 sequences) and on the first 32 sequences of E1, E2, E3. Probe-set ratios over positions 1-510 from
`RESULTS.md` § Session K: Q8_0 k-exact 0.725, k-bf16 0.810; Q6_K 0.738-0.743; Q5_K_M 0.878.

- SKH-1. Harness, arm / llama.cpp over positions 1-510, on each of E1 and E2: Q8_0 k-exact 0.70-0.85, Q8_0 k-bf16
  0.78-0.92, the three Q6_K arms 0.72-0.88, Q5_K_M 0.85-1.00. On E3: Q8_0 k-exact 0.70-0.95, k-bf16 0.78-1.00, Q6_K
  0.72-0.98, Q5_K_M 0.85-1.08. (The in-sample selection makes held-out ratios higher than the probe ratios, by at
  most 0.10 on the domains of the probe sets.)
- SKH-2. Harness: the upper end of the 95% interval is below 1 on E1 and E2 for every Q8_0- and Q6_K-size arm.
- SKH-3. Harness stage time 50-90 minutes (10 blocks of 32 sequences, 10 arms each).
- SKG-1. Every linear of the 4 GGUF files equals the harness's tensor bit for bit (196 of 196 per file), and the
  files' linear bits per weight (exact at 16) equal the planned bpw within 1e-6.
- SKG-2. llama.cpp KLD / llama.cpp's file at the same size, on C1p and on C2: within 0.06 of the harness's ratio over
  positions 256-510 (`mean_kl_half2`, phase 2 records: Q6_K k-bf16 0.762 / 0.744, k-only 0.764 / 0.743, Q5_K_M
  0.948 / 0.846) for the Q6_K and Q5_K_M arms, within 0.15 for Q8_0 k-bf16 (0.833 / 0.823; session H's largest gap,
  0.11, was at the Q8_0 size).
- SKG-3. llama.cpp on E1, E2, E3 (32 sequences): the Q8_0 k-bf16 and the two Q6_K arms below 1 on every set; Q5_K_M
  below 1 on E1 and E2.

### Check of the session K held-out and llama.cpp predictions, 2026-10-24 (`results/desktop/session_k/analysis_phase3.json`; `RESULTS.md` § Session K; predictions above unchanged)

- SKH-1 held on E1 and E3 for every arm and on E2 for the Q8_0 arms; missed on E2 for the Q6_K arms (0.710, 0.718,
  0.715, below the predicted 0.72) and for Q5_K_M (0.812, below 0.85): better than predicted. The assumption that
  held-out ratios are higher than the probe ones on the probe domains was wrong for E2.
- SKH-2 held: every upper end below 1 on E1 and E2 for the Q8_0- and Q6_K-size arms.
- SKH-3 missed: 44.2 minutes (predicted 50-90); the per-block arm loads were faster than the 38-61 s of the first
  block.
- SKG-1 held: 196 of 196 linears equal in each file, types as planned, linear bpw equal to the plan.
- SKG-2 held: largest gap 0.088 (Q8_0 k-bf16 on C1p, within 0.15); 0.022-0.060 for the others. *Note 2026-10-24 (review): 0.017-0.060; verdict unchanged.*
- SKG-3 held: every ratio below 1 (E3 0.83-0.98).

## Session K iso-error predictions: the smallest size at llama.cpp's error (written 2026-10-24 before the run, after the held-out results above; committed on their own with `results/desktop/session_k/k_iso_plan.json`, code 00c73ec)

Stage `iso-plan` of `scripts/session_k.py`: for each llama.cpp file, the smallest linear budget whose allocation
(Q8_0 size: k-bf16, exact matrices at 16 bits; Q6_K and Q5_K_M sizes: k-only, llama.cpp's tiers) has a predicted
probe KL over positions 1-510 of at most f = 0.90, 0.95, 1.00 times the file's measured probe KL. Planned linear
size / llama.cpp's: Q8_0 0.986, 0.979, 0.973; Q6_K 0.976, 0.968, 0.960; Q5_K_M 0.995, 0.988, 0.981 (f = 0.90, 0.95,
1.00). Stage `iso` scores the 9 arms on the probe sets and on E1, E2, E3 as stage `heldout`; ratios = arm /
llama.cpp's file of the size the arm targets.

- SKI-1. Probe sets: measured / predicted 0.95-1.10 for each arm, so arm / llama.cpp 0.86-0.99 (f = 0.90), 0.90-1.05
  (0.95), 0.95-1.10 (1.00).
- SKI-2. E2: each arm's ratio at most its probe ratio + 0.02. E1: its probe ratio + 0.00 to + 0.07.
- SKI-3. E3: above 1 for every Q6_K- and Q5_K_M-target arm; for the Q8_0-target arms 0.90-1.10.
- SKI-4. The size saving that keeps the error at or below llama.cpp's on both E1 and E2 (ratio and interval upper end
  below 1): the f = 0.90 arm at each of the three sizes (1.4%, 2.4%, 0.5% smaller linears), not the f = 1.00 arms.
- SKI-5. Stage time 30-60 minutes.

### Check of the session K iso-error predictions, 2026-10-24 (`results/desktop/session_k/analysis_phase4.json`; `RESULTS.md` § Session K; predictions above unchanged)

- SKI-1 held: measured / predicted 0.972-1.019; probe ratios 0.874-0.912 (f = 0.90), 0.940-0.968 (0.95),
  0.987-1.017 (1.00).
- SKI-2 held for every arm.
- SKI-3 held for the Q6_K- and Q5_K_M-target arms (1.008-1.272) and for Q8_0 at f = 0.90 (1.019); missed for Q8_0 at
  f = 0.95 (1.103) and 1.00 (1.173), above 1.10. The assumption that E3 adds at most 0.10 at the Q8_0 size held at
  full size (0.853 against 0.810 on the probe sets) but not for the reduced arms, which trade Q8_0 matrices for Q6_K
  ones whose cost on code the probe sets underestimate.
- SKI-4 held: below 1 on E1 and E2 (interval upper ends included) for the f = 0.90 arms only.
- SKI-5 held: 44.4 minutes.

## Session K ladder predictions: demoting the least sensitive matrices, promoting one to BF16 (written 2026-10-24 before the run; committed on their own with `results/desktop/session_k/k_ladder_plan.json`, code b8ee7f0)

Stage `ladder` of `scripts/session_k.py`, probe sets and E1-E3, KL over positions 1-510. (1) From every linear at
Q8_0 (probe KL 0.0010373, `k/pure/80`), the k matrices with the lowest measured increase per weight from Q8_0 to
Q6_K moved to Q6_K, k = 20, 49, 98 (linears 8.2693, 7.9741, 7.4574 bpw), and 49 drawn at random (8.0064 bpw).
Additive predictions / all-Q8_0: 1.133, 1.414, 2.128; random 2.231. (2) The Q6_K-size k-only arm (probe KL
0.0049160) with one matrix set to BF16: the three with the lowest measured cost at their tier
(`layers.2`, `.1`, `.8.self_attn.k_proj`, Q6_K, own costs 4.8e-6 to 7.0e-6; +0.022 bpw each) and, as a control, the
highest among those not at Q8_0 (`layers.25.mlp.up_proj`, Q6_K, 7.2e-5; +0.067 bpw). Additive prediction: the arm
loses the matrix's own cost, 0.10-0.14% of its KL for the three, 1.4% for the control.

- SKL-1. Probe sets, measured / predicted 0.95-1.10 for k = 20, 49, 98, 0.95-1.15 for the random arm; the random arm's
  KL is at least 1.4 times the k = 49 arm's.
- SKL-2. E1 and E2: each ladder arm's ratio to all-Q8_0 (llama.cpp's Q8_0 file, same tensors) within 0.85-1.20
  times its probe ratio.
- SKP-1. Each of the three low-cost promotions changes the probe KL of the arm by -1.0% to +0.5% (no gain of a few
  per cent); on E1, E2 and E3 by -1.5% to +1.0%.
- SKP-2. The control promotion lowers the probe KL by 0.5-3.0%.
- SKP-3. Stage time 35-70 minutes.

### Check of the session K ladder predictions, 2026-10-24 (`results/desktop/session_k/analysis_phase5.json`; `RESULTS.md` § Session K; predictions above unchanged)

- SKL-1 held: measured / predicted 1.026, 1.028, 0.992 (k = 20, 49, 98), 1.019 (random); random / k = 49 1.56.
- SKL-2 held: E1 and E2 ratios 0.96-1.06 times the probe ratios.
- SKP-1 held: probe -0.07% to -0.12%; E1-E3 -0.16% to 0.00%.
- SKP-2 held: -1.32% on the probe sets.
- SKP-3 held: 42.8 minutes.

## Session K Q4_K_M reference and 7-bit costs predictions (written 2026-10-24 before the run; committed on their own; code 59fc3ea)

One GPU run: stage `q4-ref` (llama.cpp's Q4_K_M file with the imatrix, linear 4.775 bpw, `q4_prep/`, on the probe
sets and E1-E3), then stage `r7-measure` (uniform RTN 6, 7, 8 g128 and the bg16 single-matrix cost of every linear
at RTN 7). Harness KL over positions 1-510, mean of C1p and C2. Known: Q5_K_M-imat 0.015908 at 5.642 bpw, all-Q4_K
0.075467 at 4.5, all-Q6_K 0.006618 at 6.5625, all-Q8_0 0.0010373 at 8.5.

- SKQ-1. Q4_K_M-imat on the probe sets: 0.035-0.060.
- SKR-1. Uniform RTN 8 g128 (8.19 bpw) / all-Q8_0: 0.8-1.6. Uniform RTN 6 g128 (6.18 bpw) / all-Q6_K: 1.3-2.5.
- SKR-2. Uniform RTN 7 g128 (7.18 bpw) / all-Q8_0: 2-4; all-Q6_K / uniform RTN 7: 1.5-3.5.
- SKR-3. bg16 base + summed RTN 7 single costs / uniform RTN 7: 0.90-1.10.
- SKR-4. The run takes 60-100 minutes.

*Note 2026-10-24 (review): uniform RTN 6 g128 is 6.1719 bits per weight, not 6.18; predictions unchanged.*

### Check of the Q4_K_M reference and 7-bit cost predictions, 2026-10-24 (`results/desktop/session_k/run_q4ref_r7.log`, `evals.jsonl`; `RESULTS.md` § Session K; predictions above unchanged)

Probe means over positions 1-510. The premise's "all-Q6_K 0.006618" is llama.cpp's Q6_K-imat file (`k/ref/llama/Q6_K-imat`).

- SKQ-1 held: 0.056078 (C1p 0.046256, C2 0.065899). The log line prints the all-position KL (0.0701 / 0.0842); a
  first reading of it as positions 1-510 was corrected before any use.
- SKR-1 half held: RTN 8 / Q8_0 1.232 (held); RTN 6 / Q6_K-imat 2.580 (missed, above 2.5).
- SKR-2 missed: RTN 7 / Q8_0 4.616 (above 4); Q6_K-imat / RTN 7 1.382 (below 1.5). RTN 7 g128 is closer to Q6_K
  than predicted: the harness's RTN is weaker against llama.cpp's imatrix k-quants than assumed.
- SKR-3 held: 0.993.
- SKR-4 held: 69.0 minutes (stages 652 s + 3437 s).

## Session K Q4_K_M-size and 7-bit evaluation predictions (written 2026-10-24 before the run; committed on their own with the plans of 7729c18)

One GPU run: stage `q4-eval` (the one distinct arm of `k_q4_plan.json`, `k/Q4_K_M/k-exact`: 4 matrices at Q6_K, 53
at Q5_K, 139 at Q4_K, 4.7749 linear bpw, predicted 0.042627, 0.760 of Q4_K_M-imat's 0.056078), then `r7-eval` (the
four distinct arms of `k_r7_plan.json`), each on the probe sets and E1-E3. Then the Q4 arm as a GGUF file
(`scripts/session_h.py`, `k_q4_gguf_plan.json`, stock file Q4_K_M-imat). Harness KL over positions 1-510. Known from
the same data: the additive model predicted all-Q4_K to 0.968 of its measured KL, the session K arms to 0.97-1.01.

- SKQ-2. Probe sets, measured / predicted 0.95-1.10.
- SKQ-3. Probe sets, arm / Q4_K_M-imat 0.70-0.86, the 95% interval below 1.
- SKQ-4. Arm / Q4_K_M-imat on E1 0.74-0.88, E2 0.68-0.84, E3 0.78-1.00.
- SKQ-5. GGUF: 196 of 196 linears bit-exact with the harness tensors; the file no larger than Q4_K_M-imat's; mean KLD
  in `llama-perplexity` (positions 256-510) / Q4_K_M-imat's 0.68-0.90 on the probe texts and E1-E2, 0.75-1.05 on E3.
- SKR-5. Each r7 arm, probe sets, measured / predicted 0.95-1.05.
- SKR-6. `k7/Q6_K/k-only+7` / `k/Q6_K/k-only` (both measured): probe 0.95-1.01; E1, E2, E3 each 0.93-1.03.
- SKR-7. `k7/Q8_0/k-bf16+7` / `k/Q8_0/k-bf16`: probe 0.97-1.02.
- SKR-8. `k7i/Q8_0/k-only+7/1.00` (0.9962 of Q8_0's size) / llama.cpp Q8_0: probe 0.97-1.06; E1-E3 0.95-1.10.
- SKR-9. `k7/Q8_0/k-only+7` (every linear at Q8_0) equals llama.cpp's Q8_0 file in the harness to 6 significant
  digits on every set.
- SKQ-6. The two stages together take 25-50 minutes.

### Check of the session K Q4_K_M-size and 7-bit evaluation predictions, 2026-10-24 (`results/desktop/session_k/analysis_phase6.json`; `RESULTS.md` § Session K; predictions above unchanged)

- SKQ-2 held: measured / predicted 1.042.
- SKQ-3 held: 0.792 of Q4_K_M-imat (C1p 0.841 [0.819, 0.865], C2 0.758 [0.726, 0.788]).
- SKQ-4 held: E1 0.803, E2 0.737, E3 0.841.
- SKQ-5 held: 196 of 196 linears bit-exact; file 434,376,704 bytes against 434,384,896; llama-perplexity KLD ratios
  0.856 / 0.784 (C1p / C2), 0.826 / 0.758 / 0.872 (E1 / E2 / E3).
- SKR-5 held: measured / predicted 0.965-1.018.
- SKR-6 held: 0.971 on the probe sets; E1 0.999, E2 0.969, E3 0.948.
- SKR-7 held: 0.990.
- SKR-8 held: 1.018 on the probe sets (the arm was planned to equal Q8_0's error at 0.9962 of its size), E1-E3
  1.014-1.026.
- SKR-9 held: equal to the reference to better than 5e-6 relative on every set.
- SKQ-6 missed: 55.7 minutes (stages 701 s + 2642 s), above 50; the held-out stage of four r7 arms took longer than
  estimated from the single-arm q4 stage.

## Session L run 1 predictions: embedding costs, layer 2's down_proj, recipes (written 2026-10-24 before the run; committed on their own; code 1df7d4b)

Plan `research/SESSION_L_PLAN.md`. Harness KL over positions 1-510, probe sets (mean of C1p and C2) unless stated.
Session K's values used below: bg16 base (RTN 8 g128 embedding, linears BF16) 1.945e-4; costs of
`layers.2.mlp.down_proj` 1.65e-4 (Q8_0), 9.05e-4 (Q6_K-imat), 6.66e-4 (Q5_K-imat), 1.72e-3 (Q4_K-imat); ratios of
the pure linear arms Q6_K / Q8_0 6.4, Q5_K / Q6_K 2.9, Q4_K / Q5_K 3.9.

- SL-1. Everything BF16 (`l/bf16`): KL below 1e-6 (the test copy holds the reference's own weights).
- SL-2. Embedding alone at Q8_0 (linears BF16): cost 0.6-1.6 times the RTN 8 embedding's (1.945e-4).
- SL-3. Embedding cost ratios, each within a factor of 2 of the pure linear arms' ratio: Q6_K / Q8_0 3.2-12.8,
  Q5_K / Q6_K 1.5-5.8, Q4_K / Q5_K 2.0-7.8.
- SL-4. llama.cpp's files with their own Q8_0 embedding (`l/ref/*`) against session K's scoring of the same files
  with the RTN 8 embedding: Q8_0 within ±15%, Q6_K-imat and Q4_K_M-imat within ±3%.
- SL-5. Hypothesis of the review (an outlier the Q6_K quantizer handles badly, not the imatrix): Q6_K without the
  imatrix (`q6pure`) still costs more than Q5_K-imat (above 6.66e-4).
- SL-6. Restoring the largest 0.1% of |w| to BF16 brings Q6_K-imat below Q5_K-imat (`q6i_mag_0.001` < 6.66e-4);
  restoring 1% brings it below 3.3e-4 (twice Q8_0's); restoring the 0.1% with the largest error does at least as
  well as the 0.1% by magnitude.
- SL-7. Weight space: the 0.1% largest squared errors hold a larger share of the Q6_K-imat error of this matrix than
  of its Q5_K-imat error.
- SL-8. Recipes, KL / the same stock file with its own embedding (`l/ref/*`), probe: Q6_K-imat with down_proj at
  Q8_0 0.85-0.93 (additive estimate 0.888), at Q5_K 0.93-0.99 (0.964); Q4_K_M-imat with down_proj at Q8_0
  0.97-1.00 (0.987), at Q5_K 0.98-1.01 (0.996). Held-out E1-E3 for Q6_K-imat with down_proj at Q8_0: 0.80-0.97.
- SL-9. prep takes at most 20 minutes; measure (probe and held-out) at most 75 minutes.

### Check of the session L run 1 predictions, 2026-10-24 (`results/desktop/session_l/analysis_phase1.json`; `RESULTS.md` § Session L run 1)

- SL-1 held: 0 on both probe sets.
- SL-2 held: 0.83 (1.61e-4 against 1.945e-4).
- SL-3 held: 10.9, 4.38, 3.57.
- SL-4 held: 0.970, 0.996, 1.000.
- SL-5 held: 1.68e-3.
- SL-6 missed on two of three parts: `q6i_mag_0.001` 9.02e-4 (not below 6.66e-4), `q6i_mag_0.01` 8.94e-4 (not below
  3.3e-4); `q6i_err_0.001` 8.55e-4, below the magnitude variant as predicted. The assumption that a few weights carry
  this matrix's Q6_K cost was wrong.
- SL-7 held: 0.473 against 0.345.
- SL-8 held: 0.872, 0.966, 0.990, 0.996; held-out 0.867, 0.875, 0.906.
- SL-9 held: 3.2 and 46.6 minutes.

## Session L run 2 predictions: allocated embedding, default-embedding files, recipes in llama.cpp (written 2026-10-24 before the run; committed on their own with `results/desktop/session_l/l_plan.json`, code f413408)

Harness KL over positions 1-510 (probe = mean of C1p and C2); llama.cpp KLD as session K (`llama-perplexity`,
positions 256-510). Predicted values below are `l_plan.json`'s additive predictions. "-defemb" files: llama.cpp's
Q6_K and Q4_K_M with the imatrix and llama.cpp's default tied-embedding type (Q6_K).

- SL2-1. The default-embedding files have the same linear types as the q8_0-embedding ones, an embedding of type
  Q6_K, and are 37.6-37.8 MB smaller. Harness probe KL, default / q8_0 embedding: Q6_K-imat 1.15-1.35 (additive 1.24),
  Q4_K_M-imat 1.01-1.06 (1.03).
- SL2-2. Every allocated arm: measured / predicted 0.90-1.15 on the probe sets.
- SL2-3. Probe KL / the reference file at the same total size: `l/Q8_0/k-bf16/emb` / Q8_0 0.75-0.85;
  `l/Q6_K/k-only/emb` / Q6_K-imat 0.58-0.72 (additive 0.64); `l/Q4_K_M/k-only/emb` / Q4_K_M-imat 0.28-0.40 (0.33);
  `l/Q6_K-def/k-only/emb` / Q6_K-imat-defemb 0.74-0.88 (0.81); `l/Q4_K_M-def/k-only/emb` / Q4_K_M-imat-defemb 0.50-0.66
  (0.58); `l/T1/k-bf16/emb` (9 bits per linear weight) / Q8_0 0.55-0.70 (0.62).
- SL2-4. Held-out: each allocated arm's ratio on E1 and E2 within 0.10 of its probe ratio; on E3 at most 0.15 above.
- SL2-5. h1: every linear and the embedding of every built file equal the evaluated tensors bit for bit.
- SL2-6. llama.cpp KLD, our file / the reference at the same size, on each of C1p, C2, E1, E2, E3: below 1.0 for every
  allocated arm; the Q6_K-imat recipe with down_proj at Q8_0 0.80-0.95.
- SL2-7. Targets (research/TARGETS.md), llama.cpp KLD on every set: T1 arm at most 0.75 of Q8_0's; T2, the
  `l/Q6_K-def/k-only/emb` file still at least 2.5 times Q8_0's; T3, `l/Q4_K_M/k-only/emb` 1.5-2.8 times
  Q6_K-imat-defemb's and `l/Q4_K_M-def/k-only/emb` 3.0-5.0 times.
- SL2-8. Times: prep-stock at most 15 minutes, eval at most 90 minutes, session_h (h0-h2, probe and held-out) at most
  4 hours.

## QAT pilot predictions: block-wise tuning of Q4_K (written 2026-10-24 before the run; committed on their own; code f413408)

Plan `research/QAT_PLAN.md` (approved 2026-10-24); code `mpq/kquant.py`, `scripts/qat_check.py`,
`scripts/qat_blockwise.py` (defaults: C1 sequences 0-111 for training, 112-127 for block MSE, 2 epochs, batch 2,
Adam: latent weights 1e-5, d/dmin 1e-3 of their mean magnitude, 6-bit scales and minimums 1e-2), `scripts/qat_eval.py`.
Every linear at Q4_K (the Q4_K_S-imat-pure file of session G), embedding RTN 8; harness KL over positions 1-510.

- QP-1. `qat_check.py` on Q4_K_S-imat-pure: 196 of 196 matrices dequantize to their `.npy` bit for bit; the codes
  Q4KFake derives from the BF16 weights and the file's scales equal the file's codes for at least 99.9% of the
  weights (hypothesis: llama.cpp's last step sets each code to the nearest for the quantized scales).
- QP-2. Tuning lowers the held-out block MSE (C1 112-127) in at least 26 of 28 blocks; median after / before at most
  0.8.
- QP-3. Probe KL, tuned / Q4_K_S-imat-pure: 0.70-0.95 (hypothesis: tuning against the model's own block outputs
  recovers part of the error that a per-block weight fit leaves).
- QP-4. Held-out: tuned / Q4_K_S-imat-pure below 1.0 on E1, E2 and E3; the ratio on E3 (code) above the one on E1.
- QP-5. Tuning of the 28 blocks takes at most 60 minutes on the GTX 1050 Ti; the check at most 15 minutes on the CPU.

## QAT pilot diagnostic predictions: why block 2 diverged (written 2026-10-24 before the runs; committed on their own; code 99eebb8)

In the pilot (`results/desktop/qat/run1/blocks.jsonl`) block 2's training loss rose from 0.0050 to 0.074 and its
held-out block MSE ended 7.9 times its initial value; every other block finished below its initial value (blocks
0-13 seen when this was written). Diagnostic: blocks 0-2 only, each configuration from llama.cpp's Q4_K tensors,
2 epochs, seed 0, `scripts/qat_blockwise.py` without `--keep-best`; ratio = block 2's held-out MSE after / before.

| config | flags | predicted block 2 ratio |
|---|---|---|
| A | defaults (as the pilot) | above 1 (the divergence reproduces) |
| B | `--lr-s 0` (6-bit scales and minimums frozen) | below 1 |
| C | `--lr-d-rel 0` (d, dmin frozen) | above 1 |
| D | `--lr-s 0 --lr-d-rel 0` (latent weights only) | below 1 |
| E | defaults with `--grad-clip 1.0` | below 1 |

- QD-1. The table above (hypothesis: a step of 1e-2 per Adam update on the integer-valued 6-bit scales flips scale
  roundings of block 2, whose down_proj input has the largest activations).
- QD-2. In A, block 0 and block 1 ratios equal the pilot's to 3 significant digits (same seed, same data).

### Check of the QAT diagnostic predictions, 2026-10-24 (`results/desktop/qat/diag/<config>/blocks.jsonl`)

Block 2 held-out MSE after / before: A 7.897, B 8.191, C 3.065, D 0.877, E 7.264 (blocks 0 / 1: A, B, E 0.909 /
0.866; C, D 0.543 / 0.744).

- QD-1 held for A, C and D, missed for B and E. The hypothesis (the 6-bit scales' learning rate) was wrong: freezing
  them (B) changes nothing; the divergence comes mainly from training d and dmin (with them frozen, C, block 2 falls
  from 7.90 to 3.07, and blocks 0 and 1 improve from 0.909 / 0.866 to 0.543 / 0.744), and the 6-bit scales add the rest
  (D, weights only, has none). Gradient clipping at norm 1 (E) does not prevent it.
- QD-2 held: A reproduces the pilot's blocks 0, 1, 2 (0.909, 0.866, 7.897) to 4 digits.

## QAT run 2 predictions: weights only, keep-best (written 2026-10-24 before the run, after the diagnostic; committed on their own; code 99eebb8)

`scripts/qat_blockwise.py --blocks 0-27 --epochs 2 --lr-s 0 --lr-d-rel 0 --keep-best` (configuration D of the
diagnostic, every block), from llama.cpp's Q4_K_S-imat-pure tensors; evaluated by `scripts/qat_eval.py` as the pilot.

- QR-1. Held-out block MSE after / before at most 1 in all 28 blocks (keep-best) and below 1 in at least 26; median
  at most 0.85.
- QR-2. Probe KL (positions 1-510), tuned / Q4_K_S-imat-pure: 0.60-0.90.
- QR-3. Held-out: tuned / Q4_K_S-imat-pure below 1.0 on E1, E2 and E3; the ratio on E3 above the one on E1.
- QR-4. Tuning takes at most 30 minutes.

### Check of the session L run 2 predictions, 2026-10-25 (`results/desktop/session_l/analysis_phase2.json`, `analysis_phase3.json`; `RESULTS.md` § Session L run 2)

- SL2-1 held: same linear types, Q6_K embedding, 37,680,064 bytes smaller (both); probe 1.214 and 1.024.
- SL2-2 held: 0.956-1.046.
- SL2-3 held: 0.816, 0.619, 0.330, 0.795, 0.590, 0.628.
- SL2-4 held for the six arms.
- SL2-5 held: 10 of 10 files, 196 of 196 linears and the embedding equal.
- SL2-6 held for the six allocated arms (all below 1 on the five sets); missed for the recipe with down_proj at Q8_0:
  0.925-0.966, E3 0.966 above 0.95. The harness overstated the recipe's gain (0.867-0.906).
- SL2-7 held for T1 (0.699-0.732), T2 (4.52-5.90), T3 at the q8_0-embedding size (1.57-1.80); missed for T3 at the
  default size: 2.49-3.10, below the predicted 3.0-5.0.
- SL2-8: prep-stock 2.2 min and session_h 2 h 50 min held; eval 92.4 min missed (at most 90).

### Check of the QAT pilot and run 2 predictions, 2026-10-25 (`results/desktop/qat/run1/analysis.json`, `run2/analysis.json`, `run1/check_q4k.json`; `RESULTS.md` § QAT pilot)

- QP-1 held: 196 of 196 bit-exact; 440,401,920 of 440,401,920 codes equal.
- QP-2: count held (26 of 28 below 1); median missed (0.966, at most 0.8 predicted).
- QP-3 missed: 1.196 (0.70-0.95 predicted). QP-4 missed: E1 1.008, E2 1.235, E3 1.468. Cause: the divergence of blocks
  2 and 27 from training d/dmin and the 6-bit scales (§ QAT diagnostic check).
- QP-5 held: 12.0 min tuning, 1.3 min check.
- QR-1: count held (28 of 28 below 1); median missed (0.916, at most 0.85 predicted).
- QR-2 held: 0.680.
- QR-3 held: E1 0.484, E2 0.771, E3 0.865; E3 above E1.
- QR-4 held: 13.0 min.

## QAT run 2 in llama.cpp predictions (written 2026-10-25 before the run; committed on their own; code f5f22f7)

`scripts/qat_gguf.py` writes run 2's tuned blocks into a copy of llama.cpp's Q4_K_S-imat-pure file;
`scripts/session_h.py --stages h2` scores it and the source file (`llama-perplexity`, positions 256-510; C1p, C2 16
sequences; E1, E2, E3 the first 32, as session K).

- QG-1. The written file has the source's size and tensor layout; 196 of 196 linears dequantize bit for bit to the
  tuned tensors the harness evaluated.
- QG-2. llama.cpp KLD, tuned / Q4_K_S-imat-pure: C1p and E1 0.45-0.70; C2 and E2 0.70-0.92; E3 0.75-0.97 (the harness
  gave 0.478, 0.484, 0.813, 0.771, 0.865; harness and llama.cpp ratios differed by up to 0.15 in session K).
- QG-3. Writing and checking at most 15 minutes; scoring at most 1 hour.

### Check of the QAT run 2 in llama.cpp predictions, 2026-10-25 (`results/desktop/qat/run2_gguf/qat_gguf.json`, `h2_kld.json`)

- QG-1 held: 419,246,080 bytes as the source, same layout, 196 of 196 linears equal.
- QG-2 held: C1p 0.536, E1 0.503 (0.45-0.70); C2 0.800, E2 0.757 (0.70-0.92); E3 0.865 (0.75-0.97).
- QG-3 held: writing and checking 2.2 minutes, scoring 25 minutes.

## QAT run 3 predictions: Q5_K, and the tuned tiers inside the allocation (written 2026-10-25 before the run; committed on their own; code 5e53a75)

Same tuning as run 2 (`--lr-s 0 --lr-d-rel 0 --keep-best`, 2 epochs, C1 0-111). Ratios are tuned / untuned, harness KL
over positions 1-510 and llama.cpp KLD over positions 256-510.

- QT-1. `qat_check.py` on Q5_K_S-imat-pure: 196 of 196 matrices bit-exact; the derived codes equal the file's for at
  least 99.9% of the weights.
- QT-2. Arm A, every linear at Q5_K, against llama.cpp's Q5_K_S-imat-pure: harness probe 0.65-0.92; in both the
  harness and llama.cpp, C1p and E1 0.55-0.85, C2 and E2 0.75-0.97, E3 0.80-1.00 (less to recover than at Q4_K).
- QT-3. Arm B, session L's `l/Q4_K_M-def/k-only/emb` (llama.cpp's default Q4_K_M size: 9 linears Q6_K frozen, 114
  Q5_K and 73 Q4_K tuned, embedding Q5_K as the student's input), against the same arm untuned: harness probe
  0.60-0.90; harness and llama.cpp C1p and E1 0.55-0.85, C2 and E2 0.75-0.97, E3 0.80-1.00.
- QT-4. Arm B in llama.cpp against llama.cpp's default Q4_K_M-imat file (untuned arm 0.573-0.750): C1p and E1
  0.35-0.65; C2 and E2 0.43-0.58; E3 0.50-0.64. Against llama.cpp's default Q6_K-imat (target T3; untuned 2.49-3.10):
  1.4-2.7 on every set.
- QT-5. Each tuning at most 30 minutes; the files keep their source's size and layout, every linear bit-exact against
  the harness tensors.

### Check of the QAT run 3 predictions, 2026-10-25 (`results/desktop/qat/run3/`; `RESULTS.md` § QAT run 3)

- QT-1 held: 196 of 196 bit-exact; 440,401,920 of 440,401,920 codes equal.
- QT-2: harness probe 0.796 held. Harness / llama.cpp: C1p 0.498 / 0.636, E1 0.509 / 0.629 (0.55-0.85: harness missed
  low, llama.cpp held); C2 1.024 / 0.999 (0.75-0.97: missed), E2 0.944 / 0.900 (held); E3 1.129 / 1.039 (0.80-1.00:
  missed). The assumption that a smaller error at Q5_K means a smaller but same-signed gain on every domain was
  wrong: tuning on English alone makes Catalan no better and code worse at Q5_K.
- QT-3 held: harness probe 0.728; harness / llama.cpp C1p 0.585 / 0.653, E1 0.575 / 0.610, C2 0.858 / 0.848,
  E2 0.828 / 0.864, E3 0.985 / 0.959.
- QT-4: against default Q4_K_M-imat held (C1p 0.490, E1 0.421, C2 0.503, E2 0.495, E3 0.611); against default
  Q6_K-imat held for C1p, C2, E1, E2 (1.681, 2.291, 1.702, 2.153), missed for E3 (2.971, above 2.7).
- QT-5 held: 10.8 and 11.0 minutes; same sizes and layouts; 196 of 196 linears bit-exact in both files.

## Session M predictions: mixed calibration and long context (written 2026-10-25 before the run; committed on their own; code a38f111)

Plan `research/SESSION_M_PLAN.md`. llama.cpp KLD over positions 256-510 (C1p, C2, E1, E2, E3) unless stated; "C3
files" are llama.cpp's files with the C3 imatrix (`scripts/prep_m.py`), "C1 files" session F/L's.

- M-1. llama.cpp's own default files, C3 / C1 imatrix: Q4_K_M and Q6_K KLD 3-20% lower on E2 and on E3, and within
  -5% to +10% on E1.
- M-2. QAT with C3, every linear Q4_K, tuned / the C3 Q4_K_S-imat-pure file: E1 0.50-0.75, E2 0.60-0.85, E3 0.60-0.88.
- M-3. QAT with C3, every linear Q5_K, tuned / the C3 Q5_K_S-imat-pure file: below 1 on all five sets; E1 0.60-0.88,
  E2 0.70-0.97, E3 0.75-0.99.
- M-4. Session L's allocation at the default Q4_K_M size from the C3 tier files, tuned with C3, against llama.cpp's
  default Q4_K_M with the C3 imatrix (same size, same calibration data): 0.40-0.70 on every set.
- M-5. That file against QAT run 3's arm B (C1 tuning, C1 tiers): KLD lower on E2 and E3, higher on E1 and C1p by at
  most 25%.
- M-6. Long context: for each of our files and its llama.cpp reference at the same size, the ratio at `-c 2048`
  (positions 1024-2047) is within 0.10 of the ratio at `-c 512` on the same L text, and below 1 on L1, L2 and L3.
- M-7. Times: prep_m at most 30 minutes; each tuning at most 15 minutes; the whole chain at most 9 hours.

### Check of the session M predictions, 2026-10-25 (`results/desktop/session_m/analysis_m.md`; `RESULTS.md` § Session M)

- M-1 held in part. Q4_K_M, C3 / C1: E2 0.964, E3 0.850 (3-20% lower: held), E1 1.031 (held). Q6_K: E3 0.965 and E1
  1.012 held; E2 0.977 (2.3% lower) missed the 3% floor: at Q6_K the imatrix moves Catalan less than predicted.
- M-2 held for E1 (0.569) and E3 (0.663); E2 0.524 missed below 0.60. Mixed tuning helps Catalan more than predicted.
- M-3: below 1 on all five sets and E1 0.667 held; E2 0.591 (below 0.70) and E3 0.683 (below 0.75) missed low. The
  prediction carried run 3's English-only Q5_K result (small, domain-narrow gain) into a mixed calibration; with
  Catalan and code in the calibration the Q5_K gain is about as large as at Q4_K.
- M-4: 0.393-0.492; held on C1p, E1, E3; missed low on C2 (0.3995) and E2 (0.393), below the 0.40 floor.
- M-5 held: E2 0.765 and E3 0.684 (lower than run 3), E1 1.096 and C1p 1.073 (higher by at most 25%).
- M-6 held: for the five same-size files the 2048 / 512 ratios differ by at most 0.036 (largest: l/Q6_K-def on L2,
  0.809 against 0.774) and are below 1 on every text.
- M-7: prep 22 min and tunings 10.8-11.0 min held; the chain took 11 h 10 min (above 9 h): missed. The estimate
  undercounted the long-context runs (6 h 50 min: ten files, three texts, two lengths, on 4 CPU threads).

## QAT run 4 predictions: Q6_K and Q8_0 tuned (written 2026-10-25 after session M, before the run; committed on their own)

Plan `research/QAT_PLAN.md` § Run 4. Calibration C3 for the tuning (session M: the gain spreads over the three
domains, 7-10% less on English than C1); tier files and llama.cpp references with the C3 imatrix
(`work/llamacpp_m3`). Arms: session L's `l/Q6_K-def/k-only/emb` (23 Q8_0, 141 Q6_K, 32 Q5_K linears; embedding Q6_K)
and `l/Q8_0/k-bf16/emb` (3 BF16, 182 Q8_0, 11 Q6_K; embedding Q8_0), every quantized linear tuned (Q8_0, Q6_K, Q5_K),
BF16 frozen; tuning as session M (latent weights only, keep-best, 2 epochs). llama.cpp KLD over positions 256-510.

- R4-1. Q6_K format check on the C3 Q6_K-imat-pure file: 196 of 196 matrices dequantize bit for bit to gguf-py; the
  fake-quantizer's initial codes equal the file's on at least 99.99% of codes. Q8_0 check on Q8_0.gguf: 196 of 196
  bit-exact and 100% of codes equal (the fake-quantizer starts from the file's tensor).
- R4-2. Q6_K-size arm, tuned / untuned: harness and llama.cpp 0.60-0.90 on every set (Q5_K tuned: 0.58-0.69).
- R4-3. Q6_K-size arm tuned / llama.cpp's default Q6_K with the C3 imatrix: 0.45-0.75 on every set (untuned, C1:
  0.762-0.879). Against llama.cpp's Q8_0 (target T2): 2.8-4.8 on every set (untuned 4.5-5.9): T2's gap narrows but
  stays above 2.5.
- R4-4. Q8_0-size arm, tuned / untuned: 0.70-0.95 on every set (less to recover at 8 bits, and only the code can move
  by one step from the nearest).
- R4-5. Q8_0-size arm tuned / llama.cpp's Q8_0: 0.60-0.90 on every set (untuned 0.874-0.962).
- R4-6. Each tuning at most 20 minutes; both files keep their source's size and layout, every linear bit-exact against
  the harness tensors; chain at most 5 hours.

## Session N run 1 predictions: tiers IQ4_XS and Q3_K measured (written 2026-10-25 before the run; committed on their own)

Plan `research/SESSION_N_PLAN.md`; code `scripts/session_n.py` (b71a1b2). Run 1 = prep (CPU) and measure (GPU),
harness KL over positions 1-510, C1 imatrix (kept after session M: the C3 imatrix moved llama.cpp's own files by at
most 15%, and keeping C1 keeps these costs comparable with session K's). Session K's summed single-matrix costs
(`RESULTS.md` § Session K, phase 1) are Q4_K_S 0.072868, Q5_K_S 0.019117.

- N-1. The bg16 base `n/bg16` equals session K's to every stored digit (same tensors, same sets, deterministic).
- N-2. Summed bg16 single-matrix cost over the 196 linears: IQ4_XS (4.25 bits) 0.060-0.100 (about Q4_K_S's at 0.25
  bits less); Q3_K (3.4375) 0.20-0.45.
- N-3. At Q3_K, at least 190 of 196 linears cost more than at Q4_K_S; IQ4_XS / Q4_K_S per-matrix median 0.8-1.3.
- N-4. Pure arms, additive / measured KL: IQ4_XS 0.90-1.05; Q3_K 0.75-1.05 (larger errors interact more).
- N-5. llama.cpp's three default files order by KL as by size: Q3_K_S > Q3_K_M > IQ4_XS, each on the probe sets and
  E1, E2, E3.

### Check of the QAT run 4 predictions, 2026-10-25 (`results/desktop/qat/run4/analysis_r4.md`; `RESULTS.md` § QAT run 4)

- R4-1 held: Q6_K and Q8_0, 196 of 196 bit-exact, 100% of codes equal.
- R4-2: llama.cpp 0.787-0.820 held on every set; harness C1p 0.624, E1 0.608, E3 0.644 held, C2 0.550 and E2 0.568
  missed low.
- R4-3 held: against default Q6_K 0.602-0.691 (0.45-0.75); against Q8_0 3.53-4.47 (2.8-4.8).
- R4-4: llama.cpp C2 0.887, E1 0.922, E2 0.900 held, C1p 0.972 and E3 0.986 missed high; harness C1p 0.851 and E1
  0.824 held, C2 0.661 and E2 0.648 missed low, E3 0.973 missed high. The gain at 8 bits splits by domain: about
  0.65 on Catalan in the harness, about none on code.
- R4-5: 0.767-0.890 held on C1p, C2, E1, E2; E3 0.962 missed high.
- R4-6 held: tunings 10.6 and 10.0 min; sizes, layouts and bit-exactness as predicted; chain 2 h 42 min.

### Check of the session N run 1 predictions, 2026-10-25 (`results/desktop/session_n/analysis_n1.json`)

- N-1 held: the base record's stored numbers equal session K's.
- N-2 held: IQ4_XS 0.089888 (0.060-0.100), Q3_K 0.365118 (0.20-0.45).
- N-3 held: 196 of 196 linears cost more at Q3_K than at Q4_K_S; IQ4_XS / Q4_K_S median 1.209 (0.8-1.3).
- N-4 held: IQ4_XS 0.964 (0.90-1.05), Q3_K 0.895 (0.75-1.05).
- N-5 held: Q3_K_S > Q3_K_M > IQ4_XS on the probe sets and on E1, E2, E3.

## Session N run 2 predictions: the planned arms in the harness and in llama.cpp (written 2026-10-25 after run 1, before run 2; committed on their own)

Arms of `results/desktop/session_n/n_plan.json` (run 1). Harness KL over positions 1-510 (probe = mean of C1p and C2;
E1, E2, E3); llama.cpp KLD over positions 256-510 through `scripts/session_h.py` (h0 with the C1 imatrix, h1, h2).
Ratios are arm / llama.cpp's default-embedding file at the same linear plus embedding size. Run 1's pure arms put the
additive model at 0.895-0.964 of the measured KL, so measured KL is expected above the plan's predictions.

- N2-1. Harness, embedding allocated: Q3_K_S size 0.28-0.42, Q3_K_M size 0.33-0.48, IQ4_XS size 0.55-0.72, on the
  probe sets and on E1, E2, E3. Embedding fixed at Q6_K: 0.88-1.08, 0.60-0.78, 0.80-0.98.
- N2-2. Plan's predicted probe KL / measured: 0.85-1.02 for every arm.
- N2-3. The 4.00 bits-per-weight arm: harness probe KL 0.165-0.21; against llama.cpp's Q3_K_S (4.25 bits per weight)
  at most 0.55 on every set, in the harness and in llama.cpp.
- N2-4. llama.cpp's ratios within 0.12 of the harness's on each set, with the same ordering of arms.
- N2-5. Every GGUF file has its planned types, linears and embedding bit-exact to the harness tensors (h1), and its
  size within 0.1% of its plan; the chain at most 4 hours.

### Check of the session N run 2 predictions, 2026-10-26 (`results/desktop/session_n/run2/analysis_n2.json`)

- N2-1: Q3_K_S size probe 0.282, E1 0.312, E3 0.294 held, E2 0.263 missed low (0.28-0.42); Q3_K_M size probe 0.343,
  E1 0.377, E3 0.381 held, E2 0.306 missed low (0.33-0.48); IQ4_XS size probe 0.590, E1 0.669, E3 0.706 held, E2
  0.544 missed low (0.55-0.72). Controls: Q3_K_S 1.000 and Q3_K_M 0.620-0.779 held; IQ4_XS probe, E1, E2 held, E3
  1.016 missed high (0.80-0.98). Catalan gains slightly more and code slightly less than the ranges allowed.
- N2-2 held: 0.896-0.981.
- N2-3 held: probe KL 0.1732; at most 0.470 (harness) and 0.489 (llama.cpp) of Q3_K_S on every set.
- N2-4 held: largest gap 0.048 (IQ4_XS size); same ordering of arms on every set.
- N2-5 held: types as planned, 196 of 196 linears and the embedding bit-exact, sizes at or below the planned files;
  chain 3 h 2 min.

## Act-floor GPU predictions: does llama.cpp's CUDA back-end add the same floor? (written 2026-10-26 before any run; committed on their own)

Repeats `research/cloud/act_floor/` (CPU, cloud) on the desktop's GTX 1050 Ti (compute capability 6.1), llama.cpp
b11727 (8f97d82) built with CUDA 12.6.3, `-ngl 99`, and on the desktop's CPU (Ryzen 3 1300X, AVX2, no AMX) with the
existing CPU build. Same model, text, files and settings as there: Qwen3-0.6B-Base da87bfb, wikitext-2-raw-v1 test
joined with "", `-c 512`, 40 chunks, `-ctk f32 -ctv f32 -fa off`, pure Q8_0, Q6_K, Q5_K_S, Q4_K_S without imatrix, a
dequantized F32 twin of each, base logits from the F32 twin of the BF16 file on the same back-end as the run.

What the CUDA back-end does with the activations (read in b11727, `ggml/src/ggml-cuda/mmq.cu`
`ggml_cuda_should_use_mmq`, `ggml-cuda.cu`): on an NVIDIA card without fp16 MMA (this one) every one of these weight
types goes through MMQ (or MMVQ for batches of at most 8), which quantizes the activations to q8_1: blocks of 32, one
scale each, the same rounding as q8_0. On the CPU, the k-quants use q8_K (blocks of 256). F32 weights: F32 activations.

- G1. Control: the GPU F32-twin logits against the CPU ones (desktop): mean KLD below 1e-5.
- G2. Each GPU twin's KLD (against the GPU base) within 5% of the cloud CPU twin's (`summary.txt`).
- G3. On the GPU, each quantized file's KLD is above its twin's (gap > 0).
- G4. GPU gap (quantized - twin) at Q8_0: 0.0009-0.0018 (cloud CPU 0.001297).
- G5. GPU gaps at Q6_K, Q5_K_S, Q4_K_S: each 0.0007-0.0030, so each below the cloud CPU gap of the same type
  (0.0058-0.0078): blocks of 32 instead of 256.
- G6. GPU: the Q6_K gap is smaller than the whole KLD of the GPU Q8_0 file (the T2 bound found on CPU does not hold on
  this GPU).
- G7. Desktop CPU (AVX2 kernels): each gap within 20% of the cloud CPU gap of the same type.
- G8. BF16 file on the GPU: mean KLD at most 1e-4.

Reasoning: the CPU floor came from the activation step, and its size from the block length (Q8_0's gap, with blocks of
32, was 5.4 times smaller than the k-quants' mean gap); CUDA uses blocks of 32 for all four types.

## Act-floor GPU sum-term test predictions (written 2026-10-26 after the GPU runs of the section above, before this test; committed on their own)

Seen on the GTX 1050 Ti (section above): the activation gap fell from the CPU's at Q8_0 and Q6_K (0.001312, 0.001182)
but not at Q5_K_S and Q4_K_S (0.006803, 0.008086). Read in b11727: on this card (DP4A MMQ path) Q4_K and Q5_K compute
`d*sc*(q . a_q) - dmin*m*S`, where `a_q` is the q8_1-quantized activation and `S` the q8_1 block's stored sum, which
is the sum of the *unquantized* activations rounded to fp16 (`quantize.cu`, `make_half2(d, sum)`;
`vecdotq.cuh` `vec_dot_q4_K_q8_1_impl_mmq`, `vec_dot_q5_K_q8_1_impl_mmq`). The CPU uses the exact sum of the quantized
values (q8_K `bsums`) in the same place. *Hypothesis*: since q runs 0-15 (0-31), `d*sc*q` is far from zero-mean, and
its activation-rounding error only cancels against the min term when both use the same quantized activations; Q6_K and
Q8_0 have no min term.

Test: a copy of llama.cpp b11727 with only the min term of those two functions changed (macro `ACT_SUM_MODE`), built
twice; mode 1 uses `d * sum(a_q)` (exact integer sum, the CPU's choice); mode 2 the same rounded to fp16. Same files,
base (GPU F32 twin) and settings as the section above.

- S1. Control: on both builds, the Q8_0 and Q6_K KLDs equal the unpatched GPU's (0.002180, 0.010467) to every printed
  digit.
- S2. Mode 1: gap (KLD - the GPU twin's) at Q5_K_S and at Q4_K_S each 0.0005-0.003.
- S3. Mode 2: each of those gaps within 25% of mode 1's (fp16 rounding of the sum is a minor part).
- S4. Mode 1: Q4_K_S and Q5_K_S KLDs below the unpatched GPU's (0.173895, 0.044838) and below the cloud CPU's
  (0.171652, 0.045853).

### Outcomes of the act-floor GPU and sum-term predictions (2026-10-26)

From `results/desktop/act_floor_gpu/analysis.md`; all measured.

| | predicted | measured | |
|---|---|---|---|
| G1 | GPU vs CPU F32 base below 1e-5 | 0.000000 | hit |
| G2 | GPU twins within 5% of the cloud's | equal to every printed digit (0.000868, 0.009285, 0.038035, 0.165809) | hit |
| G3 | every GPU gap > 0 | 0.001312, 0.001182, 0.006803, 0.008086 | hit |
| G4 | GPU Q8_0 gap 0.0009-0.0018 | 0.001312 | hit |
| G5 | GPU gaps at Q6_K, Q5_K_S, Q4_K_S each 0.0007-0.0030 | 0.001182; 0.006803; 0.008086 | hit at Q6_K; **miss** at Q5_K_S and Q4_K_S |
| G6 | GPU Q6_K gap below the GPU Q8_0 file's KLD | 0.001182 < 0.002180 | hit |
| G7 | desktop CPU gaps within 20% of the cloud's | ratios 1.002, 0.972, 1.021, 1.043 | hit |
| G8 | GPU BF16 KLD at most 1e-4 | 0.000000 | hit |
| S1 | Q8_0, Q6_K unchanged on both patched builds | 0.002180, 0.010467 on both | hit |
| S2 | mode 1 gaps at Q5_K_S, Q4_K_S 0.0005-0.003 | 0.001604, 0.001668 | hit |
| S3 | mode 2 within 25% of mode 1 | 0.001421 (-11%), 0.002009 (+20%) | hit |
| S4 | mode 1 files below unpatched GPU and cloud CPU | Q5_K_S 0.039639 < 0.044838, 0.045853; Q4_K_S 0.167477 < 0.173895, 0.171652 | hit |

G5's miss: the reasoning took block length as the only difference between back-ends; at Q4_K/Q5_K the GPU kernels'
min term uses the unquantized activation sum, which the S tests then isolated.

## Review 2026-10-28 cheap checks 1, 2 and 4 (written 2026-11-03 before any run; committed on their own)

Checks from `research/REVIEW_2026-10-28.md` § Direction, "Cheapest next checks". Desktop (GTX 1050 Ti, CPU), llama.cpp
b11727 (8f97d82), files and texts unchanged since 2026-10-25/26. KLD is llama.cpp's mean over positions 256-510 as in
the source sections; ratios are ours / llama.cpp's. Code: `scripts/session_h.py --gpu` (new), `scripts/qat_blockwise.py
--seed` (new; default 0 as before).

**Check 1, GPU re-score** of QAT run 4 (`work/r4_gguf`) and session M (`work/m_gguf`, B arm) with llama.cpp's CUDA build,
every layer on the GPU, base logits from the BF16 file on the GPU, same texts. Basis: the act-floor GPU study (Q6_K's
activation gap 0.0012 on the GPU against 0.0070 on the CPU; Q8_0's unchanged; Q4_K/Q5_K's larger on the GPU).

- A1-1. llama.cpp's Q8_0 (C3 imatrix dir): GPU KLD / CPU KLD in 0.90-1.10 on every set.
- A1-2. llama.cpp's Q6_K-imat-defemb (C3): GPU / CPU in 0.50-0.80 on every set.
- A1-3. The tuned Q6_K-size file (`q/m/l/Q6_K-def/k-only/emb-qat`): GPU / CPU in 0.40-0.85 on every set.
- A1-4. T2 on the GPU (tuned Q6_K-size file / llama.cpp Q8_0) is below the CPU's (3.53-4.47) on every set, and in
  1.3-3.0.
- A1-5. T3 on the GPU (session M's tuned Q4_K_M-size file / llama.cpp Q6_K-imat-defemb, both C3) is above the CPU's
  (1.69-2.11) on every set.
- A1-6. The tuned Q8_0-size file over llama.cpp Q8_0: GPU ratio within 0.05 of the CPU ratio on every set.

**Check 2, QAT seed repeat**: session M's pure Q4_K tuning (`qat_blockwise.py --gguf work/llamacpp_m3/Q4_K_S-imat-pure.gguf
--blocks 0-27 --epochs 2 --lr-s 0 --lr-d-rel 0 --keep-best --calib C3`) run again with seed 0 and with seed 1; each
evaluated in the harness (`qat_eval.py`) and as a GGUF in llama.cpp on the CPU (`session_h.py --stages h2`).

- A2-1. Seed 0 again does not reproduce session M's tuned codes bit for bit (*hypothesis*: non-deterministic CUDA
  reductions in the backward pass); fewer than 0.5% of the codes differ.
- A2-2. Seed 1: harness KL tuned / untuned within 0.02 of seed 0's on the probe (0.524) and within 0.03 on each set
  (C1p 0.550, C2 0.504, E1 0.546, E2 0.501, E3 0.620).
- A2-3. Seed 1: llama.cpp ratio tuned / Q4_K_S-imat-pure within 0.03 of seed 0's on each set (0.599, 0.543, 0.569,
  0.524, 0.663).

**Check 4, session N against C3-imatrix references**: llama.cpp's Q3_K_S, Q3_K_M and IQ4_XS with default embedding,
quantized with the C3 imatrix (`work/llamacpp_m3/imatrix-C3.gguf`), scored on the CPU with session N run 2's texts and
base logits; session N's arms are not re-scored (their KLDs are those of run 2, same base files).

- A4-1. Each C3 reference's KLD / the C1 reference's in 0.75-1.05 on every set; the lowest ratios on C2 or E2 (Catalan).
- A4-2. Session N's 4.00 arm over the C3 Q3_K_S (at the larger Q3_K_S file) stays below 0.60 on every set (0.39-0.49
  against the C1 reference).
- A4-3. Every allocated arm (`k-only/emb`) stays below its C3 reference on every set.

## Review 2026-10-28 cheap check 3 predictions: IQ4_XS costs on C3 windows, session N's 4.00 arm re-planned (written 2026-11-03 before the run; committed on their own)

`scripts/c3_costs.py`: the bg16 cost of each of the 196 linears at IQ4_XS (tier 42, session N's C1-imatrix tier file)
measured on C3[:30] (ten English, ten Catalan, ten code sequences), harness KL over positions 1-510, desktop GPU; the
4.00 arm re-planned with every tier's cost of matrix m scaled by (C3 cost / old C1p+C2 cost) at tier 42 (*hypothesis*:
the factor is the same at every tier); built and scored as session N run 2 (`session_h.py` h0, h1 with the C1 imatrix;
h2 on the CPU against the C3-imatrix references of check 4).

- C3-1. Spearman correlation of the old and the C3 costs over the 196 linears at least 0.85.
- C3-2. At least 14 of the 20 costliest matrices are the same on both.
- C3-3. The re-planned arm gives a different tier to at most 30 of the 196 linears; its embedding tier is unchanged.
- C3-4. llama.cpp KLD of the re-planned arm / the old 4.00 arm in 0.92-1.05 on every set, the lowest ratio on E3 (code).
- C3-5. h1: 196 of 196 linears and the embedding bit-exact to the harness tensors.

## QAT run 5 predictions: 6 epochs, and trained integer scales (written 2026-11-03 before the run; committed on their own)

Plan `research/QAT_PLAN.md` § Run 5. T2 ratio = arm's GPU KLD / llama.cpp Q8_0's GPU KLD (same texts, GPU base); run 4's
tuned arm on the GPU: 2.06-2.77 (C1p 2.377, C2 2.157, E1 2.352, E2 2.064, E3 2.771).

- R5-1. R5-E: harness KL tuned / untuned 0.50-0.62 on each set (run 4: 0.550-0.644).
- R5-2. R5-E: GPU T2 ratio 0.85-1.00 of run 4's on every set.
- R5-3. R5-S: at least 20 of 28 blocks keep a tuned epoch (not epoch 0).
- R5-4. R5-S: GPU T2 ratio within 0.05 (relative) of R5-E's on every set; no set lower by more than 10%.
- R5-5. Neither arm lowers the T2 ratio by 10% or more against run 4 on all five sets.

## idx8 in a GGUF, decoded at load in llama.cpp (written 2026-11-03 before any code of it; committed on their own)

Plan `research/IDX8_GGUF_PLAN.md`. Dev box (i5-3470T, 4 cores), CPU build, Qwen3-0.6B-Base, the BF16 GGUF of sessions
F-N (1,198,182,176 B). Basis for the size: the 196 linears at the measured 10.8348 bits per weight
(`results/devbox/idx8_sizes/qwen3-0.6b-base.json`); the embedding not measured, assumed 10.4-11.2 (*estimate*).

- X1. idx8 file / BF16 file in 0.665-0.690 (estimate 0.672-0.685 plus blob headers); the linears' blobs within 0.5% of
  the measured idx8 sizes.
- X2. `llama-idx8-check`: 197 of 197 tensors equal to the source BF16 tensors; each of the three decoder mutants
  makes at least one tensor differ.
- X3. The C1p logit files written from the BF16 and the idx8 file are byte-identical; KLD 0 (llama.cpp prints
  0.000000) and same top token 100%.
- X4. Decode time of the 197 tensors with 4 threads in 1-15 s (scalar LUT walk, *estimate* 50-150 M symbols/s per
  core); load with `--no-mmap` slower than the BF16 file's by about the decode time.
- X5. Peak RSS of `llama-perplexity` with the idx8 file within 10% of the BF16 file's (both `--no-mmap`): the
  decoded model is BF16, the blob buffer is one tensor at a time.

### Check of X1-X5, 2026-11-03 (`results/devbox/idx8_gguf/`; `RESULTS.md` § idx8 tensors in a GGUF)

| | prediction | measured | verdict |
|---|---|---|---|
| X1 | file ratio 0.665-0.690; linears within 0.5% of measured idx8 sizes | 0.6773; 0.9953-1.0005 | right |
| X2 | 197 of 197 equal; each decoder mutant caught | 197 of 197; X-M1-X-M3 caught | right |
| X3 | logit files byte-identical; KLD 0, same top 100% | identical; -0.000000, 100.000% | right |
| X4 | decode 1-15 s on 4 threads; load slower by about the decode | 1.76 s; load +1.50 s | right |
| X5 | peak RSS within 10% of the BF16 file's | +0.3% | right |

### Check of the review 2026-10-28 cheap checks 1-4, 2026-11-03 (`results/desktop/review_checks/analysis.md`; `RESULTS.md` § Review 2026-10-28 cheap checks 1-5)

| | prediction | measured | verdict |
|---|---|---|---|
| A1-1 | Q8_0 GPU / CPU in 0.90-1.10 | 0.955-0.993 | right |
| A1-2 | Q6_K-imat GPU / CPU in 0.50-0.80 | 0.542-0.601 | right |
| A1-3 | tuned Q6_K-size GPU / CPU in 0.40-0.85 | 0.559-0.605 | right |
| A1-4 | T2 on the GPU below the CPU's, in 1.3-3.0 | 2.064-2.771 | right |
| A1-5 | T3 on the GPU above the CPU's | 2.630-3.437 against 1.685-2.105 | right |
| A1-6 | tuned Q8_0-size ratio, GPU within 0.05 of CPU | differences 0.087, 0.014, 0.055, 0.023, 0.069 | miss on C1p, E1, E3 |
| A2-1 | seed 0 not bit for bit; under 0.5% of codes differ | 196 of 196 files identical | miss: deterministic |
| A2-2 | seed 1 harness within 0.02 (probe) / 0.03 (sets) | 0.004 / at most 0.005 | right |
| A2-3 | seed 1 llama.cpp within 0.03 | at most 0.007 | right |
| C3-1 | Spearman at least 0.85 | 0.989 | right |
| C3-2 | at least 14 of top 20 shared | 18 | right |
| C3-3 | at most 30 tiers changed; embedding tier unchanged | 19; IQ4_XS | right |
| C3-4 | new / old in 0.92-1.05, lowest on E3 | 0.979-1.017, lowest on C1p (E3 highest) | half |
| C3-5 | h1 196 of 196 and embedding bit-exact | yes | right |
| A4-1 | C3 / C1 reference in 0.75-1.05, lowest on C2 or E2 | 0.88-1.04, lowest on E3 | half |
| A4-2 | 4.00 arm / C3 Q3_K_S below 0.60 | 0.421-0.532 | right |
| A4-3 | every arm below its C3 reference | 0.286-0.770 | right |

Tally: 13 right, 2 half, 2 misses. The code set (E3) is where a mixed calibration helps llama.cpp most and where
re-planned costs help least: the C3 windows hold ten code sequences, and their costs did not lower E3.

### Check of R5-1 to R5-5, 2026-11-03 (`results/desktop/qat/run5/analysis_r5.md`; `RESULTS.md` § QAT run 5)

| | prediction | measured | verdict |
|---|---|---|---|
| R5-1 | R5-E harness tuned / untuned 0.50-0.62 on each set | 0.565-0.654 (C1p 0.633, E3 0.654) | miss on C1p, E3 |
| R5-2 | R5-E GPU T2 0.85-1.00 of run 4's on every set | 0.971-1.018 (C2, E2 1.018) | miss on C2, E2 |
| R5-3 | R5-S: at least 20 of 28 blocks keep a tuned epoch | 28 of 28 | right, vacuous: S equals E |
| R5-4 | R5-S T2 within 0.05 of R5-E's | 1.000 on every set | right, vacuous: the scales never moved |
| R5-5 | neither arm lowers T2 by 10% or more on all sets | lowest 0.971 | right |

Tally: 1 right, 2 vacuous, 2 misses. The misses are on the side of "six epochs help a little"; they did not help in
llama.cpp. R5-3 and R5-4 were written assuming the scales would move; at `--lr-s 1e-3` they could not (Adam's
drift over 336 steps, about 0.34, is below the 0.5 that changes a rounded scale), which the plan did not check.

## QAT run 5b predictions: integer scales at --lr-s 3e-3 and 1e-2 (written 2026-11-03 before the run; committed on their own)

Plan `research/QAT_PLAN.md` § Run 5b. R5-E's GPU T2: C1p 2.376, C2 2.195, E1 2.284, E2 2.102, E3 2.760. "Scales
changed" = `scripts/qat_scale_diff.py` against R5-E, over the Q5_K and Q6_K tensors.

- S0. Control, R5-S against R5-E: 0 integer scales, 0 fp16 scales changed.
- S1. R5-S3: 2-40% of the integer scales changed; largest change at most 2; 0 fp16 scales changed.
- S2. R5-S10: more scales changed than in R5-S3, 10-80%; largest change at most 5; 0 fp16 scales changed.
- S3. Both arms: at least 20 of 28 blocks keep a tuned epoch.
- S4. R5-S3 T2 / R5-E T2 in 0.96-1.02 on every set.
- S5. R5-S10 T2 / R5-E T2 in 0.90-1.05 on every set.
- S6. Neither arm lowers T2 by 5% or more against R5-E on four or more of the five sets.

### Check of S0-S6, 2026-11-03 (`results/desktop/qat/run5b/analysis_r5b.md`, `scale_diff_*.json`; `RESULTS.md` § QAT run 5b)

| | prediction | measured | verdict |
|---|---|---|---|
| S0 | control R5-S: 0 integer, 0 fp16 scales changed | 0, 0 | right |
| S1 | S3: 2-40% changed; largest at most 2; 0 fp16 | 24 of 24.9 M (0.0001%); 1; 0 | miss on the share |
| S2 | S10: more than S3, 10-80%; largest at most 5; 0 fp16 | 16,805 (0.067%); 3; 0 | miss on the share |
| S3 | both: at least 20 of 28 blocks keep a tuned epoch | 28, 28 | right |
| S4 | S3 / E T2 in 0.96-1.02 | 0.987-1.012 | right |
| S5 | S10 / E T2 in 0.90-1.05 | 0.975-1.033 | right |
| S6 | neither lowers T2 by 5% on four or more sets | none on any set | right |

Tally: 5 right, 2 misses. The wrong assumption (S1, S2): that the scales drift near Adam's bound (lr per step); the
steps mostly cancel.

## Placement step 1: time per byte by type on CPU and GPU, and the cost of a split (written 2026-11-09 before any run; committed on their own)

The author's idea (2026-11-09, compression/TODO.md "Placement-aware allocation"): when a model does not fit the GPU, choose each tensor's type and
where it runs together, under a VRAM budget and a time budget. Before any allocation, the cost model needs three numbers per type: bytes per
second on the CPU, on the GPU, and what a GPU/CPU split costs. Step 1 measures them.

Setup: desktop (Ryzen 3 1300X, 4 cores; GTX 1050 Ti 4 GB), llama.cpp 8f97d82da (the gguf-compression build), Qwen3-1.7B BF16 quantized with
`llama-quantize --pure` to Q8_0, Q6_K, Q5_K, Q4_K, Q4_0, IQ4_XS, Q3_K, Q2_K (no imatrix). `llama-bench -p 0 -n 64 -r 3`, 4 threads.
Rate = file bytes x tokens/s (all weights read once per token; ties the output to the embedding). CPU runs with `CUDA_VISIBLE_DEVICES=`
(section 36 of gguf-compression: `-ngl 0` still offloads large ops). Split sweep: `-ngl 0, 7, 14, 21, 28, 99` on Q8_0 and Q4_K.

- PL1. CPU: Q4_0 and Q8_0 have the two highest rates; Q2_K, Q3_K and IQ4_XS the three lowest; highest / lowest at least 1.5x.
- PL2. GPU (all layers): highest / lowest rate at most 1.5x.
- PL3. Split sweep: time per token fits t = a + b x (bytes on the CPU) within 5% at every point, per type (the split itself costs little at one token).
- PL4. Consequence, from the fits: with half the Q8_0 bytes on the GPU, putting the CPU half in Q4_0 instead of Q8_0 cuts the time per token by at least 30%.

### Note on PL1-PL4 after run 1 (2026-11-09, before run 1b)

Run 1 (`results/desktop/placement/placement1/`) found Q4_K at `-ngl 0` with the GPU visible at 26.25 tokens/s, against 17.25 with
`CUDA_VISIBLE_DEVICES=`. Hypothesis: with a GPU present, llama.cpp keeps CPU weights in the CUDA host buffer and skips the CPU repacked
formats (`--repack`, `use_extra_bufts`; `--no-host 1` lifts that), so the CPU-only rates measure another layout than the CPU part of a
split. Run 1b (`placement_step1b.sh`, same files, `-r 6`): CPU-only with `--repack 0` and `1`; `-ngl 0` with the GPU visible and
`--no-host 0` and `1`; the -ngl sweep with `--no-host 1`.
- PL5. CPU-only `--repack 0` matches `-ngl 0` with the GPU visible (`--no-host 0`) within 5% for every type.
- PL6. Repacking: at least 10% faster for Q4_0 and Q8_0, slower for Q4_K, on this CPU.

### Note before run 1c (2026-11-09)

Runs 1, 2 and 1b report llama-bench's mean and standard deviation only, and on this desktop single repetitions fall far off (deviations
up to 17 tokens/s at `-r 6`). Run 1c (`placement_step1c.sh`, `-r 9 -o jsonl`, every repetition kept) is the run on which PL1-PL6 are
judged, by medians: CPU-only with `--repack 0` and `1` for all types, all layers on the GPU for all types, and the -ngl sweep (default
`--no-host 0`) on Q8_0, Q4_K and Q4_0. Runs 1, 2 and 1b stay in the record.

### Check of PL1-PL6, 2026-11-09 (run 1c medians; `RESULTS.md` § Placement step 1)

| | prediction | measured | verdict |
|---|---|---|---|
| PL1 | CPU top two Q4_0, Q8_0; bottom three Q2_K, Q3_K, IQ4_XS; ratio at least 1.5 | top Q8_0, Q4_K (repack 0) or Q8_0, Q6_K (1); bottom Q2_K, Q3_K, Q4_0 or Q4_K; ratio 2.08 | miss |
| PL2 | GPU ratio at most 1.5 | 2.84 | miss |
| PL3 | t = a + b x CPU bytes within 5% | Q8_0 4.5%, Q4_0 4.9%, Q4_K 6.0% | 2 of 3 |
| PL4 | CPU half in Q4_0 cuts at least 30% | 11% (estimate from the rates) | miss |
| PL5 | CPU-only repack 0 = -ngl 0 with GPU within 5% | ~~0.2-0.8%~~ 0.6-0.8% (three types; corrected 2026-12-12) | right |
| PL6 | repack +10% Q4_0 and Q8_0, slower Q4_K | +14.3%, -0.9%, x0.661 | half |

## Placement step 2: type and side chosen together under a VRAM budget, against -ngl (written 2026-11-09 before any run; committed on their own)

Plan: `scripts/placement_step2.py` (header), runner `scripts/placement_step2.sh`. Qwen3-1.7B on the desktop, llama.cpp 8f97d82da (CUDA build).
Units: the 28 layers and the output matrix; types Q8_0, Q6_K, Q5_K, Q4_K (`llama-quantize --pure`, no imatrix, embedding Q8_0 on the CPU).
- Error: KLD(BF16 || file) in `llama-perplexity` (`-c 512`, scored on the second half of each chunk), BF16 base logits on the CPU, files on
  the GPU. Stage `sens`: all Q8_0 (twice on C1p), the uniform Q6_K, Q5_K, Q4_K files, and each unit alone at each lower type on C1p
  (87 files). Planned KLD = KLD(all Q8_0) + the sum of the units' increases (negative increases set to 0).
- Time: the step-1 cost per weight of (type, side) (run 1c), summed over units. VRAM: the GPU units' weight bytes, budgets 0.5 and 1.0 GB
  (the model fits the 4 GB card; the budgets stand for a model that does not).
- Baselines (llama.cpp's way): a uniform file with the largest `-ngl` under the budget: Q6_K, Q5_K, Q4_K at 0.5 GB; Q6_K, Q5_K at 1.0 GB
  (uniform Q8_0 leaves the allocator nothing: Q8_0 is the top type here; Q4_K at 1.0 GB fits whole).
- Arms per baseline: `eqkld` (least planned time, planned KLD at most the baseline's), `eqtime` (least planned KLD, planned time at most the
  baseline's), `ctrl` (types chosen for KLD at the baseline's total bytes, blind to placement, then the largest `-ngl` under the budget).
  Joint arms are placed with `-ngl 99 -ot <pattern>=CPU`. Measured: KLD on C1p (the set the costs came from) and E1 (held out), tokens/s
  by `llama-bench -p 0 -n 64 -r 9 --repack 0` (medians).

- PS1. Additivity: the uniform Q6_K, Q5_K and Q4_K files' KLD on C1p is within 30% of the planned KLD; the sum underestimates Q4_K.
- PS2. The output matrix has the largest single increase at Q4_K of the 29 units; the largest per-weight increase among layers is at least
  3x the median layer's.
- PS3. Equal KLD: `eqkld` is at least 15% faster (measured tokens/s) than its baseline for at least 4 of the 5 baselines, with measured KLD
  on C1p at most 1.15x the baseline's.
- PS4. Equal time: `eqtime` has measured KLD at most 0.8x the baseline's on C1p and at most 0.9x on E1, for at least 4 of the 5, with
  measured time at most 1.05x the baseline's.
- PS5. Placement matters beyond types: `eqtime` has lower measured KLD on C1p than `ctrl` for at least 4 of the 5; `ctrl` is within 5% of
  its baseline's time.
- PS6. Planned time is within 10% of measured for every arm.
- PS7. `-ngl 99 -ot` with the baseline's placement matches `-ngl n` within 5% for every baseline.

### Note before the step 2 evaluation run (2026-11-09)

The sensitivity stage ran (`results/desktop/placement/placement2_sens/`, every job exit 0) and the plan is
`results/desktop/placement/placement2_plan/` (`plan.json`, `plan.txt`, `jobs.txt`), committed before the evaluation run: its planned
times and KLDs are the arms' predictions. Q4_K is the lowest and the fastest type of the four, so for the Q4_K baseline every arm plans the
same types as the baseline (eqkld and eqtime differ only in which units sit on the GPU, at equal planned time); PS3-PS5 are then judged on
the other four baselines and the Q4_K arms are reported as a check of placement alone.

### Note during the step 2 evaluation (run 2a), and predictions for run 2b (2026-11-09)

Run 2a's first timings: the Q6_K baseline at 0.5 GB ran at 20.40 tokens/s with `-ngl 6` and at 8.63 with the same units on the CPU through
`-ngl 99 -ot` (llama-bench means, 2.4x slower): PS7 fails, and every joint arm of run 2a, placed through `-ot`, is timed on that slower
path. Hypothesis: with `-ngl 99` the CPU layers' attention and KV cache stay on the GPU, so each token crosses between devices several times
per CPU layer, and each crossing costs a synchronisation (slow under WSL2). Run 2a continues (its KLDs and the `-ot` timings stay in the
record). Seen before writing this: only that baseline's KLD and its two timings (49.0 ms with `-ngl 6` against 44.30 ms planned).

Run 2b: `placement_step2.py plan-ngl` (tests and mutants M-PS5, M-PS6) plans the joint arms only over placements `-ngl` expresses (the
output and the last n - 1 layers on the GPU), choosing types and n together; baselines and controls as run 2a. Planned (C1p, `plan.txt` of
run 2b): eqkld 3.8% and 2.7% less time than the Q6_K baselines (0.5, 1.0 GB), 10.1% and 16.7% less than the Q5_K ones; eqtime planned KLD
0.71, 0.92, 0.57, 0.55 of the baseline's (Q6_K 0.5, Q6_K 1.0, Q5_K 0.5, Q5_K 1.0).
- PS3b. eqkld at least 10% faster (median tokens/s) than its baseline for both Q5_K baselines; for the Q6_K baselines within 5% of it.
- PS4b. eqtime measured KLD on C1p at most 0.8x the baseline's for 3 of the 4 (all but Q6_K at 1.0 GB), at most 0.9x on E1 for the same 3.
- PS5b. eqtime measured KLD on C1p below ctrl's for at least 3 of the 4.
- PS6b. Planned time within 10% of measured for every arm of run 2b.

### Predictions for run 2c, interleaved timing (2026-11-09, after run 2b, before run 2c)

Run 2b's timings are noisy: single repetitions down to half the median, the same baseline 9% apart between runs 2a and 2b (Q5_K at 0.5 GB:
38.38 and 42.00 ms). Its medians (seen before writing this) put eqkld at 0.86 and 0.85 of the Q5_K baselines' time, within that noise. Run 2c
(`placement_step2.py timing-jobs`, tests and mutant M-PS7) times run 2b's files only: base, eqkld and eqtime of the Q5_K and Q6_K baselines
at 0.5 and 1.0 GB, interleaved over 5 rounds of `-r 3`; the ratio is the median of the 5 per-round arm / base time ratios.
- PS3c. eqkld / base time at most 0.90 for both Q5_K budgets (planned 0.900, 0.833), between 0.93 and 1.00 for both Q6_K (planned 0.962,
  0.973).
- PS4c. eqtime / base time between 0.95 and 1.05 for all four (planned 1.000, 1.000, 0.999, 0.991).

### Check of PS1-PS7, PS3b-PS6b, PS3c-PS4c, 2026-11-09 (`RESULTS.md` § Placement step 2)

| | prediction | measured | verdict |
|---|---|---|---|
| PS1 | uniform files within 30% of planned; sum underestimates Q4_K | 7.5%, 3.4%, 9.3% under | right |
| PS2 | output the largest increase at Q4_K; max / median layer at least 3x | layer 2 largest (0.191; output 0.014); 44.9x | half |
| PS3 | eqkld at least 15% faster for 4 of 5 (run 2a, -ot) | 1.14-3.32x slower | miss |
| PS4 | eqtime KLD at most 0.8x C1p, 0.9x E1, time at most 1.05x, 4 of 5 | KLD 0.51-0.86x C1p (Q4_K 1.0); time 1.37-3.24x | miss |
| PS5 | eqtime KLD below ctrl for 4 of 5; ctrl within 5% of base time | 4 of 5 (Q4_K equal); 0.975-1.009 | right |
| PS6 | planned time within 10% for every arm | -ot arms 32-245% off | miss |
| PS7 | -ot placement = -ngl within 5% | 1.44-3.09x slower (medians) | miss |
| PS3b | eqkld at least 10% faster for Q5_K; Q6_K within 5% | run 2b medians 0.864, 0.846; 0.958, 0.959 | right on run 2b (noisy; see PS3c) |
| PS4b | eqtime KLD at most 0.8x C1p and 0.9x E1 for 3 of 4 | 0.71, 0.58, 0.55 / 0.75, 0.56, 0.54 (Q6_K 1.0 GB 0.91, 0.84) | right |
| PS5b | eqtime KLD below ctrl for at least 3 of 4 | 4 of 4 | right |
| PS6b | planned time within 10% for every arm of run 2b | two arms 13.5% and 17% off | miss |
| PS3c | eqkld / base at most 0.90 for Q5_K; 0.93-1.00 for Q6_K | 0.904, 0.853; 0.960, 0.974 | 3 of 4 |
| PS4c | eqtime / base 0.95-1.05 | 1.002, 0.999, 1.006, 0.987 | right |

## Session AQ: automatic imatrix and tuning pipeline, Qwen3-1.7B (written 2026-11-09, before the run)

Plan `research/AUTOQUANT_PLAN.md`; code `scripts/autoquant.{py,sh}`. KLD on the first 16 sequences of C1p, C2, E1, E2,
E3, positions 256-510, every layer on the GPU. Ranges from session G and M (Qwen3-0.6B-Base) widened for a different,
post-trained model. Known before writing: the tokenizer check on the dev box (all 832 rows equal), and step 2's KLDs.

- AQ1. Step 2's files rebuilt from the new BF16 conversion reproduce step 2's KLD on C1p and E1 within 0.5% (same
  llama.cpp tree, deterministic CPU base logits).
- AQ2. imatrix C3 / no imatrix, KLD on every text: Q4_K_M 0.65-0.95, Q5_K_M 0.70-0.95, Q6_K 0.75-0.97.
- AQ3. Q4_K_M, imatrix C3 / C1: C1p and E1 1.00-1.10; E2 and C2 0.85-1.02; E3 0.80-1.00 (session M: 1.067, 0.938,
  1.031, 0.964, 0.850).
- AQ4. Tuned / untuned (same file, same C3 imatrix), every text: Q4_K_M 0.45-0.80, Q5_K_M 0.45-0.85, Q6_K 0.50-0.90.
- AQ5. Size ladder: Q4_K_M tuned / Q5_K_M untuned 0.70-1.40; Q5_K_M tuned / Q6_K untuned 0.80-1.60, on every text.
- AQ6. Every tuned file: same bytes and layout as its source, all 196 linears equal to the tuned tensors; median
  held-out block MSE after / before 0.80-0.95 for each tuning.
- AQ7. Each tuning 25-70 min; part A 6-11 h; part B 1-2 h.
- AQ8. Part B, at both budgets: Q5_K_M-C3 time / step 2's uniform Q5_K 1.00-1.10 (a larger file, fewer GPU layers);
  step 2's eqtime Q5_K arm KLD / Q5_K_M-C3 KLD 0.65-1.00 on C1p and E1, its time / Q5_K_M-C3 0.90-1.02.
- AQ9. Part B, at both budgets: Q5_K_M-C3-tuned KLD / step 2's eqtime Q5_K arm KLD 0.50-0.90 on C1p and E1 (the tuning
  gains more than step 2's placement-aware types, at a time within 10%).

Note 2026-11-09, during the run, before any KLD of session AQ: AQ1's E1 half is void. Step 2's `E1.txt` held the first
32 sequences of E1 (its `base_E1.log`: 32 chunks), this run's the first 16, so the KLDs differ by text, not by file.
Seen before writing: the BF16 perplexities only (C1p 27.0533 in both runs; E1 15.3459 on 32 chunks, 16.2782 on 16).
AQ1 is judged on C1p alone.

### Check of AQ1-AQ9, 2026-11-10 (`RESULTS.md` § Session AQ)

| | prediction | measured | verdict |
|---|---|---|---|
| AQ1 | step 2's files reproduce step 2's KLD on C1p within 0.5% (E1 void, note above) | 10 of 10 equal to run 2b's to every printed digit; Q8_0 equal | right |
| AQ2 | imatrix C3 / none: Q4_K_M 0.65-0.95, Q5_K_M 0.70-0.95, Q6_K 0.75-0.97 | 0.547-0.585; 0.641-0.765; 0.628-0.802 | miss (larger gains; Q6_K in range on 4 of 5) |
| AQ3 | C3 / C1: English 1.00-1.10, Catalan 0.85-1.02, code 0.80-1.00 | 1.013, 1.024; 0.951, 0.961; 0.953 | right |
| AQ4 | tuned / untuned: Q4_K_M 0.45-0.80, Q5_K_M 0.45-0.85, Q6_K 0.50-0.90 | 0.655-0.751; 0.632-0.709; 0.513-0.773 | right |
| AQ5 | Q4_K_M tuned / Q5_K_M 0.70-1.40; Q5_K_M tuned / Q6_K 0.80-1.60 | 1.645-1.867; 1.443-1.663 | miss |
| AQ6 | same bytes and layout, 196 linears equal; median block MSE ratio 0.80-0.95 | files right; 0.970, 0.954, 0.932 | half (MSE in range for Q6_K only) |
| AQ7 | tuning 25-70 min; part A 6-11 h; part B 1-2 h | 27.0-29.1 min; 4 h 26 min; 14 min | tuning right, run times miss |
| AQ8 | Q5_K_M / uniform Q5_K time 1.00-1.10; eqtime Q5_K KLD / Q5_K_M 0.65-1.00, time 0.90-1.02 | 1.132, 1.128; KLD 1.57-1.79; time 0.906, 0.882 | miss |
| AQ9 | Q5_K_M tuned / eqtime Q5_K KLD 0.50-0.90, time within 10% | 0.389-0.425; 1.104, 1.133 | miss (larger gain, 10-13% slower) |

AQ2, AQ8, AQ9 missed in the same direction: llama.cpp's imatrix and mixes are stronger on this model than predicted
from Qwen3-0.6B-Base, and step 2's joint arms weaker against them.

## Session PT: placement step 2 over imatrix and tuned tiers, against llama.cpp's mixes (written 2026-11-10, before the run)

Plan `research/PLACEMENT_TIERS_PLAN.md`; code `scripts/placement_tiers.py`. Known before writing: session AQ's KLDs of
the mixes (plain and tuned) and step 2's costs without an imatrix (layer 2 60% of the summed increases at Q4_K).

- PT1. Every untuned Q6_K/Q5_K/Q4_K linear of a cost or arm file equals the same tensor of the uniform imatrix file of
  its type, byte for byte (`splice.jsonl`: `differ_before` empty everywhere).
- PT2. Median over the 140 (layer, type) costs of tuned increase / imatrix increase: 0.45-0.85.
- PT3. With the imatrix, layer 2 is still the layer with the largest increase at Q4_K, holding 25-55% of the summed
  increases of the 28 layers and the output at Q4_K.
- PT4. The additive model on the six refs (3 mixes, plain and tuned): predicted KLD on C1p within -15% to +5% of the
  measured (step 2 underestimated uniform files by 3.4-9.3%).
- PT5. eqtime arms, mean over E1, E2, E3 of KLD / ref's KLD: imat set 0.70-0.95, tuned set 0.75-1.00; below 1 for at
  least 10 of the 12.
- PT6. eqtime arms' measured time / ref's 0.96-1.04 for all 12; eqkld arms' time / ref's 0.85-1.00 with E-mean KLD /
  ref's 0.90-1.15.
- PT7. In at least 8 of the 12 eqtime arms layer 2 is at a higher type (more bits) than in its mix.
- PT8. Phase 1 4.5-7 h; phase 2 1-2.5 h.

### Check of PT1-PT8, 2026-11-10 (`RESULTS.md` § Session PT)

| | prediction | measured | verdict |
|---|---|---|---|
| PT1 | every untuned tensor equal to the uniform file's | 152 of 152 splices equal | right |
| PT2 | median tuned / imatrix increase 0.45-0.85 | 0.848 | right (edge) |
| PT3 | layer 2 largest at Q4_K, 25-55% of the sum | layer 0 largest; layer 2 3.8%; output 18.8% | miss |
| PT4 | refs predicted within -15% to +5% | plain -2.8%, -10.5%, -3.4%; tuned +21.8%, +15.5%, +75.1% | half |
| PT5 | eqtime E-mean: plain 0.70-0.95, tuned 0.75-1.00; at least 10 of 12 below 1 | plain 0.681-0.930; tuned 0.834-1.427; 10 of 12 below 1 | half |
| PT6 | eqtime time 0.96-1.04 (12 of 12); eqkld time 0.85-1.00, KLD 0.90-1.15 | 0.954-1.056 (~~9~~ 10 of 12, corrected 2026-12-12); 0.887-0.979; KLD plain 0.963-1.134, tuned 1.094-1.976 | half |
| PT7 | layer 2 at more bits in at least 8 of 12 eqtime arms | 8 of 12 | right |
| PT8 | phase 1 4.5-7 h, phase 2 1-2.5 h | 4 h 54 min, 1 h 47 min | right |

## Sessions AX and AQ4: the AQ pipeline on SmolLM2-1.7B (Llama) and Qwen3-4B (written 2026-11-10, before the runs)

Plan `research/AUTOQUANT_MODELS_PLAN.md`. Known before writing: session AQ's results on Qwen3-1.7B (imatrix / none
0.55-0.80, tuned / untuned 0.51-0.77, tuned Q4_K_M / untuned Q5_K_M 1.64-1.87), the tiny-model tests.

- AX1. `qat_gguf.py` check on all three tuned SmolLM2 files: same layout and bytes, all 168 linears equal bit for bit
  to the tuned tensors (the permuted attn_q / attn_k included).
- AX2. SmolLM2 tuned / untuned KLD, every text: Q4_K_M 0.55-0.90, Q5_K_M 0.55-0.90, Q6_K 0.55-0.95.
- AX3. SmolLM2 imatrix C3 / none, every mix and text: 0.55-0.90.
- AX4. SmolLM2's KLD is higher on Catalan than on English for the same file (C2 / C1p and E2 / E1 above 1) for at
  least 80% of the file-pairs (an English-centred model; Qwen3-1.7B's were within about 10%).
- AX5. Each SmolLM2 tuning 25-50 min; no tuned block worse than its start on held-out MSE (keep-best).
- Q4A. Qwen3-4B tuned / untuned KLD, every text: 0.50-0.85 for each mix.
- Q4B. Qwen3-4B imatrix C3 / none: 0.55-0.85 for each mix and text.
- Q4C. Qwen3-4B Q4_K_M-C3 KLD on C1p 0.020-0.055 (Qwen3-1.7B: 0.0573).
- Q4D. Each Qwen3-4B tuning 50-110 min, peak CUDA memory below 3.5 GB (fits the card).
- Q4E. Part B, both budgets: tuned Q4_K_M KLD / untuned Q5_K_M 1.3-2.0 on every text, time 0.80-0.95.

### Check of AX1-AX5, 2026-11-10 (`RESULTS.md` § Session AX)

| | prediction | measured | verdict |
|---|---|---|---|
| AX1 | 3 tuned files: same layout, 168 linears equal | 3 x 168 equal, same bytes | right |
| AX2 | tuned / untuned: Q4_K_M 0.55-0.90, Q5_K_M 0.55-0.90, Q6_K 0.55-0.95 | 0.725-0.903; 0.699-0.857; 0.636-0.798 | right on 14 of 15 (Q4_K_M E1 0.903) |
| AX3 | imatrix / none 0.55-0.90 | Q4_K_M 0.455-0.562; Q5_K_M 0.584-0.695; Q6_K 0.747-0.839 | miss for Q4_K_M, right for the others |
| AX4 | Catalan KLD above English for at least 80% of pairs | 20 of 20 (1.47-2.11) | right |
| AX5 | 25-50 min per tuning; no block worse | 30.2-32.5 min; none worse | right |

### Check of Q4A-Q4E, 2026-11-11 (`RESULTS.md` § Session AQ4)

| | prediction | measured | verdict |
|---|---|---|---|
| Q4A | tuned / untuned 0.50-0.85, every mix and text | 0.609-0.814 | right (15 of 15) |
| Q4B | imatrix C3 / none 0.55-0.85 | 0.661-0.859 | right on 14 of 15 (Q6_K E1 0.859) |
| Q4C | Q4_K_M-C3 on C1p 0.020-0.055 | 0.0513 | right |
| Q4D | 50-110 min per tuning, peak below 3.5 GB | 74.4-80.2 min, 3.03-3.04 GB | right |
| Q4E | tuned Q4_K_M / untuned Q5_K_M KLD 1.3-2.0, time 0.80-0.95 | KLD 1.864-2.021; time 0.777 (1.0 GB), 0.744 (2.0 GB) | KLD right on 3 of 5 (E1 2.021, E3 2.003); time missed (faster) |

## Session PB: BF16 as a type in session PT's search (written 2026-11-10, before the run)

Plan `research/PLACEMENT_TIERS_PLAN.md` § Session PB. Known before writing: session PT's phase 1 costs (all-Q8_0 KLD
0.003187 on C1p) and phase 2's plan; nothing of PB's own runs.

- PB1. BF16 rates in step 1's frame: CPU 55-80 ms per Gw (Q8_0's 35.47 x 2 / 1.0625 = 66.8 if bound by bytes), GPU
  18-40 ms per Gw (Q8_0's 12.75 x 1.88 = 24.0).
- PB2. Each unit alone at BF16 changes the C1p KLD by -3e-4 to +5e-5 (one unit's share of all-Q8_0's 0.0032); the
  sum over the 29 units is a decrease of 0.0010-0.0032.
- PB3. At most 4 of the 24 arms take BF16 for any unit.
- PB4. An arm that takes BF16 has measured E-mean KLD within 0.97-1.03 of phase 2's arm of the same name (the gain
  is small), at a time within 3% of its ref.

Note 2026-11-10, before session AQ4's tuning (after AX's first tuning, before any AQ4 result): AQ4 runs the tuning with
`--checkpoint auto` (on for Qwen3-4B's blocks), added because AX's peak memory scaled to Qwen3-4B exceeds the card
(`research/AUTOQUANT_MODELS_PLAN.md` run log). Q4D's memory half now tests the run with checkpointing; its time half
gains the recomputation (Q4D's 50-110 min range is kept).

### Check of PB1-PB4, 2026-11-11 (`RESULTS.md` § Session PB)

| | prediction | measured | verdict |
|---|---|---|---|
| PB1 | BF16 CPU 55-80 ms per Gw, GPU 18-40 | CPU 66.4, GPU 22.2 | right |
| PB2 | each unit -3e-4 to +5e-5; sum a decrease of 0.0010-0.0032 | -1.8e-5 to -8.03e-4 (blk.2 -8.03e-4, output -4.20e-4 out of range); sum -0.00352 | right on 27 of 29 units; sum missed (larger than all-Q8_0's whole KLD) |
| PB3 | at most 4 of 24 arms take BF16 | 0 | right |
| PB4 | a BF16 arm within 0.97-1.03 of phase 2's | no BF16 arm | not testable |

## Session TA: types and placement first, then the chosen file tuned as a whole (written 2026-11-11, before the run)

Plan `research/TUNE_AFTER_PLACEMENT_PLAN.md`. Known before writing: session PT's untuned eqtime arms (E-mean KLD over
the imatrix mix 0.837, 0.757, 0.684, 0.681, 0.732, 0.930 for pa_00, 02, 04, 06, 08, 10), session AQ's tuning of the
mixes (tuned / untuned 0.655-0.751 Q4_K_M, 0.632-0.709 Q5_K_M, 0.513-0.773 Q6_K; block 2 kept at its start in all
three), session PT's spliced tuned Q6_K arms (1.30, 1.43 of the tuned mix). Nothing of TA's own runs.

- TA1. Rebuild: texts equal session AQ's by sha256; `pa_00` and `pa_08` have session PT's sizes in bytes and its KLD
  on all five texts to every printed digit (10 of 10).
- TA2. Each tuned arm / its untuned arm, E-mean: 0.60-0.85.
- TA3. Tuned arm / tuned mix, E-mean: Q4_K_M arms 0.75-1.00, Q5_K_M 0.70-1.00, Q6_K 0.75-1.10; at least 4 of the 6
  below 1 (the placement gain survives the tuning, smaller than before it).
- TA4. Both Q6_K tuned arms below 1.20 of the tuned mix (better than the spliced arms of session PT).
- TA5. Block 2 keeps its start (keep-best, epoch 0) in at least 4 of the 6 tunings.
- TA6. Each tuning 25-40 min; the session 3-5 h.

### Check of TA1-TA6, 2026-11-11 (`RESULTS.md` § Session TA)

| | prediction | measured | verdict |
|---|---|---|---|
| TA1 | texts, sizes and KLD of `pa_00`, `pa_08` equal session AQ's and PT's (10 of 10) | texts sha256 equal; sizes equal; KLD equal on 10 of 10 | right |
| TA2 | tuned / untuned arm 0.60-0.85 | 0.668-0.792 | right |
| TA3 | tuned arm / tuned mix: Q4_K_M 0.75-1.00, Q5_K_M 0.70-1.00, Q6_K 0.75-1.10; at least 4 of 6 below 1 | Q4_K_M 0.837, 0.773; Q5_K_M 0.742, 0.818; Q6_K 0.937, 1.065; 5 of 6 below 1 | right |
| TA4 | both Q6_K tuned arms below 1.20 of the tuned mix | 0.937, 1.065 | right |
| TA5 | block 2 keeps its start in at least 4 of 6 | 4 of 6 (pa_02 and pa_06 kept epoch 1) | right, at the limit |
| TA6 | each tuning 25-40 min; session 3-5 h | 27.4-29.3 min; 3 h 57 min | right |

## Stock-build control: the patched desktop build against stock llama.cpp (written 2026-11-11, before the run)

Plan `research/STOCK_CONTROL_PLAN.md`. Known before writing: gguf-compression section 36 (1 warp: 0.69-0.89 of the
table's time per token at batch 1 on 8 files, all layers on the GPU; KLD between the two 0.0006-0.0018 at batch 1) and
section 37 (`mmq` configuration); none of this control's runs.

- SC1. The three mixes quantized by both builds have the same bytes (3 of 3).
- SC2. KLD at batch 512, stock / patched: within 0.97-1.03 for each of the 8 files and 2 texts.
- SC3. Arm / mix KLD (pa_00, pa_04, pa_08): the two builds within 0.03 of each other on both texts.
- SC4. Pure files on the GPU, time stock / patched: Q8_0 1.10-1.25, Q6_K 1.30-1.55, Q5_K 1.15-1.45, Q4_K 1.15-1.45.
- SC5. Split runs (session PT's arms and refs at their -ngl), time stock / patched: 1.00-1.10 each (most of the time is
  on the CPU, which the patch does not change).
- SC6. Arm / ref time: stock within 0.03 of patched for each of the 6 pairs, so session PT's eqtime arms stay within
  0.95-1.06 of their refs on stock llama.cpp.

### Check of SC1-SC6, 2026-11-11 (`RESULTS.md` § Stock-build control)

| | prediction | measured | verdict |
|---|---|---|---|
| SC1 | same bytes for the 3 mixes | 3 of 3 | right |
| SC2 | KLD stock / patched 0.97-1.03 for 8 files x 2 texts | 0.918-1.026; tuned pa_08 E1 0.918, pa_00 E1 0.961 | missed on 2 of 16 |
| SC3 | arm / mix KLD within 0.03 between builds | -0.044 to +0.023; pa_00 E1 -0.044 | right on 5 of 6 |
| SC4 | pure, stock / patched: Q8_0 1.10-1.25, Q6_K 1.30-1.55, Q5_K 1.15-1.45, Q4_K 1.15-1.45 | 1.142, 1.090, 1.186, 1.305 | right on 3 of 4 (Q6_K lower) |
| SC5 | split runs 1.00-1.10 | 1.007-1.161; Q4_K_M@25 1.161, pa_02@26 1.148, Q5_K_M@21 1.103 | right on 9 of 12 (misses at high -ngl) |
| SC6 | arm / ref time, stock within 0.03 of patched (6 pairs) | -0.043 to +0.054; pa_02, pa_08, pa_10 outside | right on 3 of 6; stock ratios 0.968-1.051 |

## Session QC: session AQ's pipeline on Qwen2.5-Coder-14B-Instruct, on a rented GPU (2026-11-13, before the run)

The author's request (2026-11-13): re-quantize the dense model of gguf-compression sections 90-92 with our pipeline, on
a pod, and compare with the file used there (bartowski's Q4_K_M, which has its own imatrix). Script
`pod/pod_run_qc.sh` (session AQ's settings; imatrix, base logits and KLD with every layer on the GPU), AQ_KEY
`qwen2.5-coder-14b`. First a smoke run on the desktop with Qwen2.5-Coder-0.5B-Instruct (same jobs, 24 blocks) to
check the pipeline on the Qwen2 architecture (biases on q, k, v), which it has not run on.

- QC1. Smoke run: every job exits 0; the tuned 0.5B file has the untuned one's size; its KLD on C1p is lower.
- QC2. tokcheck: the Qwen2.5 tokenizer encodes the qwen3-0.6b-base sets as the source does (all rows equal).
- QC3. Our Q4_K_M with imatrix C3 against bartowski's Q4_K_M: KLD within 0.85-1.15 of it on C1p, E1 and E3 (both
  have an imatrix; session AQ: the imatrix's language moved Q4_K_M by at most 5 %).
- QC4. Tuned / untuned (our Q4_K_M-C3): 0.60-0.85 on each text (sessions AQ, AQ4: 0.61-0.75 at Q4_K_M).
- QC5. Tuning time 1-3 min per block on a 40-48 GB GPU (48 blocks).
- QC6. The tuned file has the untuned file's size in bytes.

Estimate: 2.5-3.5 h of pod, $1.5-2.1 at $0.59/h.

*Note 2026-11-13, during the smoke run:* the 0.5B's tuning stopped at its first tensor (`q_proj: Q5_0, not in
--tune-types`): its 896-wide rows are not multiples of 256, so llama.cpp's Q4_K_M gives those tensors Q5_0. The 14B's
rows (5120, 13824) are. The smoke run is repeated with Qwen2.5-Coder-1.5B-Instruct (1536, 8960); QC1 is judged on it.

Smoke results (2026-11-13, `results/desktop/session_qc/smoke15/`; the stopped 0.5B run in `smoke05/`):
- QC1: held on Qwen2.5-Coder-1.5B-Instruct (every job exit 0; 28 blocks tuned in 28 min on the GTX 1050 Ti; tuned
  file 986,049,024 bytes as the untuned; KLD tuned / untuned 0.685 on C1p, 0.769 on E3).
- QC2: held (tokcheck exit 0 on both smoke models).

Results (2026-11-13, third pod attempt; RESULTS.md § Session QC, `results/pods/session_qc/try3/`):
- QC3: held. Ours / bartowski's 0.999 (C1p), 1.004 (E1), 0.884 (E3).
- QC4: held on C1p (0.849) and E1 (0.779), missed on E3 (0.876, above 0.85).
- QC5: held, 66 s per block.
- QC6: held, 8,988,111,136 bytes both.
- Cost: missed. Three attempts, $2.42; the first two failed (pip refused by the image; the tuned-file check out of
  memory), $1.44 of it.

## Session QD: types and -ngl chosen together for Qwen2.5-Coder-14B on the desktop (2026-11-13, before the run)

The author's choice (2026-11-13): while the pod runs session QC, the desktop chooses layer types and `-ngl` together
for the split model (session PT's idea), with `scripts/placement_qc.py`: imatrix-weighted proxies per tensor and type,
scaled to KLD by four groups of 12 layers and the output (all-Q4_K file with one group at Q8_0), a mixed-integer
program per `-ngl` under the reference's GPU bytes. Reference: our Q4_K_M-C3 (imatrix from the Q8_0 file) at `-ngl 19`
(autotune's choice for bartowski's Q4_K_M, section 90). KLD against Q8_0's logits (the BF16 file cannot run on the
desktop: 29.5 GB against 23 GiB of RAM), 16 x 512 tokens of C1p, E1, E3. `scripts/qc_desktop.sh` phase 1 now; plan;
phase 2 (arms, KLD), then timing and the code tests of the best arm.

- QD1. The group scales differ by more than 2x between the four groups (depth matters, as session PT's costs).
- QD2. The calibrated proxy predicts the uniform Q5_K and Q6_K files' KLD (not used to fit) within 30 %.
- QD3. The eqtime arm's KLD is 0.70-0.95 of the reference's on E1 and E3 (session PT, eqtime against Q4_K_M:
  0.80-0.84 at 0.5 GB, 0.70-0.84 at 1.0 GB).
- QD4. The eqkld arm generates at least 5 % faster than the reference at its own `-ngl`, measured.

Estimate: phase 1 3-4 h, phase 2 1-2 h.

Results (2026-11-13; RESULTS.md § Session QD, `results/desktop/session_qd/`):
- QD1: held, scales 1.13e-6 to 3.70e-6 (~~3.28x~~ 3.27x, corrected 2026-12-12). The smallest is the deepest group, whose KLD drop was the largest:
  its proxy differences are larger still.
- QD2: held, Q5_K predicted 0.849 of measured, Q6_K 1.017.
- QD3: held, eqtime / reference 0.719 (E1), 0.811 (E3); 0.794 on C1p.
- QD4: held, eqkld 1.067x the reference's speed; its KLD came out 1.024-1.155 of the reference's, not equal.
- Phase 1 took 3.6 h (15:02-18:37 UTC) with one restart (the proxy's KeyError on output.weight), phase 2 46 min, timing 17 min.

## Session QA: session QC's pipeline on an AMD MI300X, 14B and 32B (written 2026-11-26, before the run)

Script `pod/droplet_run_qa.sh` (one MI300X droplet, ROCm 10.2 image, torch 2.16.0.dev20261125+rocm10.2, llama.cpp
8f97d82da built for HIP gfx942). Part 1 repeats session QC (A40, CUDA) on Qwen2.5-Coder-14B-Instruct; part 2 runs the
same pipeline on Qwen2.5-Coder-32B-Instruct (381fc969), whose BF16 reference does not fit the A40, if at least 9000 s
are left before the droplet's stop time (else logged SKIP). QC's values (measured, § Session QC): Q4_K_M-C3 8,988,111,136
bytes, KLD 0.010460 / 0.010975 / 0.014289 (C1p / E1 / E3); tuned 0.008878 / 0.008552 / 0.012512 (0.849 / 0.779 /
0.876 of untuned); bartowski's 0.010470 / 0.010934 / 0.016159; tuning 66 s per block.

- QA1. Our 14B Q4_K_M-C3 has QC's size in bytes (8,988,111,136): the quantizer's output size does not depend on the
  imatrix values.
- QA2. The 14B untuned and bartowski KLD on the HIP build are within 5 % of QC's on each text (the imatrix and the
  BF16 reference are computed on another GPU's arithmetic; section "Stock-build control" saw a build move one KLD by 8 %).
- QA3. 14B tuned / untuned within 0.05 of QC's ratios on each text (0.849 / 0.779 / 0.876).
- QA4. Tuning time per block on the MI300X at most 33 s, half of the A40's 66 s (estimate: the tuning runs fp32
  matrix products, TF32 off; MI300X 163.4 TFLOPS FP32 matrix against the A40's 37.4 FP32, specifications; memory and
  Python overheads take part of that).
- QA5. If part 2 runs: 32B tuned / untuned at most 0.90 on each text, and the 32B's untuned Q4_K_M-C3 KLD below the
  14B's on C1p and E1.
- QA6. The whole droplet (session 4 of idx8-kernels and this) under $15 at $2.59/h (estimate).

Added 2026-11-26, before the run (the user asked for a mixed-precision file to be tuned too): part 1 also builds session
QD's eqtime arm for the 14B (238 Q4_K, 94 Q5_K, 4 Q6_K linears, output Q6_K; QD measured it against Q8_0 at 0.794 /
0.719 / 0.811 of the Q4_K_M-C3 reference, `results/desktop/session_qd/`) with this run's imatrix, measures it
against BF16 and tunes it as a whole (session TA's method).

- QA7. Untuned eqtime / untuned Q4_K_M-C3 at most 0.85 on each text, against BF16.
- QA8. Tuned eqtime / untuned eqtime at most 0.90 on each text, and tuned eqtime below tuned Q4_K_M-C3 on each text
  (session TA: 5 of 6 arms kept their lead over the mix after both were tuned).

Check of QA1-QA8, 2026-11-26 (RESULTS.md § Session QA): QA1 right (8,988,111,136 bytes); QA2 missed (5 of 6 held; our
Q4_K_M's E3 1.051 of QC's); QA3 right (0.858 / 0.792 / 0.833 against 0.849 / 0.779 / 0.876); QA4 right (median
12.1 s per block); QA5 right (32B 0.847 / 0.889 / 0.853, and below the 14B on C1p and E1; transcribed); QA6 right (about
$5.7); QA7 right (0.810 / 0.718 / 0.752); QA8 right (0.806 / 0.827 / 0.813, and 0.760 / 0.750 / 0.734 of the tuned Q4_K_M).

*Correction 2026-11-26 (review):* the check above first read "QA2 right on 5 of 6"; QA2 says "on each text", so with
E3 at 1.051 it missed (5 of 6 held). The line was reworded; this note records the change.
