# Independent review of session A (mixed-precision-quantization, 2026-10-19)

Reviewer: fresh-eyes agent, no part in the work. Scope of every statement: Qwen3-0.6B-Base, RTN g128 asymmetric,
embedding RTN8, probe sets 16 x 512 tokens of C1p and C2, evaluation sets E1/E2 128 x 512 and E3 64 x 512, RTX 3090
session of 2026-10-19. Recomputations: review_a/verify.py, verify2.py, verify3 (outputs verify_out.txt,
verify2_out.txt, verify3_out.txt), all from evals.jsonl, s4_allocations.json, s5_top.json, bpw.json and the proxy
files, not from analysis.json. Nothing in the repo was modified.

## A. Verified, and discrepancies

### Verified (recomputed from evals.jsonl; agreement to the printed precision)
- mean_kl equals the mean of kl_seq in all 1401 records.
- Every ratio in the RESULTS.md allocation table and the bootstrap CIs sampled (B3 bg3 {8,4,2} sens, B3 continuous,
  B4 bg16 {6,4,3}, B4 units {8,4,2}, B4 k3; seed 0, 10,000 resamples): identical to three decimals. paired_bootstrap
  uses the same resample indices for both arms; percentile CI of the ratio of resampled means; inputs are the 128
  per-sequence means per domain.
- Non-monotone bg3 counts (32 / 21 / 12); bg16 0 violations (also 0 on C1p and C2 separately).
- Additivity: pairs 1.003 (0.920-1.087) and 0.999 (0.963-1.018); sets of 10 1.114 (1.039-1.196), 0.992 (0.942-1.004).
- Spearman: C1p vs C2 0.862/0.861/0.869 (bg16), 0.680/0.524/0.553 (bg3); P1 vs dKL at 3 bits 0.270 all, within-type
  median 0.416; P3 0.468; params 0.496; bg16 vs bg3 0.704 (2 bits), 0.428 (4 bits: bg16 dKL4 vs -bg3 cost4);
  top-20 on 128 sequences Spearman 0.980, median ratio 1.055 (range 0.91-1.20).
- H6: 10 matrices = 5.00% of weights carry 36.5% of sum dKL4 (9 matrices, 5.24%, 29.9% at 3 bits); searchsorted
  logic is correct at the exact 0.05 boundary.
- H5 deciles and random-10% values; KV "deciles" 4 and 9 equal the bg16 probe KL (1.985e-4).
- H7 ratios (rtn8 1.0020/1.0038, 1.0245/1.0175; m4 0.9980/1.0009, 1.0089/1.0110).
- Sizes: every matrix-level sens arm has the same container bytes as the uniform arm of its budget (332,707,931 and
  388,188,251); random controls are 0.005-0.0096 bpw larger (within the stated 0.01), which favours the controls, so
  the H2 verdicts are conservative; k2 arms are smaller (3.1076, 4.0145 bpw) as RESULTS says.
- The recorded allocator objectives reproduce from the singles in state-dict order (1.6930, 0.2133, -2.3993).

### Discrepancies, overclaims, missing caveats
1. RESULTS.md:29 "Any allocation with a 2-bit tier is worse than uniform at B3 (ratios 1.9-2.6)" is false as
   written. B3 k3, k4 and continuous put 29 matrices (12.9% of weights) at 2 bits and measure 1.017-1.020 (E1),
   0.998-1.017 (E2); k2 has 12 at 2 bits and measures 1.075. The 1.9-2.6 arms are the {8,4,2} tier set, which at B3
   has no 3-bit option and forces ~50% of the weights to 2 bits (measured 0.50-0.51 in every {8,4,2} arm,
   plan.weights_per_bits). Correct: "the {8,4,2} tier set at B3 forces half the weights to 2 bits and is 1.9-2.6 x".
2. RESULTS.md:29-31 "the interaction appears only with many matrices at 2 bits at once (hypothesis; not separated)":
   the session's data already separate it in part (measured). Measured dKL / sum of single dKL from BF16 on the probe
   sets, by total predicted dKL: 1.000 below 0.05 nat (58 cases), 1.024 at 0.05-0.2 (15), 1.116 at 0.2-0.5 (7; includes
   uniform-4 at 1.018 with all 196 matrices at 4 bits), 1.577 for uniform-3 (all 196 at 3 bits, no 2-bit matrix),
   1.993 for uniform-2. Superadditivity is a function of total damage and is present with no 2-bit tier. The B3
   {8,4,2} arms are at 2.46 x their prediction (bg16 costs), so a further 2-bit-specific term is not excluded, but the
   additive cost model is already 1.6 x off at the B3 operating point (uniform-3 KL 1.63-1.69 nat).
3. RESULTS.md:41 "At B4, k = 4 and continuous (which use the estimated 5- and 6-bit costs) are worse than k = 3":
   wrong attribution. k3 at B4 = {3,4,5} also uses the estimated 5-bit cost (47 matrices at 5 bits). k4 and
   continuous differ by putting 6 matrices at 2 bits whose bg3 2-bit costs are negative (-0.0189 to -0.0000). Their
   bg16 2-bit singles sum to 0.101 nat; measured k4 - k3 = 0.091 nat, continuous - k3 = 0.090 (E1/E2 mean).
4. RESULTS.md:36 "A likely cause is that one matrix moves the KL by little against a 1.75 nat background
   (hypothesis)": partly settled (measured). Paired SE over the 32 probe sequences: bg3 4-bit median 1.88e-3 vs bg16
   4-bit 3.3e-5 (57 x); median |dKL|/SE 5.2 (bg3) vs 21.8 (bg16). Of the 32 wrong-sign 4-bit costs, 15 exceed 2 SE
   and 9 exceed 3 SE; 17 of 32 are wrong-sign on both domains. About half are compatible with sampling noise, half
   are real on these probes. The bg3 costs are also biased: sum of bg3 gains 3->4 = -1.675 vs measured uniform-4 -
   uniform-3 = -1.455 (0.87); 3->8: -2.463 vs -1.746 (0.71). The bg3 additive model predicts negative KL for every
   B4 bg3 sensitivity arm ({6,4,3}: 1.75 - 2.40 = -0.65 nat): unusable as a cost model regardless of noise.
5. RESULTS.md:63 "no sign of clusters" overreaches: the dip test at n = 196 has low power, and matrix type alone
   explains 44% (4 bits) / 34% (3 bits) of the variance of log10(dKL/weight); v_proj has the highest per-weight
   median (1.16e-9 at 4 bits vs 0.22-0.51e-9 for the other types). What was measured: the dip test does not reject
   unimodality.
6. PREDICTIONS.md:48 (H1, B3 {8,4,3}: "miss"): untestable as posed. At B3 = the uniform-3 size, a tier set whose
   smallest width is 3 bits cannot differ from uniform; the protocol foresaw it. Label "not testable (design)".
7. PREDICTIONS.md:52 (H1c "miss at B4"): the k-tier and continuous arms were run with bg3 costs only (protocol s4).
   Given 3-4, H1c is untested with a valid cost model; say so. ("k2 below budget" is an artefact of require_all_tiers
   with negative costs.)
8. PREDICTIONS.md:56 (H4 "more additive than predicted"): true for sets of 10 (sum <= 0.81 nat); at full scale the
   2-bit ratio is 1.99 (uniform-2). Scope the verdict and add the full-scale number.
9. RESULTS.md:17,22 vs PREDICTIONS.md: B3 "3.1508"/"3.148", B4 "4.1585"/"4.156": two values for one budget. 3.1484
   is the allocator's bits per linear weight; 3.1508 is the container's bits per non-embedding weight (denominator
   440,467,456 includes 65,536 layer-norm weights kept raw at 16 bits, plus header). State both once (NORMS 4.3).
10. E3 (code) is absent from RESULTS.md. On E3 the best arms gain less or nothing vs uniform-4: bg16 {6,4,3} 0.946,
    units {8,4,2} 0.900, bg16 {8,4,3} 1.009; B3 continuous 1.370. The allocation is fitted on text probes and does
    not transfer to code at B3. Needed as a caveat.
11. RESULTS.md:54 "Spearman bg16 vs bg3 single dKL ... 4 bits 0.428": a sign-flipped bg3 gain vs a bg16 damage; the
    like-for-like pairing (bg16 dKL3 - dKL4 vs bg3 gain4) gives 0.416; bg16 dKL2 - dKL3 vs bg3 cost2 0.712.
    Conclusions unchanged; the label should say what is compared.
12. Cost-model extrapolation is 3.7 x wrong at 8 bits (measured, stated nowhere): sum(bg16 dKL4/256) = 0.00113 vs
    measured uniform-8 - bg16 = 0.00415 on the probes. Between measured widths the rule holds (median
    dKL4/(dKL3/4) = 0.90, IQR 0.84-1.01). The 6-bit tier of the best arm is priced too low; if its cost were 4 x
    the rule, the predicted {6,4,3} ratio moves from 0.737 to 0.810 (measured 0.831 E1/E2 mean). State it as a
    known weakness of the {6,4,3} and {8,4,3} arms.
13. Minor, scripts/analyze_session_a.py: line 225 names an E1/E2 full-set number emb8_only_probe; the H2 table
    prints order_holds = False for groups with no controls (analysis.md rows for bg16 and B3 bg16), which reads as a
    failed ordering. s4_allocations.json has no record for the unit-level random controls.
14. Unit-level sizes are an allocator count (RESULTS says so); the container was not run on them, so 0.834/0.856 is
    at modelled equal size, within ~0.003 bpw by the partial-group argument in alloc.unit_bits.

## B. Assessment of the provisional conclusions

"H1 not reached" is well supported, and stronger than written: with bg16 costs the exact MILP's own predicted
optimum at B4 is 0.737 of the sum of singles for {6,4,3}, 0.731 for {5,4,3}, 0.703 for {8,6,5,4,3} (estimate;
5/6/8-bit costs extrapolated, and the 8-bit extrapolation is known to be 3.7 x low). Under its own additive model the
matrix-level approach could not clear 0.75 by more than a few percent, and the measured arms land at 1.09-1.15 x
their prediction (the uniform-4 probe-to-full shift is 0.965, so the relative shortfall is 13-19%). The 0.75
threshold is 0.16 bpw on the measured uniform curve (ln KL slope 1.75/bpw between uniform-3 and -4); the best
measured arms are worth 0.07-0.14 bpw (estimated from that slope).

The two explanations offered:
- "2-bit tier interaction": partly contradicted. Superadditivity rises with total KL and is 1.58 x with no 2-bit
  matrices (uniform-3); the {8,4,2} failure at B3 is first a forced-50%-at-2-bits design (the cost model itself
  predicted only 0.967 of uniform-3 for that arm) and second the general superadditivity at ~1.7 nat. Whether 2-bit
  matrices add a specific term beyond that (2.46 x vs 1.6-2.0 x) is open.
- "noisy bg3 costs": supported for about half the wrong-sign cases; the other half are real on these probes, and the
  bg3 cost model is biased (sum of gains exceeds the whole) because the 3-bit background is in the superadditive
  regime. bg3 costs are unusable at B4. A 4-bit background sits in the additive regime (uniform-4 measured/sum =
  1.018), where bg4 singles should equal bg16 differences within a few percent (hypothesis, cheap to test, D8).

Alternatives examined with the existing data:
- Probe-set noise: not limiting for bg16 costs (median dKL/SE 22 at 4 bits; top-20 on 128 sequences Spearman 0.98).
  It is for bg3.
- Probe-to-evaluation generalisation: a 6-15% shortfall exists even where costs are exact (s5 rest-4, 16-bit cost = 0
  by definition: predicted 0.632, measured 0.724 E1 / 0.672 E2), larger on in-domain English than on Catalan. Not
  separable from the extrapolated-cost error with session A data; the s5 case bounds it.
- Allocator objective / budget accounting: correct (objectives reproduce; sizes byte-equal). Defect: require_all_tiers
  with negative costs (k2 under budget).
- Embedding: 1.8e-4 nat, 0.07% of uniform-4; irrelevant.
- Domains: E2 gains more than E1 in every bg16 arm (0.789 vs 0.879; 0.875 vs 0.957); E3 least. Costs are the C1p/C2
  mean; C2 singles are 6-9% larger in total. No further explanation available.
- Sequence/token heterogeneity: none that threatens the CIs. Sequence CV 0.12-0.15, no sequence above 1% of the
  total, top 1% of tokens carry 9-10% of the KL; the best arms are below uniform on 99-100% of E1/E2 sequences.
- Within-matrix concentration (unreported): the P1-ranked top decile of rows at 2 bits costs 9.00 nat = 66% of the
  sum of the ten row deciles (cols 6.01, 73%; hidden 2.48, 47%), against 0.60-0.66 for a random 10% of rows. The
  strongest heavy-tail signal in the session, at unit level.

## C. Conclusions (scope as in the header)
1. Measured: at B4 (4.158 bpw) the best matrix-level allocation with BF16-background costs ({6,4,3}) gives 0.879
   [0.871, 0.888] (E1) and 0.789 [0.781, 0.797] (E2) of uniform-4 at byte-equal size; unit-level {8,4,2} 0.834/0.856.
   No arm reaches 0.75. On code (E3): 0.946 and 0.900.
2. Estimated: the additive model's own optimum over {2,3,4,5,6,8} at B4 is 0.70 of uniform-4; the approach cannot
   clear H1 on this model and quantizer even with a perfect allocator unless true 5/6-bit costs are lower than the
   extrapolation (the 8-bit extrapolation is 3.7 x too low, so the opposite is more likely).
3. Measured: the additive cost model holds to 2% at 0.3 nat total (all 196 at 4 bits) and fails by 1.58 x at 1.75 nat
   (all at 3 bits) and 2.0 x at 11 nat (all at 2 bits). Costs from a 3-bit background are biased (sum of 3->8 gains =
   1.41 x the total gain) and 57 x noisier than from BF16. At the B3 budget on this model, any allocation built from
   additive single-matrix costs rests on a model that is already 1.6 x off.
4. Measured: 2-bit RTN g128 is not usable here at any granularity tested. Per weight, the least sensitive decile at
   2 bits costs 5.7 x (hidden units), 6.6 x (cols), 11.6 x (rows) the per-weight cost of uniform-4; {8,4,2} at B3
   (forced 50% at 2 bits) is 1.9-2.6 x uniform-3.
5. Measured: the sensitivity signal is real and reproducible (sens < every random < inverted in all 7 groups with
   controls; C1p vs C2 Spearman 0.86; top-20 on 128 sequences 0.98), concentrated in v_proj, layers 26-27 MLP and
   layers 0-2 attention (type explains 44% of the variance of log per-weight dKL at 4 bits) and, within matrices,
   in the top P1 decile of rows/cols (66-73% of the 2-bit damage).
6. Measured: the P1 proxy ranks matrices within type at median 0.42 (3 bits) and fails for v_proj (-0.02) and
   o_proj (-0.25), the types that matter most; not usable for matrix selection on this model.
7. Hypothesis: matrix-level mixed precision on this model/quantizer is worth <= 0.16 bpw at B4 (0.75 = 0.16 bpw on
   the uniform curve); the measured arms are worth 0.07-0.14 bpw. The plan's branch "tiers lose but the signal is
   real" applies at B4. At B3 the question is open: no arm with a sane tier set and BF16-background costs was run.
8. Measured: BF16 for the top tier is unnecessary (RTN8 and m4 within 2.5%, H7), but 5.24% of the weights at 16 bits
   costs +0.62-0.67 bpw for 0.67-0.77 of uniform; interpolating the uniform curve (hypothesis: log-linear between 4
   and 8 bits) a uniform model of that size would be at ~0.5 of uniform-4. Uniform-5/6 would settle this.

## D. Proposals, ranked by information per GPU-hour (full-set eval 42 s, probe eval 3.7 s)
1. Uniform RTN at 5, 6 (and 7) bits, full sets and probes (~3 min). Tests the baseline curve, the 5/6-bit
   extrapolation at aggregate level, the s5 top-tier trade. Decision: can any "protect the top" scheme beat the
   uniform curve at its size. Prediction: uniform-6 - bg16 > 2 x sum(dKL4)/16; uniform-5 within 1.5 x of sum(dKL4)/4.
2. B3 allocations with bg16 costs, tier sets {4,3,2}, {5,4,3,2}, {16,4,3,2} (3 x 42 s). The only untested B3 arm
   not forced to 50% 2-bit; MILP predicts 0.857/0.833 of the sum of singles (10-13 matrices at 2 bits, 9-13 at 4-5).
   Decision: does mixed precision have anything at the 3-bit budget. Prediction: 0.85-1.00 of uniform-3 on E1/E2,
   above 1.0 on E3.
3. Unit-level allocations at B3 with {4,3} and {5,4,3}, at B4 with {5,4,3}, 2 random controls each (~6 min; the
   3-bit unit costs exist in the P1 units at b3). Decision: can the within-matrix heavy tail be exploited without a
   2-bit tier. Prediction: B4 units {5,4,3} <= 0.85 (E1, E2); B3 units {4,3} 0.80-0.95.
4. Deciles at 3 bits, rest BF16, rows/cols/hidden, 3 random-10% controls (~2.5 min). Tests whether the 66-73% top-
   decile concentration holds at 3 bits. Prediction: top decile >= 50% of the sum of deciles for rows and cols.
5. Superadditivity curve at 3 bits: random sets of 20, 50, 100 matrices at 3 bits from BF16, 3 seeds, probes (9 x
   3.7 s); the 196 point exists (1.58). Replaces the planned growing 2-bit sets, whose shape is known (1.00 -> 1.11 ->
   1.99). Prediction: ratio is a monotone function of the sum of singles, >= 1.3 at >= 0.6 nat, the same curve for 2-
   and 3-bit sets at equal sum (falsified if 2-bit sets sit clearly above).
6. bg16 singles at 5 and 6 bits (~24 min). Keep; drop 8-bit singles (per-matrix 8-bit dKL ~2e-5, at the paired SE
   of ~3e-5: mostly noise; use uniform-8 scaling or the top 30 only). Prediction: median dKL6/dKL4 >= 2/16; the B4
   MILP with measured costs predicts {6,4,3} above 0.78.
7. Generalisation of the costs: top 30 and 30 random singles at 3 and 4 bits on 64 sequences per domain (~30 min).
   Tests how much of the 6-15% shortfall at exact costs (s5) is probe sampling. Prediction: 16-sequence costs of
   the top 30 within +-10% of the 64-sequence costs.
8. Singles from a 4-bit background: subset first (top 40 by bg16 dKL + 20 random, at 3 and 6 bits, ~8 min).
   Prediction: bg4 3-bit cost = bg16 (dKL3 - dKL4) within +-10% for >= 80% of the subset. If it holds, the remaining
   136 are unnecessary.
9. GPTQ uniform 3/4 bits before any GPTQ+allocation. Decision: is the B3 regime still superadditive with a better
   quantizer (if GPTQ-3 KL <~ 0.5 nat, the additive model and matrix allocation may work there). GPTQ singles only if
   GPTQ-3 is below ~0.6 nat.
10. llama.cpp (H1b): compare Q4_K_M (its own mix) against Q4_K_S/Q4_0 at their bpw in the same harness, with and
    without imatrix, token_embd q8_0. That measures llama.cpp's allocation effect with its own quantizer; "our RTN
    allocation vs k-quants" conflates quantizer and allocation and is predicted refuted. llama.cpp already upgrades
    attn_v and the last ffn_down layers, the matrices this session finds most sensitive.
11. Write PREDICTIONS_B.md before the run with the additive model's predicted ratio for every allocation arm, so
    measured/predicted is tracked (the real test of the cost model).

Weak or unnecessary in the session B plan: 8-bit singles; growing 2-bit sets (answered in substance, D5); all-196
bg4 singles before the subset test (D8); GPTQ+allocation before GPTQ uniform (D9); H1b as "ours vs llama.cpp mix"
(D10). Missing: D1-D4, D7, D11, and E3 in the write-up.

## E. Open questions
- A 2-bit-specific interaction beyond total-damage superadditivity (2.46 x vs 1.6-2.0 x)? D5 answers it.
- Why E2 gains more than E1 in every bg16 arm, and E3 least: probe mix, or real domain-dependence of sensitivity
  (rankings agree at 0.86; magnitudes differ 6-9%).
- The 6-15% shortfall with exact costs (s5): probe sampling, selection bias, or non-additivity at the 16/4 mix? D7.
- Does the within-matrix concentration survive at 3 bits and at matched size? D3-D4.
- Transfer to a larger model, where uniform-3 is far less damaging (B3 may sit in the additive regime): not testable
  here; the 0.6B results are the pessimistic case for matrix-level allocation.
