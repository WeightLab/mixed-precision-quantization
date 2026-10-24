# Review: conclusions against data (mixed-precision-quantization, 2026-10-24)

Reviewer: independent, read-only. Scope: RESULTS.md top correction, Track B, Session H (incl. position-0), Step 0,
Step 2, Step 3, GPU validation, Session S, all Session K subsections; their copies in PREDICTIONS.md (session K checks),
INVENTORY.md, README.md, research/LLAMACPP_PORT_DESIGN.md, research/QAT_PLAN.md. All recomputations used the repo
venv on the committed files (paths relative to `results/desktop/` unless stated).

## Findings

### 1. major. Session H, "Which matrices make position 0 diverge", first bullet (bold), and INVENTORY.md line 42
- Written: "`model.layers.27.mlp.up_proj` and `.gate_proj` hold 99.7% of the summed single-matrix cost at both tiers";
  INVENTORY: "two last-layer MLP matrices hold 99.7% of the position-0 cost".
- Data (`session_h/pos0_sensitivity.json`, `single_on_concentration_probe32`): 99.7% is the **top-3** share (0.9974 /
  0.9969). The pair holds (1.40814 + 0.86331) / 2.30574 = **0.985** (RTN 8) and (1.08946 + 0.70225) / 1.84183 =
  **0.973** (Q8_0). Step 0's own table gives the same 0.985 / 0.973, so RESULTS contradicts itself.
- Same bullet: "the early-layer `down_proj` ... is third, at 1-3% of the top cost". Data: 0.028347 / 1.408139 = 2.0%
  (RTN 8), 0.044431 / 1.089456 = 4.1% (Q8_0) of the top cost; or 1.2% / 2.4% of the summed cost.
- Fix: "hold 98.5% (RTN 8) and 97.3% (Q8_0) of the summed single-matrix cost; with `layers.2.mlp.down_proj`, the
  top 3 hold 99.7%"; "third, at 2-4% of the top cost (1-2% of the sum)". Fix INVENTORY line 42 the same way.

### 2. major. Session H, cause 2 ("llama.cpp's quantized activations (ruled out)")
- Written: "with every file requantized to F32 weights ... llama.cpp's KLD moves little (Q8_0 0.000917 / 0.000973 ...)".
- Data: default runs (`session_h/h2_kld.json`) vs F32 runs (`session_h/f32_check/run.log`), C1p / C2:
  Q8_0 0.002500 / 0.002626 → 0.000917 / 0.000973 (÷2.7); Q6_K-imat 0.012692 / 0.013770 → 0.005558 / 0.006931
  (÷2.3 / ÷2.0); Q5_K_M-imat 0.020249 / 0.024440 → 0.013273 / 0.017274 (÷1.5 / ÷1.4). The absolute KLD moves by
  1.4-2.7 times. What moves little is the **ratio** to the reference: Q6_K k-only 0.754 / 0.794 (default) vs 0.755 /
  0.768 (F32); Q5_K_M k-exact 0.950 / 1.013 vs 1.021 / 1.014.
- Fix: "the ratios to llama.cpp's file move little (...); the absolute KLD falls 1.4-2.7 times, so llama.cpp's
  default KLD includes an activation-quantization term that the harness does not have". Worth one line in
  § Session K held-out too, since those llama.cpp ratios are under the default path.

### 3. major. Session K "Q4_K_M reference and 7-bit single costs", table and first bullet; LLAMACPP_PORT_DESIGN.md "For scale"
- Written: uniform RTN 8 g128 **8.1797** linear bpw, RTN 6 g128 **6.1797**; "RTN 6 g128 has 2.58 times Q6_K-imat's KL
  at **0.38** fewer bits per weight"; design doc: "Q6_K-imat has 0.39 of RTN 6 g128's KL at 0.38 more bits per weight".
- Data: the size model is b + (16 + b)/128 (`mpq/ecsq.py` `rtn_bpw`, `mpq/alloc.py` `unit_bits`, `docs/INTERFACES.md`,
  `tests/test_pack.py`; RESULTS § Track B and § Session D use 8.1875). RTN 8 = **8.1875**, RTN 7 = 7.1797 (correct),
  RTN 6 = **6.1719**. 6.5625 − 6.1719 = **0.39**.
- Fix both rows, "0.38" → "0.39" in RESULTS and in the design doc. PREDICTIONS SKR-1/SKR-2 premises ("8.19", "6.18")
  must stay as written (NORMS 3.2); add a dated note under them that RTN 6 g128 is 6.17 bpw.

### 4. major. Session K "Held-out sets and GGUF files", first bullet (bold)
- Written: "on E1 and E2 the ratios are within 0.04 of the probe ratios (E2 lower than the probe sets for every arm)".
- Data (recomputed from `kh/...` records, pooled sequences; equals the table): Q5_K_M E2 0.812 vs probe 0.878 (−0.066),
  E1 0.922 (+0.044); Q6_K k-bf16 E1 0.784 vs 0.743 (+0.041). E2 is not lower for Q8_0 k-bf16 (0.815 vs 0.810).
- Fix: "within 0.041 at the Q8_0 and Q6_K sizes and 0.066 at the Q5_K_M size; E2 lower than the probe sets for 5 of
  the 6 arms (Q8_0 k-bf16 0.815 against 0.810)". The SKH-1 check sentence "was wrong for E2" is right for 5 of 6.

### 5. major. Session K "The smallest size at llama.cpp's error", first bullet (bold)
- Written: "2.7-4.0% matches it on the probe sets only".
- Data (`analysis_phase4.md`, f = 1.00 sizes 0.9729, 0.9602, 0.9811): savings 2.7%, 4.0%, **1.9%**. Fix: "1.9-4.0%".
- Written: "On code (E3) every reduced arm is at or above llama.cpp's error except Q8_0 at f = 0.90 (1.019, interval
  crossing 1)". 1.019 is above 1, so the "except" contradicts the number; Q5_K_M at f = 0.90 (1.008 [0.984, 1.032])
  also has an interval crossing 1. Fix: "every reduced arm is above llama.cpp's error on E3 (1.008-1.272); the
  intervals of Q8_0 and Q5_K_M at f = 0.90 include 1".

### 6. minor. Same subsection, second bullet
- "0.72-0.88 of llama.cpp's error at equal size": phase 2 gives 0.7254-0.878, written 0.73-0.88 elsewhere (4.3).
- "the KL falls by a factor of about 2.5-4 per bit per weight, so a 26% lower KL is worth about 0.24 bits per weight
  (a 3.7% smaller Q6_K-size file)": this is an estimate under a "(measured)" heading and is not labelled (2.1). A
  factor of 2.5-4 per bit gives ln(1/0.74)/ln(4..2.5) = 0.22-0.33 bpw, not a single 0.24 (0.24 corresponds to ~3.5
  per bit). Fix: label "estimated", give 0.22-0.33 bpw (3.3-5.0% of 6.5625).

### 7. minor. Session K "Demoting ...", last bullet
- Written: "The additive model predicted all 8 arms to 0.99-1.03 on the probe sets".
- Data (`k_ladder_plan.json` vs `evals.jsonl`): ladder arms measured / predicted 1.026, 1.028, 0.992, 1.019; the four
  promotion arms 0.970, 0.969, 0.970, 0.971 (as their base arm, 0.969). Only as ratios to their base (predicted
  0.99905 vs measured 0.9993, etc.) are the promotions at 1.000-1.001.
- Fix: "0.99-1.03 for the 4 ladder arms; 0.97 for the 4 promotion arms in absolute terms (as the base arm), 1.00 as
  ratios to the base".
- Also: "49 chosen at random by 127%" compares arms of different size (8.0064 vs 7.9741 bpw); add "at 0.4% larger size".

### 8. minor. Top correction and Session H second-table bullet (bold): ranges mix two columns
- Written: "0.78-0.82 of uniform RTN at 5-6 bits per weight and 0.77-0.81 of llama.cpp's Q6_K-imat" (over positions
  1-510).
- Data (`session_h/position_split.md`, positions 1-510 column): 0.781, 0.812 → **0.78-0.81**; 0.796, 0.768 →
  **0.77-0.80**. The upper ends 0.82 / 0.81 are the 256-510 column (0.824, 0.808). Session S's scope bullet and
  INVENTORY line 34 already say 0.78-0.81, so the copies disagree (4.3). INVENTORY line 38 (0.77-1.01) is correct.

### 9. minor. Top correction ("39-72% ... for llama.cpp's files") and INVENTORY.md line 12
- Data: true for the three reference files (Q8_0 72%, Q6_K-imat 39%, Q5_K_M-imat 60%), but `position_split_c_to_f.json`
  also holds llama.cpp's Q6_K (no imatrix) at 2.0720/511/0.013353 = **30%** and Q5_K_M 51%. Fix: "39-72% for
  llama.cpp's Q8_0, Q6_K-imat and Q5_K_M-imat (30% for Q6_K without imatrix)" or "30-72% for llama.cpp's five files".

### 10. minor. Session H position-0 section, third bullet
- Written: "the 9 arms with both matrices exact have position-0 KL 0.0001-0.021".
- Data (tiers from `session_c/c2_allocations.json`, `session_d/d_allocations.json`, `session_f/f_allocations.json`,
  `session_g/g_plan.json`; position 0 from `position_split*.json`): 8 arms (c2/B6, c2/B7, d2/B8, f1 Q8_0 / Q6_K /
  Q5_K_M, g1 Q8_0 and Q6_K k-exact), 0.0001-0.0208. The "2 with only 27.up_proj exact" (c2/B5 0.888, g1 Q5_K_M
  k-exact 0.788) and "neither" (g1 k-only 1.4345, 1.5163) are right. Fix 9 → 8.

### 11. minor. Step 0, second bullet
- Written: "With the pair BF16, position 0 falls to 0.04-0.12 at the k-quant tiers and RTN 8".
- Data (`step0/pos0_tiers.json`, `pair_bf16`): Q4_K_S 0.4207. Fix: "0.04-0.12 at RTN 8, Q8_0, Q6_K and Q5_K_S; 0.42 at Q4_K_S".

### 12. minor. Step 0, last bullet
- Written: position-0 term "27-92% for the pair, `layers.2.mlp.down_proj` and `layers.26.mlp.down_proj`".
- Data (`step2/corrected_costs.json`, `pos0_term_share`): 26.down 0.329 / 0.123 / 0.107 at 4 / 5 / 6 bits. Range
  over the four matrices: **11-92%**. (The "98%" (192/196) and "4 matrices move >5%" are right.)

### 13. minor. Session K phase 1, first bullet (bold)
- "within 9% of the measured costs at each tier": Q4_K_S is 1.093 (9.3%). Write "within 9.3%" or "within 10%".
- "wrong for one matrix": `analysis_phase1.md` lists others off by 1.4-1.7 times (layers.3.mlp.gate_proj 1.65 at Q6_K,
  layers.23.mlp.down_proj 1.54 / 1.67 at Q5_K / Q4_K, layers.26.mlp.up_proj 1.41 at Q8_0). Write "wrong by a large
  factor for one matrix (others up to 1.7 times)".

### 14. minor. Session K GGUF bullet "In llama.cpp itself ..."
- "(0.83 on E3)" for the Q6_K size: k-bf16 0.839, k-only 0.829 → "0.83-0.84". Other ranges (0.67-0.76, 0.87-0.94,
  0.82-0.98) recomputed from `session_k_gguf/h2_kld.json`, correct.

### 15. minor. PREDICTIONS.md, check of SKG-2
- "0.022-0.060 for the others": gaps |llama.cpp ratio − harness `mean_kl_half2` ratio| are 0.0595, 0.0301, 0.0439,
  0.0435, **0.0169**, 0.0223. Fix: "0.017-0.060". Verdict (held) unchanged.

### 16. minor. INVENTORY.md line 51
- "held-out 0.72-0.96": the E1-E3 table's minimum is 0.710 (Q6_K k-exact, E2). Fix: "0.71-0.96".

### 17. minor. Session S, scope bullet (NORMS 4.5)
- "on Qwen3, step 3's allocation was 0.98-0.99 of llama.cpp with an imatrix at the Q6_K size" is used as current
  evidence; session K (2026-10-24) replaced it (0.74 with measured costs). The conclusion (uniform RTN is the weaker
  baseline) still stands (RTN 6 g128 is 2.58 times Q6_K-imat's KL, § Q4_K_M reference). Add a dated note.

### 18. minor. research/LLAMACPP_PORT_DESIGN.md, table rows 1-2 and Recommendation 2
- "estimated idx8 size, 10.80 bpw for those 3" and "10.83 bpw (estimated)": in `results/devbox/idx8_sizes/qwen3-0.6b-base.json`
  these are the `bits` / `measured_bits_per_weight` fields (10.7987 for the 3, 10.8348 for all 196); the estimated
  fields give 10.78 and 10.82. The 4.77 MB saving uses the measured bits (estimated: 4.79 MB). Relabel as measured
  idx8 sizes (or quote the estimated values).
- "the measured gain is 4.77 MB at the Q8_0 size and nothing at the smaller sizes": the Q6_K-size k-exact arm holds 1
  exact matrix (layers.2.mlp.down_proj, ~2.04 MB saved, probe 0.738 vs 0.743 for k-bf16). Say "no exact matrix in the
  runnable arms at the smaller sizes; one (2.0 MB) in the Q6_K k-exact arm".

### 19. minor. Session K Q4_K_M/7-bit, last bullet
- "the arm equals Q8_0 to 5e-6": the per-sequence KLs of `k7/Q8_0/k-only+7` and `k/ref/llama/Q8_0` are identical
  (difference 0 on every sequence, both domains). Write "identical".

### 20. minor. README.md status line
- "sessions A-K have run": session I was not run (INVENTORY line 41) and there is no session J (only "stage J",
  pending). Write "sessions A-H, K and S have run (I not run)".

### 21. minor. Session K phase 2, first bullet (bold) and INVENTORY line 40
- "beats llama.cpp's imatrix files at all three sizes": the Q8_0 reference has no imatrix, and the headline omits
  "in-sample" (stated only in the scope bullet below). Suggest "beats llama.cpp's Q8_0, Q6_K-imat and Q5_K_M-imat files
  ... (in-sample, probe sets)".
- INVENTORY line 40: "about 1 elsewhere" covers 0.89 at the Q8_0 size; RESULTS gives the numbers (0.89, 0.99); copy them.

### Note outside this dimension
- research/QAT_PLAN.md cites the Gemma 3 QAT release "through a search summary, page not opened" (NORMS 2.5 wants the
  primary text). It is disclosed and used only as an existence claim.

## Checked and found correct (one line each)

- Top correction: position-0 shares 72% / 39% / 60% (three reference files), 71% / 48% / 9% for RTN 8 / 7 / 5; 0.95-1.36 range.
- Track B: ECSQ medians 0.511 / 0.493 / 0.466, 0.276 vs Q4_K, min 0.365 on 196/196; entropy 7.634 / 3.610, SLB 7.086 / 2.999; RTN 8 / 4 g128 8.1875 / 4.1562.
- Session H GGUF table: all ten KLD ratios (C1p, C2) and the "mean / ref" ratio-of-means column; file MB; harness ratios 0.263-0.725.
- Session H: "0.78-0.80 of Q6_K-imat, 0.89 / 0.99 elsewhere"; position-0 KL 1.39 / 2.18 / 12.1, RTN 1.57-3.37, exact arms 0.0001-0.89.
- Session H: second-half match (0.000948 vs 0.000917; 0.013249 vs 0.013273) from `position_split.json`.
- Session H position-split table (12 rows, three columns) equals `position_split.md`; "1.04-1.36 (worse)" range.
- Session H llama-bench: Q8_0 pp512 92.4 ± 22.1 t/s (24%), BF16 tg128 21.3.
- Position-0 table values (1.5662, 1.3905, single_on, leave-one-out 0.9827 / 1.4508, 0.9327 / 1.1238); 37% / 33% removed; sum 2.27; all256 1.9931 / 1.6272.
- Step 0 table: all 9 rows × 6 columns recomputed from `pos0_tiers.json`; "82-100%", "1% / 31-33%", RTN 4-7 pair_bf16 0.27-3.56.
- Step 2 table and claims: 0.12% correction and CPU/GPU agreement, 8.5% / 91.5%, 4 matrices > 5% at each width.
- Step 3 table equals `analysis.md`; 1.28 × session G k-only; 1.33-1.34 of prediction; 34 changes (18 v_proj + 2 + 12 + 1 + 1); session G Q6_K predicted to 1%; down_proj RTN 4 cost 0.0180.
- GPU validation table equals `analysis.md`; 5.3e-5 / 3.0e-4; CPU 4270 s vs 529 s (8.1x); 784 × 15-19 s ≈ 3.3-4.1 h.
- Session S phase 1 and 2 tables equal `analysis_phase1/2.md`; top-3 matrices per width; 3-28%; 0.97-1.01; 0.53-0.85; 0.97-1.04 (12 arms); random 1.77; 10.78 bpw estimate.
- Session K intro: 792 evaluations in 13599 s (3.78 h); phase 2 193 s; SK-5 times 14.86-19.34 s (median 15.76).
- Session K phase 1 table (sums, ratios, top-10% share with 19 matrices, pure additive/measured); down_proj 9.4x / 3.7x; 11 validation arms 0.970-1.024; step 3 Q6_K 0.987-0.993; pure arms = llama.cpp files.
- Session K phase 2 table: counts, bpw, KL, measured/predicted, per-domain ratios and CIs, mean ratios (ratio of means); 2 differing matrices; down_proj exact or Q8_0 in every Q6_K arm; all-position 0.20-0.88 / 0.68-0.71 / 0.46.
- Held-out table: all 18 ratios recomputed from `kh/{arm}/{set}/{block}` records (128 / 128 / 64 sequences); E3 0.94-0.96 and 1.002.
- llama.cpp table (session_k_gguf): file bytes, all 20 ratios vs Q8_0 / Q6_K-imat / Q5_K_M-imat; 196/196 bit-exact; E3 tokens 14,792 of 16,384.
- Iso table equals `analysis_phase4.md`; 0.5-2.4% savings at f = 0.90; E1 1.04-1.07 at f = 1.00.
- Ladder tables equal `analysis_phase5.md`; 15-26%, 41-70%, 2.7% / 6.2%, 45% vs 127%; promotions 0-0.16%, prediction 0.10-0.14%, control 0.6-2.1% at 3.0x the extra size.
- Q4_K_M reference: KLs, ratios 1.232 / 4.616 / 6.380 / 16.46 / 54.06; 2.58x, 1.38x, 0.22x; additive 0.993; 22% / 8% shares; RTN 7 7.1797 bpw; r7 plan 19 / 0.976, 10 / 0.989, 0.996; r7 sensitivity 0.84 / 0.73, 0.95 / 0.87, 1.00 / 0.994.
- Q4_K_M size: counts 4 / 53 / 139, 4.7749 vs 4.775; harness and llama.cpp ratios; 434,376,704 vs 434,384,896 bytes; 0.760 predicted, 0.792 measured, 1.042; session B 1.157 / 1.065 / 1.007 (E1 / E2 / E3).
- 7-bit arms: 0.971 / 0.999 / 0.969 / 0.948; 0.990 / 0.991 / 0.993 / 0.973; 1.018 / 1.018 / 1.014 / 1.026; measured/predicted 0.965-1.018; "0-5%" and "1-3%".
- PREDICTIONS session K checks: SK-1..8, SKH-1..3, SKG-1..3, SKI-1..5, SKL-1..2, SKP-1..3, SKQ-1..6, SKR-1..9 verdicts (held / missed) match the committed ranges (SKG-2 range wording: finding 15).
- PREDICTIONS P1-P5, S0-1..5, S2-1..3 checks agree with the data.
- INVENTORY lines 13, 27, 34 (0.78-0.81), 37, 38, 47, 50, 52, 56 agree with RESULTS; README authorship section present.
- LLAMACPP_PORT_DESIGN: 467.9 MB of linears at 8.5 bpw (440,401,920 weights), 67.7% of BF16, 0.725 vs 0.810, 7-bit rows.
- QAT_PLAN: ~15 M parameters per block (15.7 M), 64 k tokens (128 × 512).
