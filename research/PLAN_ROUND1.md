# Round 1 plan (2026-10-19, draft for the author's decision; nothing has run)

Built from four independent reviews of the research files (`review_2026-10-19/`: logic audit, evidence check against the
primary texts, round-1 plan, hypotheses and alternatives). The round-1 plan review is the backbone; the changes below come
from the other three. Where the reviews disagree, the choice made here is marked **(choice)** and is the author's to
confirm. Times and costs are estimates. No experiment starts before the author says so and before `PREDICTIONS.md` is
committed (NORMS 3.1).

## 0. What the reviews changed
- **The evidence holds** (all numbers the conclusions rest on were found in the primary texts; the four 2026 papers exist).
  Seven readings were too strong and are corrected in `ANALYSIS.md` §6; none reverses a conclusion.
- **The plan as written could not decide its own question.** Blocking: (1) the Stage 3 go rule differed between files and
  had no minimum effect size; (2) total-bpw budgets are infeasible with a 26% embedding (at 3.0 total bpw, an 8-bit
  embedding leaves 1.06 bpw for everything else); (3) the number of tiers, the core of the claim, was never varied.
- **Missed units and baselines:** input columns are a dense, permutable unit (one global permutation of the hidden
  dimension), with the lowest measured runtime cost of any island (OWQ +1.5–3.5%); missing arms: uniform 3-bit at the 3-bit
  budget, AWQ-scaled uniform, a weight-only rotation arm.
- **Sensitivity must be measured where it is used:** singles from a uniform-3-bit background, not only from BF16.
- **A stronger candidate than tiers:** entropy-constrained (variable-rate) quantization with an entropy coder, which makes
  tiers unnecessary and uses the project's own assets (estimated 0.16–0.43 bit/weight at equal weight distortion, from
  HyperQuant's and NWC's reported gains; to be tested, H9).
- **The top tier:** the project's own idx8 + 4-bit mantissa (m4, 7.83 bpw, +0.07% perplexity on Qwen3-14B, measured) is a
  cheaper "8-bit tier" than Q8_0 (8.5 bpw); the top-tier contest is BF16 vs Q8 vs m4/m3, not lossless vs Q8.

## 1. Hypotheses for round 1
Model: Qwen/Qwen3-0.6B-Base (pinned revision). Metric: mean KL(P_BF16 ‖ P_q) per token (fp32 compute), with top-1 flips and
ΔCE. Budgets in **non-embedding bpw**, embedding (tied, one tensor) fixed at 8-bit RTN g128 in every arm, baselines
included. Equal size = byte-exact, all metadata counted. 95% paired bootstrap CI over sequences, per domain.

| ID | Claim tested | Confirmed if (fixed now) | Refuted if |
|---|---|---|---|
| H1 | Sensitivity-ordered tiers beat uniform RTN g128 at equal bpw | KL ≤ 0.75 × uniform, CI upper < 0.90, both domains | CI lower ≥ 0.90 on either domain |
| H1b | …and beat llama.cpp's imatrix mix at its own measured bpw | ≥ 10% lower KL, CI excludes 0, both domains | within 10% or above, on either |
| H1c | Three tiers are the right number | 3 tiers beat 2 tiers and continuous allocation by ≥ 10% at one budget | 2 tiers or continuous within 10% or better |
| H2 | The signal is real: inverted > random (5 seeds) > sensitivity; within-matrix shuffle worse than the ranking | as in the plan review (§2) | sensitivity CI overlaps random → tools suspect, stop and debug |
| H3 | Cheap proxy (activation-weighted error) ranks matrices as end-to-end KL does, beyond size and type | Spearman ≥ 0.7 within matrix type, above a size-only control | < 0.5 → matrix-level allocation only |
| H4 | Effects add (at 4 bits); sensitivity from BF16 ranks like sensitivity from a 3-bit background | ratio set/Σ singles in [0.7, 1.3]; Spearman between the two rankings ≥ 0.7 | outside → greedy re-measured allocation in round 2 |
| H5 | A 2-bit tier is usable on this model | least sensitive decile at 2 bits costs ≤ 0.5 × U₄ | > 0.5 × U₄ → only tier sets without 2 bits |
| H6 | Sensitivity is heavy-tailed, not three clusters | top 5% ≥ 50% of Σ singles, dip test p > 0.05 | clusters (p < 0.05) support "three levels" |
| H7 | The top tier needs no BF16/lossless | Q8 and m4 within 10% of BF16 on the top 5%, CI includes 0 | BF16 better beyond that → lossless tier justified at its cost |
| H8 | The English-calibrated ranking holds for Catalan | Spearman ≥ 0.7, top-5% Jaccard ≥ 0.6 | below → domain-specific allocation |
| H9 | Variable-rate (entropy-coded) quantization beats fixed rate | ≥ 0.2 bpw less at equal activation-weighted error on ≥ 90% of matrices at 3–5 bpw | < 0.1 bpw on the median matrix |

Thresholds at 10% follow the power calculation of the plan review (§4: 128 sequences per domain resolve ~7–9%); the 0.75
factor in H1 is what "clearly lower" means here **(choice)**. The absolute claim ("parts at 2 or 4 bits without significant
loss") is not a round-1 hypothesis: the example thresholds in `ANALYSIS.md` §5 (KL below Q8_0's, top-1 ≥ 99%) are 20×
below what any 4-bit method reaches on an 8B model; "significant" is defined against uniform at equal size.

## 2. Work, point by point (three parallel tracks)

**Track A: measurement tools (CPU, 0 USD; develop on the i3 with SmolLM2-135M).** Each tool has tests that can fail,
shown with mutants, listed in `tests/MUTANTS.md`.
1. Data (`data/`): C1, C1′ (WikiText-2 train), C2 (Catalan Wikipedia), E1 (WikiText-2 test), E2 (Catalan, disjoint
   articles), E3 (code, informational); 128 × 512 tokens each **(choice; the logic audit suggests 256 × 256)**; 32-token
   overlap test with a leak mutant; sha256 manifest.
2. KL harness: per-token KL, flips, ΔCE; paired bootstrap; KL(P,P) = 0, perturbed-weight, argument-swap and
   unpaired-bootstrap mutants.
3. Quantizer: RTN g128 at 2/3/4/8/16 bits with maps per row, input column, hidden unit, KV group (q/k rows keep their RoPE
   pairs), by permutation into dense tiers; error-bound, floor, off-by-one and wrong-permutation mutants.
4. Serializer and bpw: bytes on disk, total and non-embedding bpw, breakdown; omit-scales and omit-map mutants; GGUF
   cross-check. 4b: idx8 and m4/m3 bits/weight measured on the sensitive matrices.
5. Proxies: activation-weighted error per matrix/row/column/hidden unit/KV group; magnitude, parameter count and type-mean
   controls; Fisher optional (laptop, ~8 GB).
6. Allocation solver: exact for ≤ ~700 units, greedy beyond; random, inverted and within-matrix-shuffled allocations;
   2 / 3 / 4 tiers and continuous; budget mutants.
7. Baselines: llama.cpp (pinned commit; k-quants and IQ types, with and without imatrix, embedding q8_0), GPTQ g128
   (quantized once per matrix and bit width with teacher-forced inputs, so any allocation is assembled for free), HQQ,
   AWQ-scaled RTN, Hadamard-rotated RTN/GPTQ; all scored by our harness on dequantized weights.
8. Noise floor: fp32 vs bf16 compute, threads, GPU vs CPU, GPU determinism with a TF32 mutant, per-sequence SD and design
   effect, CI vs number of sequences; Stage-0 go rule: the floor must be ≥ 3× below the smallest effect to rank (one matrix
   at 4 bits; one decile at 2 bits), measured with two such probes.
9. Session script for a rented 24 GB GPU (~0.4 USD/h): one script, `tee`, rsync every 10 minutes, ALL DONE, watcher; dry
   run end to end on SmolLM2 on CPU first.

**Track B: variable-rate quantization study (CPU, 0 USD; independent of track A until its end-to-end step).**
10. ECSQ per matrix of Qwen3-0.6B-Base: uniform-threshold quantizer with deadzone, step from the activation-weighted error,
    Huffman/ANS over the codes with an idx8-style block index; curve (bpw incl. scales and index, weighted error) against
    Q3_K/Q4_K/Q6_K-style fixed rate at the same scale granularity (H9). Reuses gguf-compression's entropy code.
11. Outlier-index coding: entropy of real OWQ/SpQR-style masks vs 16-bit indices (computed bound: 0.13–0.16 bpw saved per
    1% of outliers; 0.03–0.08 at SpQR's 0.2–0.5%).

**Track C: documents.** 12. Corrections applied (`ANALYSIS.md` §6). 13. `PREDICTIONS.md` with the numeric predictions for
H1–H9, committed before the first GPU session. 14. Methodology file with the exact protocol (NORMS 4).

**GPU session A (~3 h, ~1.2 USD; needs 1–9 and 13).**
15. Baseline curve (all arms of point 7 over their bit widths; E1, E2, E3).
16. Single-matrix probes at 2/3/4 bits from BF16 and from a uniform-3-bit background (196 × 3 × 2, on 16 × 512 tokens per
    domain; top 20 re-run on the full set); additivity on 30 pairs and 10 sets of 10.
17. Stratified decile probes (within each matrix) per granularity, with within-matrix shuffle controls.
18. Allocations at the uniform-3/4-bit budgets (3.148, 4.156 bpw) and at the measured bpw of llama.cpp's Q3_K_M and
    Q4_K_M: tier sets {8,4,2}, {8,4,3}, {6,4,3}; 2 / 3 / 4 tiers and continuous; sensitivity, random × 5, inverted; top
    tier BF16 vs Q8 vs m4.

**After session A.** 19. Analysis: every hypothesis against its prediction, misses kept. 20. Session B (~2 h, ~0.8 USD)
for what A leaves open (predictions committed first). 21. Preliminary conclusions with scope ("Qwen3-0.6B-Base, two
domains, these budgets"), then the round-2 decision.

Total: about a week of work, 2–3 USD of GPU (5 USD budget with margin). No H200.

## 3. What round 1 leads to
- Tiers win (H1, H1b): round 2 with GPTQ as the allocation quantizer, a rotation baseline, Qwen3-1.7B, then MoE
  (granite-3.1-1b-a400m, then OLMoE-1B-7B-0125, whose published baseline is BF16 7.95, uniform 3-bit 11.78, AlphaQ 9.19).
- Tiers beat uniform RTN only: sensitivity-driven per-tensor types in llama.cpp (`--tensor-type`) against its default mix.
- 2-bit tier fails (H5): tier sets without 2 bits; variable rate at 3 bits.
- Tiers lose but the signal is real (H2 holds): uniform + a small island (≤ 1%, input columns or single weights) with the
  island's values and index losslessly coded; and the variable-rate line (H9) if positive.
- No signal (H2 fails, tools pass): repeat once on Qwen3-1.7B; if still negative, a negative-result write-up.
- Variable rate positive (H9): it becomes the main line (a byte-exact, open, variable-rate format with a measured KL curve,
  then a GPU decoder in idx8-kernels), with the allocation question absorbed into its rate parameter.

## 4. Decisions for the author before predictions are written
1. Second evaluation domain: Catalan (proposed) or code. 2. Fixed allocation quantizer: RTN (proposed) or GPTQ.
3. Evaluation shape: 128 × 512 or 256 × 256 tokens. 4. The H1 effect size (0.75 proposed). 5. Whether track B (variable
rate) runs in round 1 in parallel (proposed) or waits. 6. Fisher proxy in round 1 or not (needs the laptop).
7. GPU: a 24 GB pod at ~0.4 USD/h for session A.
