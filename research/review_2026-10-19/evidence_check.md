# Review 2 of 4: the evidence behind research/ANALYSIS.md, checked against the primary texts (2026-10-19)

**Provenance.** A Claude Code agent (Fable model), read-only. Method: every cited paper's arXiv HTML (LaTeXML rendering of
the primary text) downloaded with curl and converted to plain text by its own parser (table rows kept as cells), then
grepped; no summarising model involved and no numbers from memory. "Table N row" means the row text was read. PDFs not
opened (the HTML carries the same tables). llama.cpp `tools/perplexity/README.md` fetched raw from GitHub master. The paper
texts stayed in a session scratchpad and are not kept here.

## 1. The 2026 arXiv ids exist (abstract pages read)
| id | title on arXiv | submitted |
|---|---|---|
| 2605.23078 | GEMQ: Global Expert-Level Mixed-Precision Quantization for MoE LLMs (Deng et al.) | 21 May 2026 |
| 2606.04980 | AlphaQ: Calibration-Free Bit Allocation for Mixture-of-Experts Quantization (Yang, Ma, …, Mahoney, Rusch, Liu) | 3 Jun 2026 |
| 2608.30564 | Q-Strata: Hierarchical Bit Allocation for Mixed-Precision Quantization of MoE LLMs (Lee, Chu, Song) | 31 Aug 2026 |
| 2604.06515 | Efficient Quantization of Mixture-of-Experts with Theoretical Generalization Guarantees (Chowdhury, El Maghraoui, Tsai, Wang, Burr, Liu, Wang) | 7 Apr 2026 (numbers not checked; not used by ANALYSIS) |
| 2507.23279, 2511.15015, 2509.02512, 2509.15455, 2508.03332 | Super Experts, DynaExq, MoPEQ, CoopQ, LieQ | exist with the stated titles (existence only) |

## 2. Claim by claim
- **Super weight (2411.07191).** Table 1: Original C4 7.08, Wiki-2 5.67; Prune SW 763.65, 1211.11; Prune Non-SW (the next
  7,000 largest) 7.57, 6.08. CONFIRMED. "1–6 per model": Table 2 lists 1 (Llama-7B, Llama2-7B, Mistral) to 6 (Phi-3-mini).
  CONFIRMED. All in mlp.down_proj (CONFIRMED), but Table 2 lists OLMo-7B-0724 layers 1, 2, 7 **and 24** and Llama-30B 3, 3,
  10: "early" is the abstract's wording, contradicted by its own Table 2. MISREAD (minor) in ANALYSIS §1.
- **AWQ (2306.00978) Table 1.** OPT-6.7B row 10.86 | 23.54 | 11.58 | 11.39 | 11.36 | 23.41 | 22.37 | 22.45 | 23.54 | 24.23 |
  24.22 (w3-g128; FP16% by activation 0.1/1/3, by weight, random). CONFIRMED, including weight magnitude ≈ random (for
  OPT-13B weight magnitude is worse than random: 46.07/48.96/54.49 vs 44.87/42.00/39.71). Table 2 / §3.1: s = 2 gives 11.92,
  RTN 23.54; "such a mixed-precision data type will make the system implementation difficult" verbatim. CONFIRMED.
- **SpQR (2306.03078).** §4.1 "In some cases, 1% of the weights account for over 75% of the total quantization error."
  App. D eq. (4) b̄ ≃ b_w + (b_s+b_z)/β₁ + 64/(β₁β₂) + 32 r_o, "each outlier requires memory storage of ∼32 bits". App. E
  "optimal fraction of outliers is 0.2-0.5% depending on the model and groupsize". Fig. 5 text "unstructured outliers reduce
  perplexity significantly faster than their row counterpart … even after accounting for the different memory footprint".
  All CONFIRMED. Table 9 (LLaMA-65B): GPTQ-4b 3.83 (4 b); "3-bit statistics" 3.74 at 3.63 b; "16-bit statistics" 3.84 at
  3.67 b: numbers CONFIRMED, but both configurations use **no outliers**; literature_dense's gloss "much of the gain comes
  from small groups, not outliers" is not what Table 9 tests (the paper: "both small quantized groups and unstructured
  outliers independently improve perplexity"). MISREAD (literature_dense only). Table 3: SpQR 3.90 b → 3.68 vs GPTQ-4b 3.83.
  CONFIRMED.
- **LWQ (2406.17415).** App. A.1: "three level quantization almost always performs worse than two level quantization …
  LLaMa2-7b with fixed overall model bit size of 4-bits … two least important layers to 2-bits each and one most important
  layer to 8-bits … three level quantization always performs worse than one level quantization when the target bit-level is
  the same". CONFIRMED verbatim; setting (x layers 8-bit, 2x layers 2-bit, rest 4-bit, 32 layers) from the Fig. 7 caption;
  bar values in the figure only. The Fig. 7 quantizer is **not stated** (main experiments HF Quanto; Table 2 GPTQ):
  UNVERIFIABLE detail. LWQ never compares its two-level mixes with uniform integer bits at equal size, so the three-level
  result is its only equal-size mixed-vs-uniform comparison.
- **CMPQ (2410.13056) Table 1.** OPT-2.7 Wiki/C4, OPT-6.7 Wiki/C4: 3-bit 13.45 14.08 11.48 12.28; IntProg 14.75 14.88 12.69
  13.13; 10%2b,10%4b 13.53 14.27 11.61 12.42; 1%2b,1%4b 13.38 14.05 11.45 12.26. §3.1 quotes verbatim. CONFIRMED (CMPQ's
  non-uniform quantizer, not GPTQ). ANALYSIS's "loses as soon as more than about 1% move" extrapolates from k = 1 (gain) and
  k = 10 (loss): crossover not in the paper. MISREAD (wording). Table 3 ablation, LLaMA2-7B Wiki: RTN > 100 | +O_act 8.53 |
  +Non-uniform 6.45 | +Mixed-Precision 6.21 | +O_q 6.14: 6.45 → 6.21 CONFIRMED; literature_dense's "mixed precision is the
  smallest part of the gain" is **WRONG** (the +O_q step, 0.07, is smaller than mixed precision's 0.24). CMPQ's final 3-bit
  numbers equal the 1%2b,1%4b row.
- **SqueezeLLM (2306.07629) Table 2** (LLaMA-7B, C4 | Wiki): SqueezeLLM 0.45% 3.24 b 7.56/6.13; GPTQ g128 3.24 b 7.89/6.27;
  AWQ g128 7.90/6.44; at 4.27 b 7.18/5.77 vs GPTQ g128 4.24 b 7.21/5.78, AWQ 7.22/5.82; 13B 4.26 b 6.68 vs 6.70. CONFIRMED
  (≤ 0.03 at ~4.25 b holds; the −0.14 at 3.24 b is the WikiText-2 column, 6.13 vs 6.27; the 0.33 gap is C4). Ablation:
  sensitivity-agnostic k-means 18.08 vs sensitivity-based 7.75 (C4). CONFIRMED. Latency Table 3, dense 3.02 b vs 0.45%
  sparse: 7B 1.5 → 1.7 s, 13B 2.4 → 2.5, 30B 4.0 → 4.4, 65B 7.6 → 8.8: 4–16% (text "around 10%"). Range is 4–16%, not 10–16%.
- **Llama-2-70B ≈ 2-bit table.** FP16 3.32 (ctx 2048: QuIP# Table 2, BiLLM Table 3, QuaRot Table 7; SliM-LLM prints 3.31).
  GPTQ-2b g128: SliM-LLM Table 1 8.78, BiLLM Table 3 9.12. BiLLM 1.08 b 8.41. SliM-LLM 2-bit 6.28 (g128). QuaRot Table 7
  QuaRot-GPTQ A16W2 5.60: **asymmetric per-column** (no groups), no fine-tuning; plain GPTQ A16W2 per-column there 25.30.
  QuIP# 2-bit: Table 2 (ctx 2048) 4.16, Table 4 (ctx 4096) 3.91, both the full method **with fine-tuning**; no FT 4.16 at
  ctx 4096; no FT & no E8 4.87 at ctx 2048. AQLM Table 1 (ctx 4096, FP16 3.12): 2.07 b → 3.94 with block-wise fine-tuning
  (Phase 3), 3.83 with end-to-end FT. All numbers CONFIRMED. ANALYSIS §2.5 "QuIP#, AQLM beat every salience-based method by
  about 2 perplexity … with all overhead counted" is **MISREAD in magnitude and like-for-like**: the ≈ 2-PPL gap (6.28 →
  4.16) is PTQ vs fine-tuned codebook methods; PTQ-only rotation gives 0.68 (QuaRot-GPTQ 5.60 vs SliM-LLM 6.28); QuIP#
  without FT/E8 1.4. Direction unchanged.
- **MixLLM (2412.14590).** Table 7 q 3.93 | k 12.36 | v 71.22 | o 18.70 | gate 0.73 | up 1.46 | down 53.82 (Llama 3.1 8B, 10%
  global 8-bit out-features). Table 1 Llama 3.1 70B W4A8 3.30 → W4.4A8 (p10) 3.02 (float16 2.81). Table 5 Llama 3.1 8B
  W3.9A8 6.50 vs W4A8 6.54. CONFIRMED.
- **Q-Strata (2608.30564).** Table 1 (Mixtral BF16 3.88 | Qwen1.5-MoE 6.79 | DeepSeek-V2-Lite 5.92) at 2.25 b: GPTQ
  5.73/10.41/8.59, MxMoE 5.69/8.07/6.78, Q-Strata 5.62/7.98/6.74; Mixtral 2.00 b GPTQ† 11.37, MxMoE 8.03, Q-Strata 6.90;
  1.75 b MxMoE 25.20, Q-Strata 12.14. CONFIRMED. Caption: these rows are after a random Hadamard **rotation** (so MxMoE 8.07
  here ≠ MxMoE's own 8.79), and the 2.0-bit "uniform" row is per-channel 2-bit. App. B quote verbatim. Table 8 (App. D.1):
  calibration JSD ρ 0.98 (no rotation) / 0.99 (rotation); GEMQ additive proxy 0.42 / 0.28; over **32 random same-budget
  per-expert allocations on DeepSeek-V2-Lite at 2.0 bits**. Table 11: three seeds within 0.08 PPL; 23–89 GPU-hours.
  CONFIRMED. ANALYSIS §2.8 "interactions matter" is Q-Strata's framing; Table 8 does not separate non-additivity from proxy
  quality: number right, interpretation a hypothesis.
- **GEMQ (2605.23078).** Table 1 (#Bits = average per expert; DeepSeekV2-Lite | Qwen1.5-MoE | Qwen3-30B-A3B | Mixtral): FP
  7.22/8.71/3.84; 2.5 b Uniform 10.36/10.29/6.10; PMQ 9.01/10.94/5.10; GEMQ 8.02/9.39/5.03. CONFIRMED. But §4: the "Uniform"
  baseline at 2.5/1.5 bits puts the first half of the layers at 3/2 bits and the second half at 2/1: a two-level layer
  split, not uniform (AlphaQ uses the same convention, citing Huang et al.). MISREAD (label) in literature_moe. ANALYSIS uses
  it only for "PMQ worse than uniform on Qwen3-30B-A3B", which holds against that split. Note: the columns of the GEMQ row as
  read here give FP 7.22 for DeepSeek-V2-Lite and 8.71 for Qwen1.5-MoE, while literature_moe assigned 7.22 to Qwen1.5-MoE
  and 8.71 to Qwen3-30B-A3B (to be re-read before use). Table 19 (bpe 2.5, B = {1,2,3}): attention 8 → 4.81, 17.00 GB;
  4 → 4.97, 16.37 GB; 2 → 31.14, 16.06 GB. CONFIRMED. "> 40% of tokens re-routed" is stated for **1.5-bit**; router FT "less
  than one minute on three NVIDIA H100 GPUs" CONFIRMED.
- **AlphaQ (2606.04980).** Table 3 (OLMoE-1B-7B, 3-bit budget): BF16 7.95 / 70.45; Uniform 3-bit 11.78 / 64.73; Alpha+Noise
  9.19 / 67.11. CONFIRMED (integer budget: truly uniform). Table 1: Qwen3-30B-A3B 2.5 b Uniform 10.29, PMQ 10.94, AlphaQ
  9.27 (original 8.71); Qwen1.5-MoE 3.5 b 7.38 vs 7.22. CONFIRMED. Table 5 layer-wise (per up/gate/down projection) beats
  expert-wise: Mixtral 6.28 → 6.11 (2-bit), 4.72 → 4.37 (3-bit); DeepSeek 7.47 → 7.30, 6.81 → 6.69. CONFIRMED.
- **MxMoE (2505.05799) Table 1.** Qwen1.5-MoE 6.79 / 11.19 / 8.79 / 7.15 / 7.02; DeepSeek-V2-Lite 5.92 / 8.49 / 7.01 / 6.18
  / 6.08. CONFIRMED. Qwen2-MoE 3.25: GPTQ 6.11 vs MxMoE 6.18. CONFIRMED. §5 attention full precision. CONFIRMED. Table 3
  (linear vs expert granularity) is at **W5A5**: DeepSeek 6.11 vs 6.32, Qwen1.5-MoE 6.95 vs 6.98: scope omitted in the docs.
- **NAEE (2402.14800) Table 2.** Mixtral r = 6: Random 63.04, Frequency 60.77, Ours 64.22; "The method based on activation
  frequency gets the worst performance." CONFIRMED (Instruct 67.03 / 65.48 / 67.45, same order).
- **QuantMoE-Bench (2406.08155).** Table 1 DeepSeek-MoE-16B-base: GPTQ 3 b 64.30; 2 b 49.43; +Attn+Shared 2.12 b 61.55;
  +Attn+Shared+Freq+FirstL 3.06 b 65.35. Table 3 Mixtral First 4 / Last 4 at 2.30 b 51.12 / 45.54; First 8 / Last 8 at
  2.54 b 58.16 / 47.36. Table 2 Mixtral Random 4 (3.03 b) 63.70 ± 0.49 vs Frequent 4 63.82; Random 15 and 20 rows (DeepSeek)
  identical. CONFIRMED. Selective reading: the same table has Frequent 2 54.20 vs Random 2 49.10 ± 7.73, and the paper's own
  answer to Q1 is "Fairly good". "Attention ≈ 3%" is derivable (+Attn costs 0.06 b from 2 to 4 bits), not stated. COPA n =
  100 not stated in the paper.
- **MoQE (2310.02410).** §2.1.1 and §3.2 quotes verbatim, sections right. CONFIRMED.
- **llama.cpp tools/perplexity/README.md.** LLaMA 3 8b (CUDA, RTX 4090): q8_0 KLD 0.001355, q6_K 0.005452, q4_K_M (WT 10m
  imatrix) 0.028152, PPL 6.382937 ± 0.039055 vs f16 6.233160 ± 0.037828; iq3_XXS 0.183625; "11 GiB for LLaMA 2 or 37 GiB for
  LLaMA 3". BF16 vs FP16 (CPU): mean KLD 0.00002515, same top p 99.739%. Numbers CONFIRMED. But the scoreboard KLDs are
  relative to **FP16 stored as uint16**, so even the f16 row has KLD 0.000551: ANALYSIS §2.6 "Q8_0, whose KL to BF16 is
  0.00136" is MISREAD (baseline FP16; ~0.00055 of it is the logit-storage floor).
- **Gholami survey (2103.13630).** §III-C, §III-F, §IV-B quotes verbatim, sections right. CONFIRMED.
- Other ANALYSIS numbers: "per-weight or per-column islands cost 10–27% speed": 27% is SliM-LLM's **group-wise**
  mixed-precision kernel (61.2 vs 83.9 tok/s), not a sparse island: MISREAD (attribution); the island cost measured is
  SqueezeLLM's 4–16%. "Attention about 5–8% of the weights in the MoEs read" and the safetensors-derived model table:
  UNVERIFIABLE here (literature_moe's scripts were not kept).

## 3. Which ANALYSIS.md conclusions change
No conclusion reverses. To correct:
1. §2.4: "1%+1% gains 0.07 PPL, 10%+10% loses 0.08 (OPT-2.7B); crossover not measured"; LWQ's Fig. 7 quantizer unstated,
   bar values not read.
2. §2.5: the ≈ 2-PPL gap at 2 bits is to fine-tuned codebook methods; against PTQ-only rotation (QuaRot-GPTQ per-column W2
   5.60) it is 0.68 to SliM-LLM, QuIP# without FT/E8 1.4; state the like-for-like caveat and that SliM-LLM's g128 scales are
   not counted.
3. §2.6: "KLD to FP16 (uint16-stored logits, floor 0.00055) is 0.00136; BF16 vs FP16 is 0.000025 in a separate CPU run".
4. §2.8: the ρ contrast is one experiment (32 random per-expert allocations, DeepSeek-V2-Lite, 2.0 b) and does not isolate
   non-additivity: "interactions matter" is a hypothesis (Q-Strata's argument); additivity still to be measured.
5. §1 / §2.2: "in mlp.down_proj, mostly early (OLMo-7B also at layer 24)"; the 27% is group-wise mixed precision.
6. §1 MoE: "per linear beats per expert" rests on MxMoE Table 3 at W5A5 (margins 0.21 and 0.03 PPL) and AlphaQ Table 5
   (0.12–0.35 PPL); "frequency sometimes harmful" rests on NAEE (pruning) and on PMQ, a composite score, trailing a 3/2
   layer split; QuantMoE-Bench calls frequency "fairly good". State these scopes.
7. §4 Stage 4: the AlphaQ OLMoE baseline (7.95 / 11.78 / 9.19) is confirmed and usable; GEMQ/AlphaQ "uniform x.5-bit"
   rows are first-half/second-half layer splits.
