# Preliminary analysis of the plan (2026-10-19)

**Status (2026-10-19, later):** reviewed by four independent agents (`review_2026-10-19/`); corrections in §6 below; the
method of §4 is superseded by `PLAN_ROUND1.md`, which keeps its stages but fixes the go rules, the budgets and the arms.

The author's plan, in short: different parts of each layer have different sensitivity to quantization; keep the most
sensitive in BF16 or lossless idx8, sort the rest into about three levels, quantize parts at 4 or 2 bits "without
significant loss", so that the model is much more accurate than a uniform quantization of the same size; find the
sensitivities neuron by neuron, first on a small dense model, then on a small MoE; find a cheap way to see the losses
before scaling the tests (e.g. "a single path of n layers").

This file is the synthesis. The evidence is in `literature_dense.md`, `literature_moe.md` and `methodology_review.md`,
written by Claude Code agents from the primary texts, with their reading limits stated at the top of each. Every number
below is from those files and must be checked against the paper before it is used anywhere else (NORMS 2.5). Several
cited papers are from 2026 (GEMQ 2605.23078, AlphaQ 2606.04980, Q-Strata 2608.30564): their existence and numbers were
read by an agent and not yet checked by a second reader.

## 1. What the literature supports, and at which granularity

- **Unequal sensitivity is established**, at three scales: single scalars ("super weights", 1–6 per model, in an early
  down_proj; one removed raises Llama-7B WikiText-2 perplexity 5.67 → 1211, arXiv 2411.07191); about 0.05–1% of weights
  or input channels (AWQ: 1% of input channels kept in FP16 takes OPT-6.7B INT3 RTN from 23.54 to 11.39; SpQR: in some
  cases 1% of weights carry over 75% of the error); matrix types and depth (v_proj and down_proj more sensitive, first and
  last layers more critical).
- **The structure is along input channels and single weights, not "neurons" (output rows).** It comes from activation
  outliers in fixed hidden dimensions (LLM.int8(), SmoothQuant, AWQ, OWQ). Weight magnitude alone selects no better than
  random (AWQ Table 1). Row outliers exist but give less than unstructured selection (SpQR Fig. 5).
- **The useful high-precision fraction is small and saturates** (AWQ 1% ≈ 3%; SpQR optimum 0.2–0.5%; QUIK beyond 256
  columns).
- **MoE:** attention, shared experts, the router and the first layers are the cheap high-value tier (about 5–8% of the
  weights in the MoEs read); allocation per linear (gate/up/down of each expert) beats per expert; expert usage frequency
  is a weak and sometimes harmful signal; loss-, reconstruction- or divergence-based signals work better.

## 2. Where the plan's reasoning fails or is imprecise

1. **"Asymmetric" is the wrong word.** Asymmetric quantization means a zero-point offset; non-uniform quantization means
   unequally spaced levels inside one quantizer. Different bit widths for different parts is **mixed-precision
   quantization** (Gholami et al. survey, arXiv 2103.13630, §IV-B). The repository is named for that.
2. **"Neuron" must be replaced by an exact unit**, chosen per experiment: weight, input column, output row, MLP hidden unit
   (row of gate and up plus column of down), head, matrix, expert. The choice decides both what is found and whether it can
   run: MLP hidden units, heads and experts can be permuted into tiers that are separate dense tensors (no new kernel);
   per-weight or per-column islands need a sparse format and cost 10–27% speed in the measured cases.
3. **"Three levels" is a design choice, not a property to discover.** The literature shows heavy-tailed sensitivity, not
   clusters. Test it (histogram of the measured sensitivities), do not assume it.
4. **Coarse three-level mixes have lost to uniform at equal size.** LWQ (layer-wise, 8/2 bits around a 4-bit average):
   "three level quantization always performs worse than one level quantization when the target bit-level is the same".
   CMPQ: mixing 2 and 4 bits for a 3-bit average loses as soon as more than about 1% of channels move. The mechanism is that
   2-bit error grows faster than 4-bit error shrinks. "Parts at 2 bits without significant loss" is the claim most at risk.
5. **"Much less imprecise" depends almost entirely on the baseline.** Gains are large against round-to-nearest or GPTQ
   without groups at ≤ 3 bits, small against strong uniform methods (SqueezeLLM vs GPTQ-g128: ≤ 0.03 perplexity at about
   4.25 bits), and negative at 2 bits against uniform rotation/codebook formats (QuIP#, AQLM beat every salience-based
   method read by about 2 perplexity on Llama-2-70B, with all overhead counted). llama.cpp's k-quant mixes with an
   importance matrix are already mixed precision across tensors. The claim must be tested at **equal total bits including
   scales and the precision map**, against those baselines.
6. **The lossless top tier (idx8) changes size, not accuracy.** It costs about 11.2 bits/weight against 8.5 for Q8_0, whose
   KL to BF16 is 0.00136 on LLaMA-3-8B (llama.cpp's measurement). It is worth it only where 8 bits measurably hurt (super
   weights, maybe lm_head): a comparison to make, not an assumption. For a 1% island the difference is about 0.05 bits per
   weight: small by construction. The index of a sparse island (about 16 bits per entry) costs more than the values' coding.
7. **Neuron-by-neuron end-to-end probing is not feasible and below the measurement's resolution.** Qwen3-0.6B has 344,064
   output rows; one probe on 8k tokens takes 1–2 minutes on the laptop (estimate), so the full sweep is 1–2 years, and one
   row's effect (KL of order 10⁻⁷–10⁻⁶ nat, estimate) is likely below compute-path noise. Sensitivities must come from
   analytic proxies computed in one or a few passes, validated end to end only on aggregates (deciles, matrices).
8. **There is no isolated "path of n layers".** Every layer reads and writes the residual stream and attention mixes tokens,
   so a change anywhere spreads. What can be cheap is the measurement: per-matrix reconstruction error weighted by the
   calibration activations, block output error with teacher-forced inputs, and end-to-end KL on a few thousand tokens.
   Q-Strata reports that the model-level divergence on calibration data predicts test perplexity at ρ = 0.98–0.99, while an
   additive proxy reached only 0.28–0.42: interactions matter and must be measured.
9. **Small dense models do not stand in for MoE numbers** (they are more fragile; routing and expert structure do not
   exist). They are the place to build and validate the tools.

## 3. What would be new

Sensitivity tiers are not new. The gaps the reading found, in order of fit for this project:
1. **A controlled comparison of granularities** (weight, input channel, output row, hidden unit, matrix, expert) under one
   quantizer and one byte-exact accounting rule. Published comparisons mix quantizers, contexts and bit-counting rules.
   This suits the project's way of working and needs no large GPU.
2. **A clean re-measurement** of published mixed-precision claims against GPTQ-g128 / llama.cpp imatrix mixes / a rotation
   method at exactly equal file size. Several layer-wise papers have weak or non-standard baselines.
3. **Weight-only rotation plus a small high-precision island** at 2–3 bits with honest accounting (done so far only for
   W4A4, ResQ).
4. **Lossless coding inside quantized formats** where the project's tools apply: the island's values and, more, its index;
   the scales and zero points (0.125–0.156 bits/weight, low entropy). Entropy coding of the integer codes themselves gains
   little (the project's GGUF measurements: Q4_K_M 96.57% of the file, Q8_0 94.90%).

## 4. Proposed method (changes to the plan)
- **Measure, don't search, first.** Stage 0 builds the harness: KL(BF16 ‖ quantized) per token as the primary metric,
  top-1 agreement and ΔPPL as secondary, paired bootstrap over sequences, a measured noise floor (fp32 vs bf16 arithmetic,
  thread count), disjoint calibration and evaluation text in two domains, byte-exact bits per weight (total and
  non-embedding), and mutant tests for each tool. Baselines: RTN g128, GPTQ g128, HQQ, llama.cpp k-quants with imatrix.
- **Stage 1: matrix level, end to end** (196 matrices of Qwen3-0.6B-Base × 2/3/4 bits ≈ 600 probes: ~15 h on the laptop or
  ~20 min on a 0.4 USD/h GPU, estimate). Validates the cheap proxies (activation-weighted error, Fisher, magnitude as a
  control) by rank correlation, and measures additivity on random pairs and sets.
- **Stage 2: fine granularity through proxies**, validated by deciles (quantize only decile k of the ranking; a shuffled
  ranking must give a flat curve) and by stability across calibration sets.
- **Stage 3: the actual claim**: allocations at 3.0, 3.5, 4.0 total bits per weight, same quantizer; sensitivity-based vs
  random (must be worse) vs inverted (must be worst) vs llama.cpp imatrix mix vs uniform; and idx8 top tier vs Q8 top tier.
  Go to MoE only if the sensitivity allocation beats the llama.cpp mix by more than the confidence interval on both
  evaluation domains; otherwise write the negative result (NORMS 4.7).
- **Stage 4: MoE**: granite-3.1-1b-a400m-base (2.67 GB, laptop CPU) to port the tools, then OLMoE-1B-7B-0125 (13.84 GB,
  a rented 24 GB GPU for calibration and reference logits; published baseline AlphaQ: BF16 7.95, uniform 3-bit 11.78,
  mixed 9.19), then Qwen1.5-MoE-A2.7B for shared experts and direct comparison with MxMoE, Q-Strata, GEMQ, AlphaQ.
  Units: per linear inside experts; attention, router, embedding/head and first block held high; per-expert token counts
  logged with a minimum.
- **Storage vs runtime stated per result.** GGUF cannot express per-expert bits (experts are one 3D tensor per layer);
  permuted tiers can.
- An H200 is not needed for any stage up to OLMoE (estimate: below about 15 GB of weights a 24 GB GPU suffices).

## 5. Decisions for the author
1. The unit per stage. 2. The primary metric and the two evaluation domains (Catalan? code?). 3. The bits-per-weight
definition (total and non-embedding; metadata). 4. The quantizer held fixed across allocations (RTN for transparency, GPTQ
for strength). 5. The bit-width set ({2,3,4,8}, with or without BF16/idx8). 6. Storage-only or runtime target. 7. Whether
the claim is "beats llama.cpp imatrix mixes at equal size" (it should be). 8. The loss threshold that counts as
"significant", fixed before the runs (e.g. KL below Q8_0's, or top-1 agreement ≥ 99%). 9. Laptop (free, not always on)
or a 0.4 USD/h 24 GB GPU for Stage 1. 10. What follows a negative Stage 3: a write-up, rotation methods, or
entropy-constrained quantization.

## 6. Corrections (2026-10-19, after the reviews in `review_2026-10-19/`)

None reverses a conclusion. Each line: what this file said, and what holds.
- §1: super weights "in an early down_proj" → in mlp.down_proj, mostly early (OLMo-7B-0724 also at layer 24, the paper's
  Table 2). "One removed raises perplexity 5.67 → 1211" stands (214×; methodology_review's "about 1000×" is wrong).
- §1: "the useful high-precision fraction is small and saturates" → an FP16 island saturates below about 1% on a 3–4-bit
  base; for 8- and 4-bit tiers no saturation point was read (MixLLM finds 10% at 8 bits useful).
- §1 (MoE): "per linear beats per expert" rests on MxMoE Table 3, which is at W5A5 (margins 0.21 and 0.03 PPL), and AlphaQ
  Table 5 (0.12–0.35 PPL). "Frequency sometimes harmful" rests on NAEE (pruning) and on PMQ, a composite score, trailing a
  3/2-bit layer split that GEMQ calls "uniform"; QuantMoE-Bench itself calls frequency "fairly good".
- §2.2: "per-weight or per-column islands cost 10–27% speed" → column islands (OWQ) +1.5–3.5%; unstructured sparse
  (SqueezeLLM) 4–16%; the 27% is SliM-LLM's group-wise mixed-precision kernel, not an island. Input columns are also
  permutable into dense tiers: they are a unit to test, not only an axis for scaling.
- §2.4: "CMPQ loses as soon as more than about 1% of channels move" → 1%+1% gains 0.07 PPL and 10%+10% loses 0.08 (OPT-2.7B);
  the crossover was not measured. CMPQ is per input channel, not coarse; only LWQ is a coarse (layer) mix, and its Fig. 7
  quantizer is not stated.
- §2.5: "QuIP#, AQLM beat every salience-based method by about 2 perplexity, all overhead counted" → the ≈ 2-PPL gap is to
  fine-tuned codebook methods; against PTQ-only rotation (QuaRot-GPTQ per-column W2, 5.60) the gap to SliM-LLM (6.28) is
  0.68, QuIP# without fine-tuning or E8 1.4; SliM-LLM's g128 scales are not counted; contexts differ (2048 vs 4096).
- §2.6: "Q8_0, whose KL to BF16 is 0.00136" → KLD to FP16 logits stored as uint16 (a storage floor of 0.00055 is part of it);
  BF16 vs FP16 is 0.000025 in a separate CPU run. "For a 1% island the difference is about 0.05 bpw" is idx8 vs BF16; idx8 vs
  Q8_0 is 0.027. The right top-tier comparison includes the project's m4 (7.83 bpw, +0.07% PPL on Qwen3-14B, measured,
  idx8-kernels `results/RESULTS_qwen3-14b.md`).
- §2.7: "one row's effect is below compute-path noise" assumed uniform sensitivity; only the typical row is unmeasurable.
  The cost argument alone (0.65–1.3 years on the laptop) suffices.
- §2.8: the Q-Strata contrast (ρ 0.98–0.99 vs 0.28–0.42) is one experiment (32 random per-expert allocations,
  DeepSeek-V2-Lite, 2.0 bits) and does not isolate non-additivity from proxy quality: "interactions matter" is a hypothesis.
- §4: budgets in total bpw are infeasible with the 26% tied embedding (at 3.0 total bpw an 8-bit embedding leaves 1.06 bpw
  for the rest): budgets are in non-embedding bpw with the embedding fixed in every arm (`PLAN_ROUND1.md`). The Stage 1
  cost assumed 8k tokens per probe while the evaluation sets are 65k tokens (8×). The OLMoE Fisher proxy needs about 83 GB in
  fp32, not a 24 GB GPU, unless computed layer by layer.
- §5: the example thresholds for "significant loss" (KL below Q8_0's, top-1 ≥ 99%) are unreachable at 3–4 bpw; the round-1
  claim is relative (vs uniform and vs llama.cpp's mix at equal size).
- literature_dense: "mixed precision is the smallest part of the CMPQ gain" is wrong (the +O_q step, 0.07, is smaller than
  mixed precision's 0.24); "SpQR's gain comes from small groups, not outliers" misreads Table 9 (both configurations have no
  outliers); SqueezeLLM vs GPTQ-g128 at 3.24 b is −0.14 on WikiText-2 (6.13 vs 6.27) and −0.33 on C4 (7.56 vs 7.89).
  literature_moe: GEMQ/AlphaQ "uniform 2.5-bit" rows are first-half/second-half layer splits; the GEMQ Table 1 column
  assignment must be re-read before use (`review_2026-10-19/evidence_check.md`).
