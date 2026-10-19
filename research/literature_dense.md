# Literature: sensitivity-aware mixed-precision quantization of dense transformer LLMs (2026-10-19)

**Provenance.** Written by Claude Code agents (one coordinating, three readers), 2026-10-19, from arXiv HTML/PDF fetched
through WebFetch. WebFetch passes pages through a smaller extraction model, so quotes and table cells are close to
verbatim but **not guaranteed exact: check every number against the PDF before it goes into any other doc** (NORMS 2.5).
Values shown only in figures were not read; the appendix tails of SpQR and SqueezeLLM were not read; v1 dates are inferred
from the arXiv id unless stated. **Not read in primary text:** OBS (1993); Atom; SpinQuant; PTQ1.61; Any-Precision LLM;
HIGGS; llama.cpp k-quant/imatrix mixes (no paper). HQQ was read on the Dropbox repost of its blog (the mobiusml URL
returns 404). LLM-MQ is not on arXiv; read from its NeurIPS 2023 ENLSP workshop PDF. Correction to the brief:
arXiv 2310.00287 is not PB-LLM; PB-LLM is 2310.00034.

## A. Second-order sensitivity and bit allocation

| Paper (arXiv, date) | Granularity | Metric | Allocation | Effect vs uniform at equal size |
|---|---|---|---|---|
| HAWQ 1905.03696 (2019-04) | block/layer (CNNs, QAT) | top Hessian eigenvalue / #params | ordering only; bits by hand ("only determine the relative ordering", Limitations) | no equal-size uniform baseline; reversed order 66.72% vs 74.26% (Inception-V3) |
| HAWQ-V2 1911.03852 (2019-11) | layer | average Hessian trace (Hutchinson) | Pareto frontier of Σ Tr(H)·‖Q(W)−W‖² | RetinaNet: uniform 4-bit 31.5 mAP at 18.13 MB vs mixed 34.1 at 17.90 MB |
| HAWQ-V3 2011.10680 (2020-11) | layer, INT4/INT8 | as V2, layers assumed independent | ILP under size/BOPS/latency | ResNet18: mixed 70.50% at 7.9 MB, between INT4 68.45% (5.6 MB) and INT8 71.56% (11.2 MB) |
| OBQ/OBC 2208.11580 (2022-08) | per weight (order); per layer (allocation) | (quant(w)−w)²/[H⁻¹]_pp | greedy order + error compensation; per-layer DP (§6) | CNN/BERT, BOP-constrained; no equal-BOP uniform table |
| GPTQ 2210.17323 (2022-10) | none (uniform bits) | same saliency, dropped | fixed column order | n/a |
| APTQ 2402.14866 (2024-02) | per linear, 2/4 bits | trace of attention-aware Hessian | greedy top-R at 4 bits | no uniform 3-bit baseline; non-standard evaluation (FP16 C4 5.22; GPTQ-4bit Wiki2 8.14 vs the usual 7.08 / 6.13) |
| LLM-MQ (ENLSP 2023) | layer at 2/3/4 + 0.5% FP16 outliers | first-order Taylor \|gᵀΔW\| (Hessian "not PSD for ≈15% layers", §2.2) | integer program | LLaMA2-13B Wiki 8.54 at 3.0 b vs AWQ-3b 8.81; 2-bit gain comes from the outliers; no uniform+outlier baseline |
| CMPQ 2410.13056 (2024-10, TMLR) | per input channel, {2,3,4} + 0.5% FP16 | L2 norm of input activation | quantile thresholds | negative results below |
| LWQ 2406.17415 (2024-06) | per block | LIM (−cos in/out) or z-score | most important layers high | negative results below |
| MixLLM 2412.14590 (2024-12) | per output channel, global ranking | 1st + 2nd-order Taylor loss | top 10% channels at 8 bits | matrix-level evidence below |
| LieQ 2508.03332, CoopQ 2509.15455 (2025) | per layer, 2/4 bits | effective-rank shift; Shapley values | — | weak baselines: LieQ's GPTQ-3b at chance; CoopQ has no uniform baseline |

**Per-weight saliency in OBQ/GPTQ sets order and compensation, never bits.** OBC §5: "the weight selection metric
influences only the quantization order, but not the quantization value." GPTQ §4: the greedy order's "improvement over
quantizing the weights in arbitrary order is generally small, in particular on large, heavily-parametrized layers." It
becomes a bit-allocation criterion only in SpQR (per weight) and OWQ (per column).

**Negative results for layer-level and multi-level allocation (measured by those papers):**
- LLM-MQ-style layer ILP worse than uniform: CMPQ Table 1, 3.0-bit, WikiText-2: OPT-2.7B 14.75 vs uniform 13.45; OPT-6.7B
  12.69 vs 11.48. CMPQ §3.1: layer scores "struggle to effectively distinguish the sensitivity of different layers, as the
  gradients in a converged LLM are nearly zero".
- Mixing 2 and 4 bits to average 3 loses beyond about 1% of channels: CMPQ OPT-2.7B, 10%/10% at 2b/4b 13.53 vs uniform
  13.45; 1%/1% 13.38. "the additional information loss introduced by 2-bit quantization outweighs the compensatory gains
  from 4-bit."
- Three levels worse than one at equal average: LWQ App. A.1, Fig. 7, LLaMA2-7B at a 4-bit average with x layers at 8 b
  and 2x at 2 b: "three level quantization always performs worse than one level quantization when the target bit-level is
  the same." Bar values in the figure only (not read). Layer-granular with RTN/GPTQ: not proof for finer granularity.
- CMPQ ablation (Table 3): mixed precision is the smallest part of the gain (LLaMA2-7B 6.45 → 6.21 at 3 bits); the FP16
  outliers and the non-uniform codebook give more.

**Matrix-level evidence:**
- MixLLM Table 7, Llama-3.1-8B, share of each matrix type's output channels chosen for 8 bits: v_proj 71.2%, down_proj
  53.8%, o_proj 18.7%, k_proj 12.4%, q_proj 3.9%, up_proj 1.5%, gate_proj 0.7% (k/v are small under GQA).
- MixLLM: 10% of output channels at 8 bits improves Llama-3.1-70B Wiki2 3.30 → 3.02 for +0.4 bits; a 3/4/6-bit mix at 3.9 b
  gives 6.50 vs uniform W4A8 6.54 on Llama-3.1-8B.
- OWQ App. Table 13, OPT-6.7B: weak columns protected in Wk+Wq 11.26 PPL vs 111.57 for Wq+Wv (interacts with truncation tuning).
- SpQR §3.2, LLaMA-65B: head-wise stripes in Q/K (horizontal) and O (vertical), absent in V and MLP; "more sensitive
  outliers are present for deeper layers."

**Layer depth (pruning, not quantization):** ShortGPT 2403.03853 (Block Influence = 1 − cos): first layers and the last
are critical; removing the last FFN of Llama2-7B takes PG19 PPL 7.60 → 12.35. Gromov et al. 2403.17887: MMLU robust to
removing 45–55% of deep layers on Llama-2 (20% on Qwen); "one should never drop the final layer"; GSM8K and HellaSwag on
70B degrade "immediately with any amount of pruning". LieQ: "shallow layers tend to be more important." Super Weight:
critical scalars in an early down_proj.

## B. Outliers and salient structure

| Paper | Granularity | Metric | Fraction kept high | Avg bits incl. overhead | Gain at (near-)equal size |
|---|---|---|---|---|---|
| LLM.int8() 2208.07339 | input feature dims | activation magnitude ≥ 6.0 | ~0.1% of dims; 6 dims at 6.7B | INT8 + FP16, W8A8 | C4 13B: 12.45 vs vector-wise int8 16.48 |
| SmoothQuant 2211.10438 | input channel | max\|X_j\|^α / max\|W_j\|^(1−α) | none (rescaling) | W8A8 | OPT-175B Wiki 11.17 vs FP16 10.99 |
| AWQ 2306.00978 | input channel | mean activation magnitude | 0.1–3% FP16 (motivation only) | 3-bit g128 ≈ 3.24 b | OPT-6.7B INT3 RTN 23.54 → 11.39 with 1% FP16 by activation |
| OWQ 2306.02272 | input columns | λ_j‖ΔW_{:,j}‖², λ = H_jj | ~0.15% of columns | 3.01 b (index counted) | LLaMA-7B 3-bit OPTQ 8.13 → 6.66; 65B 5.41 → 4.25 |
| SpQR 2306.03078 | per weight, groups of 8–32 | \|Δw\|²/[H⁻¹]_jj | <1% used; 0.2–0.5% optimal (App. E) | 3.9–4.7 b; ~32 bits/outlier | LLaMA-65B 3.68 at 3.90 b vs GPTQ-4b 3.83 |
| SqueezeLLM 2306.07629 | per output channel (codebook) + per weight (sparse) | diagonal Fisher | 0.45% in CSR | 3.24 / 4.27 b (sparse counted) | LLaMA-7B C4 at 3.24 b: 7.56 vs GPTQ-g128 7.89 / AWQ 7.90 |

AWQ Table 1 (INT3-g128 RTN, WikiText-2, OPT-6.7B, 0.1 / 1 / 3% of input channels in FP16): by activation 11.58 / 11.39 /
11.36; by weight magnitude 23.41 / 22.37 / 22.45; random 23.54 / 24.23 / 24.22. Weight magnitude ≈ random. AWQ then rejects
mixed precision (§3.1): it "will make the system implementation difficult"; uniform INT3 with scaling (s = 2) reaches
11.92, within 0.53 PPL of the 1%-FP16 result.

SpQR: outlier patterns (§3.2) column, row ("within one output unit"), head stripes, rotary periodicity, unstructured. Fig. 5:
"unstructured outliers reduce perplexity significantly faster than their row counterpart." Bits (App. D):
b̄ ≈ b_w + (b_s + b_z)/β₁ + 64/(β₁β₂) + 32·r_o. §4.1: "In some cases 1% of the weights account for over 75% of the total
quantization error." Table 9 (LLaMA-65B): with 16-bit statistics 3.84 ≈ GPTQ-4b 3.83; with 3-bit statistics 3.74: much of
the gain comes from small groups, not outliers. §6: the sparse multiply is "very difficult to implement" (not fused).

SqueezeLLM: most of the gain is the Fisher-weighted non-uniform grid (unweighted k-means 3-bit 18.08 C4; Fisher-weighted
7.75). The 0.45% FP16 part adds about 0.2 PPL for +0.22 bits. At ~4.25 b vs GPTQ-g128 the difference is ≤ 0.03 PPL. The
sparse part costs about 10–16% latency.

Single scalars and activations: Super Weight 2411.07191: 1–6 scalars per model, "always … mlp.down_proj … early layer"
(scope: their Table 2), found data-free with one prompt; pruning one scalar in Llama-7B takes Wiki2 5.67 → 1211.11, pruning
the next 7,000 largest outliers only 6.08; holding it out lets INT4 RTN tolerate larger blocks (figure only). Massive
Activations 2402.17762: a few activations ~10⁴× the median in fixed dims (LLaMA2-7B dims 1415, 2533) from layers 2–4;
zeroing them gives PPL inf, setting them to their mean 5.47 → 5.47; no weight-quantization experiments.

Partial binarization and salience-driven mixed precision:
- PB-LLM 2310.00034: salient set at 8 bits, 5–50% of weights; magnitude ≈ Hessian criterion. Its "1.7 bits" omits a 1-bit
  bitmap ("we do not delve into saving the cost of storing the index"): ~2.7 b with it. LLaMA-7B PTQ, 10% salient: Wiki2
  85.78; its GPTQ-4b baseline 8.14 is non-standard (same as APTQ's).
- BiLLM 2402.04291: salient columns by w²/[H⁻¹]², residual-binarized; "1.08 bits" omits ~1 flag bit per weight (§3.3),
  ~2.1 b before scales. Llama-2-70B Wiki2 8.41 vs GPTQ-2b-g128 9.12.
- SliM-LLM 2405.14917: groups of 128 at N−1 / N / N+1 bits, average N; salience w²/[H⁻¹]², split by KL search; scale/zero
  not counted in "2 bits". Wiki2 at 2 bits: Llama-2-7B GPTQ 60.45 → 16.01; 70B 8.78 → 6.28 (BiLLM reports GPTQ 9.12 for the
  same model). 3 bits: Llama-2-7B 6.29 → 6.24. On OmniQuant at 2 bits: 70B 6.55 → 6.44. Kernel: 2-bit decode 27% slower
  than GPTQ (61.2 vs 83.9 tok/s, LLaMA-7B); "out-of-the-box deployment tools still cannot well support efficient
  mixed-precision computing."
- CherryQ 2404.02837: impact ½·H_ii·Δ², H_ii by Fisher; 1/256 of each row (~0.39%) FP16, INT16 indices. QAT vs PTQ
  baselines (not like-for-like). Llama-2-7B 3-bit C4 7.39 vs OmniQuant 7.75.

W4A4 with outlier islands: QUIK 2310.09259: 256 outlier input columns FP16, down_proj INT8; 128 → 1024 outliers takes 70B
3.80 → 3.62, diminishing after 256; cost "within 15% of Ideal 4-bit". ResQ 2412.14363: PCA subspace of 1/8 of the hidden
dimension at 8 bits, rest rotated to 4 bits; Llama-3-70B W4A4KV4 4.1 vs SpinQuant 6.2, QuaRot 5.7; 14% slower than pure
INT4. Strongest recent evidence that a high-precision island helps after rotation, but for W4A4, not weight-only 2-bit.

## C. Rotation and codebook methods (the strongest contrary evidence)

All uniform formats: every weight gets the same bits, nothing kept high. QuIP# 2402.04396 (RHT incoherence + E8 lattice;
§2.3: "keeping outliers in FP16 require[s] extra storage and can negatively impact performance"). AQLM 2401.06118
(additive codebooks over groups of 8, all overhead counted). QuaRot 2404.00456 ("without any channels identified for
retention in higher precision"). HQQ (blog): uniform, calibration-free, group-wise zero-point optimization; Llama-2-70B
2-bit g32 Wiki2 4.82 (setup not necessarily comparable).

Llama-2-70B at about 2 bits, Wiki2, each from its own paper (contexts differ, indicative): FP16 3.32 (ctx 2048); GPTQ-2b
g128 8.78–9.12; BiLLM 8.41; SliM-LLM 6.28 (scales not counted); QuaRot-GPTQ W2 5.60; QuIP# 2-bit 4.16 (ctx 2048) / 3.91
(ctx 4096); AQLM 2.07 b 3.94 (ctx 4096). At 2 bits the uniform vector-codebook formats beat every salience-based
mixed-precision method found, by about 2 PPL, with all overhead counted.

## 1. Synthesis
1. **Sensitivity is very uneven**, at three scales: a handful of scalars (super weights, early down_proj); about 0.05–1% of
   weights or input channels (AWQ: 1% of channels in FP16 cuts OPT-6.7B INT3 RTN 23.54 → 11.39; SpQR: 1% of weights can
   carry over 75% of the error); matrix types and depth (v_proj and down_proj more sensitive, MixLLM; first and last layers
   more critical, ShortGPT, Gromov, LieQ; SpQR finds more sensitive outliers deeper in LLaMA-65B).
2. **The structure follows input channels, not output neurons**: driven by static activation-outlier features (LLM.int8(),
   SmoothQuant, AWQ, OWQ, QUIK). Per-weight selection still weights by H = XXᵀ or Fisher. Row outliers exist but lose to
   unstructured selection (SpQR Fig. 5). Weight magnitude ≈ random (AWQ). MixLLM uses output channels, at 8 vs 4 bits.
3. **The useful high-precision fraction is tiny and saturates**: AWQ 1% vs 3%; SqueezeLLM beyond 0.05%; SpQR 0.2–0.5%;
   QUIK beyond 256 columns.
4. **The gain at equal size depends almost entirely on the baseline**: large against RTN or no-group GPTQ at ≤ 3 bits
   (OWQ LLaMA-7B 8.13 → 6.66 for +0.01 b; SliM-LLM at 2 bits); small against strong uniform baselines (SqueezeLLM vs
   GPTQ-g128 −0.14 at 3.24 b, ≤ 0.03 at ~4.25 b; SliM-LLM+ vs OmniQuant −0.1 on 70B at 2 bits); negative against
   rotation/codebook uniform methods at 2 bits; zero or negative for layer-wise ILP and three-level layer mixes (CMPQ, LWQ).
5. **Overhead and hardware cost are real.** ~32 bits per sparse FP16 weight with index (SpQR); 0.45% costs ~0.22 b
   (SqueezeLLM); so each 1% at BF16 costs about 0.3 b/weight and 10% about 3 b/weight (estimated from those formulas).
   Several headline bit counts omit bitmaps or scales (PB-LLM "1.7" ≈ 2.7; BiLLM "1.08" ≈ 2.1; SliM-LLM omits g128 scales).
   Kernels: SqueezeLLM sparse +10–16% latency; OWQ +1.5–3.5%; SliM-LLM 2-bit −27% decode vs GPTQ; LLM.int8() about −27% at
   d = 4096; SpQR unfused. AWQ and SmoothQuant reject mixed precision for these reasons.

## 2. Where the hypothesis is already done, and gaps
Already done: keep the sensitive part at 16 bits and quantize the rest (LLM.int8(), OWQ, SpQR, SqueezeLLM, CherryQ, QUIK,
LLM-MQ, PB-LLM); several sensitivity levels in a matrix (SliM-LLM N±1 per group; CMPQ {2,3,4} + FP16; MixLLM 3/4/6/8 per
channel; SpQR); layer/matrix sensitivity (HAWQ family, APTQ, LLM-MQ, LWQ, LieQ, CoopQ); practice: llama.cpp k-quant mixes
(not read in primary text). **Sensitivity tiers are not where the novelty lies.**

Against the hypothesis as stated ("much less imprecise than uniform at the same size"): coarse tiers with 2-bit parts were
worse than uniform at equal size (CMPQ, LWQ); at 2 bits uniform rotation/codebook methods beat salience-based mixed
precision; large BF16 fractions cost about 0.3 b per 1%.

Gaps (no paper found):
- (a) Rotation plus sparse islands, weight-only, at 2–3 bits, every byte counted, compared at exactly equal file size
  (ResQ does it only for W4A4).
- (b) A lossless-coded high tier (e.g. idx8-style exponent code instead of raw FP16). Size benefit small by construction:
  1% × (16 − ~11) ≈ 0.05 b/weight (~11 bits from ~70% of BF16, estimate); the 16-bit index per outlier dominates; outliers
  have unusual exponents and may code worse (hypothesis). Compressing the index (bitmaps, run lengths, OWQ-style column
  islands) is the larger lever.
- (c) A controlled comparison across granularities (per weight / input channel / output channel / matrix / layer) under
  one quantizer and one accounting rule.
- (d) Kernel-friendly structured mixed precision with three tiers at dense-kernel speed.
- (e) Weak evaluations in several layer-wise papers (APTQ, LieQ, CoopQ, LLM-MQ): a clean re-measurement against GPTQ-g128 /
  AWQ / QuIP# at equal file size would itself be useful.

## 3. Terminology
- **"Asymmetric quantization"** is a clipping range not symmetric about zero, with a zero-point offset (Gholami et al.,
  survey 2103.13630, §III-C: "is not necessarily symmetric with respect to the origin"). Says nothing about different bits.
- **"Non-uniform quantization"** is the spacing of levels inside one quantizer (§III-F: "quantization steps as well as
  quantization levels are allowed to be non-uniformly spaced"): SqueezeLLM k-means, NF4, codebooks. Orthogonal to bit allocation.
- **The term is "mixed-precision quantization"** (Gholami §IV-B: "each layer is quantized with different bit precision";
  sensitivity by "the trace of the second-order operator (i.e., the Hessian)"). Qualified by granularity (layer-, channel-,
  group-, element-wise), criterion (sensitivity-aware, Hessian-aware, salience-driven, outlier-aware), and storage
  ("dense-and-sparse decomposition", "sparse-quantized representation").
- Suggested description: "sensitivity-aware mixed-precision weight quantization with a sparse lossless high-precision
  tier", with the granularity stated (e.g. per input channel). Replace "neuron" by the exact unit.

Sources (primary texts): arXiv 1905.03696, 1911.03852, 2011.10680, 2208.11580, 2210.17323, 2402.14866, 2410.13056,
2406.17415, 2412.14590, 2508.03332, 2509.15455, 2208.07339, 2211.10438, 2306.00978, 2306.02272, 2306.03078, 2306.07629,
2411.07191, 2402.17762, 2405.14917, 2310.00034, 2402.04291, 2404.02837, 2310.09259, 2412.14363, 2404.00456, 2402.04396,
2401.06118, 2403.03853, 2403.17887, 2103.13630. HQQ: dropbox.tech blog repost. LLM-MQ: NeurIPS 2023 ENLSP workshop PDF.
