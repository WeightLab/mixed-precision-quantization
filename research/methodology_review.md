# Plan review: mixed-precision quantization by sensitivity, dense → MoE (2026-10-19)

**Provenance.** Written by a Claude Code agent (not by a human reviewer), 2026-10-19, from the author's plan (in Catalan,
translated in the brief). Nothing was run or downloaded. Compute times are **estimates**: FLOPs/token ≈ 2 × parameters,
an assumed sustained fp32 throughput of 20–40 GFLOP/s on the i3 and 100–200 GFLOP/s on the 5500U, and an assumed 10×
gain from a rented GPU; Stage 0 replaces them with measurements. **Citations:** the agent confirmed through web search that
each paper exists and checked its abstract, but did not read the full texts; section numbers marked "(verify)" come from
memory and must be checked against the primary text before they go into any other doc (NORMS 2.5).

Qwen3-0.6B counts used throughout (from the published config; **check config.json at the pinned revision**):
28 layers, hidden 1024, MLP intermediate 3072, 16 query heads and 8 KV heads of dimension 128, vocabulary 151,936, tied
embeddings. Per layer: q has 2048 output rows; k, v, o 1024 each; gate and up 3072 each; down 1024. That is **12,288 output
rows per layer, 344,064 in total**; **86,016 MLP hidden units**, 448 query heads, 196 linear matrices, 28 layers.
Parameters: about 15.7 M per layer, about 440 M outside the embedding; the embedding is 155.6 M, **26% of the model**.

## 1. Reasoning flaws and imprecisions

**1.1 "Neuron" is undefined, and the choice decides the outcome.** Candidate units differ in physics, storage cost and what a
kernel can use:
- **Output row of W.** One dot product per row. Per-output-channel or per-group scales already run along this axis, so a bit
  width per row costs little and row-wise kernels can handle it.
- **Input column of W (hidden dimension).** Activation outliers live here. LLM.int8() (verify §4) finds a few hidden
  dimensions with very large activations; AWQ (verify §2.1) protects about 1% of input channels selected by activation
  magnitude. A column's error is scaled by E[x_j²], the diagonal of H = XXᵀ (what llama.cpp's imatrix accumulates).
  Keeping columns in high precision cuts across quantization groups; OWQ moves them out.
- **MLP hidden unit j** = row j of gate, row j of up, column j of down. The functional unit, and **permutable without
  changing the function**: hidden units can be reordered into tiers, so each MLP becomes two or three smaller dense MLPs at
  different precisions whose outputs are summed. Exact and kernel-friendly. Attention heads (in KV-sharing groups) and MoE
  experts have the same property.
- **Expert / head / matrix / layer.** Coarse units; metadata negligible; runtime support exists or is easy (GGUF has a type
  per tensor; MxMoE, arXiv 2505.05799, builds mixed-precision GroupGEMM).

What to do: choose the unit per experiment and state it. Recommended: MLP hidden units + attention heads (or KV groups) +
matrices for the dense model, experts first for MoE. Treat input columns as a separate axis, better handled by scaling or
rotation (AWQ; Hadamard rotation as in QuaRot, QuIP#) than by bit allocation.

**1.2 Terminology.** "Asymmetric quantization" already means affine quantization with a zero point. "Non-uniform
quantization" means a non-uniform grid (SqueezeLLM's k-means, NF4). The plan describes **mixed-precision quantization /
bit allocation**.

**1.3 The "fact" needs its sources and its scope.** Unequal sensitivity: SpQR (structured outliers in rows and columns),
SqueezeLLM (Fisher-weighted, dense-and-sparse), AWQ, OWQ, SliM-LLM (arXiv 2405.14917; per-group salience-driven
allocation). Extreme case: "The Super Weight in LLMs" (arXiv 2411.07191): pruning one parameter can raise perplexity by
about 1000×. MoE: QuantMoE-Bench (arXiv 2406.08155): shared experts and the first MoE layers need more bits; tests
expert-frequency allocation. MxMoE reports 2.4 lower WikiText-2 perplexity than GPTQ at 2.25 bits (abstract figure).
These show that **groups/units** differ. None shows that sensitivity falls into **three levels**: that is a design choice
(a knapsack with three bit widths), not a property to discover. Test it: report the distribution of the proxy (share of the
top 1% and 5%, any gap). A heavy-tailed continuum is the likely outcome (**hypothesis**).

**1.4 Neuron-by-neuron end-to-end probing is infeasible and below measurement resolution.**
- Count: 344,064 rows (or 86,016 hidden units) × 3 bit levels = 0.26–1.0 M probes.
- Cost: one probe on 8k tokens ≈ 9.8 TFLOP, about 1–2 min on the laptop (caching activations at layer l saves about half).
  344k probes ≈ **1–2 years on the laptop**; on a GPU at ~1 s per probe ≈ 4 days ≈ $400 on an H200.
- Resolution: if effects added, one row's share of the KL of uniform 2-bit quantization would be about KL_total / 344k.
  With KL_total of order 0.1–1 nat (**hypothesis**), 3e-7 to 3e-6 nat, probably at or below compute-path noise.
Instead: **analytic per-unit proxies in one or a few passes** (§2), validated end-to-end only on aggregates: quantize decile k
of the proxy ranking and measure ΔKL, 10 probes per granularity.

**1.5 Non-additivity.** ΔL ≈ gᵀδ + ½ δᵀHδ; singles give only diagonal blocks of H. BRECQ (verify §3) argues cross-layer
dependence within a block makes layer-wise reconstruction insufficient; the gains of block or end-to-end fine-tuning in
2-bit methods (AQLM, QuIP#) are indirect evidence that interactions matter at low bits. Greedy knapsack assumes additivity:
**measure it** (Stage 1): interaction = Δ(A∪B) − ΔA − ΔB on random pairs and on sets of 10.

**1.6 Calibration dependence and overfitting.** Proxy, allocation and evaluation on disjoint text, at least two evaluation
domains. Rare units (MoE experts that see few calibration tokens) get noisy estimates; report tokens per unit.

**1.7 "Keep sensitive parts in idx8".** idx8 is lossless: accuracy **equals BF16**, only size changes. About 70% of BF16 ≈
**11.2 bits/weight** (estimate from the ratio given). The relevant alternative for the top tier is 8-bit (Q8_0, 8.5 bpw).
If Q8 is below the noise floor, idx8 spends 2.7 bpw more on its fraction for nothing (protecting 5%: 0.56 bpw in idx8 vs
0.43 in Q8). Make "lossless top tier vs 8-bit top tier" an explicit comparison (Stage 3).

**1.8 Bit accounting must be complete.** Average bpw = (all bytes on disk × 8) / (all weights), including:
- Group scales and zero points: an fp16 scale per 128 weights is 0.125 bpw; with a 4-bit zero point 0.156. Reference points
  (llama.cpp PR #1684, verify): Q2_K 2.5625, Q3_K 3.4375, Q4_K 4.5, Q6_K 6.5625.
- The precision map: a tier label per row ≈ log₂3 / 1024 ≈ 0.0015 bpw; a per-weight mask about 1 bpw unless sparse; sparse
  outliers about 32 bits each (16-bit value + 16-bit index; SpQR's format, verify): 1% outliers = 0.32 bpw.
- The embedding and lm_head (26% of Qwen3-0.6B). Report "total" and "non-embedding" bpw and say which one a claim uses.
- A unit test: computed bpw equals serialized bytes, failing if scales are left out (mutant).

**1.9 Storage-only vs runtime.** Mixed bit widths per row or column inside one tensor are not supported by GGUF or standard
kernels. Storage-only gains are real but labelled as such; decoding to BF16 at load saves no GPU memory. Tiers built from
permuted hidden units, heads or experts can run as separate dense tensors with per-tensor types. Prefer such units.

**1.10 "Much less imprecise" needs a metric and a baseline at EQUAL average bpw.**
- Primary: mean token-level KL(P_BF16 ‖ P_q); secondary: top-1 agreement ("flips", Dutta et al. 2024, arXiv 2407.09141,
  where KL tracks flips and accuracy hides them) and ΔPPL.
- Baselines at the same total bpw on the same tokens: uniform RTN g128 at 2/3/4 bits; GPTQ g128; HQQ; llama.cpp k-quants
  with an imatrix (Q3_K_M, Q4_K_M, IQ3_XXS). llama.cpp mixes are **already mixed precision across tensors** (Q4_K_M uses
  Q6_K for half of attn_v and ffn_down, from the quantize description, verify). That mix and SliM-LLM are the bar; beating
  uniform RTN alone proves nothing new.
- Hold the quantizer fixed when comparing allocations (RTN vs RTN, GPTQ vs GPTQ; NORMS 2.3).

**1.11 Small models do not stand in for MoE.** Small dense models are more sensitive; experts, routing and frequency do not
exist there. 0.6B results establish the **method and tools**, not MoE numbers.

**1.12 "Iterative precision tests so the debugging is maximal"** has no operational meaning yet. Define it: a fixed
evaluation harness, a measured noise floor, mutant tests, a committed prediction before each change.

## 2. The "single path of n layers" idea, and proxies that work

Every layer reads and writes the residual stream, which carries every earlier layer's output, and attention mixes tokens.
There is **no isolated path**: quantizing a "chain" of neurons perturbs everything downstream. What can be cheap is the
*measurement*, not an isolated subnetwork.

| proxy | captures | evidence | cost for 0.6B on CPU (estimate) |
|---|---|---|---|
| Per-matrix output error δHδᵀ, H = XXᵀ from calibration activations (GPTQ/OBQ objective); per row δ_i H δ_iᵀ, all rows at once | local error weighted by inputs (outlier columns included) | basis of GPTQ, AWQ, OWQ; ignores output-side importance and interactions | one forward over 128×512 tokens ≈ 79 TFLOP: ~10 min laptop, 35–65 min i3; 4 distinct H per layer, ~1.2 GB total |
| Block (one decoder layer) output error, BF16 inputs teacher-forced | intra-block interactions | BRECQ: block level is the right granularity (verify §3) | same pass plus per-block recomputation |
| Output-weighted (K-FAC-like) s_i = δ_i H δ_iᵀ · E[(∂L/∂y_i)²] | local error × downstream importance | first-order approximation of the Fisher diagonal | gradients w.r.t. layer outputs, ~2–3× forward |
| Fisher / squared-gradient diagonal per weight (SqueezeLLM) | second-order loss sensitivity | caveat: empirical Fisher ≠ true Fisher (Kunstner et al. 2019); for "stay close to BF16" use the Fisher of the model's own distribution (sampled labels, or KL to teacher); accumulate per sequence | ~8 GB (weights + grads + accumulator in fp32): **fits the laptop, not the i3**; ~15–30 min laptop |
| First-order Taylor gᵀδ | linear term | near an optimum E[g] ≈ 0: noisy, sign uncertain; cross-check only | as Fisher |
| End-to-end KL on a few thousand tokens | the target | ground truth; Dutta et al. support KL | ~1–2 min per probe on the laptop; full fp16 log-probs for 8k tokens = 2.5 GB, so recompute the reference or keep top-256 + residual mass with an error bound |

No published correlation of row-level proxies vs end-to-end KL in LLMs was found. **Measure it** at matrix level (196
probes, end-to-end affordable) and decile level (10 probes per granularity): about one laptop day to learn whether the cheap
proxy predicts the expensive metric. This is the valid "preliminary test with minimal compute".

## 3. Staged design

Every stage: predictions committed before the run; results `tee`d under `results/<machine>/` with conditions; evaluation
tokens disjoint from calibration; CIs from a **paired bootstrap over sequences** (e.g. 2,000 resamples); allocations
compared by paired per-sequence KL differences.

**Stage 0: harness, baselines, noise floor.**
- Question: smallest resolvable ΔKL; KL-vs-bpw curve of existing methods.
- Model: SmolLM2-135M on the i3 (540 MB fp32), then Qwen3-0.6B on the laptop; pinned revisions.
- Data: E1 = 64 × 512 tokens of WikiText-2 test; E2 = 64 × 512 from a second domain (code or Catalan: a choice).
- Noise floor: a deterministic CPU forward gives BF16 vs BF16 = 0, so measure (a) fp32 vs bf16 arithmetic, (b) 1 vs 4
  threads, (c) bootstrap CI half-width.
- Baselines: RTN g128 at 2/3/4/8 bits (own code); llama.cpp `llama-quantize` (Q8_0, Q4_K_M, Q3_K_M, Q2_K, with and without
  imatrix) with `llama-perplexity --kl-divergence`; GPTQ g128 with 128×512 calibration tokens (~1 h laptop, estimate).
- Mutants: KL(P,P) = 0 and fails if one weight is perturbed; 8-bit RTN error ≤ scale/2 and floor-instead-of-round fails;
  computed bpw = serialized bytes and leaving scales out fails.
- Predictions (examples): compute-path noise ≥ 10× below uniform-4-bit KL; imatrix k-quants beat RTN at equal bpw.
- Compute: ~1–2 laptop days, $0. Go if the noise floor is ≥ 10× below uniform-4-bit KL.

**Stage 1: coarse sensitivity, proxy validity, additivity.**
- Model Qwen3-0.6B; calibration C1 = 128 × 512 tokens of WikiText-2 train; evaluation E1, E2.
- 196 matrices + embedding + lm_head, each alone at 2, 3, 4 bits (rest BF16): 594 probes ≈ 15 h laptop or ~20 min on a
  $0.4/h 24 GB GPU (an H200 is unnecessary). Proxies at the same granularity: H-weighted error, output-weighted score,
  Fisher, and weight magnitude as a naive control.
- Additivity: 30 random pairs and 10 random sets of 10 matrices at 2 and 4 bits; ratio Δjoint / Σ singles with CI.
- Predictions (examples, hypotheses): Spearman(Fisher, ΔKL) ≥ 0.7, magnitude lower; early layers, v_proj/down_proj and
  lm_head in the top decile; additivity within 1 ± 0.3 at 4 bits, outside at 2 bits.
- Falsification: Spearman < 0.5 → the proxy fails. Go: Spearman ≥ 0.7 on both sets → finer granularity; else matrix-level
  end-to-end allocation. Additivity failing at 2 bits → greedy allocation with re-measurement, not one-shot knapsack.

**Stage 2: fine-grained proxy, decile validation, stability.**
- Granularities: MLP hidden units (86,016), query heads or KV groups, output rows; input columns as a separate track.
- Decile test: per matrix type, only proxy decile k at 2 bits; 10 probes per granularity (~15 min laptop). Prediction:
  ΔKL monotone top to bottom, Kendall τ ≥ 0.8. **Control:** shuffled ranking must give a flat curve (τ ≈ 0).
- Stability: C1 vs disjoint C1′ vs other-domain C2; Spearman and top-5% Jaccard per matrix; prediction within-domain
  Spearman ≥ 0.9, cross-domain ≥ 0.7, Jaccard ≥ 0.6; 10 calibration bootstrap resamples for rank CIs.
- "Three levels" test: proxy histogram, share of top 1%/5%; prediction heavy-tailed, no gap (hypothesis).
- Go: monotone and stable → Stage 3. Unstable across domains → per-domain or matrix-level allocation, recorded as a finding.

**Stage 3: allocation at equal bpw against baselines (the actual claim).**
- Budgets 3.0, 3.5, 4.0 total bpw, all metadata included; also non-embedding bpw.
- Allocations, same quantizer: (a) sensitivity-based at the Stage 2 granularity; (b) same at matrix level; (c) **random**
  at equal bpw, 5 seeds; (d) **inverted**; (e) activation-only (imatrix/AWQ-style); (f) llama.cpp imatrix k-quant mix at
  matching bpw; (g) uniform; (h) top tier idx8 vs top tier Q8 at the same split.
- Evaluation E1, E2: KL, top-1 agreement, ΔPPL, optionally one or two small tasks.
- Required ordering: inverted > random > sensitivity in KL, paired CIs not overlapping; otherwise the method is not working.
- Go to MoE only if (a) beats (f) and SliM-LLM-style allocation at equal bpw on both sets by more than the CI. If it only
  beats uniform or random: negative result (NORMS 4.7), stop.
- Compute: ~30 configurations × 2 sets × ~2 min ≈ 2 h laptop, plus ~1 h GPTQ per configuration if GPTQ is the quantizer.

**Stage 4: MoE.**
- granite-3.x-1b-a400m first (~1.3 B total, ~2.6 GB BF16, laptop CPU feasible; check expert count and top-k). Then
  OLMoE-1B-7B (6.9 B total, 64 experts, 8 active, 16 layers, no shared expert, verify; ~13.8 GB BF16: a 24 GB GPU at
  ~$0.4/h, or layer-streamed on the laptop).
- Granularity: expert, then units within experts. Log calibration tokens per expert, minimum (e.g. ≥ 256); below it the
  estimate is flagged and gets a default tier.
- Extra baselines: expert-frequency allocation (QuantMoE-Bench), MxMoE if code is available.
- Predictions (hypotheses): early MoE layers above median sensitivity; expert sensitivity correlates weakly with routing
  frequency (Spearman < 0.5). Go/no-go as Stage 3.

**Stage 5: packing and runtime** (only after a positive Stage 3/4): permute hidden units into tiers; per-tier tensors (GGUF
per-tensor types or custom); size on disk and speed measured separately; storage-only gains labelled.

## 4. Link to the lossless work
- **idx8 on the high tier** works but competes with an 8-bit tier at 8.5 bpw vs ~11.2; worth it only if Q8 measurably hurts
  the protected units (Stage 3 (h)). Candidates where lossless still matters: super weights (arXiv 2411.07191), lm_head.
- **Entropy coding of quantized integer codes:** the gguf-compression results show little left: Q4_K_M 96.57% of the file,
  Q6_K 96.69%, Q8_0 94.90%. Equal-mass grids (NF4, k-means) are near maximum entropy by design. The principled combination
  is **entropy-constrained quantization** (finer uniform grid + entropy coder): can beat fixed-rate b bits at equal storage,
  storage-only unless a decoder exists; the idx8/DF11 decoders are the relevant experience.
- **Scales and zero points** (0.125–0.156 bpw) are low-entropy with exponent-like structure: candidates for the existing
  exponent coders.
- **Not complementary:** lossless coding of BF16 values of a tensor that is then quantized gains nothing.

## 5. Decisions for the researcher
1. The unit (hidden unit, head, row, input column, matrix, expert); may differ per stage.
2. Primary metric (KL to BF16 vs PPL vs tasks) and evaluation domains (Catalan? code?).
3. bpw definition: total vs non-embedding; what counts as metadata.
4. Quantizer held fixed across allocations: RTN or GPTQ (~1 h per configuration on CPU).
5. Bit-width set: {2,4,8}, {2,3,4,8}, or including idx8/BF16.
6. Storage-only vs runtime target (decides whether units must be permutable tiers).
7. Whether the claim to test is "beats llama.cpp imatrix mixes at equal bpw". It should be.
8. The effect size that counts as "significant loss", fixed in advance (e.g. ΔKL below Q8_0's, or top-1 agreement ≥ 99%).
9. Calibration budget and minimum tokens per MoE expert.
10. Laptop (free, not always on) or ~$0.4/h 24 GB GPUs; an H200 is unnecessary below ~15 GB of weights.
11. Whether to start with SmolLM2-135M on the i3 for the harness, then Qwen3-0.6B.
12. What happens if Stage 3 is negative: a negative-result write-up, a pivot to rotation methods (QuaRot/QuIP#), or to
    entropy-constrained quantization.

Sources named by the agent: QuantMoE-Bench arXiv 2406.08155; MxMoE 2505.05799; SliM-LLM 2405.14917; The Super Weight
2411.07191; Accuracy is Not All You Need 2407.09141. From memory, not checked: LLM.int8(), SpQR, SqueezeLLM, AWQ, OWQ,
BRECQ, HAWQ-V2, Kunstner et al. 2019, llama.cpp PR #1684.
