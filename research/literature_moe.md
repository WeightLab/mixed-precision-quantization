# Literature: MoE mixed-precision quantization, candidate models, evaluation practice (2026-10-19)

**Provenance.** Written by a Claude Code agent, 2026-10-19. Primary texts from arXiv HTML fetched that day. Numbers marked
**[raw]** were grepped from the converted full HTML by the agent; **[summ]** came through a summarising fetch (less
reliable); **[abs]** abstract only. Model facts (configs, licences, totals) from the HF API and `config.json`; parameter
shares per component **measured** from safetensors headers with HTTP range reads (no weights downloaded). Tool support
checked against llama.cpp master `412a363c` (2026-10-19), the transformers model list, vLLM `registry.py`, GPTQModel model
definitions. **The agent's scripts and dumps were in a temporary scratchpad and are not kept: re-derive any number before
it is used in a result doc (NORMS 1.1, 1.2), and check it against the primary text (2.5).**

Bit counting differs between papers: Li et al. "3 bits" omits g128 scale/zero overhead; MxMoE and Q-Strata include it
(2-bit at g128 = 2.25 effective); GEMQ and AlphaQ count bits per expert or per layer and (in what was read) do not say
whether overhead is included; several papers keep attention at 4 or 16 bits outside the budget. "X bits" is not comparable
across papers.

## A. MoE quantization papers

**QuantMoE-Bench, Li et al. 2024 (2406.08155) [raw].** Mixtral-8x7B, DeepSeek-MoE-16B-base; GPTQ g128 weight-only;
512×4096-token WikiText calibration (§4.1); 2/4/8 bits by hand-crafted heuristics. Granularity: attention vs FFN, shared
experts, per-expert frequency, first/last blocks, per-linear outlier score max_j(max|W_:,j| / mean|W_:,j|). "Q2 … Attention
layers are more bit-efficient." "Q4: Does the shared expert always deserve more bits? A: Yes." First blocks deserve more
than last. Mixtral Table 3: first-4 blocks at 4 bits 51.12 vs last-4 45.54 (both 2.30 bits); first-8 vs last-8 58.16 vs
47.36. DeepSeek Table 1: +Attn+Shared (2.12 bits) 61.55 vs uniform 2-bit 49.43 (attention ≈ 3% of weights). Limitations:
the headline 65.35 vs 64.30 compares 3.06 bits with 3-bit GPTQ (not equal size); frequency advantage small (Mixtral
frequent-4 63.82 vs random 63.70 ± 0.49, Table 2, within noise); Table 2 has identical "Random 15" and "Random 20" rows
(probably a copy error); COPA (n = 100) is in the task average.

**MoQE, Kim et al. 2023 (2310.02410) [raw].** Encoder-decoder MT transformers (24 enc + 12 dec layers, 32 experts every
other layer); channel-wise linear and log-scale, no calibration; 2-bit needs QAT. §2.1.1: "dense FFN layers get
significant impact with lower bit quantization of 2-bit and 3-bit … 3-bit … drops 23 %". §3.2, Fig. 3: "The MoE model can
maintain accuracy within -0.3 down to 3-bit and -1.82 for 2-bit … dense model loses … -42.96 BLEU" at 2 bits. Mechanism:
dense FFN weights have more outliers than expert weights (§2.1, App. E, skewness). Caveat: the main source for "experts are
more robust", but a 2023 MT model, not a decoder-only LLM.

**QMoE, Frantar & Alistarh 2023 (2310.16795) [raw].** SwitchTransformer base128 (7B), large128 (26B), c2048 (1.6T); only
experts quantized, rest BF16 (§2.3: "it suffices to focus on compressing just those experts"). GPTQ to ternary +
dictionary coding of ~90% zeros: 0.807 bits/param on c2048 (Table 7). C4 validation loss (Table 5): c2048 1.18 BF16, 1.20
2-bit, 1.26 ternary (+6.7%); base128 1.73 → 1.76 2-bit, 1.99 ternary (+15%). Robustness grows with scale.

**MC-MoE / PMQ, Huang et al. 2024 (2410.06270) [raw].** Mixtral 8x7B and 8x22B; one bit width per expert from {1,2,3} by
LP over frequency^α · routing weight^β · F-norm reconstruction error^γ; non-MoE layers 4 bits; 128×2048 C4 calibration,
then GPTQ. Table 2 (8 tasks, Mixtral-8x7B): 16-bit 71.29; uniform 3 b 69.09; uniform 2 b 42.67; BSP (Li et al.) 2.54 b
49.07; Hessian allocation 2.54 b 67.18; PMQ 2.54 b 67.50; PMQ 1.57 b 54.49. Gain over a plain Hessian allocation 0.3 points.
Larger drops on GSM8K, HumanEval.

**MxMoE, Duanmu et al. 2025 (2505.05799) [raw numbers].** Per-linear-block bits (gate/up/down per expert) by ILP over
output perturbation and a GPU runtime model; attention full precision (§5); g128. §3: "Down_proj block in Expert 40
requires higher precision than the Gate_proj block within the same expert"; activation frequency varies > 10× within a
block. Table 1, Wiki2: Qwen1.5-MoE BF16 6.79, GPTQ 2.25 11.19, MxMoE 2.25 8.79, GPTQ 3.25 7.15, MxMoE 3.25 7.02;
DeepSeek-V2-Lite 5.92, 8.49, 7.01, 6.18, 6.08. Gain at 3.25 small; Qwen2-MoE at 3.25 worse than GPTQ. Table 3:
linear-level allocation beats expert-level.

**Q-Strata, Lee/Chu/Song 2026-08 (2608.30564) [raw].** Per-block ILP over a grid of budgets, then global lazy-greedy on
model-level Jensen–Shannon divergence; {1,2,3,4} bits at g128, overhead included. App. B: "every other linear layer,
including the routing gates and the attention projections, stays at 16 bits". Table 1, Wiki2 (bits: uniform GPTQ /
MxMoE / Q-Strata): Qwen1.5-MoE (BF16 6.79) 2.25 b: 10.41 / 8.07 / 7.98; DeepSeek-V2-Lite (5.92) 2.25 b: 8.59 / 6.78 /
6.74; Mixtral (3.88) 2.0 b: 11.37 / 8.03 / 6.90; Mixtral 1.75 b: – / 25.20 / 12.14. Calibration JSD correlates with test
perplexity at ρ = 0.98–0.99; GEMQ's additive proxy 0.28–0.42 (Table 8). Three calibration seeds within 0.08 perplexity
(Table 11). Cost 23–89 GPU-hours of search per model. Also run on Qwen3-30B-A3B.

**GEMQ, Deng et al. 2026-05 (2605.23078) [raw].** Global per-expert ILP with a loss-increase proxy; experts {1,2,3}, attention
4-bit, router 16-bit; router fine-tuning (< 1 min on 3 H100s); without it > 40% of tokens re-routed at low bits. Table 1 at
2.5 bits per expert, Wiki2 (FP / uniform / PMQ / GEMQ): Qwen1.5-MoE 7.22 / 10.36 / 9.01 / 8.02; Qwen3-30B-A3B 8.71 /
10.29 / 10.94 / 9.39; Mixtral 3.84 / 6.10 / 5.10 / 5.03. On Qwen3-30B-A3B, PMQ (frequency-leaning) is worse than uniform.
Table 19 (Mixtral, 2.5 bpe), attention bits: 8 → 4.81 Wiki2 at 17.00 GB; 4 → 4.97 at 16.37 GB; 2 → 31.14. Attention is
cheap to protect and catastrophic to crush. Limitations: calibration dependence; gradient memory.

**AlphaQ, Yang et al. 2026-06 (2606.04980) [raw].** Calibration-free; per-layer importance from the heavy-tailed spectral
metric PL_Alpha_Hill, then ILP; expert layers {1,2,3,4}, non-expert (router included) uniform 4-bit; GPTQ g128. Table 1:
Qwen3-30B-A3B 2.5 b uniform 10.29, PMQ 10.94, AlphaQ 9.27 (BF16 8.71); Qwen1.5-MoE 3.5 b 7.38 vs BF16 7.22. OLMoE-1B-7B
(Table 3): BF16 PPL 7.95, average 70.45; uniform 3-bit 11.78 / 64.73; AlphaQ 9.19 / 67.11. Layer-wise beats expert-wise
(Table 5).

**Others.** NAEE 2402.14800 [raw]: Mixtral expert pruning by subset enumeration on reconstruction loss; Table 2 at r = 6:
theirs 64.22, random 63.04, **frequency 60.77** (frequency-based dropping worse than random). Super Experts 2507.23279
[raw]: experts emitting massive down_proj activation outliers (Table 1): 3 of 6144 in Qwen3-30B-A3B, 2 of 1782 in
DeepSeek-V2-Lite-Chat, 1 of 256 in Mixtral; pruning the 3 in Qwen3 breaks it (AIME/MATH-500 near 0); about pruning — that
they also need high precision is a **hypothesis**. 2604.06515 (RPI/IBM) [summ]: rarer experts (small router-norm change)
need more bits; beats PMQ above 2.0 bits on Mixtral. MoEQuant 2505.03804 [summ]: expert-balanced self-sampling
calibration, gate-affinity token weighting; at 4-bit gains mostly 1–5 points on HumanEval/GSM8K (Mixtral HumanEval
27.60 → 32.15). EAQuant 2506.13329 [summ]: W4A4 to W2A4 on OLMoE, DeepSeek-MoE, Mixtral; router W8A8 aligned with a KL
term; "minute deviations in gating scores can distort the top-k selection". MiLo 2504.02658 [summ + raw grep]: INT3 HQQ +
low-rank compensators; "Dense layers are the most rank sensitive structure"; kurtosis predicts INT3 error. HOBBIT
2411.01433 [summ]: offloading that swaps cache-miss low-gate experts for int4/int2 copies on llama.cpp; claims ≤ 1% loss
with < 20% of experts quantized. DynaExq 2511.15015 [summ]: runtime precision by traffic; on Qwen3-30B/80B-A3B the top-10
experts for text, math, code are "entirely disjoint". MoPEQ 2509.02512 [abs]: per-expert bits via Hessian trace, VLM MoEs.
DeepSeek quantization analysis 2505.02390 [summ]: DQ3_K_M puts q6_k on the first `ffn_down_exps` and q4_k every fourth
layer, 3.59 bpw.

**What these papers agree on**
1. Attention, shared experts and the first layers are the high-value tier. Attention is ~3–8% of weights in these MoEs and
   the most bit-efficient place to spend bits (Li Q2, GEMQ Table 19, MiLo, MoQE). Estimate for a lossless tier at ~11.2
   bits/weight: keeping all non-expert weights lossless costs about 0.77 bits of the average on OLMoE (6.9% non-expert) and
   0.57 on Qwen3-30B-A3B (5.05%).
2. Usage frequency is a weak and sometimes harmful signal (worse than random for pruning, NAEE; worse than uniform on
   Qwen3-30B-A3B, GEMQ/AlphaQ; barely above random on Mixtral, Li; shifts with domain, DynaExq, NAEE Table 3).
   Loss-, reconstruction- and JSD-based signals do better.
3. Per-linear (gate/up/down) allocation beats per-expert (MxMoE Table 3, AlphaQ Table 5). Within-block choices can use
   local proxies; across blocks, model-level divergence (Q-Strata).
4. Experts vs dense FFNs: MoQE (MT, 2023) and QMoE (1.6T) show experts more robust. **No measurement found** of a modern
   decoder-only dense model against an MoE of the same family under the same quantizer. On 14–30B MoEs at ≤ 2.5 bits the
   loss is still large with the best allocation (Qwen1.5-MoE 6.79 → 7.98 at 2.25 bits); ~3.5 bits is where papers report
   "near BF16".
5. The router is small (≤ 0.06%) but its effect is not: keep it at 16 bits; re-routing at low bits is a measured failure.

## B. Candidate models (total, routed share, BF16 size measured from safetensors headers; active = total − routed·(1 − k/E))

| HF repo | Total / active | Experts, top-k, shared | Layers / hidden | Routed % | BF16 (10⁹ B) | Licence |
|---|---|---|---|---|---|---|
| allenai/OLMoE-1B-7B-0125 (also -0924) | 6.919B / 1.28B | 64, 8, none | 16 / 2048 | 93.1 | 13.84 | Apache-2.0 |
| ibm-granite/granite-3.1-1b-a400m-base | 1.335B / 0.43B | 32, 8, none | 24 / 1024 | 90.5 | 2.67 | Apache-2.0 |
| ibm-granite/granite-3.1-3b-a800m-base | 3.299B / 0.88B | 40, 8, none | 32 / 1536 | 91.6 | 6.60 | Apache-2.0 |
| ibm-granite/granite-4.0-h-tiny | 6.939B / 1.47B | 64, 6, shared MLP 2.7% | 40 (36 Mamba + 4 attn) / 1536 | 87.0 | 13.88 | Apache-2.0 |
| Qwen/Qwen1.5-MoE-A2.7B | 14.316B / 2.69B | 60, 4, 4 shared (5.8%) | 24 / 2048 | 87.0 | 28.63 | other (Qwen) |
| Qwen/Qwen3-30B-A3B(-Base) | 30.532B / 3.35B | 128, 8, none | 48 / 2048 | 95.0 | 61.06 | Apache-2.0 |
| deepseek-ai/DeepSeek-V2-Lite | 15.707B / 2.66B | 64, 6, 2 shared, MLA, first layer dense | 27 / 2048 | 91.7 | 31.41 | other (DeepSeek) |
| microsoft/Phi-tiny-MoE-instruct | 3.755B / 1.29B | 16, 2 | 32 / 4096 | 75.1 | 7.51 | MIT |
| microsoft/Phi-mini-MoE-instruct | 7.65B | 16, 2 | 32 / 4096 | – | 15.30 | MIT |
| Tiiny/SmallThinker-4BA0.6B-Instruct | 4.269B / 1.10B | 32, 4 | 32 / 1536 | 84.9 | 8.54 | Apache-2.0 |
| LiquidAI/LFM2-8B-A1B | 8.340B / 1.56B | 32, 4, conv hybrid | 24 / 2048 | 92.9 | 16.68 | other |
| jetmoe/jetmoe-8b | 8.52B | 8, 2, attention MoE too | 24 / 2048 | – | 17.04 | Apache-2.0 |
| moonshotai/Moonlight-16B-A3B | 15.96B | 64, 6, 2 shared, DeepSeek-V3 arch | 27 / 2048 | – | 31.92 | MIT |
| microsoft/Phi-3.5-MoE-instruct | 41.87B | 16, 2 | 32 / 4096 | – | 83.7 | MIT |
| Qwen/Qwen2-57B-A14B | 57.41B | 64, 8, shared | 28 / 3584 | – | 114.8 | Apache-2.0 |

No MoE under 2B total was found besides granite-3.x-1b-a400m.

Small dense: Qwen/Qwen3-0.6B-Base (0.596B, 28 / 1024, vocab 151936 tied, 1.19 GB, Apache-2.0); Qwen/Qwen2.5-0.5B (0.494B,
24 / 896, 151936 tied, 0.99 GB); HuggingFaceTB/SmolLM2-360M (0.362B, 49152); SmolLM2-1.7B (1.711B); meta-llama/Llama-3.2-1B
(gated; mirror unsloth/Llama-3.2-1B; 1.236B, 16 / 2048, 128256 tied, llama3.2 licence); TinyLlama 1.1B (stored F32);
allenai/OLMo-1B-0724-hf (1.28B, 50304, stored F32); ibm-granite/granite-3.1-2b-base (2.53B, 49152); granite-4.0-350m / -1b
(0.35B / 1.63B, 100352). Note: the post-trained `Qwen/Qwen3-0.6B` holds 0.752B parameters because it stores lm_head as well
as the embedding although the config says tied; `-Base` does not (SmallThinker shows the same duplication). Consistent with
the earlier lm_head duplication finding of this project.

Dense/MoE pairs with the same tokenizer (vocab matched from configs; same training not verified): Qwen3-0.6B / 1.7B with
Qwen3-30B-A3B (151936); Qwen1.5-MoE-A2.7B upcycled from Qwen-1.8B (Qwen blog: "we start by repurposing our existing
Qwen-1.8B"; vocab 151936), the closest dense↔MoE weight relationship available; OLMo-1B-0724 with OLMoE-1B-7B (50304;
OLMo-2 uses 100352); Granite 3.1 2b with 1b-a400m / 3b-a800m (49152); Granite 4.0 350m / 1b with h-tiny (100352; Mamba
hybrid confounds).

Tool support: transformers native for olmoe, granitemoe, granitemoehybrid, qwen2_moe, qwen3_moe, deepseek_v2/v3, phimoe,
jetmoe, lfm2_moe (smallthinker and deepseek-moe-16b v1 need remote code). llama.cpp converter: all of the above except
JetMoE. vLLM: all except JetMoE, SmallThinker. GPTQModel: olmoe, granitemoe(hybrid), qwen2_moe, qwen3_moe, deepseek_v2/v3,
lfm2_moe, phi3, llama, qwen2/3, with a `dynamic` per-module bits override by regex. AutoGPTQ and AutoAWQ are archived.
**The llama.cpp converter merges all experts of a layer into one 3D tensor (`blk.N.ffn_{gate,up,down}_exps`) with one quant
type**: `llama-quantize --tensor-type <regex>=<type>` varies bits per layer and projection, but **per-expert bits cannot be
expressed in GGUF** without code changes. GPTQModel's README: its models run in HF Transformers "(minus `dynamic`)";
mixed per-expert bits in vLLM's fused MoE kernels not verified; MxMoE ships its own kernels.

## C. Evaluation of "no significant loss"
- Papers: WikiText-2 perplexity (often with C4); zero-shot averages via lm-eval-harness (PIQA, ARC-e/c, HellaSwag,
  WinoGrande, BoolQ; sometimes MMLU, COPA, OBQA); newer work adds GSM8K, HumanEval, MMLU 5-shot because perplexity hides
  reasoning losses (MC-MoE limitations; Q-Strata Table 9: Qwen1.5-MoE GSM8K 0.0% under uniform 2-bit).
- KL and flips: Dutta et al. 2024 (2407.09141) [summ]: 0–2% accuracy difference can hide up to 13.6% flips; KL correlates
  with flips at Spearman 0.981 on MMLU; they recommend KL plus flips. Q-Strata's JSD vs test perplexity ρ ≈ 0.98–0.99.
  "Give Me BF16 or Give Me Death" (2411.02355) [summ]: recovery as % of BF16 over > 500k evaluations.
- Noise floors, measured, llama.cpp `tools/perplexity/README.md` (LLaMA-3-8B, WikiText-2), vs FP16: BF16 KLD 0.000025,
  same top-1 99.74%; Q8_0 KLD 0.00136; Q6_K 0.0055; Q4_K_M (imatrix) 0.028, PPL 6.383 ± 0.039 vs 6.233; IQ3_XXS 0.184.
  Absolute PPL uncertainty (±0.6%) ≫ paired ΔPPL uncertainty (±0.0008–0.015): report paired Δ or KLD.
- Other noise: calibration seed within 0.08 PPL (Q-Strata Table 11); Williams & Aletras (2311.09755) [abs]: "substantial
  variations in downstream task performance" with calibration data; random-allocation SD up to ±7.7 points at 2.5 bits (Li
  Table 2).
- Zero-shot standard errors (estimated, binomial at p ≈ 0.5, split sizes recalled, not checked): ARC-c (1172) ±1.5 pt,
  WinoGrande (1267) ±1.4, PIQA (1838) ±1.2, ARC-e (2376) ±1.0, BoolQ (3270) ±0.9, HellaSwag (10042) ±0.5, COPA (100) ±5.
  Differences under ~1 point on averages are generally not resolvable; paired McNemar or flips help.
- Cost: llama.cpp KLD base-logit file "11 GiB for LLaMA 2 or 37 GiB for LLaMA 3" on WikiText-2 (uint16). Scaling with
  vocabulary (estimate): ~15–17 GiB for OLMoE/Granite-3 (50k/49k), ~44 GiB for Qwen (152k), unless `--chunks` is used or
  top-k logits are stored. The base pass at BF16 for OLMoE (13.84 GB) does not fit the 14 GB laptop: generate base logits
  once on a rented GPU.

## D. Recommendation (the agent's)
- **Dense: Qwen/Qwen3-0.6B-Base.** 1.19 GB BF16 (runs on the i3 and the laptop), Apache-2.0, supported everywhere, same
  tokenizer as Qwen3-30B-A3B (the MoE with the most 2026 baselines: GEMQ, AlphaQ, Q-Strata, Super Experts, DynaExq). Risks:
  very small models degrade much more per bit (QMoE base128 vs c2048), so 2-bit results will not transfer; embeddings are
  26% of the parameters; use -Base, not the post-trained checkpoint that stores lm_head twice.
- **MoE: allenai/OLMoE-1B-7B-0125** (or -0924 to match OLMo-1B's tokenizer). Fully open (data, code, checkpoints); 64
  experts top-8; published baselines (AlphaQ: BF16 7.95, uniform 3-bit 11.78, mixed 9.19; EAQuant); 16 layers; every tool.
  Risks: no shared experts; 13.84 GB BF16 needs a rented ~24 GB GPU for GPTQ calibration and base logits (quantized versions,
  Q8 ~7.4 GB estimated, can be evaluated on the laptop CPU); fragile at 3 bits (+48% PPL uniform).
- **Fully local fallback:** granite-3.1-3b-a800m-base (6.60 GB) or granite-3.1-1b-a400m-base (2.67 GB), with dense sibling
  granite-3.1-2b-base; no published quantization baselines found on these.
- **Second-stage MoE for the shared-expert tier and direct comparison with MxMoE / Q-Strata / GEMQ / AlphaQ:**
  Qwen/Qwen1.5-MoE-A2.7B (28.6 GB BF16, 4 shared experts, upcycled from Qwen-1.8B, numbers in all four papers); rental
  only (~40–80 GB GPU, estimated); licence "other". Qwen3-30B-A3B (61 GB) is the scale-up after that.
- Protocol the literature supports: keep attention, router, embedding/head and the first block high or lossless (~5–7% of
  weights); allocate expert bits per linear by loss/KL sensitivity, not frequency; find Super-Expert outliers first and pin
  them high (hypothesis); report paired KLD, top-1 agreement and ΔPPL vs BF16 with uncertainty, against uniform at **equal
  effective bits including scale/zero overhead**; zero-shot or GSM8K only as a final check.

Sources: arXiv 2406.08155, 2310.02410, 2310.16795, 2410.06270, 2505.05799, 2608.30564, 2605.23078, 2606.04980, 2402.14800,
2507.23279, 2604.06515, 2505.03804, 2506.13329, 2504.02658, 2411.01433, 2511.15015, 2509.02512, 2505.02390, 2407.09141,
2411.02355, 2311.09755, 2411.07191 (abstract only). Qwen MoE blog qwenlm.github.io/blog/qwen-moe/. llama.cpp
`tools/perplexity/README.md`, `tools/quantize/README.md`; GPTQModel README; HF API and configs.
