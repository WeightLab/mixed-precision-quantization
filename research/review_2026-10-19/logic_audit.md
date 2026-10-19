# Review 1 of 4: logic and consistency audit (2026-10-19)

**Provenance.** A Claude Code agent (Fable model), read-only. Read README.md, research/ANALYSIS.md, literature_dense.md,
literature_moe.md, methodology_review.md, NORMS.md, REPORTING.md. Nothing modified; only derived numbers were recomputed
(python, from the Qwen3-0.6B config values in the docs). Whether papers are quoted right is out of scope (review 2).

Recomputed and correct: Qwen3-0.6B per-layer linear 15,728,640; 28 layers 440.4 M; embedding 155.58 M = 26.1%; total
596.0 M; 12,288 rows/layer, 344,064 total; 86,016 hidden units; 448 query heads; 196 matrices; 9.76 TFLOP per 8k-token
probe (49–98 s at 100–200 GFLOP/s); 594 probes at 1.5 min = 14.9 h; 2.49 GB for 8k × 151,936 fp16 logits; idx8 0.7 × 16 =
11.2 bpw; 5% at idx8 0.56 vs Q8 0.43 bpw; 0.125/0.156 bpw scales; 1% sparse outliers 0.32 bpw; tier label log2(3)/1024 =
0.0015 bpw; 0.77/0.57 bpw for a lossless non-expert tier on OLMoE/Qwen3-30B; every active-parameter row of the MoE table;
BF16 sizes; the zero-shot binomial SEs (1 SE, not 95% CI).

## 1. Wrong or weak inferences, arithmetic, units, like-for-like
1.1 (important) Probe cost vs evaluation size: 1–2 min per probe is for 8k tokens, but E1 + E2 = 65,536 tokens, 8×: 594
probes ≈ 120 h on the laptop (2–3 h GPU), not 15 h (20 min). Say which token count each stage's probes use.
1.2 (minor) "assumed 10× gain from a rented GPU" vs 594 probes in 20 min (45×) and ~1 s per probe on an H200 (60–120×).
1.3 (important, logic) "one row's effect ≈ KL_total / 344k … below noise" assumes uniform sensitivity, the premise the
project rejects; under a heavy tail the rows that matter are far above the mean. Only the *typical* row is unmeasurable.
The cost argument (0.65–1.3 years at 1–2 min; "1–2 years" is high) suffices.
1.4 (minor) "4 distinct H per layer, ~1.2 GB": 2 × 1024² + 2048² + 3072² = 15.7 M floats per layer × 4 B × 28 = 1.76 GB
fp32 (0.88 GB one triangle).
1.5 (important) Stage 2 "10 probes per granularity (~15 min)": per matrix type, so 7 types × 10 deciles × 3 granularities
+ shuffled control = 420 probes (7–14 h).
1.6 (minor) Stage 3 "~30 configurations, ~2 h": 3 budgets × (a, b, 5 random, d, e, f, g, 2 for h) = 39; with GPTQ ~1 h
each, ~39 h.
1.7 (minor) "pruning one parameter raises perplexity about 1000×": 1211.11 / 5.67 = 214×.
1.8 (important, misattribution) ANALYSIS §2.2 "per-weight or per-column islands cost 10–27% speed": per-column (OWQ) is
+1.5–3.5%; 10–16% is SqueezeLLM's unstructured sparse part; 27% is SliM-LLM's per-group 2-bit decode. Column islands cost
least, which reverses the argument against columns (5.1).
1.9 (minor) ANALYSIS §2.6 "for a 1% island about 0.05 bpw": that is idx8 vs BF16; idx8 vs Q8_0 is 1% × 2.7 = 0.027.
1.10 (minor) ANALYSIS §2.4 CMPQ "loses as soon as more than about 1% move": the data are 1%/1% better (13.38 vs 13.45),
10%/10% worse (13.53); the crossover is in (1%, 10%). The heading "coarse three-level mixes" groups CMPQ (per input
channel, fine) with LWQ (per layer); only LWQ is coarse.
1.11 (important, contradiction) literature_dense: SqueezeLLM vs GPTQ-g128 at 3.24 b is 7.56 vs 7.89 (gap 0.33) in Table B
but "−0.14" in synthesis 4. One is wrong or refers to another model/dataset.
1.12 (important, overgeneralisation) "each 1% at BF16 costs about 0.3 b/weight and 10% about 3": 32 bits per entry is the
unstructured format. At 10% density a bitmap (1 bpw) + values (1.6) is 2.6 gross; for structured units (rows, columns,
hidden units, heads) the index is ~0 and the net cost over a 4-bit base is 10% × 12 = 1.2 bpw. Also 0.3 is gross, not net.
1.13 (important, overgeneralisation) "the useful high-precision fraction is small and saturates": saturation points are
0.05% (SqueezeLLM), 0.2–0.5% (SpQR), 1% (AWQ), 256 columns ≈ 6% (QUIK), and MixLLM finds 10% at 8 bits useful: a 200×
range, all 16- or 8-bit islands on a 3–4-bit base. Say: the FP16 island saturates below ~1% on a 3–4-bit base; for 8- and
4-bit tiers no saturation point was read.
1.14 (minor, non sequitur) Q-Strata ρ 0.98–0.99 (calibration JSD vs test PPL, a transfer check) vs GEMQ proxy 0.28–0.42:
the low value may be a bad per-expert proxy, not non-additivity. Keep "must be measured", drop the inference.
1.15 (minor) ANALYSIS §2.5 drops the caveat that the 70B ~2-bit numbers come from different contexts (2048 vs 4096) and are
indicative, and that SliM-LLM's 6.28 omits scales.
1.16 (minor) Attention / non-expert share given three ways (5–8%, ~3–8%, ~5–7%); the table gives DeepSeek attention ~3%,
OLMoE non-expert 6.9%, Qwen3-30B 5.05%, Qwen1.5-MoE non-routed 13%. One statement, scoped per model.
1.17 (minor) Li et al. "+Attn+Shared (2.12 bits) 61.55 vs uniform 2-bit 49.43" is not equal size: "+12 points for +0.12 bpw".
1.18 (important, accounting) Qwen3-0.6B-Base has a tied embedding (one tensor): "embedding + lm_head" as two probes needs
untying, which changes the weight count and the bpw denominator. Decide: one tensor (591 probes) or untied in every arm.

## 2. Internal contradictions
2.1 (blocking) The Stage 3 go rule differs: ANALYSIS: beat the llama.cpp mix by more than the CI on both domains;
methodology: beat (f) **and SliM-LLM-style allocation**, which is not an arm and not planned: undecidable as written. One rule
in one file; add SliM-LLM-style (per-group N±1) as arm (i) or drop it.
2.2 (important) "a 24 GB GPU suffices below ~15 GB" vs the Fisher proxy in fp32 (weights + grads + accumulator): OLMoE 6.9 B
× 12 B = 83 GB. True for GPTQ and reference logits, not for the Stage 1 lead proxy, unless computed layer by layer with
output gradients only.
2.3 (important) "direct comparison with MxMoE, Q-Strata, GEMQ, AlphaQ" vs literature_moe's own "'X bits' is not comparable
across papers": needs their code re-run under byte-exact accounting, or call it indicative.
2.4 (minor) Baseline lists differ (HQQ in ANALYSIS only; ANALYSIS omits arms (b) and (e); methodology §2 says 196 probes ≈ one
laptop day vs 594 probes 15 h in Stage 1). Fine if ANALYSIS is the summary and methodology the spec, except the go rule.
2.5 (important, latent) ANALYSIS: structure is along input channels, not rows; methodology recommends row-based units and
parks columns for scaling/rotation, but never applies per-channel scaling before measuring row sensitivity, and Stage 3 has
no "AWQ/SmoothQuant scaling + uniform" or rotation arm. The hidden assumption (after column effects are removed, what remains
is along rows) must be a stated, tested hypothesis.

## 3. Hidden assumptions, go/no-go rules, thresholds
3.1 (blocking) Total-bpw budgets of 3.0/3.5/4.0 with 26% embeddings: the embedding at BF16 alone is 4.18 bpw of total, at Q8
2.22, leaving (3.0 − 2.22)/0.739 = 1.06 bpw for the rest at 3.0: infeasible. The embedding/lm_head choice dominates every
arm, and idx8 on lm_head (0.261 × 11.2 = 2.92 bpw) is impossible under any total budget ≤ 4. Define budgets on non-embedding
bpw, treat the embedding identically in every arm (and in the llama.cpp arm, whose token_embd/output types follow its rules),
report total bpw alongside.
3.2 (important) llama.cpp mixes exist only at their own bpw points; set the budgets to the measured bpw of the llama.cpp
files, not to 3.0/3.5/4.0.
3.3 (blocking) "Much more accurate" has no effect size: with 64k paired tokens a 1% KL reduction passes. Fix a minimum gain
before running (e.g. KL ≤ 0.7 × KL(f) at equal bpw, or equal KL at ≥ 0.25 bpw less, on both domains).
3.4 (important) The example "no significant loss" thresholds (KL below Q8_0's 0.00136; top-1 ≥ 99%) are 20× below Q4_K_M
imatrix (0.028) on an 8B model and unreachable at 3–4 bpw on 0.6B: they decide the absolute claim false in advance. Make the
relative claim (vs uniform and vs the llama.cpp mix at equal bpw) primary.
3.5 (important) The Stage 0 go (noise floor ≥ 10× below uniform-4-bit KL) is nearly automatic (BF16-vs-FP16 floor ~1000×
below Q4_K_M). Stage 1's smallest effect (one matrix at 4 bits, if additive ≈ 0.028/196 = 1.4e-4) is only ~6× above that
floor. State the Stage 0 go in terms of the smallest effect Stages 1/2 must rank, measured with one or two such probes.
3.6 (important, hidden assumption) Sensitivity is measured around BF16 (one part quantized, rest BF16) but used in a fully
quantized background. Run Stage 1 twice at the same cost: singles from BF16 and singles from a uniform-3-bit background
(raise one matrix to 4/8 bits, or drop it to 2); the second is what the knapsack consumes; their agreement is a finding.
3.7 (important) Stage 1 Spearman across 196 matrices is driven by size (1–3 M) and type (7 kinds); add parameter count and
type mean as control proxies, report Spearman within type, and rank by ΔKL per bit saved.
3.8 (minor) Stage 1 rule leaves 0.5–0.7 undefined; the thresholds (0.7/0.5, additivity 1 ± 0.3, τ ≥ 0.8, Spearman 0.9/0.7,
Jaccard 0.6) are unmotivated: give a reason (e.g. what a size-only proxy reaches) or declare them a priori arbitrary.
3.9 (important) Stage 2 deciles over all 86,016 units across 28 layers can show layer depth, not unit ranking, and the
shuffled control is flat by construction. Use stratified (within-matrix) deciles and a within-matrix shuffle control: it
tests whether unit-level information adds anything over matrix level, i.e. over what llama.cpp already does.
3.10 (minor) Stability over 86,016 units is dominated by near-zero units; use top-k overlap and a weighted correlation on the
top 5–10%.
3.11 (minor) Rows of q/k are not freely permutable: RoPE pairs row i with i+64 inside a head; keep pairs or stop at heads.
Under GQA the k/v unit is the 224 KV groups, not 448 query heads.
3.12 (minor) Arm (h) idx8 vs Q8 top tier is not equal size; it answers "does Q8 hurt the protected set" (BF16 vs Q8 there).
3.13 (important) Whether a *relative* advantage on 0.6B transfers to 7B+ is unstated; state it as a hypothesis and add a
dense Qwen3-1.7B (same tokenizer) at Stage 3 if 0.6B is positive, before MoE.
3.14 (minor) Fine-tuning parity: PTQ-only for every arm, or the same fine-tuning for all.

## 4. Improvements
4.1 Under GPTQ with teacher-forced BF16 inputs, each (matrix, bits) is quantized once and any allocation is assembled free;
Stage 1 needs no extra GPTQ and Stage 3's "1 h per configuration" disappears (sequential GPTQ with quantized inputs is a
separate variable).
4.2 Adaptive probing: screen on 2k tokens, confirm top and bottom ranks on the full set; cache activations at layer l: ~5×
cheaper Stage 1.
4.3 Missing Stage 3 baselines: uniform 3-bit GPTQ-g128 at 3.0; AWQ/SmoothQuant-scaled uniform; a weight-only rotation arm
(Hadamard + GPTQ, cheap at 0.6B); a continuous (entropy-constrained) allocation as the "no tiers" end.
4.4 The tier-count claim is never tested: add 2 / 3 / 4 tiers / continuous at one budget, same proxy, same quantizer, with a
committed prediction (from the Stage 2 histogram).
4.5 Group testing: random 5–10% subsets at 2 bits, a few hundred probes, sparse (log-)linear regression of ΔKL on membership:
per-unit effects for the heavy tail under approximate additivity, residual = non-additivity, end to end, ~500 probes, no proxy.
4.6 Super weights need no idx8 tier (1–6 scalars as exact exceptions at ~48 bits each); lm_head is ruled out by 3.1. Bound
the lossless lever on quantized formats: scales + zero points are 0.125–0.156 of 3–4.5 bpw (3–4%), and the gguf-compression
whole-file results (Q4_K_M 96.57%) already include them: ~3–5%.
4.7 Evaluation set: 256 × 256 tokens instead of 64 × 512 gives a better-behaved bootstrap at equal cost.
4.8 Positive controls at Stage 2: weight magnitude (≈ random in AWQ) and input-activation norm (good in AWQ) as proxies.
4.9 A sub-result even if fine granularity fails: arm (b) measured matrix-level allocation vs (f) llama.cpp's hand rules,
same granularity: "measured vs heuristic", gap (c)/(e); give it its own prediction.

## 5. Dismissed too quickly
5.1 (important) Input-column tiers: the strongest positive results (AWQ 1%, OWQ 0.15%, QUIK 256 columns) are column islands;
OWQ costs 1.5–3.5%; columns are permutable into dense tiers (down_proj columns are MLP hidden units; o_proj columns follow
heads; q/k/v/gate/up columns index the residual stream, and since outlier dimensions are fixed across layers, one global
permutation of the hidden dimension (embedding columns, norms, all residual matrices) makes a column island a dense split
with no sparse format). Columns belong in Stages 2/3 as a unit.
5.2 Three levels without a 2-bit tier: the negative evidence is for mixes with a 2-bit tier; Q4_K_M (Q4_K + Q6_K) and Q3_K_M
are three-level mixes in production. Test {3,4,6} at 4.0 and {2,3,4} at 3.0–3.5 separately; predict the 2-bit case loses
and the other ties or wins.
5.3 "Single path of n layers" survives as cheap measurements (teacher-forced block error; truncated-model KL at ~l/28 of a
probe).
5.4 Super-expert pinning: two probes; put it in Stage 4's predictions.

## Ten most important fixes, ranked
1. (blocking) One Stage 3 go rule, in one file, with a committed minimum effect size (e.g. KL ≤ 0.7 × the llama.cpp mix at
   equal bpw on both domains), and no undefined SliM-LLM-style arm unless implemented. (2.1, 3.3)
2. (blocking) Budgets on non-embedding bpw; tied embedding treated identically in every arm; budgets at the measured bpw of
   the llama.cpp files; idx8 on lm_head infeasible under total ≤ 4. (3.1, 3.2, 1.18)
3. (blocking/important) A tier-count sweep (2/3/4/continuous) at one budget: the author's actual claim. (4.4)
4. (important) Sensitivity at the operating point (from a uniform-3-bit background) as well as from BF16. (3.6)
5. (important) Compute accounting: 8k vs 65k tokens (8×), 420 decile probes, 39 Stage 3 configurations, GPU speed-up,
   H storage 1.76 GB, OLMoE Fisher memory 83 GB. (1.1, 1.2, 1.4, 1.5, 1.6, 2.2)
6. (important) Missing baselines: uniform 3-bit at 3.0, AWQ/SmoothQuant-scaled uniform, weight-only rotation; PTQ-only
   parity. (4.3, 3.14)
7. (important) Stratified deciles with a within-matrix shuffle; size/type control proxies and ranking per bit saved. (3.9, 3.7)
8. (important) The "no significant loss" examples are unreachable at 3–4 bpw: relative claim primary; Stage 0 go tied to the
   smallest effect to be ranked. (3.4, 3.5)
9. (important) Input-column tiers back in as a dense, permutable unit; correct "10–27%", "10% = 3 b/weight", "saturates".
   (5.1, 1.8, 1.12, 1.13)
10. (minor) 214× not 1000×; 0.027 not 0.05; CMPQ crossover in (1%, 10%); SqueezeLLM 0.33 vs 0.14; one scoped number for the
    attention share; the KL-resolution argument; the Q-Strata inference; "direct comparison" needs re-run accounting.
