# Review 4 of 4: hypotheses, alternatives and outcomes (2026-10-19)

**Provenance.** A Claude Code agent (Fable model), read-only, nothing run or posted. Read the repo's README and
research files and, for the author's assets, gguf-compression/README.md and RESULTS.md, idx8-kernels/README.md,
idx8-kernels/cuda/README.md, idx8-kernels/cuda/results/RESULTS_qwen3-14b.md, mantissa_compression/FINDINGS.md. Web papers
were read through WebFetch's extraction model: numbers close to verbatim but **not verified against the PDF**. Marks:
[v] the number also appears in this repo's literature files; [x] only from extraction; [mem] from memory.

Two asset facts from the author's own repos that the plan does not yet use:
- idx8 + 4-bit mantissa ("m4"): **7.83 bits/weight, +0.07% WikiText-2 PPL on Qwen3-14B**, better than per-channel INT8
  (+0.26%) and FP8 (+0.27%); m3 ≈ +0.49% (measured, `idx8-kernels/cuda/results/RESULTS_qwen3-14b.md`). A ready-made
  "8-bit tier" cheaper than Q8_0 (8.5 bpw) and apparently more accurate than INT8 (one model, PPL only; KL not measured).
- Q4_K codes have 3.86 bits of entropy out of 4, Q6_K 5.78 of 6, scales near full entropy (`gguf-compression/RESULTS.md`):
  fixed-rate block-scaled quantizers leave nothing for a post-hoc entropy coder. The gain from entropy coding exists only if
  the quantizer is redesigned for it (2A).

## 1. Steelman and stress test

Steelman: tiers are a discretised rate-distortion bit allocation. For groups with sensitivities s_i the RD-optimal rule is
b_i = b̄ + ½·log2(s_i / geometric-mean s) (reverse water-filling, textbook [mem]). With sensitivities spanning 10× the
optimal spread is ±1.66 bits, so three tiers two bits apart are coarse but not absurd. They can beat strong uniform
baselines only if all hold:
1. The sensitivity signal is validated (rank correlation to end-to-end KL ≥ 0.7, shuffled control flat) and stable across
   calibration domains.
2. The high tier is tiny (≤ 1% of weights, input-column or super-weight granularity) and its index cheap (structured
   columns, or an entropy-coded bitmap, 2B): ≤ 0.1–0.2 bpw.
3. Byte-exact equal size against llama.cpp imatrix mixes and GPTQ-g128 (not RTN), on ≥ 2 evaluation domains, same base
   quantizer, and the bottom tier is **not** scalar 2-bit.
4. The baseline is scalar (k-quants, GPTQ). Against rotation + VQ/TCQ at ≤ 2.5 bpw (QuIP#, AQLM, QTIP) a scalar mixed scheme
   is doomed: QTIP Table 1 [x] gives 2-bit Gaussian Lloyd-Max MSE 0.118 vs the distortion-rate bound 0.063 (2.7 dB ≈ 0.45
   bit/weight); no reallocation among scalar tiers recovers that, and uniform VQ formats lead every salience-based method by
   ≈ 2 PPL on Llama-2-70B [v].

Where it is doomed: moving a fraction f from 4 to 2 bits saves 2f bpw and pays for f/2 at 8 bits. With scalar quantizers
the 2-bit tier's error grows faster than the 8-bit tier's shrinks (CMPQ: > ~1% of channels at 2 bits loses at a 3-bit
average [v]; LWQ: three levels always worse than one at a 4-bit average [v]). "Parts at 2 bits without significant loss"
fails unless the 2-bit tier is itself rotated VQ/TCQ, and then the island is a small add-on to someone else's method. On a
0.6B model the 2-bit tier is more fragile still (an HF card reports mean KL 0.153 for 4-bit GPTQ on Qwen3-0.6B [x,
unverified] vs 0.028 for Q4_K_M on LLaMA-3-8B [v]).

| sub-hypothesis | rating | why |
|---|---|---|
| Granularity: input columns, ≤ 1% | promising (but known) | AWQ/OWQ/QUIK [v]; saturates at 0.1–1%; index cheap. Not new. |
| Granularity: a few scalars (super weights) | promising, free, tiny | 1–6 per model [v]; lossless island ≈ 0 bpw; gain measurable only at ≤ 3 bits. |
| Granularity: output rows / "neurons" | likely dead | SpQR Fig. 5 rows lose to unstructured [v]; probing infeasible [v]; MixLLM's 10%-rows-at-8-bit ties W4A8 at equal bits (6.50 vs 6.54) [v]. |
| Granularity: MLP hidden units / heads (permutable tiers) | uncertain | no comparison under one quantizer; kernel-friendly; gap (c). Expected gain small (hypothesis: within 0.05 PPL-equivalent at 4 bpw). |
| Granularity: matrix / tensor type | promising but shipped | Q4_K_M keeps attn_v/ffn_down at Q6_K; CVXQ (2409.02026) and Radio (2505.03031) allocate per matrix by rate-distortion [x]. Beating that needs within-matrix allocation. |
| 3 tiers with a 2-bit floor | likely dead | CMPQ, LWQ [v]; QTIP Table 1 gap [x]. |
| 2 tiers (4-bit + ≤ 1% high) | uncertain | vs GPTQ-g128 at ~4.25 b ≤ 0.03 PPL (SqueezeLLM) [v]; at 3.24 b −0.14 [v]; needs a noise floor ≥ 10× below. |
| Continuous allocation (variable rate) | promising | 2A; tiers become unnecessary. |
| Lossless (idx8, 10.84 bpw) top tier vs 8-bit | likely dead, except super weights | 2.3 bpw × fraction for a KL difference Q8_0 puts at 0.00136 [v]; m4 (7.83 bpw) beat INT8 on 14B [measured]. Right comparison: m4/m3 vs Q8_0/Q6_K. |
| MoE: per-linear by loss/KL | promising but crowded | MxMoE, Q-Strata, GEMQ, AlphaQ [v]; Q-Strata 23–89 GPU-h per model [v]. |
| MoE: frequency as signal | dead | worse than random (NAEE), worse than uniform on Qwen3-30B (GEMQ/AlphaQ) [v]. |

## 2. Alternatives and complements

**2A. Entropy-constrained (variable-rate) scalar quantization + the idx8-style coder and decoder. Best fit to the assets.**
- Evidence: NWC (2510.11234, §5.1, Fig. 6) [x]: ECSQ "stays close to the Shannon limit across all sources and rates";
  fixed-rate SQ/VQ/TCQ gaps widen with rate, advantage pronounced at ≥ 4 bits. HyperQuant (2606.23406) [x, abstract/HF
  page]: Rice coding of lattice indices recovers 0.6–0.8 dB at 4 bps over a finite codebook; an unbounded lattice with
  variable-length codes adds 0.36–1.79 dB; weights at 4 bps +3.8% PPL vs HIGGS +6.4%, at 3 bps +22.1% vs +33%
  (Llama-3.1-8B). EntroLLM (2505.02380, Table 2) [x]: tensor-level quantization makes codes spiky; Huffman saves 2.1–2.6
  bits at 8-bit and 2.4–2.6 at 4-bit (accuracy evidence thin, unverified). "The Great Inversion" (2608.25188) [x, abstract]:
  shared-scale grouped quantization rewards flattening (k-quants: 3.86/4 bits of entropy, measured in gguf-compression),
  allocation-flexible coding rewards concentration. Textbook [mem]: uniform ECSQ within 0.255 bit of R(D) at high rate
  (Gish–Pierce 1968).
- Expected gain (estimate): 1.0–2.6 dB from HyperQuant's two components at 6.02 dB/bit ⇒ **0.16–0.43 bit/weight at equal
  weight distortion**: a Q4_K-class file 4–10% smaller at equal activation-weighted MSE, or lower KL at equal size.
  Conservative prediction: ≥ 0.2 bpw at 3–5 bpw; near 2 bpw the scalar gap to R(D) stays (QTIP Table 1) and VQ wins.
- Cost: CPU only, 2–4 days: uniform-threshold quantizer with per-channel (or per-tensor) scale, fine step and deadzone,
  imatrix-weighted; Huffman or ANS over the codes with the idx8 block index; dequantize-to-BF16 for evaluation. A decoder
  later in idx8-kernels. HyperQuant and NWC (`parda21/NWC`) have GPU decoders: novelty is the k-quant-compatible,
  byte-exact, open variant, not the idea.
- It absorbs the original hypothesis: with a Lagrangian λ the rate per block/column/expert follows sensitivity
  continuously; tiers are no longer a design choice and the allocation is exact in bytes.
- First falsifiable experiment: Qwen3-0.6B-Base, every linear: curve (bpw incl. scales + index, activation-weighted MSE)
  for Q3_K/Q4_K/Q6_K-style fixed rate vs ECSQ at matched scale granularity. Prediction: ECSQ ≥ 0.2 bpw cheaper at equal
  weighted MSE on ≥ 90% of matrices at 3–5 bpw; fail if < 0.1 on the median matrix. Then end-to-end: KL vs llama.cpp
  imatrix Q4_K_M/Q3_K_M at equal total bytes on two domains.

**2B. Lossless coding of the sparse-outlier index (and values).** SpQR stores 16-bit value + 16-bit index per outlier
(32 bits) [v]; the information cost of a random 1% mask is H(0.01) = 0.081 bit/weight vs 0.16 at 16 bits per index
(computed). Values 16 → ~10.8 (idx8 lossless) or ~7.8 (m4). Gain (computed): per 1% of outliers 0.32 → 0.19 bpw (lossless
values) or ~0.16 (m4), i.e. 0.13–0.16 bpw per 1%; at SpQR's optimum 0.2–0.5%: **0.03–0.08 bpw**. Exact, cheap, small: a
component, not a result. Cost: hours. First experiment: real OWQ/SpQR-style masks on Qwen3-0.6B, index entropy vs 16 bits.

**2C. Lossless coding of scales and zero points.** Measured by the author: Q4_K metadata entropy 0.397 vs 0.409 coded bpw;
Q6_K 8-bit scales 7.17–7.64 bits of entropy; FP16 d/dmin 0.035 bpw (`gguf-compression/RESULTS.md`). Ceiling ≈ 0.05 bpw
(~1%). **Likely dead** standalone; part of 2A's accounting only.

**2D. The "8-bit tier" as idx8-m4 / m3 instead of Q8_0 / Q6_K (lossless only for super weights).** m4 7.83 bpw +0.07% PPL
vs INT8 +0.26% on Qwen3-14B (measured, one model, PPL only); Q8_0 8.5 bpw KLD 0.00136, Q6_K 6.56 bpw KLD 0.0055 on
LLaMA-3-8B [v]. m3 (+0.49% PPL, ≈ 6.8 bpw, estimate) vs Q6_K is the open contest. Gain (estimate): on the protected 5–8%,
0.67 bpw × fraction ≈ 0.03–0.05 bpw of the average, plus a (hypothesised) lower KL than INT8-type tiers. Reuses `m4.py`;
decides the plan's top-tier question. Cost 1–2 days CPU. First experiment: Qwen3-0.6B and one 1–4B model, KL and bpw for
{Q8_0, Q6_K, m4, m3, lossless idx8} on all linears and on llama.cpp's "protected" tensors only. Prediction: KL(m4) <
KL(Q8_0) at 0.67 bpw less; KL(m3) vs KL(Q6_K) undecided.

**2E. Rotation (RHT) + a small high-precision island, weight-only, 2–3 bits.** ResQ for W4A4 only [v]; QuIP# §2.3: FP16
outliers hurt after incoherence [v]; after RHT weights are ≈ iid Gaussian (QTIP §2.1) [x], so no outliers are left to
island; the island would have to be chosen by output-side sensitivity, never measured. **Uncertain, likely small**
(hypothesis: ≤ 0.1 PPL at 3 bpw on a 7B model). First experiment: Qwen3-0.6B, RHT + RTN 3-bit g128 vs same + 1% columns at
8 bits at equal bpw, two domains.

**2F. MoE-specific.** Expert delta coding: D²-MoE (2502.17298) [x] measures inter-expert cosine similarity 0.3–0.5 on
Mixtral/Phi-3.5/DeepSeek, so a lossless delta keeps ≥ 50% of the expert's energy (estimate): **lossless delta coding is
dead**; lossy low-rank delta (D²-MoE, 2510.02345, LorExperts 2608.07814) is crowded and GPU-heavy. Per-linear allocation is
crowded in 2026. What fits: the RD/ECSQ framing (2A) applied to the expert bank (λ gives rarely used or insensitive experts
fewer bits), where GGUF's one type per merged expert tensor no longer matters. Test on granite-3.1-1b-a400m only after 2A
is positive on dense. Lossless non-expert tier: 0.57–0.77 bpw of the average at 10.84 bpw [v], ~0.4–0.5 with m4 (estimate);
worth it only if Q8 measurably hurts attention/router, which the MoE papers do not suggest (GEMQ Table 19: attention 8-bit
4.81 vs 4-bit 4.97 [v]). Likely dead; router at 16 bits is free (≤ 0.06%).

**2G. Lossy + idx8 joint code.** Coding the exponent with the kept mantissa bits gains ≈ 0.07 bpw (mantissa_compression,
measured for the top 2–3 bits); for m4 about 0.05–0.1 bpw (estimate). Marginal; fold into 2D.

## 3. Possible outcomes
- **Positive on 2A:** a variable-rate, byte-exact, GGUF-granularity format with a measured KL-vs-bpw curve on 2–3 small
  models and later a batch-1 GPU decoder. A tool plus a findings doc; novelty implementation-level (HyperQuant/NWC exist).
- **Negative on tiers** (expected for the 2-bit floor and the lossless tier): a short negative-result note with byte-exact
  accounting against imatrix mixes; modest value; the "lossless vs 8-bit tier" negative and m4-vs-Q8 would be new, small.
- **Mixed** (most likely, hypothesis): ≤ 1% input-column islands help a little at 3 bpw and nothing at 4; the 2-bit tier
  loses; m4 beats Q8_0 as the top tier. Value: the harness and the controlled granularity curve (gap (c)).
- Most valuable reachable in round 1: the harness + the ECSQ-vs-fixed-rate curve on Qwen3-0.6B, both CPU-only.

## 4. Ranked recommendation for round 1
1. **2A, ECSQ / variable rate vs k-quant fixed rate** (storage-only first): largest expected gain (0.16–0.43 bpw,
   estimate), uses the entropy-coding and index assets, makes tiers unnecessary, a decoder path exists. Prediction: ≥ 0.2
   bpw at equal weighted MSE at 3–5 bpw.
2. **2D (+2B), the top-tier contest:** m4 / m3 / Q8_0 / Q6_K / lossless idx8 at equal bytes by KL, plus entropy-coded
   outlier index. Cheapest; decides open decision 5 with data.
3. **The minimal tier test:** matrix level + ≤ 1% input-column island at 3.0 and 4.0 bpw, same quantizer, vs llama.cpp
   imatrix and GPTQ-g128 at equal bytes, with random/inverted/shuffled controls; the 2-bit floor as one arm with a
   committed prediction that it loses. Skip neuron-level search and MoE in round 1.
Before any of them: Stage 0 (harness, noise floor, byte-exact bpw with mutants, two domains); decide total vs
non-embedding bpw before the first number (embedding is 26% of Qwen3-0.6B).

## Verification status of web sources
Via extraction only (check before citing anywhere, NORMS 2.5): HyperQuant 2606.23406 (abstract, HF papers page); NWC
2510.11234 (HTML §5.1; Fig. 6 numbers not in text); QTIP 2406.11235 (HTML, Table 1; its Table 5 Llama-2-7B AQLM value came
out as 5.33, which looks wrong: do not use); EntroLLM 2505.02380 (HTML Table 2); D²-MoE 2502.17298 (HTML Figs. 1–2, Tables
2, 6); 2510.02345 (abstract); LorExperts 2608.07814 (alphaxiv summary only); CVXQ 2409.02026 and Radio 2505.03031 (PDF
extraction; tables not read); survey 2510.16805 (found, not read). From memory, not verified: reverse water-filling rule;
Gish–Pierce 0.255-bit ECSQ gap; Lloyd-Max 2-bit Gaussian 9.30 dB.
