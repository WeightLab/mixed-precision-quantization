# Review 3 of 4: methodology, tests and a round-1 plan (2026-10-19)

**Provenance.** A Claude Code agent (Fable model), read-only. Read README.md, NORMS.md and research/*.md. Checked on the web
that day: Qwen3-0.6B-Base and SmolLM2-135M `config.json`; llama.cpp `tools/perplexity/README.md`,
`tools/quantize/README.md`, `common/arg.cpp`; GPTQModel README (7.7.0-dev); HQQ README; `wikimedia/wikipedia` dataset card.
In-house code looked at: `gguf-compression/kquants.py` (Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/TQ2_0 layouts; reusable for GGUF bpw
accounting and dequantization). Every time and cost is an **estimate** unless marked measured. The synthesis that adopts
or changes this plan is `../PLAN_ROUND1.md`.

Model facts (from the fetched config): 28 layers; per layer q 1024×2048, k 1024×1024, v 1024×1024, o 2048×1024,
gate/up/down 1024×3072 = 15,728,640 linear weights; 196 linear matrices, 440,401,920 non-embedding linear weights;
embedding 151,936×1024 = 155,582,464 (26.1%), tied; 86,016 MLP hidden units; 344,064 output rows; 8 KV groups per layer.

## 1. Stages: keep, cut, merge, reorder
| Stage | Round 1 | Why |
|---|---|---|
| 0 harness, baselines, noise floor | keep, shrink: tools on the i3 with SmolLM2-135M; Qwen3-0.6B noise floor and baseline curve in the first GPU session | the laptop is not always on; a 24 GB GPU does the baseline curve in minutes (~0.1 USD) |
| 1 matrix probes, proxy validation, additivity | keep; merge with 2 into one GPU session (A); proxies computed on CPU before it | one calibration pass on CPU; end-to-end probes on GPU; one session, one log |
| 2 fine proxies, deciles, stability | keep deciles and the histogram; defer calibration-seed stability; keep the free two-domain check | deciles do not need additivity |
| 3 equal-bpw allocation vs baselines | keep: the kill test, in session A right after the probes; session B as buffer. Two budgets, 3.15 and 4.16 non-embedding bpw (the bpw of uniform 3- and 4-bit RTN g128), so uniform at exactly equal size exists. RTN g128 the fixed allocation quantizer; GPTQ, HQQ baselines only | the hypothesis is about allocation (NORMS 2.3); GPTQ per configuration costs an hour on CPU and adds a calibration confound |
| 4 MoE | cut from round 1 | first show the effect where tools are cheapest |
| 5 packing / runtime | cut, except the byte-exact serializer needed for bpw | |
| rotation / entropy-constrained / sparse islands | cut from round 1; round-2 pivots | |

Round 1 decides: (a) whether a sensitivity-ordered 3-tier allocation beats uniform RTN and llama.cpp's imatrix mix at equal
size (H1, H1b); (b) whether the signal is real (H2); (c) whether cheap proxies predict end-to-end KL (H3); (d) whether a
2-bit tier is usable (H5); (e) lossless vs 8-bit top tier (H7); (f) tiered vs continuous sensitivity (H6). Waits for round
2: stronger quantizers, sub-1% sparse islands, seed stability, kernels, MoE, a third domain as a criterion, entropy coding.

## 2. Hypotheses (refuting measurement and threshold)
Notation: KL = mean over scored tokens of KL(P_ref ‖ P_q) in nats, P_ref = BF16 weights with fp32 compute. U_b = KL of
uniform RTN g128 at b bits (all 196 linears; embedding fixed at 8-bit RTN g128 in every configuration). CIs: 95% paired
bootstrap over sequences, 2,000 resamples, per domain. Both domains = E1 (English) and E2 (Catalan).

Noise-floor basis (llama.cpp measurement, LLaMA-3-8B, WikiText-2; scored tokens estimated from "37 GiB" / (128,256 × 2 B)
≈ 1.55×10⁵): Q4_K_M KLD 0.031273 ± 0.000238 → per-token SD ≈ 0.094, coefficient of variation (CoV) ≈ 3.0; Q8_0 0.001355 ±
0.000006 → CoV ≈ 1.7; Q3_K_M (imatrix) 0.084358 ± 0.000588 → CoV ≈ 2.7. Planning CoV 3 per token. With 512-token sequences
and a design effect of 3 (hypothesis, measured in T9), the per-sequence SD of a paired KL difference ≈ 0.25 μ (planning) to
0.33 μ (worst). At n = 128 sequences per domain the 95% CI half-width on a paired ratio ≈ 4.3–5.7%: thresholds ≥ 10% are
resolvable with margin.

| ID | Hypothesis | Measurement | Confirmed if | Refuted if |
|---|---|---|---|---|
| H1 | At equal non-embedding bpw the sensitivity-ordered 3-tier RTN allocation has clearly lower KL than uniform RTN g128 | r = KL(alloc)/U_b at B₃ = 3.148 and B₄ = 4.156 bpw, tiers {8,4,2} (and {8,4,3} at B₃), matrix granularity from measured ΔKL, plus finer granularity from proxies if H3 holds | r ≤ 0.75, CI upper < 0.90, both domains | CI lower ≥ 0.90 on either domain; between: mixed |
| H1b | The allocation beats llama.cpp's imatrix k-quant mix at matching bpw (±0.05), best configuration of each | KL vs Q3_K_S/Q3_K_M/IQ3_XXS/IQ3_S or Q4_K_S/IQ4_XS (imatrix from C1, embedding q8_0), Pareto plot | ≥ 10% below the llama.cpp log-linear interpolation, CI excludes 0, both domains | above or within 10% on either domain |
| H2 | inverted > random > sensitivity | sensitivity vs 5 random (same bpw ± 0.01) vs inverted | KL(sens) ≤ 0.9 × min KL(random), non-overlapping CIs, KL(inverted) ≥ 1.1 × max KL(random) | KL(sens) CI overlaps a random seed's; then H1 is uninterpretable and the tools suspect |
| H3 | the activation-weighted proxy ranks matrices as end-to-end KL does | Spearman ρ, proxy P1 (δHδᵀ) vs measured single-matrix ΔKL (196 at 3 bits; also 2, 4), CI over matrices; magnitude P3 as control | ρ ≥ 0.7 (CI lower ≥ 0.5) on E1 and E2; ρ(P3) < ρ(P1) | ρ < 0.5 → matrix granularity only |
| H4 | effects add at 4 bits, not at 2 | 30 random pairs, 10 sets of 10: R = ΔKL(set)/Σ singles | 4 bits: median R in [0.7, 1.3] | outside at 4 bits → one-shot allocation misspecified; greedy with re-measurement in round 2 |
| H5 | the least sensitive weights tolerate 2 bits | lowest decile (10% of non-embedding weights) at 2 bits, rest BF16: ΔKL₂,low | ≤ 0.5 × U₄ both domains | > 0.5 × U₄ → no 2-bit tier can win at B₄; at B₃ the 2-bit share is ~60% (0.05×8.19 + 0.35×4.156 + 0.60×2.141 = 3.15), so {8,4,2} at B₃ is refuted a priori; only {8,4,3} runs |
| H6 | sensitivity is heavy-tailed and continuous, not clustered | share of Σ singles (4 bits) in the top 5% of weights; histogram of log(ΔKL per weight); Hartigan dip test | top 5% ≥ 50% and dip p > 0.05 → no natural 3 levels | top 5% < 25% → flat; dip p < 0.05 → clusters, "3 levels" supported |
| H7 | 8-bit top tier costs nothing measurable | top 5% at BF16 vs 8-bit RTN g128: ΔKL₈ on an fp32 reference subset | \|ΔKL₈\| ≤ 0.1 × KL(top@16), CI includes 0 | ≥ 0.1 with CI excluding 0 → lossless tier justified; cost 5% × (bpw_idx8 − 8.19) ≈ 0.15 bpw (idx8 measured in T4b) |
| H8 | the English ranking holds for Catalan | Spearman of P1 ranks from C1 vs C2; top-5% Jaccard | ρ ≥ 0.7, Jaccard ≥ 0.6 | ρ < 0.7 → domain-specific; one extra C2-derived allocation on E2 |

The agent's own predictions (for the author to adopt or replace): H1 refuted at B₃ with {8,4,2}, mixed at B₄ (r ≈
0.8–0.95); H1b refuted; H2 confirmed; H3 ρ ≈ 0.75 at 3 bits, lower at 2; H4 additive at 4 bits, R > 1.3 at 2 bits; H5
refuted on 0.6B (ΔKL₂,low ≈ U₄); H6 heavy-tailed, no dip; H7 confirmed; H8 ρ ≈ 0.8.

## 3. Work breakdown
Conventions: every task writes `results/<machine>/<task>/` with `env_info.json` (date, commit, command line, machine, GPU,
driver, library versions), full logs via `tee`; tests in `tests/`, each with its mutant(s) shown failing, recorded in
`tests/MUTANTS.md`. Machines: i3 (SmolLM2-135M only: fp32 540 MB + logits 100 MB per sequence; Qwen3-0.6B fp32 2.4 GB +
311 MB logits + torch does not fit reliably), laptop (14 GB: Qwen3-0.6B fp32; Fisher ~8 GB), GPU (rented 24 GB, 0.4 USD/h).
Dev model: HuggingFaceTB/SmolLM2-135M (30 layers, hidden 576, 9/3 heads, vocab 49,152, tied). Throughput (estimates):
laptop 100 GFLOP/s → Qwen3-0.6B ≈ 84 tok/s → 128×512 tokens ≈ 13 min; 24 GB GPU bf16 ≥ 5,000 tok/s → 13 s (T9 measures).

**Wave 0 (CPU, parallel, 0 USD).**
- **T1 Data** (i3): token ids [n_seq, 512] for C1, C1′ (two disjoint windows of WikiText-2 raw train), C2 (Catalan
  Wikipedia `wikimedia/wikipedia` 20231101.ca, fixed article index ranges), E1 (WikiText-2 raw test, 128 × 512 after a fixed
  offset), E2 (Catalan, disjoint articles), E3 (CPython stdlib `Lib/*.py`, 64 × 512, informational); `data/manifest.json`
  with sources, sha256, tokenizer revision. Tests: no 32-token window shared between any C and any E set (mutant: copy an E1
  sequence into C1 → fails); shapes/dtype; decode(encode) round trip; manifest sha256 (mutant: flip one token → fails). 1 h.
- **T2 KL harness** (i3, SmolLM2): per-token KL, top-1 agreement, CE of both, summary with CI and conditions; all positions
  but the first; reference computed live (no logit storage). Tests: KL(P,P) = 0 exactly; one weight × 1.01 gives KL > 0 and
  × 1.10 more; argument-swap mutant caught by an asymmetric synthetic pair checked against `scipy.special.rel_entr`;
  per-token KL ≥ −1e-6; top-1 on constructed logits with known 70% agreement; bootstrap coverage ≥ 93% in 100 repetitions on
  synthetic data and power check; unpaired-resampling mutant fails on correlated data; byte-identical reruns on CPU. 1 day.
- **T3 Quantizer** (i3): RTN asymmetric per group of g along the input dimension, b ∈ {2,3,4,8,16}, per-row, per-hidden-unit
  and per-head-group bit maps by permutation into contiguous tiers; dequant. Tests: error ≤ scale/2 + 1 ulp (floor mutant
  fails); codes in range; b = 16 exact; idempotence; group off-by-one mutant; rows at 16 exact, rows at 2 ≤ 4 values per
  group; permuted tiers equal the row map after un-permuting (wrong inverse mutant); planted-outlier column test. 0.5 day.
- **T4 Serializer and bpw** (i3): one container (header JSON, bit-packed codes, fp16 scales, b-bit zeros, 2-bit tier map);
  `bpw.py` → bytes, bpw_total, bpw_nonemb, breakdown. Reference values: RTN g128 asym 2 → 2.1406, 3 → 3.1484, 4 → 4.1563,
  8 → 8.1875 (b + (16 + b)/128); per-row 2-bit map on 1024-wide rows 0.00195 bpw; per 128-unit block 0.00065. Tests: bpw ==
  8 × file size / N (omit-scales and omit-map mutants fail); pack/unpack bit-exact; GGUF cross-check via `gguf.GGUFReader`
  against gguf-compression's Llama-3.2-1B files. **T4b**: idx8 bits/weight of the most sensitive and of random matrices
  (existing idx8 code); the "≈ 11.2 bpw" is an estimate until this runs. 1 day.
- **T5 Proxies** (laptop for Qwen3-0.6B, i3 for SmolLM2; or inside session A): P1 activation-weighted error δHδᵀ with H =
  XXᵀ/n from forward hooks on C1 (4 distinct H per layer: 3×1024² + 3072² floats = 50 MB per layer, 1.4 GB fp32; diagonal
  variant for the i3), per matrix / row / hidden-unit block / KV group, at b ∈ {2,3,4}; P3 control ‖δ‖²; P2 Fisher diagonal
  (model's own sampled labels, per sequence, ~8 GB, laptop only, optional); P4 output-weighted (optional). Tests: hook H ==
  X.T @ X / n on a toy (output-hook mutant fails); planted outlier ranked first; identity-H mutant gives P3's ranking;
  Fisher finite-difference check; per-row sums equal the matrix total. ~2 h on the laptop.
- **T6 Allocation solver** (i3): minimise Σ s_u(b_u) under the byte budget (map included); exact MILP (`scipy.optimize.milp`)
  for ≤ ~700 units, greedy by marginal cost per bit for 344k rows (checked against MILP); random(seed) and inverted at the
  same budget. Tests: budget respected and tight (no-constraint mutant); hand-computed 3-unit optimum (maximise mutant);
  monotone in budget; random/inverted within 0.01 bpw (budget-ignoring mutant); greedy within 1% of MILP. 0.5 day.
- **T7 llama.cpp baselines** (build on i3, run in session A): pinned commit; `convert_hf_to_gguf.py --outtype bf16`;
  `llama-imatrix -f C1.txt -c 512 --chunks 128`; `llama-quantize --imatrix … --token-embedding-type q8_0
  --output-tensor-type q8_0 … <T>` for Q2_K, Q3_K_S/M/L, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K_S, Q4_K_M, Q5_K_M, Q6_K, Q8_0, each
  also without imatrix and with `--pure`; `llama-perplexity --kl-divergence-base/--kl-divergence` as a cross-check only.
  Primary numbers from **our harness on dequantized GGUF weights** (`gguf.GGUFReader` + `gguf.quants.dequantize`), same
  tokens, same code. llama.cpp's KLD has a floor of 0.000551 (uint16 logit storage, its "f16" row), 0.4× Q8_0's KLD, so it
  cannot resolve H7. Tests: `gguf.quants` Q8_0 == `kquants.py` dequant bit-exact; bpw from tensor types matches file size
  minus header; our KL on Q4_K_M vs llama.cpp's within 3 SE after its floor.
- **T8 GPTQ and HQQ** (dev on i3, run in A): own GPTQ Algorithm 1 (2210.17323 §4; block 128, damp 0.01, g128, no act-order)
  from T5's H, validated against GPTQModel (`QuantizeConfig(bits=b, group_size=128, desc_act=False, sym=True)`) on one
  matrix within 1e-3 relative; GPTQModel's `dynamic` per-module override noted for round 2 (its checkpoints run in HF
  "minus `dynamic`"). HQQ `BaseQuantizeConfig(nbits=b, group_size=128)`, `dequantize()`; bpw from serialized scale/zero
  tensors. Tests: GPTQ with H = I equals RTN (wrong Cholesky orientation mutant); GPTQ error ≤ RTN on every SmolLM2 matrix
  (no-feedback mutant).
- **T9 Noise floor and throughput**: KL(fp32 ‖ bf16 compute) (prediction ≈ 2.5e-5); 1 vs 4 threads; GPU vs CPU; GPU
  determinism with TF32 off (TF32-on mutant must show KL ≠ 0); per-sequence SD and design effect from RTN g128 vs g64; CI
  half-width vs n ∈ {16, 32, 64, 128}; tokens/s per machine.
- **T10 Predictions**: `PREDICTIONS.md`, committed before session A; a second commit before session B.

**Wave 1, GPU session A** (24 GB, ~3 h, ~1.2 USD; `pod/session_a.sh`, `tee`, rsync every 10 min, ALL DONE, end-watcher).
- **T11 Baseline curve**: BF16; RTN b ∈ {2,3,4,8} × g ∈ {32,64,128,256}; GPTQ g128 b ∈ {2,3,4}; HQQ g128 b ∈ {2,3,4,8};
  12 llama.cpp types × {imatrix, none}; E1, E2, E3; embedding alone at 4 and 8 bits. ~15 min plus quantization.
- **T12 Single-matrix probes and additivity**: 196 × {2,3,4}, rest BF16, on 16 × 512 tokens of E1 and E2; top 20 at 4 bits
  re-run on full E1; 30 pairs + 10 sets of 10 at 2 and 4 bits. ~25–40 min.
- **T13 Deciles**: per granularity (matrix, KV group, 128-unit hidden block, output row) and proxy, decile k at {2,4} bits,
  plus a shuffled control; 16 × 512 tokens, E1 and E2. ~200 probes, ~10 min.
- **T14a First allocations**: B₃ and B₄, tiers {8,4,2} and {8,4,3}, matrix granularity from measured ΔKL; sensitivity,
  random × 5, inverted; top tier 16 vs 8 (H7, 16-sequence fp32 full-vocabulary reference subset in RAM); finer allocation
  only if the in-session ρ ≥ 0.7 (logged either way). ~10 min plus packing.

**Wave 2.** T15 analysis (verdicts H1–H8, Pareto data, correlations, deciles, histogram and dip test, additivity, the
prediction-vs-result table); T16 session B (~2 h, ~0.8 USD, predictions first; revised configurations, n = 256 where a CI
straddles); T17 write-up with scope and failures kept.

Dependencies: wave 0 tasks are independent (T1 → T2, T3 → T4/T5/T6) and can go to separate agents; session A needs T1–T10;
T15 → predictions → T16 → T17. Wall time ≈ 1 week; GPU ≈ 2–3 USD (budget 5 with margin). No H200.

## 4. Evaluation protocol
- Splits: C1, C1′ (WikiText-2 train), C2 (Catalan Wikipedia): 128 × 512 each; E1 (WikiText-2 test), E2 (Catalan, disjoint
  articles): 128 × 512 = 65,536 tokens each; E3 code 64 × 512, informational. Disjointness by 32-token hashing.
- Reference: BF16 weights of Qwen/Qwen3-0.6B-Base at a pinned revision, fp32 compute, TF32 off, fixed batch size, attention
  mode recorded.
- Per token: KL_t; top-1 flip; ΔCE. Reported: mean KL (primary), 99th-percentile KL, flip rate, mean ΔCE. Per-token arrays
  saved in fp32 (gzip or LFS), never rounded.
- Paired bootstrap over sequences, 2,000 resamples, fixed seed; difference and ratio of means; percentile 95% CI.
- Power: n = 7.85 (SD/δμ)²; planning SD: δ = 0.05 → 196, 0.10 → 49, 0.20 → 13 sequences; worst case δ = 0.10 → 86,
  0.05 → 342. Choice: 128 per domain (δ ≈ 7–9% at power 0.8). Single-matrix probes on 16 sequences (SE ≈ 6%). If the
  measured SD exceeds 0.33 μ, session B uses 256.
- Reference storage: none on GPU (reference recomputed, ~13 s per domain); full fp32 log-probs would be 39.8 GB per domain.
  For H7, a 16-sequence fp32 full-vocabulary subset (4.98 GB) in RAM, sha256 recorded. Top-K truncation not used (no useful
  bound on the tail term).
- bpw: bpw_total = 8 × file bytes / 595,984,384 (+ norms); bpw_nonemb = 8 × (file bytes − embedding bytes) / 440,401,920.
  Claims use bpw_nonemb with the embedding fixed at 8-bit RTN g128 (8.1875) everywhere, llama.cpp included
  (`--token-embedding-type q8_0`). All metadata counted.

## 5. Baselines (all scored by the same harness on the same tokens)
| Baseline | Tool | Configuration | bpw_nonemb |
|---|---|---|---|
| RTN g128 asym | own (T3) | b ∈ {2,3,4,8}; g32/64/256 for the curve | 2.1406 / 3.1484 / 4.1563 / 8.1875 |
| GPTQ g128 | own port validated vs GPTQModel 7.7.0-dev | b ∈ {2,3,4}, sym, no act-order, damp 0.01 | as RTN |
| HQQ g128 | `pip install hqq` (version recorded) | b ∈ {2,3,4,8} | from serialized tensors |
| llama.cpp k-quants, ± imatrix, `--pure` | pinned commit | Q2_K … Q8_0 as in T7 | measured from tensor types; Llama-3.1-8B reference values (quantize README): Q2_K 3.1593, Q3_K_S 3.6429, Q3_K_M 3.9960, IQ3_XXS 3.2548, IQ3_S 3.6606, IQ4_XS 4.4597, Q4_K_M 4.8944, Q6_K 6.5633, Q8_0 8.5008 (Qwen3-0.6B's differ; measured, not copied) |
| llama.cpp cross-check | `llama-perplexity` KLD | Q8_0, Q4_K_M, Q3_K_M | only at ≥ Q4 level (floor 0.000551) |
| random / inverted | own (T6) | same tiers and budget, 5 seeds | within 0.01 |
Equal size: budgets at the exact bpw of uniform RTN 3- and 4-bit; llama.cpp and HQQ compared on the Pareto plot (log-linear
interpolation between the two nearest points, or the nearest within 0.05 bpw); ratios as KL_alloc / KL_baseline;
llama.cpp/HQQ comparisons are "best configuration of each", RTN like-for-like.

## 6. Decision tree after round 1
1. Positive (H1 both budgets, H2, H1b, both domains): round 2 with GPTQ as the allocation quantizer; permuted hidden-unit
   tiers as dense tensors, size and speed; a rotation baseline; MoE (granite-3.1-1b-a400m, then OLMoE-1B-7B).
2. Positive vs RTN only: sensitivity-driven per-tensor k-quant types via `llama-quantize --tensor-type` vs llama.cpp's mix;
   MoE only if that wins.
3. Positive at B₄, negative at B₃ (H5 refuted): tiers {8,4,3}; budgets 3.5 and 3.15 with {8,4,3} and {8,3,2} at ≤ 1% 2-bit;
   entropy-constrained 3-bit.
4. Negative but H2 holds: uniform b-bit + a sparse island ≤ 1% (per weight or input column), every byte counted, with the
   project's coders on the island's values and index; idx8-coded vs fp16 vs no island at equal size. Dense only.
5. Negative and H2 fails: re-run mutants and T9; if the tools pass, repeat T12/T14a once on Qwen3-1.7B; if still negative,
   write the negative result and stop the line.
6. Inconclusive: session B with 256 sequences; if still straddling, report the bound and treat as negative for MoE.
7. Mixed across domains (H8 refuted): allocations from C1 ∪ C2 and from C2; MoE decision waits.

## 7. Risks
0.6B fragile at 2 bits (probe 2/3/4; H5 decides; {8,4,3} always run; report the distribution); calibration/evaluation
leakage (T1 hashing test); laptop off (nothing critical needs it); session lost (one script, tee, rsync, ALL DONE,
watcher; dry run on SmolLM2 on CPU first); GPU nondeterminism (TF32 off; T9 (d)); tool drift (pins, command lines in the
script); bit-accounting disputes (bytes on disk, both definitions, embedding fixed, mutants); llama.cpp KLD floor (our fp32
harness primary); proxy fails (H1 at matrix granularity does not need proxies); non-additivity (realised vs Σ singles
always reported; deciles additivity-free); i3 memory (SmolLM2 only); result size (gzip/LFS); over-claiming (every claim
scoped); Catalan tokenization (ratios within domain, paired).

Decisions left to the author before T10: adopt or replace the numeric predictions; Catalan as E2 (code as E3) and RTN as
the fixed quantizer; the two budgets (3.148 and 4.156 bpw_nonemb) and tier sets ({8,4,2}, {8,4,3}, top tier 16 vs 8);
whether the Fisher proxy (laptop only) is in round 1.
