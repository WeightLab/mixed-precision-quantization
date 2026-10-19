# Predictions, round 1

Written 2026-10-19, before any experiment of this repository has run (only literature reading and planning so far),
committed on their own (NORMS 3.1). Never edited after a result; the check goes below each section, dated, misses kept.
Plan and hypothesis definitions: `research/PLAN_ROUND1.md` §1.

## Decisions taken before the predictions (2026-10-19)
- The author fixed the H1 effect size at **0.75** ("clearly lower" = KL at most 0.75 × uniform at equal size); "if needed,
  we measure later".
- The author asked to start everything and work unattended. The other open decisions were taken by Claude Code with the
  defaults the plan proposed: second evaluation domain **Catalan** (code as an informational third domain); fixed
  allocation quantizer **RTN g128, asymmetric**; evaluation sets of **128 sequences × 512 tokens**; track B (variable rate)
  **runs in round 1**; the Fisher proxy runs **only if** the laptop is reachable (otherwise recorded as not run);
  a rented GPU is used only when the author rents one (Claude Code does not rent, pay or create accounts); until then the
  experiments run on the CPU of the development box, at the scale it allows, stated with each result.

## Predictions (hypotheses; Qwen3-0.6B-Base; budgets in non-embedding bpw; embedding fixed at 8-bit RTN g128)
- **H1** (tiers vs uniform RTN at equal bpw). At B₃ = 3.148 bpw with tiers {8,4,2}: refuted (ratio KL(alloc)/KL(uniform)
  ≥ 0.90). At B₃ with {8,4,3} and at B₄ = 4.156 bpw: mixed, ratio between 0.80 and 0.95. Not confirmed (≤ 0.75) anywhere.
- **H1b** (vs llama.cpp imatrix mix at its measured bpw): refuted on both domains.
- **H1c** (three tiers are the right number): refuted; 2 tiers or the continuous allocation within 10% of 3 tiers.
- **H2** (inverted > random > sensitivity): confirmed.
- **H3** (proxy ranks matrices): Spearman between the activation-weighted proxy and single-matrix ΔKL ≈ 0.75 at 3 bits
  (between 0.6 and 0.9), lower at 2 bits; above the size-only control.
- **H4** (additivity at 4 bits; BF16 vs 3-bit-background rankings agree): set/Σ singles in [0.7, 1.3] at 4 bits, above 1.3 at
  2 bits; Spearman between the two rankings ≥ 0.7.
- **H5** (2-bit tier usable): refuted; the least sensitive decile at 2 bits costs about U₄ (between 0.5 and 2 × U₄).
- **H6** (heavy tail, not three clusters): confirmed; top 5% of weights by matrix carry ≥ 50% of Σ single-matrix ΔKL at
  4 bits; dip test p > 0.05.
- **H7** (top tier needs no BF16): confirmed; Q8 and m4 within 10% of BF16 on the top 5%.
- **H8** (English ranking holds for Catalan): confirmed; Spearman ≈ 0.8 (between 0.7 and 0.95).
- **H9** (variable rate beats fixed rate): confirmed on per-matrix weighted error: ECSQ ≥ 0.2 bpw cheaper than fixed-rate
  RTN of the same scale granularity at equal activation-weighted error, on ≥ 90% of matrices at 3–5 bpw (estimate behind
  it: 0.16–0.43 bpw, `research/review_2026-10-19/hypotheses_alternatives.md` 2A). Against llama.cpp's Q4_K (which has its
  own scale structure) the margin is smaller, 0.1–0.3 bpw.
- **Noise floor:** KL between fp32 and bf16 compute of the BF16 model ≤ 1e-4 nat per token, at least 10× below the KL of
  uniform 4-bit RTN g128.

### Note, 2026-10-19 (after the CPU noise-floor run on SmolLM2-135M; predictions above unchanged)
The noise-floor prediction is about Qwen3-0.6B-Base and is still untested. On SmolLM2-135M, CPU, the fp32-vs-bf16-compute
KL measured 1.153e-3 nat/token (`results/devbox/noise_floor_smollm2/summary.md`), above 1e-4 and 46× the plan review's
2.5e-5. All arms are scored in fp32 compute, so this term does not enter the comparisons.
