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

### Check, 2026-10-19 (session A, RTX 3090; numbers in `RESULTS.md` § Session A, from `results/rtx3090/session_a/analysis.json`; predictions above unchanged)
| prediction | result | verdict |
|---|---|---|
| H1, B₃ {8,4,2}: ratio ≥ 0.90 | 2.52 / 2.63 (E1 / E2, bg3 costs) | holds |
| H1, B₃ {8,4,3}: 0.80–0.95 | the allocator returned uniform 3 bits (ratio 1 by construction) | **miss** |
| H1, B₄: 0.80–0.95 | bg3 costs (primary): 1.12–1.58, **miss**; bg16 costs: 0.789–1.106; units: 0.834–0.862 | **miss** for the primary arm; in range on E1 and E2 for the 2 unit-level arms, on one domain each for bg16 {8,4,3} and {6,4,3} |
| H1: ≤ 0.75 nowhere | lowest 0.789 (B₄, bg16, {6,4,3}, E2) | holds |
| H1b (vs llama.cpp imatrix) | not run (baseline module ready, no Qwen3 run) | untested |
| H1c: k = 2 or continuous within 10% of k = 3 | B₃: k2 +5.4%, continuous −0.1% (E1); B₄: k2 +20.5%, continuous +37.5% (E1); k2 below budget at both | **miss** at B₄, holds at B₃ |
| H2: inverted > random > sensitivity | holds in all 7 groups with controls, E1 and E2 | holds |
| H3: Spearman P1 vs ΔKL ≈ 0.75 (0.6–0.9) at 3 bits, lower at 2, above size control | 0.270 over all 196, median 0.416 within type; size-only control 0.496 and unweighted P3 0.468 over all | **miss** (below the range and below the control) |
| H4: additivity at 4 bits in [0.7, 1.3] | pairs 0.963–1.02, sets of 10 0.942–1.00 | holds |
| H4: above 1.3 at 2 bits | pairs median 1.00 (max 1.09), sets median 1.11 (max 1.20) | **miss** (more additive than predicted) |
| H4: Spearman bg16 vs bg3 ≥ 0.7 | 0.704 at 2 bits, 0.428 at 4 bits | holds at 2 bits, **miss** at 4 |
| H5: least sensitive decile at 2 bits within 0.5–2 × U₄ | row 1.16, col 0.657, hidden 0.571, KV 0.707 (KV not a real decile: 8 groups) | holds |
| H6: top 5% of weights ≥ 50% of Σ ΔKL at 4 bits | 36.5% | **miss** |
| H6: dip test p > 0.05 | 0.98 | holds |
| H7: RTN8 and m4 within 10% of BF16 on the top 5% | −0.20% to +2.45% | holds |
| H8: Spearman C1p vs C2 in 0.7–0.95 | 0.861–0.869 (bg16); bg3 0.524–0.680 | holds for bg16 |
| Noise floor ≤ 1e-4, ≥ 10× below U₄ | 9.510e-4; U₄ is 299× larger | **miss** on the bound, holds on the ratio |
| H9 | track B, weighted run in progress | untested |

#### Corrections to the check above, 2026-10-19 (after the independent review, `results/devbox/review_session_a/REPORT.md`)
- H1, B₃ {8,4,3}: "not testable (design)", not a miss: at the uniform-3 size a tier set whose smallest width is 3 cannot
  differ from uniform (the protocol says so).
- H1c: untested with a valid cost model. The k-tier and continuous arms used only the bg3 costs, which are noisy and
  biased (`RESULTS.md`); the B₄ "miss" stands as measured for those costs only.
- H4 at 2 bits: the "more additive than predicted" verdict holds for sets of up to 10 matrices (Σ singles ≤ 0.81 nat).
  For all 196 matrices at 2 bits the ratio is 1.99, and at 3 bits 1.58.
- H4 rankings at 4 bits: the like-for-like Spearman (bg16 ΔKL₃ − ΔKL₄ vs the bg3 4-bit gain) is 0.416; verdict unchanged.
- H6 dip test: "does not reject unimodality" (n = 196, low power), not "confirmed".
