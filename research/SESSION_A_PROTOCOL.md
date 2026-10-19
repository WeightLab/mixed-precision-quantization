# Session A protocol (2026-10-19, written and committed before the session runs)

Implements `PLAN_ROUND1.md` points 15–18 (except the llama.cpp/GPTQ/HQQ/AWQ/rotation baselines, which run separately
once their module is reviewed) as `scripts/session_a.py`, run by `pod/run_session_a.sh` on one rented 24 GB GPU. The
predictions it tests are those of `PREDICTIONS.md` (committed earlier); nothing here changes them. Choices made while
writing the script, which the plan left open, are listed so they are dated before the results.

## Model, compute, metric
- Qwen/Qwen3-0.6B-Base at revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd; 196 linear matrices (7 per layer × 28)
  = 440,401,920 weights (count printed by the script at start); tied embedding.
- Reference and test model are two fp32 copies on the GPU, TF32 off; the test copy's linears (and the embedding) are
  overwritten in place with dequantized tensors from `mpq.quant` (RTN g128 asymmetric). KL(P_ref ‖ P_q) per scored
  position, same definitions as `mpq.eval` (checked by `tests/test_session_a.py`); per-sequence means stored for the
  paired bootstrap; per-token KL stored for full-set evaluations.
- The embedding is RTN 8-bit g128 in every arm (also measured alone: `s1/emb8_only`). Arms "at 16 bits" keep the
  original bf16 values.

## Data
- **Probe sets** (rankings, singles, deciles, additivity): the first 16 sequences × 512 tokens of **C1p** (WikiText-2
  train, disjoint from C1 used for the Hessians) and of **C2** (Catalan, calibration articles). The evaluation sets are
  not used to rank anything, so the allocations are not fitted to the data they are scored on.
- **Full sets** (all comparisons of H1, H5's U₄, H7): E1 (WikiText-2 test, 128), E2 (Catalan, disjoint articles, 128),
  E3 (code, 64, informational).
- Top 20 singles (3 bits from BF16) are re-run on 128 sequences of C1p.

## Stages
- **s0** noise and determinism: identity KL must be exactly 0; a repeated RTN4 evaluation must give identical per-token
  arrays; TF32 mutant (TF32 on for the test copy only) must give KL > 0; bf16 compute vs fp32 compute (the
  noise-floor prediction); GPU vs CPU fp32 on 2 sequences.
- **s1** uniform RTN g128 at 2/3/4/8 bits on all linears, full sets and probe sets.
- **s2** singles: each matrix at 2/3/4 bits from BF16 (bg16) and at 2/4/8 bits from a uniform-3-bit background (bg3);
  backgrounds re-measured every 50 matrices (drift); additivity: 30 random pairs and 10 random sets of 10 matrices at
  2 and 4 bits from BF16 (seed 1234).
- **s5** top tier: the matrices with the highest measured ΔKL per weight (bg16, 3 bits) until ≥ 5% of the linear
  weights, at BF16 / RTN8 g128 / m4 (BF16 mantissa rounded to 4 bits, RNE), the rest uniform 3 or uniform 4. m4's size
  (7.83 bpw) is the Qwen3-14B measurement, an assumption for this model.
- **s4** matrix-level allocations (`mpq.alloc`) at the uniform-3 and uniform-4 budgets, Σ over the linears of
  n·(b + (16+b)/128) bits (3.1484375 and 4.15625 bpw of linear weights): tier sets {8,4,2}, {8,4,3}, {6,4,3} with costs
  from bg3 (primary, H4) and from bg16; for bg3, controls inverted and random × 5 (seeds 0–4) at the same size within
  0.01 bpw; k = 2/3/4 tiers and "continuous" over {2,3,4,5,6,8} (bg3 costs). An allocation that comes out uniform
  (any tier set whose smallest width equals the budget's width) is not re-run. Unit-level (MLP hidden units + attention
  KV groups, tiers {8,4,2} and {8,4,3}, greedy) with P1 proxy scores scaled per layer so their sum equals the measured
  bg16 single ΔKL of the layer's matrices; controls random × 2.
- **s3** deciles: for each unit kind (row, col, hidden, kvgroup), units ranked by P1 at 2 bits within each matrix (row,
  col) or layer (hidden, kvgroup); decile d of every matrix/layer at 2 bits, the rest BF16; 3 random-10% controls per
  kind. Needs `results/devbox/proxies/qwen3-0.6b-base/p1_C1.json`; skipped (and re-run later) if absent.
- **bpw** byte-exact container size (`mpq.pack`, `mpq.bpw`) of the uniform arms and the stage-4 matrix-level
  allocations.

## Cost model used by the allocator (estimates, stated before the results)
Costs are measured single-matrix ΔKL on the probe sets, mean of the two domains. Widths not measured are estimated from
the nearest measured width w below them by ΔKL ∝ 4^-(b-w) towards the 16-bit value (16 bits: 0 for bg16; for bg3 the
8-bit cost minus 1/255 of the 4→8 bit difference). The allocator assumes the costs add (tested by H4 on the additivity
probes).

## What each hypothesis reads
H1: s4 sens vs s1 uniform at the same budget (E1, E2; ratio and paired CI). H1c: s4 k2/k3/k4/continuous. H2: s4 sens vs
random vs inverted. H3: proxy (P1 matrix sums) vs s2 singles, Spearman within matrix type, vs the `params` control. H4:
s2 additivity sets vs sums of singles; bg16 vs bg3 rankings. H5: s3 least-sensitive decile at 2 bits vs U₄ (s1 uniform4
on the probe sets). H6: distribution of s2 singles (top 5% share, dip test). H7: s5. H8: s2 singles C1p vs C2 rankings.
H9 is track B (CPU), not this session.

## Run and record
`pod/run_session_a.sh` (memory check, environment, model download at the pinned revision, data manifest check, tests,
the session with `tee`, `ALL DONE`). Results are pulled to `results/rtx3090/session_a/` every 10 minutes during the run;
the pod type, cost and duration go in that directory's `SESSION.md`.
