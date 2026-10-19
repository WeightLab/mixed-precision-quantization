# Track B, ECSQ vs fixed rate on plain MSE (devbox, 2026-10-19)

Scope: the 196 linear matrices of Qwen/Qwen3-0.6B-Base (revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd), storage only,
**distortion = plain MSE** (no activation weighting, no KL). **H9 is not tested by this run**: H9 is stated on
activation-weighted error, which needs the Hessian files of the proxy step (not yet computed for this model). All numbers
below are measured, from `summary.json` / `summary_tables.md` (generated) and `extra_stats.txt`.

## Method
- ECSQ: uniform-threshold quantizer (dead zone f = 0.5), fp16 step per mode (g128: per 128 weights, as RTN g128; row;
  tensor), codes coded with one canonical Huffman table per matrix; rate counts the table, the steps, and an idx8-style
  block index every 256 symbols (also reported: index every 64, no index, order-0 entropy).
- Fixed rate: RTN g128 asymmetric at 3/4/5 bits (`rtn*`: at the RTN points themselves; `at*`: at exactly 3/4/5 bpw on the RTN curve, interpolated), and ggml's k-quants Q3_K..Q6_K, ported from
  `quantize_row_q*_K_ref` (llama.cpp 098ce526, no imatrix), checked against the compiled ggml functions on 3 matrices
  (97.0–100% of blocks byte-identical, MSE within 4e-5 relative; `../kquant_crosscheck/`).
- Saving = fixed-rate bpw − ECSQ bpw at the fixed-rate point's MSE, ECSQ bpw interpolated linearly in log2 MSE along each
  mode's curve, no extrapolation. Halving the grid changes savings by median 0.017, max 0.046 bpw.
- Coder check: the g128 point nearest 4 bpw was encoded for all 196 matrices, every block decoded from its index entry
  alone, exact; encoded size = counted size.

## Results (median [q25, q75] over 196 matrices; share of matrices with saving ≥ 0.2 bpw)
| ECSQ mode, accounting | vs RTN3 g128 | vs RTN4 g128 | vs RTN5 g128 | vs Q4_K |
|---|---|---|---|---|
| g128, index/256 | 0.471 [0.460, 0.492]; 1.00 | 0.446 [0.436, 0.469]; 1.00 | 0.412 [0.400, 0.437]; 1.00 | 0.260 [0.252, 0.274]; 1.00 |
| g128, index/64 | 0.379; 1.00 | 0.360; 1.00 | 0.322; 1.00 | 0.169; 0.09 |
| best mode per matrix, index/256 | 0.612; 1.00 | 0.571; 1.00 | 0.536; 1.00 | 0.398; 1.00 |

- Per matrix, the smallest g128 saving over RTN 3/4/5: median 0.412, range 0.373–0.518 bpw (0.279 minimum with index/64).
- Best mode: tensor-wide step on 184 matrices, row on 12. Under MSE a single step per matrix is what high-rate theory
  predicts, so the per-group scales only spend side bits; under weighted error this may change (hypothesis).
- Rate breakdown, g128 point nearest 4 bpw (median): 4.245 bpw = codes + table 4.090 (order-0 entropy 4.050) + steps
  0.125 + index 0.031.

## Against the predictions (PREDICTIONS.md, H9; checked here on MSE only, the weighted check is still due)
- "≥ 0.2 bpw on ≥ 90% of matrices at 3–5 bpw": holds on 196/196 on MSE.
- "0.16–0.43 bpw" (the estimate behind H9): **missed upward** for g128 vs RTN (medians 0.41–0.47) and best mode (0.54–0.61).
- "Against Q4_K, 0.1–0.3 bpw": g128 inside on 94.9% of matrices (rest up to 0.325); best mode **missed upward**
  (median 0.398, above 0.3 on every matrix).

## Outlier index (plan point 11; `outliers/`)
Unstructured masks of the top 0.2/0.5/1% per matrix; gap coding (Huffman-coded Elias-gamma), every mask round-tripped exactly.
| mask, 1% | 16-bit index | coded | random-mask bound | saving per 1% of weights |
|---|---|---|---|---|
| by \|w\| | 0.160 | 0.074 | 0.081 | 0.069–0.086 |
| by RTN-3 g128 error² | 0.160 | 0.047 | 0.081 | 0.111–0.113 |

At 0.2–0.5% the index alone saves 0.014–0.039 (magnitude) and 0.022–0.056 bpw (RTN error); the plan's 0.03–0.08 included
coding the values, not done here. RTN-error masks are structured (whole wide-range groups), which GPTQ-updated errors may not
be (not measured).

## Failed or dropped
- Dead zone f = 0.35 on layer 0 (`trial_layer0_dz/`): ~0.1 bpw better at the 2-bit point, 0.03–0.18 bpw worse from 3 bits up;
  the full run uses f = 0.5.
- A first summary pooled all ECSQ modes into one curve, which biased savings low (layer 0, g128 vs RTN4: 0.435 vs 0.443);
  replaced by per-mode interpolation.

## Next
Weighted run once `H/` exists: `scripts/ecsq_study.py run --hdir results/<machine>/proxies/qwen3-0.6b-base/H` then
`summary --weighted`, and `scripts/outlier_index.py --hdir …` (w²·H_jj and SpQR-style masks). Not done: end-to-end KL, GPTQ
error feedback, imatrix comparators, decode speed, value coding of outliers.

The helper scripts under `results/devbox/ecsq/` (`mutants_run.py`, `kquant_crosscheck/compare.py`, `extra_stats.py`) are
kept as run, unlinted, as evidence of how the numbers were produced; library code and tests pass `ruff check`.
