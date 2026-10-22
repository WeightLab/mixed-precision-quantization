# Session C protocol: allocations between 5 and 7 bits per weight, some matrices exact (CPU, 2026-10-22)

## Question

The author's goal (2026-10-20) is to start from idx8 (lossless, about 10.83 bits per weight on Qwen3-0.6B-Base) and
reduce size with minimal loss. Round 1 tested 3 to 4.7 bits per weight. This session measures the region in between:
at the sizes of uniform RTN 5, 6 and 7 bits, does an allocation that keeps the most sensitive matrices exact and
quantizes the rest to 4-6 bits beat uniform RTN at the same size, and by how much? And does it matter that the exact
matrices are stored with idx8 (about 10.83 bits) rather than as raw BF16 (16)?

## Design

- Model, data, harness: as sessions A and B (Qwen3-0.6B-Base at da87bfb, probe sets C1p and C2, 16 sequences of 512
  tokens each, KL per token against the BF16 model, fp32 compute, embedding at RTN 8 g128 in every arm,
  `scripts/session_a.py`). Device: CPU (the author's desktop, Ryzen 3 1300X, 4 threads, WSL2 Ubuntu 24.04,
  torch 2.14.1+cpu). A one-arm check on 2026-10-22, before this protocol, gave uniform RTN 6 on the probe sets within
  1.8e-5 (C1p) and 4.1e-5 (C2) relative of session B's RTX 3090 values, in 588 s; stage c0 repeats it inside the
  session's records.
- Costs: measured bg16 single-matrix ΔKL from session A (2/3/4 bits) and session B (5/6 bits); the exact tier costs 0.
  No cost is extrapolated; 7 and 8 bits are not tiers because no single-matrix cost was measured at those widths.
- Sizes: session B's model (codes + fp16 scale + b-bit zero per group of 128) for RTN tiers; for the exact tier,
  either 16 bits per weight ("raw") or the matrix's idx8 size ("idx8"): `scripts/idx8_sizes.py`, per matrix estimated
  from the weights (Huffman on the exponent histogram + 8 bits + the idx8 index) and scaled so that each layer's 7
  matrices add up to the measured idx8 size of that layer (idx8-kernels `cuda/results/m3/sizes_qwen3-0.6b.json`,
  commit fe24eab). Estimate before scaling: 10.8192 bits per weight against 10.8348 measured.
- Allocator: `mpq.alloc.allocate` (exact MILP, 196 matrices), minimising the summed cost under the budget of uniform
  RTN b at the same size (b = 5, 6, 7: 5.1641, 6.1719, 7.1797 bits per non-embedding weight).
- Arms (`scripts/session_c.py`, plan with predictions in `results/desktop/session_c/c_plan.json`):

| key | budget | tiers | exact tier counted as |
|---|---|---|---|
| c0/uniform6@probe | (6.17) | uniform 6 | (cross-device check) |
| c1/uniform7@probe, c1/uniform8@probe | 7.18, 8.19 | uniform | reference points |
| c2/B5/t6-5-4/raw | B5 | 6, 5, 4 | (no exact tier) |
| c2/B5/t16-6-5-4/idx8 | B5 | exact, 6, 5, 4 | idx8 |
| c2/B6/t16-6-5/raw | B6 | exact, 6, 5 | 16 bits |
| c2/B6/t16-6-5/idx8 | B6 | exact, 6, 5 | idx8 |
| c2/B7/t16-6-5/idx8 | B7 | exact, 6, 5 | idx8 |
| c3/B6/t16-6-5/idx8/random0 | B6 | exact, 6, 5 | idx8, random placement with the same tier sizes (seed 0) |

  Dropped before the run because their allocations were identical to one above: B5 with tiers {6,5,4,3} (no matrix
  at 3), B6 and B7 with a 4-bit tier added (no matrix at 4).
- Comparisons: KL(arm) / KL(uniform at the same budget) per probe domain, with a 95% paired bootstrap over the 16
  sequences of each domain (as session B). Uniform 5 is session B's GPU record (no CPU run here; the c0 check bounds
  the device difference); uniform 6 and 7 are this session's CPU records.
- Run: about 10 minutes per arm, 9 arms (estimate from the check above). Output: `results/desktop/session_c/`
  (evals.jsonl, run.log, env_info, c0/c2/c3 JSON). The analysis script and the RESULTS.md section come after the run.

## What would change the plan

If c0 differs from the GPU record by more than 1e-3 relative, the comparisons with session B's uniform 5 are dropped
and only same-session ratios are reported.

## Run notes

- 2026-10-22 17:31 UTC, first launch (commit c0da95d): c0 finished (uniform 6, 569.7 s); c1 stopped at uniform 7
  with `ValueError: bits must be one of (2, 3, 4, 5, 6, 8)`: `mpq.quant.SUPPORTED_BITS` had no 7 (round 1 never used
  it). Fixed by adding 7 to the supported widths and to the quantizer tests' widths (a 7-bit-only mutant fails 5 of
  them); the session resumed from its records (c0 not re-run). The arms and predictions are unchanged.
- 2026-10-22 17:34-18:43 local time (UTC+2), second launch (commit e3c080b): c1, c2, c3 ran, 8 arms in 4,148 s;
  `exit 0`. Results fetched into `results/desktop/session_c/` (local path and host name replaced by placeholders in
  `run.log` and `run_conditions.txt`).
