# Session B protocol (2026-10-19, written before the session runs)

Follows session A (`RESULTS.md` § Session A) and its independent review (`results/devbox/review_session_a/REPORT.md`),
whose ranked proposals (§D) set the content. Predictions: `PREDICTIONS.md` § Session B, committed before this file.
Script `scripts/session_b.py`, runner `pod/run_session_b.sh`, on the same RTX 3090 pod as session A (same container
cap, 13 GiB host RAM). Harness, model, sets and metric as in `research/SESSION_A_PROTOCOL.md`; session A's records
are read, never rewritten.

## Precomputed inputs (`scripts/prep_baselines.py`)
- **Hessians** X^T X / n per linear input, teacher forced on C1 (128 × 512), fp32 forward with TF32 off, accumulated in
  fp64 on the GPU. Checked against the dev-box Hessians of `mpq.proxies` (CPU, same data): relative Frobenius
  difference 2.0e-7 and 5.0e-7 on two matrices (`results/rtx3090/session_b/hessians_vs_devbox.txt`).
- **GPTQ** (`mpq.baselines.gptq`): g128 asymmetric on our RTN grid, block 128, damping 0.01, columns in natural order
  (no act-order), each matrix independently from the unquantized model's inputs (not the sequential, quantized-input
  variant of the reference code), widths 2/3/4/6/8. Same size model as RTN g128.
- **llama.cpp** b11727 (8f97d82d), CPU build: BF16 GGUF from the HF checkpoint, imatrix from C1 as text (HF decoding;
  llama.cpp re-tokenizes it, the alignment check is in the manifest), `llama-quantize` with token embedding and output
  at q8_0, dequantized by gguf-py 0.19.0. Arms: Q2_K … Q5_K_M, IQ3_XXS, IQ4_XS, Q4_0 with imatrix; Q3_K_M, Q4_K_M,
  Q4_K_S, Q4_0 without; Q4_K_M `--pure` (all Q4_K) with and without. Their own q8_0 embedding is kept (8.5 bpw against
  our RTN 8 g128 at 8.19 bpw); sizes are their tensor-type counts.

## Stages
As listed in the docstring of `scripts/session_b.py`. Choices fixed here:
- **Costs** for b8 are bg16 single-matrix ΔKL measured at every width used (2/3/4 from session A, 5/6 from b5; 16 bits
  = 0). No width is extrapolated; 8 bits is not offered (its singles are below the probe noise, review §D6).
- **Additive prediction** of each b8 arm: KL(all BF16 + RTN 8 embedding, probes) + Σ costs, recorded with the arm, so
  measured / predicted is tracked (review §D11).
- **Unit-level** arms use P1 unit scores scaled per layer group to the measured singles (as session A); the 5-bit unit
  cost is the scaled 4-bit cost / 4 (an estimate: the 4^-Δb rule held between measured widths, median ratio 0.90).
- **Random controls** match the sensitivity arm's size within 0.01 bpw (`mpq.alloc.random_alloc`).
- **H1b** is read as: llama.cpp Q4_K_M with imatrix vs our b8 allocation at its non-embedding bpw (RTN and GPTQ),
  plus llama.cpp's own allocation effect (Q4_K_M vs Q4_K_S vs `--pure` Q4_K, with and without imatrix).
- b3 deciles use the P1 3-bit unit scores; KV groups are left out (8 per layer, not decile-able).

## Run and record
`pod/run_session_b.sh` (installs, llama.cpp build, tests, the three prep steps, the session with `tee`, `ALL DONE`);
every step skips work already done. Results in `results/rtx3090/session_b/`; dequantized arms and Hessians stay in
`work/` on the pod (regenerable from the scripts; sizes ~10 GB GPTQ, ~40 GB llama.cpp) and are not fetched.
