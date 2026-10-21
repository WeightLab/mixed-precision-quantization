# Adapter study: low-rank fp16 correction of the RTN error (dev box, CPU)

Written 2026-10-20, before the run. Script: `scripts/adapter_study.py`; modules `mpq/adapter.py`, `mpq/lowmem.py`;
predictions in `PREDICTIONS.md` § Adapter study (own commit).

## Question
The author's idea (2026-10-20): run the high-precision and the low-precision model side by side, see where the
low-precision one deviates, and "add information" from the high-precision weights to the low-precision ones. Its static
form is a small high-precision correction fitted offline against the full model. The cheapest such correction is a
low-rank fp16 adapter per matrix (LoftQ / LQ-LoRA family): W ≈ Q + A B with Q the RTN dequantization and A, B of rank
r. The question measured here: **per bit per weight it costs, does the adapter recover more KL than the same bits spent
on a wider uniform quantization (the uniform curve), or than the matrix-level allocation of sessions A/B?**

## Setting
- Model Qwen/Qwen3-0.6B-Base, revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`; 196 linear matrices RTN g128
  asymmetric at 3 or 4 bits; embedding (tied head) RTN8 g128 in every arm; reference BF16. As sessions A/B.
- Metric: mean per-token KL(P_ref ‖ Q), fp32 log-softmax, first position not scored, as `mpq.eval`. The reference is
  stored on disk as fp16 log-probs (`mpq.eval.RefStore` layout; floor measured in `results/devbox/noise_floor_smollm2/`),
  because two fp32 copies of the model do not fit the box; the test model runs with the decoder body in fp32 and the
  head computed in chunks (`mpq/lowmem.py`, numerics checked against `mpq.eval.evaluate` in `tests/test_lowmem.py`).
- Sets: the probe sets of sessions A/B, C1p[:16] and C2[:16] (16 × 512 tokens each; English WikiText-2 train windows
  disjoint from the calibration windows, and Catalan Wikipedia). The full sets E1/E2/E3 are not evaluated: one arm
  on the probes takes about 27 minutes on this CPU (50 s per sequence, measured 2026-10-20); E1+E2+E3 would take 4.5 h
  per arm.
- Adapter fit (`mpq.adapter.fit`): minimise tr((E − AB) H' (E − AB)ᵀ) with E = W − Q and H' = H + 0.01·mean(diag H)·I,
  H the input-side Hessian Xᵀ X / n of the matrix on C1 (128 × 512 tokens, BF16 model inputs,
  `results/devbox/proxies/qwen3-0.6b-base/H`, sha256 in `H_sha256.txt`). Closed form: rank-r truncation of the SVD of
  E L (H' = L Lᵀ). A and B stored as fp16, balanced (A = U√S, B = √S Vᵀ L⁻¹); the evaluated matrix is
  Q + fp32(A16) fp32(B16). Variants: `w` (weighted, fitted once at rank 64 and truncated to 8/16/32/64), `plain`
  (H = I, data-free SVD), `alt16` (weighted, rank 16, three extra rounds of Q = RTN(W − AB), refit).
- Storage charged: RTN g128 bits (b + (16 + b)/128 per weight) + 16 r (out + in) bits per adapter; reported as
  computed bpw over the 440,467,456 non-embedding weights (no container is written for adapters). Over the model,
  the adapter costs 0.183 bpw per 8 ranks (Σ(out + in) = 630,784 over the 196 matrices): r 8/16/32/64 =
  0.183/0.367/0.733/1.467 bpw.

## Arms (`ARMS` in the script, evaluated in this order; each written to `evals.jsonl` when done)
u4, u3 (uniform, measured here as the in-process comparators); b4/w and b3/w at r 16, 64, 32, 8; b4/plain and
b3/plain at r 16; b4/alt16 and b3/alt16 at r 16. Fourteen arms, about 6.5 h, plus the reference build (0.5 h) and the
six fits.

## Comparators
1. The uniform curve on the probes: sessions A (3/4/8 bits) and B (5/6), log-linear interpolation in bpw, with the
   cross-machine offset measured by u4/u3 here against `s1/uniform4@probe` / `s1/uniform3@probe`.
2. The matrix-level allocations at B₄ (`b8/B4/t6-5-4-3/sens@probe`, 4.158 bpw) and the Q4_K_M-size allocation
   (4.78 bpw) of session B.
3. Within the study: plain vs weighted at r 16; alt16 vs w at r 16; the captured fraction of the weighted error per
   matrix vs the measured KL reduction (additivity of the correction).

## Record
`results/devbox/adapter/`: `run.log`, `env_info.json` (one entry per invocation), `evals.jsonl`, `fits/<cfg>/fit.json`
(per matrix: damping, weighted error before/after, captured fraction per rank, top-64 singular values, max |A16|, |B16|,
seconds; the A16/B16 files are not committed, regenerable by the fit stage), `ref_C1p/`, `ref_C2/` (fp16 stores,
5 GB, not committed), `mutants_run.py` + `mutants_run.log`, `dry_run/` (one-sequence check of every stage).

## Deviations during the run (2026-10-20)
- 10:55 UTC: the weighted fit took 29 s per matrix (95 min for the 196 matrices at 4 bits; the full SVD of up to
  1024 × 3072 dominates), against the predicted 5–40 s per matrix; six fits in sequence before any evaluation would
  have pushed the first KL result to the next day. The run was stopped after the b3/w fit, the ten arms whose fits
  existed (u4, u3, the eight `w` arms) were evaluated first, and the plain and alt16 fits followed. `alt16` was cut
  from three extra alternating rounds to one (`ALT_ROUNDS = 1` in the script); prediction A5 stands as written and
  is checked against the one-round variant.
- 2026-10-20 23:30 UTC: the chain finished (14 arms; the watcher fired at the first stage's "ALL DONE" at 17:22,
  not at the end of the chain). Analysis 2026-10-21 (`scripts/adapter_analysis.py`), results in RESULTS.md.
