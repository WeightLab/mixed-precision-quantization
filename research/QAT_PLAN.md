# Plan: tuning k-quant tensors against the BF16 model (Qwen3-0.6B-Base, desktop GPU)

> **Status 2026-10-28:** approved by the author on 2026-10-24 and run: pilot, diagnostic and runs 2-4
> (`RESULTS.md` § QAT pilot to § QAT run 4). The line below saying nothing runs is the plan as written.

Written 2026-10-24. This is a plan only; nothing runs until the author agrees. Predictions are written after the code
and before the run, in their own commit (NORMS 3.1).

## Question

The author asked (2026-10-24) whether a model quantized more aggressively could be fine-tuned so that the quantized
weights recover part of the error. Here the question is narrower and measurable: **at the same format and the same
file size, does tuning the Q4_K (and Q5_K) codes and scales against the BF16 model lower the KL below llama.cpp's
imatrix k-quants?** If it does, the tuned tensors become better tiers for the allocation of session K, and the file
still runs in stock llama.cpp, because the format does not change.

What is out of scope: training on task answers (that changes the model; the project measures fidelity to the BF16
model, so the target is the BF16 model's outputs: distillation); adapters (the adapter study of 2026-10-20/21,
`RESULTS.md` § Adapter study, found them not worth their bits at 5-7 bpw).

## What was read (2026-10-24)

- EfficientQAT (Chen et al., arXiv 2407.11062 v3, ACL 2025), read on arxiv.org/html/2407.11062v3. Sec. 3.2 Block-AP:
  block by block with a reconstruction loss, it trains all parameters of the block (weights, step sizes, zero
  points) through the quantizer, with a straight-through estimator for the rounding (App. B). Sec. 3.3 E2E-QP: then
  only the step sizes, end to end, with the quantized weights fixed. Sec. 4.1: 4096 RedPajama samples of 2048
  tokens, 2 epochs, batch 2, learning rates 1e-4 (quantization parameters) and 1e-5 (weights, 3-4 bits). Table 7:
  Block-AP on Llama-2-7B took 3.3 h and 8.5 GB on one A100-80GB. The output is ordinary group-wise uniform
  quantization (Sec. 3.2, 4.4). The page gives no results for models under 7B and its perplexity tables cover 2 and
  3 bits only; the loss formula is not written out in the parts read.
- OmniQuant (Shao et al., arXiv 2308.13137 v3, ICLR 2024), abstract page only: learnable weight clipping and a
  learnable equivalent transformation, fitted block by block; 128 calibration samples. Not read in full; the
  transformation part targets activation quantization, which this project does not do.
- Google's Gemma 3 QAT release (developers.googleblog.com, read 2026-10-24 through a search summary, page not opened):
  QAT checkpoints published as Q4_0 GGUF files that stock llama.cpp runs. It shows that trained tensors can live in
  an existing GGUF type.
- llama.cpp's own Q4_K encoder (`ggml/src/ggml-quants.c`, `quantize_row_q4_K_impl`, b11727, read 2026-10-24): for
  each 32-weight sub-block, `make_qkx3_quants` searches a scale and minimum for 4-bit codes, weighted by the imatrix
  (`quant_weights`) and by the block's own magnitudes; then `make_qp_quants` quantizes the 8 scales and 8 minimums
  to 6 bits. It fits each block's weights; it does not look at the model's outputs, which is the gap tuning would
  fill.

## Method

1. **Exact Q4_K fake-quantizer in PyTorch.** Q4_K stores super-blocks of 256 weights: 8 sub-blocks of 32, each with
   a 6-bit scale and a 6-bit minimum, times an fp16 super-scale `d` and `dmin`; weights are 4-bit codes. The forward
   pass dequantizes exactly as ggml does; rounding of the codes and of the 6-bit scales uses a straight-through
   estimator. Q5_K the same with 5-bit codes. Tested against llama.cpp: initialised from a llama.cpp Q4_K tensor
   (the Q4_K_S-imat-pure files of session G), the fake-quantizer reproduces its dequantization bit for bit.
2. **Writer.** Pack the tuned codes and scales into Q4_K blocks and write a GGUF with gguf-py; dequantize the file
   and check every linear equals the tuned tensor bit for bit (as session H's h1).
3. **Block-wise tuning (Block-AP style).** For each of the 28 decoder blocks: inputs and BF16 outputs on the
   calibration set C1 (128 × 512 tokens, the imatrix's own data, so the comparison with llama.cpp's imatrix files is
   on equal data); the student block takes the outputs of the already tuned blocks before it as input; loss = MSE of
   the block output; trainable: the full-precision latent weights and the scales; Adam, the paper's learning rates,
   2 epochs. Memory per block (about 15 M parameters, fp32, Adam) is a few hundred MB: it fits the GTX 1050 Ti.
4. **Optional end-to-end step (E2E-QP style).** Codes fixed, only `d`/`dmin` per super-block trained on the KL of
   the logits against BF16 (whole model, batch 1, 512 tokens). Run only if step 3 gives a gain.

## Arms and comparison

Harness KL over positions 1-510 on the probe sets and on E1, E2, E3 (none used for tuning), paired bootstrap:

| arm | compared with (same format, same size) |
|---|---|
| all linears tuned Q4_K | llama.cpp Q4_K_S-imat-pure (session G) |
| all linears tuned Q5_K | llama.cpp Q5_K_S-imat-pure |
| session K allocation at the Q4_K_M size with tuned tiers | the same allocation with llama.cpp's tiers, and Q4_K_M-imat |

Then the best tuned file run in llama.cpp (`llama-perplexity --kl-divergence`, as session H).

## Threats

- Overfitting to the calibration domain: C1 is English WikiText; E2 (Catalan) and E3 (code) are out of domain, and
  session K already showed gains shrinking on code.
- The tied embedding/head stays RTN 8 in the harness (q8_0 in llama.cpp) and is not tuned.
- Block-wise MSE is a proxy for the KL; the adapter study saw a proxy fail to track the KL (alternating fit).
- 0.6B parameters, one model; EfficientQAT's results start at 7B.

## Cost (estimate)

Code and tests: the fake-quantizer and writer are the bulk. Tuning: 28 blocks × 2 epochs over 64 k tokens, minutes
per block on the GTX 1050 Ti (to be measured on one block first). Evaluation: about 1 h per three arms with the
held-out sets, as session K.

## Run 4 (added 2026-10-25): Q6_K and Q8_0 tuned, toward target T2

Approved 2026-10-25 (step 3 of the next steps). At llama.cpp's default Q6_K size session L's allocation has 23 linears
at Q8_0, 141 at Q6_K and 32 at Q5_K (embedding Q6_K), and its KLD is 4.5-5.9 times Q8_0's (`research/TARGETS.md`):
tuning only Q4_K and Q5_K cannot move it. `mpq/kquant.py` now has Q6_K and Q8_0 (bit-exact against gguf-py; for Q8_0
the tuning starts from the file's tensor, because llama.cpp rounds Q8_0 codes with the scale before its fp16 rounding).
Arms, tuned as run 2 (latent weights only, keep-best), with the calibration set session M finds better: session L's
allocations at llama.cpp's default Q6_K size and at the Q8_0 size, every linear type tuned; compared with the same arms
untuned and with llama.cpp's Q6_K-imat (default embedding) and Q8_0 files, in the harness and in llama.cpp.
Predictions written after session M, before the run.

## Run 5 (added 2026-11-03): longer tuning and trained integer scales, toward T2 on the GPU

Option B of the author's list of 2026-11-03 ("attack T2/T3 with better tiers"), approved in the same list. The
2026-11-03 GPU re-score (`RESULTS.md` § Review 2026-10-28 cheap checks) puts T2 at 2.06-2.77 on the GTX 1050 Ti
(3.53-4.47 on the CPU), so the GPU is where tuning can still move it. Two knobs not tried at Q6_K, each on run 4's
Q6_K-size arm (`l/Q6_K-def/k-only/emb`, C3 tier files, C3 tuning data, keep-best per block):

- **R5-E**: 6 epochs instead of 2, latent weights only (run 4's other settings).
- **R5-S**: 6 epochs, latent weights and the integer scales (Q5_K 6-bit scales and minimums, Q6_K int8 scales) at
  `--lr-s 1e-3`, d/dmin frozen. The pilot's divergence came from d/dmin and partly from the 6-bit scales at
  `--lr-s 1e-2`; keep-best keeps the epoch with the lowest held-out block MSE, epoch 0 (untouched) included.

Each tuned arm: harness eval (`qat_eval.py`), GGUF (`qat_gguf.py`), llama.cpp KLD on the GPU (`session_h.py --gpu`)
against the GPU results of the same texts (run 4's tuned and untuned arms, llama.cpp's Q8_0 and Q6_K-imat-defemb).
Cost (estimate): about 32 min tuning and 17 min harness eval per arm, 10 min GPU KLD; about 2 h on the desktop.
What it decides: if neither knob lowers the T2 ratio by at least 10% against run 4 on the GPU, block-wise tuning of
these tiers is near its limit and T2 needs a different tier or method.

## Run 5b (added 2026-11-03): the integer scales at rates that can move them

Asked by the author on 2026-11-03 after run 5. R5-S was inert: at `--lr-s 1e-3`, Adam's drift over 336 steps
(about 0.34) never reaches the 0.5 that changes a straight-through-rounded integer scale, and R5-S came out byte for
byte equal to R5-E (`RESULTS.md` § QAT run 5). Same setup as R5-S (run 4's Q6_K-size arm, C3, 6 epochs, keep-best,
d/dmin frozen), two rates:

- **R5-S3**: `--lr-s 3e-3` (drift up to about 1 unit).
- **R5-S10**: `--lr-s 1e-2` (up to about 3.4 units; the rate that degraded block 2 in the Q4_K diagnostic, here
  under keep-best, which can fall back to epoch 0).

New check, `scripts/qat_scale_diff.py`: per type, the integer scales changed against R5-E's tensors (whose scales
are the file's), their largest change, and the fp16 scales changed (must be 0, d/dmin frozen). Run first on R5-S
against R5-E as a control (0 expected). Each arm then: harness eval, GGUF, GPU KLD, as run 5; table
`analysis_r5b.{json,md}` from `scripts/analyze_qat_run5.py --arms S3 S10 --e-dir run5`. Data
`results/desktop/qat/run5b/`. Cost (estimate, run 5's times): about 45 min per arm, 1.5 h.
What it decides: whether trained integer scales add to latent-weight tuning at Q6_K size on the GPU; if neither
lowers T2 by 5% against R5-E on at least four of five sets, they are dropped for these tiers.

*Note 2026-11-03, after run 5b*: neither rate helped (T2 0.975-1.033 of R5-E's); at most 0.067% of the scales
moved. Integer scales are dropped for these tiers. Results: `RESULTS.md` § QAT run 5b.
