# Session AQ plan: an automatic imatrix-and-tuning pipeline, and step 2's arms against it (2026-11-09)

Asked by the author on 2026-11-09: a script that takes a model with no published imatrix and makes the imatrix and
the quantized files itself, with calibration text that is not English only, plus the block-wise tuning of the QAT
runs; and the comparison of placement step 2 against llama.cpp's real mixes with an imatrix. Prepared 2026-11-09;
the author gave the go the same day. Code `scripts/autoquant.py`, `scripts/autoquant.sh`
(tests `tests/test_autoquant.py`, mutants M-AQ1..M-AQ4); predictions `PREDICTIONS.md` § Session AQ, committed before
the run.

## Model and data

- Qwen/Qwen3-1.7B, revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e (`scripts/prep_baselines.py` KNOWN_REVISIONS),
  converted to a BF16 GGUF by the llama.cpp tree's `convert_hf_to_gguf.py` (placement steps 1-2 used a BF16 file
  converted earlier for gguf-compression; part A rebuilds step 2's files from the new one and checks their KLD).
- Token sets: those of `data/qwen3-0.6b-base`. Measured on the dev box (`results/devbox/autoquant/tokenizer_check.json`):
  the Qwen3-1.7B tokenizer encodes the decoded text of every row of C1, C3, C1p, C2, E1, E2, E3 (832 rows) to the
  same ids as the Qwen3-0.6B-Base tokenizer. The run repeats the check on the desktop.
- Calibration: C3 (128 x 512 tokens; 43 English, 43 Catalan, 42 code; session M) for the imatrix and the tuning; C1
  (English WikiText) for one imatrix, to measure the language effect on a second model.
- Evaluation: KLD(BF16 || file) with `llama-perplexity`, every layer on the GPU, base logits from BF16 on the CPU,
  positions 256-510 of the first 16 sequences of C1p (English), C2 (Catalan), E1 (English, held out), E2 (Catalan,
  held out), E3 (code, held out): the same 16 x 512 tokens as step 2's C1p (step 2's E1 text was the first 32 sequences, found 2026-11-09
  during the run: its E1 numbers are not comparable with these). C3 shares no 32-token window with
  them.

## Part A: the pipeline

1. imatrix on C3 and C1 (`llama-imatrix`, CPU, `-c 512`).
2. llama.cpp's own mixes with the C3 imatrix: Q4_K_M, Q5_K_M, Q6_K (llama.cpp's default embedding and output
   types); with no imatrix; Q4_K_M with the C1 imatrix; Q8_0.
3. Tuning of each C3 mix: `scripts/qat_blockwise.py` with session M's settings (latent weights only, 2 epochs, keep
   best of the held-out block MSE, 112 training and 16 held-out C3 sequences, lr 1e-5), every linear tuned at its own
   type (Q4_K, Q5_K, Q6_K, Q8_0); embedding and output not tuned.
4. `scripts/qat_gguf.py` writes the tuned blocks into a copy of the mix: same size and layout, every linear checked
   bit for bit against the tuned tensors.
5. Step 2's files rebuilt from the new BF16 file (uniform `--pure` Q5_K and Q6_K; eqkld and eqtime arms for both
   baselines and both budgets).
6. KLD of every file on the five texts.

Order: decisive steps first; each tuning is written and its tensors deleted before the next.

## Part B: under step 2's VRAM budgets (0.5 and 1.0 GB of weights)

Each file at the largest `-ngl` whose GPU weights (the output and the last n - 1 layers, linears only, as step 2
counts) fit the budget, from the file's own tensor sizes (`autoquant.py ngl`). Timed as step 2's run 2c: 5
interleaved rounds of `llama-bench -p 0 -n 64 -r 3 -t 4 --repack 0`; per budget, each file's time over Q5_K_M-C3's,
the median of the per-round ratios. Files: the three C3 mixes (tuned files have the same layout and the same time),
step 2's uniform baselines and its joint arms at their budget.

## Questions it answers

- How much the imatrix and its language move llama.cpp's files on Qwen3-1.7B (session M measured 0.6B-Base).
- What the tuning adds on top of llama.cpp's best practice (imatrix, its own mixes), at the same size.
- Whether step 2's placement-aware types (no imatrix, no tuning) still help against llama.cpp's mixes with an imatrix
  and against the tuned files, at the same budget.

## Not covered

- Our type allocation (sessions K-L) needs per-matrix costs: hours per model; left out of the automatic pipeline.
- Chat-format calibration for an instruction model: Qwen3-1.7B is post-trained, the calibration text is plain.
- One model, one GPU (GTX 1050 Ti); other architectures need `qat_blockwise.py`'s block code adapted.

## Cost and machine

Desktop only (no rental). *Estimates*: part A 6-11 h (two CPU imatrices 1-2.5 h; three tunings 25-70 min each,
scaled from session M's 10.8-11.0 min on Qwen3-0.6B-Base by the 3.2x weights per block; about 95 KLD runs of about
20 s); part B 1-2 h. Disk: about 45 GB at the peak (the runner refuses with less than 60 GB free). Logs are fetched
with home paths stripped.

## Run log

- 2026-11-09 20:3x UTC, first launch: detached in WSL, killed when WSL shut down after the ssh session closed (no job had
  finished). Relaunched in the foreground of a held ssh session.
- 2026-11-09 21:22 UTC: `imatrix C3` exit 127, `llama-imatrix` not built in the CUDA tree; its three quantizations
  failed after it. Chain stopped by hand; `llama-imatrix` built from the same tree (8f97d82da, build 11727); resumed
  with `jobs_a_resume1.txt` (part A from `imatrix C3`, without the finished `quant Q8_0`). The bases, Q8_0, texts
  and checks of the first try stand.
- 2026-11-10 01:21 UTC: part A finished; part B 01:21-01:35 UTC; AQ_DONE. Results in `RESULTS.md` § Session AQ.
  Desktop work files (`~/compression/autoquant`, about 30 GB) kept for now.
