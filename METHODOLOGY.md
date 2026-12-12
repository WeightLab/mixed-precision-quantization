# Methodology

Written 2026-10-28 (review of that day, `research/REVIEW_2026-10-28.md`). It gathers the protocol common to the
sessions; the details of each session are in its plan (`research/*_PLAN.md`, `*_PROTOCOL.md`) and at the head of its
`RESULTS.md` section, which win where they differ. Numbers are not repeated here (NORMS 4.3).

## Question

Given a total size, which bit width should each weight matrix of a model get so that the quantized model's outputs
stay closest to the BF16 model's? The comparison that matters is against llama.cpp's own files at the same size. The
author's targets are in `research/TARGETS.md`.

## Model and data

- Model: `Qwen/Qwen3-0.6B-Base`, revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` (`data/qwen3-0.6b-base/manifest.json`):
  196 linear matrices in 28 decoder blocks and a tied embedding (151,936 × 1,024). Session S used SmolLM2-360M, the
  noise-floor run SmolLM2-135M.
  From 2026-11-09 on: Qwen3-1.7B (placement, sessions AQ, PT, PB, TA), Qwen3-4B (AQ4), SmolLM2-1.7B (AX),
  Qwen2.5-Coder-14B-Instruct (QC, QD, QA) and 32B-Instruct (QA); each section names the revision.
- Token sets, 512-token sequences, built by `scripts/make_data.py` and `scripts/make_data_m.py` (sources, ranges and
  sha256 in `data/<tag>/manifest.json`, `manifest_m.json`; the token ids are tracked):
  - C1: WikiText-2 train tokens 0-65,535 (calibration: imatrix, GPTQ, Hessians, QAT).
  - C1p, C2 (probe sets): WikiText-2 train from token 2²⁰; Catalan Wikipedia articles from index 0. Costs and plans
    use the first 16 sequences of each. They cover few documents (review 2026-10-24, finding 1).
  - E1, E2, E3 (held out): WikiText-2 test; Catalan Wikipedia from article 20,000; Python standard library top-level
    modules. Not used for any choice.
  - C3 (session M on): mixed calibration, English, Catalan and code in turn. L1-L3: 16 × 2,048-token sequences for
    long context.
  - Any window sharing 32 tokens with an earlier set is dropped.

## Metrics

- **Harness KL**: KL(BF16 ‖ quantized) per token from our PyTorch forward pass (`mpq/eval.py`), averaged over
  positions 1-510 of each sequence. Position 0 is excluded from 2026-10-23 on: it dominated the earlier all-position
  metric (`RESULTS.md` top correction, `INVENTORY.md` § 1).
- **llama.cpp KLD**: `llama-perplexity --kl-divergence` (b11727, commit 8f97d82), positions 256-510 of each chunk, on
  the GGUF files themselves. This is the measure the targets use. Unless a section says otherwise it ran on the
  desktop CPU, whose k-quant kernels quantize the activations (`RESULTS.md` § Act floor on GPU).
- Ratios are written ours / theirs (or tuned / untuned) at the same file size. Intervals, where given, are 95% over
  sequences.

## Method

1. **Tiers**: llama.cpp's own quantized tensors (Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS, Q3_K, from `--pure` files with the
   imatrix), dequantized with gguf-py; earlier sessions used RTN g128 and GPTQ tiers.
2. **Costs**: the harness KL of the model with one matrix at a tier and the rest BF16 ("bg16 single-matrix cost").
3. **Plan**: an exact MILP over the summed costs (additive model) at a size budget (`mpq/alloc.py`). The additive
   prediction is checked against the measured KL of each planned arm.
4. **Files**: each plan is written as a GGUF by `llama-quantize --tensor-type-file` (`scripts/session_h.py` h0), and
   every linear (and the embedding when allocated) is checked bit for bit against the tensor the harness evaluated
   (h1). The tuned (QAT) tensors are written into a copy of llama.cpp's file (`scripts/qat_gguf.py`) and checked the
   same way.
5. **QAT** (from 2026-10-24): block-wise tuning of the k-quant tensors against the BF16 block outputs
   (`scripts/qat_blockwise.py`, `research/QAT_PLAN.md`), on C1 or C3 sequences 0-111, best kept on 112-127; the scored
   sets are disjoint from these.

## Hardware and software

- Dev box, no GPU: an Intel Core i3-2365M with 3.6 GB RAM until October 2026 (tests, analysis, round-1 CPU runs), an
  Intel Core i5-3470T from 2026-11-03 (§ idx8 tensors in a GGUF); each `env_info` names its CPU.
- RTX 3090 pod: sessions A and B (`results/rtx3090/`).
- Desktop (Ryzen 3 1300X, 32 GB, GTX 1050 Ti 4 GB, WSL2 Ubuntu 24.04): sessions C onward (`results/desktop/`);
  harness on the GPU from 2026-10-23 after the GPU-CPU check (`RESULTS.md` § GPU validation).
  *Note 2026-11-11:* its llama.cpp GPU build (placement step 1 onward, 2026-11-09) is gguf-compression's patched tree,
  whose Pascal defaults change `mmvq`, `mmq` and the Q4_K min term; GPU times are that build's (`RESULTS.md` §
  Placement step 1, correction of 2026-11-11; control against stock llama.cpp in § Stock-build control).
- One cloud x86 CPU: the act-floor study (`research/cloud/act_floor/`).
- RunPod A40 pod: session QC (`results/pods/session_qc/`).
- One AMD Instinct MI300X VF (AMD Developer Cloud droplet, ROCm 10.2, torch nightly for ROCm, llama.cpp 8f97d82da built
  with `GGML_HIP`): session QA (`results/mi300x/session_qa/`). The A40 and the MI300X are not GPUs of one class
  (48 GB GDDR6 and 37.4 TFLOPS FP32 against 192 GB HBM3 and 163.4 TFLOPS FP32 matrix, specifications), so times
  between them compare the two cards, not the two vendors.
- Versions per run in `env_info_*.json` and `conditions*.txt` (GPU, driver, CUDA, llama.cpp commit). The repository
  commit is in `conditions*.txt`; `env_info` leaves it empty because runs used code copies (`INVENTORY.md` § 6b).

## Correctness

- Unit tests in `tests/` against independent ground truth (gguf-py and ggml's own dequantization, explicit equations);
  each new module's mutants and whether they were caught: `tests/MUTANTS.md`. The full suite and ruff ran before
  each session from session C to the review checks of 2026-11-03 (`suite_*.txt` in the result directories); no suite
  file was kept for the sessions of 2026-11-09 on (noted 2026-12-12).
- Bit-for-bit checks of every GGUF tensor against the harness tensor (step 4 above).
- Predictions for every session are committed before its run (`PREDICTIONS.md`), checked one by one after, misses kept.

## Threats to validity

- ~~One model (Qwen3-0.6B-Base); session S's second model was compared with uniform RTN only.~~ (2026-12-12) Targets and the
  allocation studies on one model, Qwen3-0.6B-Base; the tuning pipeline on five more (Qwen3-1.7B and 4B, SmolLM2-1.7B,
  Qwen2.5-Coder-14B and 32B), one run each.
- Probe sets drawn from few documents; costs chosen on one domain lose 2-13% on another (review 2026-10-24).
- Calibration asymmetry: llama.cpp's references mostly use the English C1 imatrix, our costs saw English and
  Catalan (session M bounds the imatrix's effect; stated per section).
- The harness and llama.cpp differ by up to 0.15 in ratio on the same sequences.
- Context: 512 tokens, plus 2,048 in session M only.
- One tuning seed per QAT arm, not repeated. GPU determinism checked once: session M's Q4_K tuning, rerun with seed 0
  on 2026-11-03, gave the same 196 files byte for byte (GTX 1050 Ti, `review_checks/a2/codes_compare.json`).
- ~~The CPU back-end for every target figure; the GPU only in the act-floor study, on one card.~~ (2026-12-12) Target figures
  on the CPU, and on one GTX 1050 Ti from 2026-11-03; sessions AQ-QA on a GTX 1050 Ti, an A40 or an MI300X, one card
  each (back end named per section).

## How to reproduce

1. Environment: Python venv with the versions in any `env_info_*.json`; llama.cpp b11727 built by
   `scripts/build_llamacpp.sh`.
2. Data: `scripts/make_data.py --tag qwen3-0.6b-base` and `scripts/make_data_m.py` (compare with the manifests).
3. Baselines: `scripts/prep_baselines.py llamacpp` (BF16 GGUF, C1 imatrix, every llama.cpp file, dequantized tiers).
4. Each session: its script in `scripts/` (`session_<x>.py`, `qat_*.py`) with the stages and arguments named in the
   docstring and recorded in the session's `conditions*.txt` and `chain.log`, at the commit named there; the analysis
   by `scripts/analyze_<x>.py`.
5. Tests: `python -m pytest` from the repository root (about 4 min on the desktop).

## Where the raw data is

Result files, logs and analyses are under `results/<machine>/<session>/`. GGUF files, dequantized tiers, logit bases
and Hessians are not in git: `ARCHIVE_INDEX.md` lists what is archived (up to 2026-10-24) and what is not yet.
