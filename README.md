# mixed-precision-quantization

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, the measurements and the documentation;
> the author chose what to build and measure, and decides what is published.

Research on making **GGUF files with lower error than llama.cpp's own files of the same size**. The files are standard
GGUF and run unchanged in stock llama.cpp. Two methods, used alone or together:

1. **Mixed precision**: measure how much each tensor (or layer) of a model adds to the error when it is quantized to
   each of llama.cpp's types, then choose one type per tensor that minimises the summed error at a given file size
   (an exact integer program up to 700 units, a greedy above; `mpq/alloc.py`). The plan is written by
   `llama-quantize --tensor-type-file`.
2. **Tuning** of the quantized weights: block by block, the codes of each decoder block's quantized linears (in their
   own k-quant format, through a straight-through rounding) are trained to reproduce the BF16 block's output on
   calibration text, and the best epoch on held-back sequences is kept (`scripts/qat_blockwise.py`, after EfficientQAT's
   Block-AP). The scales and minimums stay at llama.cpp's values in every run reported below (training them gave no
   gain, QAT runs 5 and 5b). The tuned blocks are written into a copy of the file, same size and layout
   (`scripts/qat_gguf.py`), and every written tensor is checked bit for bit against the one that was tuned.

Error is the KL divergence of the file's next-token distribution from the BF16 model's (`llama-perplexity
--kl-divergence`), on English, Catalan and Python text: probe sets C1p and C2, from which costs and plans were
measured, and held-out sets E1-E3, never used for a choice.

## Results

Status 2026-12-12: the last session ran on 2026-11-26 (session QA); no work is under way.

All measured; ratios are KLD of our file / KLD of the file named, at the same size unless stated. Each line's
section in `RESULTS.md` gives the data files, conditions and per-text values.

| model, back end | our file | against | KLD ratio | section |
|---|---|---|---|---|
| Qwen2.5-Coder-14B-Instruct, AMD MI300X | mixed precision (session QD's types) + tuning, 0.35% larger | our Q4_K_M, same imatrix | 0.59-0.65 | Session QA |
| same | Q4_K_M, tuned | our Q4_K_M, untuned | 0.79-0.86 | Session QA |
| Qwen2.5-Coder-14B-Instruct, NVIDIA A40 | Q4_K_M, tuned | bartowski's published Q4_K_M (our untuned file: 0.88-1.00 of it) | 0.77-0.85 | Session QC |
| Qwen3-1.7B, GTX 1050 Ti | llama.cpp's Q4_K_M, Q5_K_M, Q6_K, tuned | the same files untuned | 0.51-0.77 | Session AQ |
| Qwen3-0.6B-Base, CPU | mixed precision (linears and embedding) | llama.cpp's default Q4_K_M / Q6_K, English (C1) imatrix | 0.57-0.75 / 0.76-0.88 | Session L run 2 |
| same | mixed precision + tuning | llama.cpp's Q4_K_M, English (C1) imatrix | 0.42-0.61 | QAT run 3 |
| same | mixed precision + tuning, mixed (C3) imatrix | llama.cpp's Q4_K_M, same C3 imatrix | 0.39-0.49 | Session M |

Scope: one model per row, one GPU or CPU per row, one tuning seed per file, KLD at positions 256-510 of each
512-token sequence; ranges over the probe and held-out sets together (each section gives the held-out values alone). Tuning the 14B model took 616 s on the MI300X and 3,171 s on the A40.

What did not work, kept with why (`RESULTS.md`, `INVENTORY.md`):

- The author's targets T2 (a Q6_K-size file as near Q8_0's error as possible) and T3 (a Q4_K_M-size file near Q6_K's)
  are far on Qwen3-0.6B-Base: T2 3.5-4.5 times Q8_0's KLD on the CPU, 2.1-2.8 on the GPU; T3 not met. T1 is met
  (`research/TARGETS.md`).
- The first sessions' gains were mostly an artifact of position 0 (correction at the top of `RESULTS.md`).
- Choosing types and GPU placement together under a VRAM budget, over tiers without an imatrix (placement step 2),
  lost to llama.cpp's own mixes with one (session AQ). Over the imatrix tiers the same choice gives 0.68-0.93 of the
  mixes' KLD at 0.95-1.06 of their time (session PT), 0.74-1.07 when both are tuned (session TA).
- More tuning epochs and tuning the integer scales gave no gain (QAT runs 5, 5b). Low-rank adapters on RTN weights
  help at ranks 8-16 and lose to uniform files of the same size from rank 32, measured at 3.3-5.6 bits per weight
  (adapter study).

Side finding (one GTX 1050 Ti, llama.cpp b11727): the CUDA MMQ (DP4A) Q4_K/Q5_K kernels use the unquantized activation
sum in the min term, which adds most of the activation error at those types (§ Act floor on GPU). Not reported upstream.

## Using it

The pipeline from a Hugging Face model to tuned GGUF files is `scripts/autoquant.sh`, run on a job list from
`scripts/autoquant.py jobs` (BF16 GGUF, imatrix on mixed calibration text, llama.cpp's mixes, tuning, writing and
checking, KLD). Mixed-precision plans come from `scripts/placement_tiers.py` (session PT) or `scripts/placement_qc.py`
(session QD) and are quantized by the job list's `pquant` jobs. The tuning steps on their own, with the settings of
every run from session AQ on (the Qwen3-0.6B-Base runs before it tuned Q4_K and Q5_K only, with C1 or C3 calibration
and an allocation plan; their sections give the command lines):

    python scripts/qat_blockwise.py --gguf FILE.gguf --save-dir TUNED/ --out RECORDS/ --model HF_ID --data-tag qwen3-0.6b-base \
        --calib C3 --blocks 0-<layers-1> --epochs 2 --keep-best --lr-s 0 --lr-d-rel 0 --tune-types Q4_K Q5_K Q6_K Q8_0 --device cuda
    python scripts/qat_gguf.py --gguf FILE.gguf --qat-dir TUNED/ --file FILE-tuned.gguf --out RECORDS/ --model HF_ID

The token sets in `data/` were made with the Qwen3 tokenizer; for another model, `scripts/autoquant.py tokcheck` checks
that its tokenizer gives the same ids, or make new sets with `scripts/make_data.py`.

It is research code: each script's docstring says what it takes, and each session's command lines are recorded in its
result folder. Environment and llama.cpp build: `METHODOLOGY.md` § How to reproduce. Tests: `python -m pytest`.

## Layout

| path | holds |
|---|---|
| `mpq/` | the library: k-quant formats and fake-quantizers, the evaluation harness, the allocator, data loading |
| `scripts/` | one script per session or step (`session_<x>.py`, `qat_*.py`, `placement_*.py`, `autoquant.*`) and its analysis (`analyze_<x>.py`) |
| `pod/` | scripts run on rented GPUs |
| `tests/` | unit tests against gguf-py and ggml's own dequantization; mutants in `tests/MUTANTS.md` |
| `data/` | the token-id sets and their manifests (sources, revisions, sha256) |
| `results/<machine>/<session>/` | every session's logs, JSON and analyses |
| `research/` | plans, literature reviews, reviews of the work, targets |
| `llamacpp_idx8/` | a llama.cpp patch that loads lossless idx8-coded BF16 tensors from a GGUF |
| `RESULTS.md`, `PREDICTIONS.md`, `METHODOLOGY.md`, `INVENTORY.md` | results by session; predictions committed before each run; method; every session in date order |

GGUF files, Hessians and logit bases are not in git; `ARCHIVE_INDEX.md` says what was archived.

## History and review

The repository was regenerated on 2026-12-12, before it went public, to keep small private details (a user name, a
home path, SSH public keys, pod addresses, a machine's host name) out of its history; contents and dates are otherwise
unchanged. Commit hashes cited before that date are mapped in [REWRITTEN_HASHES.md](REWRITTEN_HASHES.md); the checks
are in `history/`. The review before publication and what was done with each finding:
[REVIEW_2026-12-12.md](REVIEW_2026-12-12.md).

## How this was made

Written with Claude Code (Anthropic), under the author's direction. Claude Code wrote most of the code and
documentation, ran the sessions and wrote the literature reviews from the primary texts; the author chose what to build
and measure, and decides what to publish. Every commit carries a `Co-Authored-By` trailer. Rules: [NORMS.md](NORMS.md);
reporting a problem: [REPORTING.md](REPORTING.md). Outside work used: [ATTRIBUTION.md](ATTRIBUTION.md).

## Licence

Code and documentation: MIT ([LICENSE](LICENSE)). `mpq/ecsq.py`, `llamacpp_idx8/idx8.patch` and
`results/desktop/act_floor_gpu/sum_test/vecdotq.patch` are derived from llama.cpp (MIT, Copyright (c) 2023-2026 The
ggml authors, [LICENSE.llama.cpp](LICENSE.llama.cpp)). The token-id sets in `data/` are derived from texts under their own
licences ([ATTRIBUTION.md](ATTRIBUTION.md)).
