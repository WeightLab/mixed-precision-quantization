# Session M plan: mixed calibration, long context (2026-10-25)

Approved by the author on 2026-10-25 (steps 1-3 and 6.1 of the 2026-10-25 next steps). This plan covers steps 1 and
2; steps 3 (QAT formats for Q6_K and Q8_0, target T2) and 6.1 (a file at 4 bits per weight overall) get their own.
Predictions `PREDICTIONS.md` § Session M, committed before the run.

## Step 1: one calibration set for both sides

Session L and the QAT runs compared our files with llama.cpp's under unequal calibration: our single-matrix costs
saw English and Catalan (C1p, C2), llama.cpp's imatrix and our QAT saw English only (C1). At Q5_K the English-only
tuning did not help Catalan and made code worse (`RESULTS.md` § QAT run 3).

- Data: C3 (`scripts/make_data_m.py`, `data/qwen3-0.6b-base/manifest_m.json`): 128 x 512 tokens, 43 English, 43
  Catalan, 42 code, interleaved, windows spread over many documents, sharing no 32-token window with any other set.
- llama.cpp side (`scripts/prep_m.py`): `imatrix-C3.gguf`; the tier files (pure Q6_K, Q5_K, Q4_K) and llama.cpp's own
  default Q6_K, Q5_K_M, Q4_K_M files made with it.
- Our side: QAT (run 2's configuration) with `--calib C3` on the C3 tier files: every linear Q4_K, every linear Q5_K,
  and session L's allocation at the default Q4_K_M size (its tiers unchanged: they were chosen from the C1-imatrix
  costs, a stated limit).
- Measures: harness (probe and E1-E3) and llama.cpp KLD (C1p, C2, E1, E2, E3), every file against llama.cpp's file of
  the same size and the same imatrix.

## Step 2: long context

`scripts/long_ctx.py`: L1, L2, L3 (16 x 2048 tokens each, English, Catalan, code), `llama-perplexity -c 2048`
(positions 1024-2047) and `-c 512` on the same text (positions 256-511), on session L's and session M's files and the
llama.cpp references; the question is whether our ratio to llama.cpp at the same size changes with context length.
