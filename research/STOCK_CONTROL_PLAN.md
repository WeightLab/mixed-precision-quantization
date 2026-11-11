# Stock-build control plan (2026-11-11)

Found on 2026-11-11 (`RESULTS.md` § Placement step 1, correction): the desktop GPU build used since placement step 1
is gguf-compression's patched llama.cpp tree, whose defaults below Volta change `mmvq` (1 warp at one column), the
`mmq` configuration and the Q4_K min term at 8 columns. Every comparison was made with one binary, but the GPU times,
the step-1 rates and possibly the KLDs are that build's. The author asked (2026-11-11) for the comparison data to be
checked against stock llama.cpp.

Builds: patched `work/llama.cpp-gqz-cuda/build-cuda` (built 2026-11-09) and stock `work/llama.cpp/build-cuda` (same
commit 8f97d82da, same CMake flags: CUDA arch 61, FA on, graphs on, native, shared libs; built 2026-10-26, llama-bench
2026-11-08; its tree has no changed tracked file). Run after session TA, on its files (Qwen3-1.7B):
- quantization: llama.cpp's mixes with imatrix C3 made by each build (same bytes expected: the quantizer is not
  patched); uniform `--pure` Q8_0, Q6_K, Q5_K, Q4_K files;
- KLD on C1p and E1, every layer on the GPU, both builds: the three mixes, `pa_00`, `pa_04`, `pa_08` and the tuned
  `pa_00`, `pa_08`;
- time per token (`llama-bench -p 0 -n 64 -r 3`, 5 rounds, builds in turn): session PT's six eqtime arms and their refs
  at their `-ngl`, and the four pure files on the GPU (`-ngl 99`).
Script `scripts/stock_control.sh`, analysis `scripts/stock_control.py` (tests `tests/test_stock_control.py`, mutants
M-SC1..M-SC3). *Estimate*: about 1 h.

What the answers change: if arm / ref times or KLD ratios move between builds, the conclusions of placement steps 1-2
and sessions AQ, PT, PB that rest on them are restated for stock llama.cpp; the step-1 GPU rates are re-measured on
the stock build if the pure-type ratios differ by type.

## Run log

2026-11-11, desktop, repo commit 559a783. Started 11:52 UTC after session TA's `TA_DONE`, `SC_DONE` 12:31 UTC (39
min); every step exit 0. Patched `work/llama.cpp-gqz-cuda`, stock `work/llama.cpp`, both 8f97d82da; library
sha256 and `LLAMA_MMVQ` string counts in `run.log`. Fetched whole to `results/desktop/stock_control/`, home paths
stripped. Results `RESULTS.md` § Stock-build control. The step-1 GPU rates were not re-measured on stock.
