# Baseline quantizer tests (devbox, 2026-10-19)

Logs of `tests/test_baselines.py` and of its mutant runner (`run_mutants.py`, mutants listed in `tests/MUTANTS.md`,
section "Baselines"), produced in `work/baselines_run/` and copied here with local path prefixes removed.

- `full_suite.log`: 16 passed, 1 skipped (GPTQModel not installed: it pins numpy 2.2.6), 793.67 s. Run before the last
  change to the AWQ test; `awq_clean.log` is the re-run of the three AWQ tests after it (3 passed).
- `mutants*.log`: each mutant makes at least one test fail (`MUT_EXIT 0` = every listed mutant was caught).
- `llamacpp_BUILD_INFO.txt`: llama.cpp b11727, commit 8f97d82da33b5f4262a87b9c4208298378b8a165, CPU build.

Measured on SmolLM2-135M only: its 576-wide rows are not a multiple of 256, so llama-quantize falls back from k-quants on
every tensor but ffn_down (Q4_K_M = 5.5431 non-embedding bpw); SmolLM2 cannot stand in for Qwen3 in llama.cpp
comparisons. No baseline has been run on Qwen3-0.6B yet.
