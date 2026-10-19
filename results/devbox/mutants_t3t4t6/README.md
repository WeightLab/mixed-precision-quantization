Mutant runs for T3/T4/T6 (quant, pack, bpw, alloc), devbox, 2026-10-19. `run_mutants_t3t4t6.py` applies each mutant
as an exact string replacement on a scratch copy of the repo and runs the listed tests; `run3/` holds the final run's
logs (one per mutant; summary in `run3.log`), every mutant failing at least one test. `gguf_real.log`: `gguf_bpw` on the
Llama-3.2-1B Q8_0 and Q4_K_M files (run without the shared lock, ~730 MB peak; weaker evidence: scratch log). Local
paths replaced by placeholders.
