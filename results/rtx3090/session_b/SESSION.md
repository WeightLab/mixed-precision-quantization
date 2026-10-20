# Session B on the same rented RTX 3090 as session A (2026-10-19)

Protocol: `research/SESSION_B_PROTOCOL.md`. Runner: `pod/run_session_b.sh` (`MACHINE=rtx3090`). Predictions:
`PREDICTIONS.md` § Session B (commit `8990e6a`, before the run). Analysis: `analysis.json` / `analysis.md`
(`scripts/analyze_session_b.py --dir results/rtx3090/session_b --prev results/rtx3090/session_a`).

## Machine
- The session A pod (`../session_a/SESSION.md`): Lium community pod, NVIDIA GeForce RTX 3090 (24 GB), driver 580.178.04,
  AMD Ryzen 9 5950X (32 threads), Linux 6.8.0-146, Python 3.12.3, torch 2.12.0+cu130, transformers 5.17.0, numpy 2.5.2
  (`env_info_20261019T195818.json`, `pip.txt`). Added for this session: gguf 0.19.0, sentencepiece 0.2.2.
- llama.cpp b11727 (8f97d82d) built on the pod, CPU only (`llamacpp_BUILD_INFO.txt`, `build_llamacpp.log`).
- Container cap 13 GiB (`memory.max` 13958643712), as in session A.
- Rate 0.30 $/h. The pod was rented at about 15:02 UTC for session A (results fetched 18:02); session B's preparation
  started at 19:31, `ALL DONE` at 21:52:25, results fetched 21:54. Billed time to the fetch about 6.9 h, about 2.1 $
  for both sessions (estimated from the rate; the deletion time is set by the user). The pod was idle about 1.5 h
  (18:02–19:31, about 0.45 $) while the session B scripts were written and tested on the dev box.

## Code
The pod copy has no `.git` (rsync excludes it), so `git_commit` in `env_info_*.json` is empty. The session ran the code
of commit `9069ba3` (`scripts/session_b.py`, `scripts/prep_baselines.py`, `pod/run_session_b.sh`, `scripts/session_a.py`
as the harness); the working tree had no changes to those files afterwards.

## Runs (UTC)
| when | what | outcome | log |
|---|---|---|---|
| 19:31–19:32 | Hessians, 196 matrices, 65536 tokens of C1, GPU | 19 s, 112 files | `prep_hessians.log`, `hessians_vs_devbox.txt` |
| 19:3x–19:37 | GPTQ with 24 workers | stopped by hand at 11.5 GB anon (cap 13 GiB) | `failed_attempts/prep_gptq_24workers_near_cap.log`, `mem_gptq_24workers.log`, `README_gptq.txt` |
| 19:38–19:41 | GPTQ with 12 workers, widths 2/3/4/6/8 | 164.1 s; `mem_gptq.log` starts with the 24-worker residue (11.1 GB anon at 19:37:50) and ends at 5.5 GB | `prep_gptq.log`, `gptq.json` |
| 19:38 | llama.cpp build | 30 threads | `build_llamacpp.log` |
| 19:41–19:58 | BF16 GGUF, C1 text (65536/65536 tokens re-tokenized identically), imatrix, 17 quantizations, dequantization to npy | all 17 arms | `prep_llamacpp.log`, `llamacpp.json`, `inputs/llamacpp_commands.log`, `inputs/imatrix-C1.gguf` |
| 19:58–21:52 | session, stages b0 … b8 and bpw (`--bpw-workers` default 1) | 747 evaluations in `evals.jsonl`, 6845 s | `run.log`, `mem.log` |

Stage durations (`run.log`): b0 50 s, b1 96 s, b2 1070 s, b3 316 s, b4 83 s, b5 1523 s, b6 1846 s, b7 579 s, b8 810 s,
bpw 464 s. Peak anonymous memory during the session 10.3 GB (21:31, start of b8, four RTN caches filled); `cur` reached
the cap with file cache during the llama.cpp step (3.1 GB anon). Probe evaluations with file-mapped plans (GPTQ,
llama.cpp) take about 8.8 s against 3.7 s for RTN plans.

Not fetched (regenerable from the scripts, `work/` on the pod): the GPTQ matrices (`work/b_gptq`, ~10 GB), the GGUF
files and dequantized llama.cpp arms (`work/b_llama`, ~7.5 GB), the Hessians (`work/b_H`). `tmp_bpw/` is the packing
scratch of the bpw stage (emptied). Per-file md5 of the fetched copy matched the pod's.

## Deviations from the predictions and failures
- **b0 is not bit-identical to session A** (`b0_cross_session.json`): uniform RTN 4 re-evaluated in a new process gives
  per-sequence KL that differs by up to 0.31% (relative, one sequence), 6e-5 relative on the E1 mean. Repeats inside one
  process are identical (session A s0; here `b7/bg4` vs `b0/uniform4@probe`), and the B₄ {6,4,3} arm, which got the same
  allocation as in session A, differs across sessions by the same amount. Hypothesis: cuBLAS or kernel selection differs
  between processes. All comparisons in the analysis are within one session except where stated.
- The unit-level arms at B₃ ({4,3}, {5,4,3}) were infeasible: the unit budget is the matrix budget minus the 172,480 bits
  of tier maps, which is below the all-3-bit size (the smallest tier is 3). A design defect of the protocol: unit-level
  B₃ arms need a 2-bit tier (session A used {8,4,2}). Recorded in `b8_allocations.json`.
- GPTQ with 24 workers approached the container cap (above). Twelve workers finished in 164 s.
