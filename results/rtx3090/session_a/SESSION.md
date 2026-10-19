# Session A on a rented RTX 3090 (2026-10-19)

Protocol: `research/SESSION_A_PROTOCOL.md`. Runner: `pod/run_session_a.sh` (`MACHINE=rtx3090`).

## Machine
- Lium community pod: NVIDIA GeForce RTX 3090 (24 GB), driver 580.178.04, AMD Ryzen 9 5950X, Linux 6.8.0-146, Python 3.12,
  torch 2.12.0+cu130, transformers 5.17.0 (all in `env_info_*.json`, `nvidia_smi_q.txt`, `pip_*.txt`).
- Host RAM: the panel shows 30 GB, but the container cgroup caps it at 13958643712 bytes (13 GiB), measured by the
  allocation test of the runner and by `memory.max`. The panel figure is not usable as a budget.
- Rate 0.30 $/h. Rented at about 2026-10-19 15:02 UTC (first record), results fetched 18:02 UTC; billed duration about 3.0 h,
  cost about 0.9 $ (estimated from the rate; deletion time set by the user).

## Code
The pod copy had no `.git` (rsync excludes it), so `git_commit` in `env_info_*.json` is empty. The main session ran the
code of commit `ba9fc16`; the bpw stage was re-run alone with `ee1a3d9` (adds `--bpw-workers`, default 1).

## Runs
| when (UTC) | what | outcome | log |
|---|---|---|---|
| 14:57 | full session, first attempt | OOM-killed by the 13 GiB cap during s0 (4.8 GB anon after load, 11.9 GB at death) | `failed_attempts/run1_oom_killed.log` |
| ~15:10 | s0+s1 test after the memory fixes, 4 GiB cache | passed, peak 13.09 GB current (too close: cache cut to 2 GiB) | `failed_attempts/test_s0s1_after_fix.log`, `mem_test_s0s1.log` |
| 15:21–17:47 | full session (s0, s1, s2, s5, s4, s3) | all measurement stages done, 1401 evaluations in `evals.jsonl` | `run.log`, `mem.log` |
| 17:47 | bpw stage in the same run | OOM-killed: 4 packing workers on top of the session's models (13311 MiB at death) | end of `run.log` |
| 17:55–18:02 | `--stages bpw --bpw-workers 1` | done, peak 8627 MiB | `run_bpw.log`, `mem_bpw.log`, `bpw.json` |

The s0/s1 numbers of the test run in `failed_attempts/` are superseded by the full run.
