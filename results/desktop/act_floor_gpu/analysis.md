# Act-floor GPU analysis

From `scripts/analyze_act_floor_gpu.py`; logs in `logs/` (and `sum_test/logs/`). Mean KLD against the F32-twin
base of the same back-end; gap = file - twin.

| type | GPU file | GPU twin | GPU gap | desktop CPU file | CPU twin | CPU gap | cloud CPU gap |
|---|---|---|---|---|---|---|---|
| Q8_0 | 0.002180 | 0.000868 | 0.001312 | 0.002167 | 0.000868 | 0.001299 | 0.001297 |
| Q6_K | 0.010467 | 0.009285 | 0.001182 | 0.016248 | 0.009285 | 0.006963 | 0.007165 |
| Q5_K_S | 0.044838 | 0.038035 | 0.006803 | 0.046017 | 0.038034 | 0.007983 | 0.007818 |
| Q4_K_S | 0.173895 | 0.165809 | 0.008086 | 0.171902 | 0.165809 | 0.006093 | 0.005843 |

BF16 file: GPU -0.000000, desktop CPU 0.000037. Control, GPU F32 twin against the CPU base: -0.000000.

Sum-term test (GPU; gap against the unpatched GPU twin): mode 0 is the unpatched build above, mode 1 the
exact sum of the q8_1 values in the Q4_K/Q5_K min term, mode 2 that sum rounded to fp16.

| type | mode 0 file | mode 0 gap | mode 1 file | mode 1 gap | mode 2 file | mode 2 gap |
|---|---|---|---|---|---|---|
| Q8_0 | 0.002180 | 0.001312 | 0.002180 | 0.001312 | 0.002180 | 0.001312 |
| Q6_K | 0.010467 | 0.001182 | 0.010467 | 0.001182 | 0.010467 | 0.001182 |
| Q5_K_S | 0.044838 | 0.006803 | 0.039639 | 0.001604 | 0.039456 | 0.001421 |
| Q4_K_S | 0.173895 | 0.008086 | 0.167477 | 0.001668 | 0.167818 | 0.002009 |
