# QAT run 5: tables (arms S3, S10)

From `scripts/analyze_qat_run5.py`. T2 = arm / llama.cpp Q8_0, GPU, positions 256-510.

| | C1p | C2 | E1 | E2 | E3 |
|---|---|---|---|---|---|
| run 4 tuned, T2 (GPU) | 2.377 | 2.157 | 2.352 | 2.064 | 2.771 |
| R5-S3 T2 (GPU) | 2.347 | 2.223 | 2.270 | 2.108 | 2.724 |
| R5-S3 / run 4 | 0.987 | 1.030 | 0.965 | 1.021 | 0.983 |
| R5-S3 harness tuned / untuned | 0.626 | 0.567 | 0.602 | 0.584 | 0.644 |
| R5-S10 T2 (GPU) | 2.392 | 2.140 | 2.360 | 2.100 | 2.801 |
| R5-S10 / run 4 | 1.006 | 0.992 | 1.004 | 1.017 | 1.011 |
| R5-S10 harness tuned / untuned | 0.638 | 0.573 | 0.621 | 0.588 | 0.676 |
| R5-S3 / R5-E, T2 | 0.988 | 1.012 | 0.994 | 1.003 | 0.987 |
| R5-S10 / R5-E, T2 | 1.007 | 0.975 | 1.033 | 0.999 | 1.015 |

R5-S3: 28 of 28 blocks kept a tuned epoch
R5-S10: 28 of 28 blocks kept a tuned epoch
