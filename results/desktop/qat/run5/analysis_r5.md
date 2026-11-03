# QAT run 5: tables (arms E, S)

From `scripts/analyze_qat_run5.py`. T2 = arm / llama.cpp Q8_0, GPU, positions 256-510.

| | C1p | C2 | E1 | E2 | E3 |
|---|---|---|---|---|---|
| run 4 tuned, T2 (GPU) | 2.377 | 2.157 | 2.352 | 2.064 | 2.771 |
| R5-E T2 (GPU) | 2.376 | 2.195 | 2.284 | 2.102 | 2.760 |
| R5-E / run 4 | 0.999 | 1.018 | 0.971 | 1.018 | 0.996 |
| R5-E harness tuned / untuned | 0.633 | 0.565 | 0.612 | 0.581 | 0.654 |
| R5-S T2 (GPU) | 2.376 | 2.195 | 2.284 | 2.102 | 2.760 |
| R5-S / run 4 | 0.999 | 1.018 | 0.971 | 1.018 | 0.996 |
| R5-S harness tuned / untuned | 0.633 | 0.565 | 0.612 | 0.581 | 0.654 |
| R5-S / R5-E, T2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

R5-E: 28 of 28 blocks kept a tuned epoch
R5-S: 28 of 28 blocks kept a tuned epoch
