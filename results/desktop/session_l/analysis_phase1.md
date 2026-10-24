# Session L run 1 (positions 1-510)

Everything BF16: 0. RTN 8 embedding cost (session K base): 0.000195.

| embedding tier | cost |
|---|---|
| 16 | 0 |
| 80 | 0.000161 |
| 60 | 0.00176 |
| 50 | 0.00769 |
| 40 | 0.0274 |

Ratios: {"60/80": 10.913, "50/60": 4.379, "40/50": 3.565}

| llama.cpp file | own Q8_0 embedding | session K (RTN 8 embedding) | ratio |
|---|---|---|---|
| Q8_0 | 0.00101 | 0.00104 | 0.9696 |
| Q6_K-imat | 0.00659 | 0.00662 | 0.9958 |
| Q4_K_M-imat | 0.0561 | 0.0561 | 0.9995 |

layers.2.mlp.down_proj, bg16 single-matrix cost:

| variant | cost |
|---|---|
| session K tier 80 | 0.000165 |
| session K tier 60 | 0.000905 |
| session K tier 50 | 0.000666 |
| session K tier 40 | 0.00172 |
| q6pure | 0.00168 |
| q5pure | 0.00734 |
| q4pure | 0.028 |
| q6i_mag_0.0001 | 0.000903 |
| q6i_mag_0.001 | 0.000902 |
| q6i_mag_0.01 | 0.000894 |
| q6i_err_0.001 | 0.000855 |
| q5i_mag_0.001 | 0.000664 |

| recipe / stock file | probe | C1p [95% CI] | C2 | E1 | E2 | E3 |
|---|---|---|---|---|---|---|
| l/recipe/Q6_K-imat/down2-80 | 0.872 | 0.863 [0.853, 0.873] | 0.879 [0.862, 0.896] | 0.867 [0.861, 0.873] | 0.875 [0.869, 0.881] | 0.906 [0.894, 0.917] |
| l/recipe/Q6_K-imat/down2-50 | 0.966 | 0.913 [0.899, 0.927] | 1.009 [0.987, 1.031] | 0.933 [0.925, 0.941] | 0.967 [0.959, 0.976] | 0.973 [0.952, 0.995] |
| l/recipe/Q4_K_M-imat/down2-80 | 0.990 | 0.978 [0.974, 0.981] | 0.998 [0.992, 1.004] | 0.977 [0.975, 0.979] | 0.991 [0.988, 0.993] | 0.993 [0.990, 0.997] |
| l/recipe/Q4_K_M-imat/down2-50 | 0.996 | 0.988 [0.980, 0.995] | 1.002 [0.995, 1.010] | 0.987 [0.985, 0.990] | 0.997 [0.994, 1.000] | 0.998 [0.993, 1.002] |

Minutes: {"prep": 3.216666666666667, "measure": 46.55}

Checks: {"SL-1": true, "SL-2": true, "SL-3": {"60/80": true, "50/60": true, "40/50": true}, "SL-4": {"Q8_0": true, "Q6_K-imat": true, "Q4_K_M-imat": true}, "SL-5": true, "SL-6": {"mag_0.001_below_q5i": false, "mag_0.01_below_2x_q8": false, "err_le_mag": true}, "SL-7": true, "SL-8": {"l/recipe/Q6_K-imat/down2-80": true, "l/recipe/Q6_K-imat/down2-50": true, "l/recipe/Q4_K_M-imat/down2-80": true, "l/recipe/Q4_K_M-imat/down2-50": true, "heldout_Q6_K-imat_down2-80": true}, "SL-9": {"prep": true, "measure": true}}
