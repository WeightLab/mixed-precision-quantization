# Session M analysis

From `scripts/analyze_session_m.py`; KLD in `*/h2_kld.json` and `long_ctx/long_ctx.json`.

| ratio (llama.cpp mean KLD, positions 256-510) | C1p | C2 | E1 | E2 | E3 |
|---|---|---|---|---|---|
| llama.cpp Q4_K_M, C3 / C1 imatrix | 1.067 | 0.938 | 1.031 | 0.964 | 0.850 |
| llama.cpp Q6_K, C3 / C1 imatrix | 1.033 | 1.012 | 1.012 | 0.977 | 0.965 |
| Q4_K C3-tuned / Q4_K_S-imat-pure (C3) | 0.599 | 0.543 | 0.569 | 0.524 | 0.663 |
| Q5_K C3-tuned / Q5_K_S-imat-pure (C3) | 0.688 | 0.576 | 0.667 | 0.591 | 0.683 |
| Q5_K C3-tuned / llama.cpp Q6_K (C3) | 0.981 | 0.989 | 1.037 | 1.027 | 1.157 |
| arm B untuned (C3 tiers) / Q4_K_M (C3) | 0.688 | 0.618 | 0.663 | 0.573 | 0.667 |
| arm B C3-tuned / Q4_K_M (C3) | 0.492 | 0.400 | 0.448 | 0.393 | 0.492 |
| arm B C3-tuned / Q6_K (C3) | 1.746 | 1.687 | 1.842 | 1.685 | 2.105 |
| arm B C3-tuned / run 3 arm B | 1.073 | 0.745 | 1.096 | 0.765 | 0.684 |

Long context, ours / llama.cpp reference (mean KLD; c2048: positions 1024-2047, c512: 256-511):

| file / reference | L1/c2048 | L1/c512 | L2/c2048 | L2/c512 | L3/c2048 | L3/c512 |
|---|---|---|---|---|---|---|
| l/T1 / llama/Q8_0 | 0.715 | 0.697 | 0.719 | 0.723 | 0.737 | 0.698 |
| l/Q8_0 / llama/Q8_0 | 0.931 | 0.926 | 0.891 | 0.880 | 0.961 | 0.932 |
| l/Q6_K-def / llama/Q6_K-imat-defemb | 0.807 | 0.820 | 0.809 | 0.774 | 0.841 | 0.841 |
| l/Q4_K_M-def / llama/Q4_K_M-imat-defemb | 0.689 | 0.680 | 0.603 | 0.583 | 0.666 | 0.659 |
| qat3/B / llama/Q4_K_M-imat-defemb | 0.473 | 0.446 | 0.489 | 0.478 | 0.631 | 0.627 |
| m/B-qat / llama3/Q4_K_M-imat-defemb | 0.488 | 0.473 | 0.395 | 0.363 | 0.515 | 0.510 |

Predictions (automatic check): M-1 miss, M-2 miss, M-3 miss, M-4 miss, M-5 hit, M-6 hit
