# Session L run 2, llama.cpp (llama-perplexity KLD, positions 256-510)

| file | bytes | linear bpw | h1 linears equal | embedding equal |
|---|---|---|---|---|
| l/Q8_0/k-bf16/emb | 639217664 | 8.4958 | 196 / 196 | True |
| l/Q6_K/k-only/emb | 532782080 | 7.2469 | 196 / 196 | True |
| l/Q4_K_M/k-only/emb | 434376704 | 5.8347 | 196 / 196 | True |
| l/T1/k-bf16/emb | 666972160 | 9.0000 | 196 / 196 | True |
| l/Q6_K-def/k-only/emb | 495098880 | 6.5624 | 196 / 196 | True |
| l/Q6_K-def/k-only/emb60 | 495090688 | 6.5622 | 196 / 196 | True |
| l/Q4_K_M-def/k-only/emb | 396701696 | 5.1503 | 196 / 196 | True |
| l/Q4_K_M-def/k-only/emb60 | 396696576 | 4.7749 | 196 / 196 | True |
| l/recipe/Q6_K-imat/down2-80 | 533549056 | 6.5763 | 196 / 196 | True |
| l/recipe/Q6_K-imat/down2-50 | 532369408 | 6.5549 | 196 / 196 | True |

| file / reference | C1p | C2 | E1 | E2 | E3 |
|---|---|---|---|---|---|
| l/Q8_0/k-bf16/emb / llama/Q8_0 | 0.934 | 0.899 | 0.905 | 0.874 | 0.962 |
| l/Q6_K/k-only/emb / llama/Q6_K-imat | 0.697 | 0.550 | 0.652 | 0.550 | 0.664 |
| l/Q4_K_M/k-only/emb / llama/Q4_K_M-imat | 0.489 | 0.361 | 0.425 | 0.366 | 0.382 |
| l/T1/k-bf16/emb / llama/Q8_0 | 0.711 | 0.725 | 0.702 | 0.699 | 0.732 |
| l/Q6_K-def/k-only/emb / llama/Q6_K-imat-defemb | 0.798 | 0.793 | 0.799 | 0.762 | 0.879 |
| l/Q6_K-def/k-only/emb60 / llama/Q6_K-imat-defemb | 0.776 | 0.759 | 0.791 | 0.733 | 0.884 |
| l/Q4_K_M-def/k-only/emb / llama/Q4_K_M-imat-defemb | 0.750 | 0.593 | 0.691 | 0.573 | 0.637 |
| l/Q4_K_M-def/k-only/emb60 / llama/Q4_K_M-imat-defemb | 0.883 | 0.812 | 0.844 | 0.776 | 0.864 |
| l/recipe/Q6_K-imat/down2-80 / llama/Q6_K-imat | 0.945 | 0.940 | 0.931 | 0.925 | 0.966 |
| l/recipe/Q6_K-imat/down2-50 / llama/Q6_K-imat | 0.979 | 1.004 | 0.962 | 0.966 | 1.006 |

Targets (research/TARGETS.md):

| target | C1p | C2 | E1 | E2 | E3 |
|---|---|---|---|---|---|
| T1 | 0.711 | 0.725 | 0.702 | 0.699 | 0.732 |
| T2 | 4.998 | 4.747 | 4.882 | 4.523 | 5.898 |
| T3_q8_0_embedding_size | 1.621 | 1.647 | 1.682 | 1.567 | 1.796 |
| T3_default_size | 2.574 | 2.700 | 2.789 | 2.492 | 3.096 |

Checks: {"SL2-5": true, "SL2-6": {"l/Q8_0/k-bf16/emb": true, "l/Q6_K/k-only/emb": true, "l/Q4_K_M/k-only/emb": true, "l/T1/k-bf16/emb": true, "l/Q6_K-def/k-only/emb": true, "l/Q4_K_M-def/k-only/emb": true, "l/recipe/Q6_K-imat/down2-80": false}, "SL2-7": {"T1": true, "T2": true, "T3_q8_0_embedding_size": true, "T3_default_size": false}}
