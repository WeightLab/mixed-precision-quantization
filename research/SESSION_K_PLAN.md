# Session K: step 3 with measured k-quant costs (Qwen3-0.6B-Base, 2026-10-23)

Question: does our allocation beat llama.cpp with an imatrix when the cost of each matrix at each k-quant tier is
measured instead of estimated? Step 3 (estimated costs) gave 0.74-0.81 of llama.cpp at the Q8_0 size, 0.98-0.99 at
Q6_K and 0.97 at Q5_K_M, with the Q6_K arms at 1.33 times their prediction; on SmolLM2-360M measured costs predicted
allocations to 0.97-1.04 (`RESULTS.md` § Step 3, § Session S). Written before any run; predictions in
`PREDICTIONS.md` § Session K.

Design (`scripts/session_k.py`), desktop GPU, probe sets, positions 1-510, embedding RTN 8:

| phase | what | evaluations (estimated time) |
|---|---|---|
| 1, measure | bg16 base; the four pure tiers (Q8_0, Q6_K, Q5_K_S, Q4_K_S with the imatrix, session G's files); llama.cpp's Q8_0, Q6_K-imat, Q5_K_M-imat; 196 × 4 single-matrix costs | 792 (3.5-5.5 h) |
| 1, plan | MILP at the three sizes, tier sets k-exact / k-bf16 / k-only as in step 3; the measured-cost model applied to session G's and step 3's arms (KL already measured); step 3's estimated costs per matrix for comparison | none |
| 2, eval | the planned arms | about 8 (5 minutes) |

Phase 2's predictions are written after the plan, before phase 2 runs. Decision: if the Q6_K- and Q5_K_M-size arms
stay at 0.95 or more of llama.cpp with measured costs, the per-matrix allocation does not beat llama.cpp's imatrix
k-quants on this model except at the Q8_0 size, and the next step is not a llama.cpp build of those sizes.
