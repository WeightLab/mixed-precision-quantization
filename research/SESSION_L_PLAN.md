# Session L plan: the embedding, layer 2's down_proj, and the targets (2026-10-24)

Approved by the author on 2026-10-24 ("endevant", after `research/TARGETS.md`). Code `scripts/session_l.py`, tests
`tests/test_session_l.py`; predictions `PREDICTIONS.md` § Session L, committed before each run. Desktop (GTX 1050 Ti,
WSL2), harness as session K (KL over positions 1-510), llama.cpp b11727 for the GGUF files.

## Questions

1. **Embedding** (review 2026-10-24, Direction): the tied embedding/head is 26% of the weights and has been fixed at
   RTN 8 (harness) or Q8_0 (GGUF) in every arm. What does it cost at Q8_0, Q6_K, Q5_K, Q4_K, and does allocating it
   with the linears lower the error at the sizes of llama.cpp's Q8_0, Q6_K and Q4_K_M files (targets T1-T3)?
2. **layers.2.mlp.down_proj** (review finding 5): its measured cost is lower at Q5_K (6.66e-4) than at Q6_K (9.05e-4).
   Is it the imatrix (Q6_K and Q5_K without it), or a few weights (Q6_K with its largest-magnitude or largest-error
   weights set back to BF16)? And does moving this one matrix in llama.cpp's own Q6_K-imat and Q4_K_M-imat files
   (`--tensor-type`) help, as the additive model says for Q6_K (0.888 of the file's KL, estimate)?
3. **T1 at 9 bits**: the allocation at 9 bits per linear weight, measured.

## Runs

- Run 1: `prep` (CPU: embedding tensors, down_proj variants, stock types), `measure` (probe; refs and recipes also
  E1-E3). Then `plan` on the dev box; its predictions are committed before run 2.
- Run 2: `eval` (the planned arms, probe and E1-E3) and session_h on `l_gguf_plan.json` (h0, h1, h2 on the probe and
  held-out sets): the allocated arms and the recipes in llama.cpp.

## Not in this session

The QAT pilot (`research/QAT_PLAN.md`), also approved on 2026-10-24, is written while run 1 runs and gets its own
predictions.
