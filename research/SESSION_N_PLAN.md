# Session N plan: files near 4 bits per weight overall (2026-10-25)

Approved by the author on 2026-10-25 (step 6.1 of the 2026-10-25 next steps: a size at 4 bits per weight overall,
which no file of sessions K-M reaches; the smallest, llama.cpp's default Q4_K_M size, is 5.32 bits per weight over all
weights). Code `scripts/session_n.py`; predictions `PREDICTIONS.md` § Session N, committed before each run.

- Tiers: session K's (Q8_0, Q6_K, Q5_K, Q4_K, BF16) and two below: IQ4_XS (4.25 bits per weight) and Q3_K (3.4375),
  llama.cpp's pure files with the C1 imatrix like session G's tiers; their bg16 single-matrix costs measured for the
  196 linears (session K's protocol, positions 1-510) and the embedding's at both (session L's).
- References: llama.cpp's own Q3_K_S, Q3_K_M and IQ4_XS with the C1 imatrix and its default embedding type (Q6_K).
- Arms: MILP over the 196 linears and the embedding at each reference's linear-plus-embedding size, with a control
  whose embedding is fixed at Q6_K (as llama.cpp's); and at 4.00 bits per weight over linears and embedding.
- Run 1: prep (CPU) and measure (GPU); the plan on the dev box, its predictions committed; run 2: eval (harness) and
  the GGUF files in llama.cpp (KLD on C1p, C2, E1, E2, E3).
- The C1 imatrix keeps these costs comparable with session K's; whether the C3 imatrix (session M) should replace it
  is decided after session M.
