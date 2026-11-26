# mixed-precision-quantization

Research on **sensitivity-aware mixed-precision weight quantization**: giving different parts of a model's weights
different bit widths (including BF16 or the project's lossless idx8 coding for the most sensitive parts) according to
measured sensitivity, to reduce size with the smallest loss. First a small dense model, then small mixture-of-experts
models. Private.

~~Status (2026-10-19): literature review, four independent reviews of it, and a round-1 plan waiting for the author's
decisions; no experiment has run.~~ Superseded 2026-10-24: sessions A-H, K and S, steps 0-3 and the adapter study have run (2026-10-19 to
2026-10-24); session I was planned and not run.
Status 2026-10-28: sessions L, M and N, QAT (pilot and runs 2-4) and the act-floor studies ran on
2026-10-24/26; reviewed 2026-10-28 (`research/REVIEW_2026-10-28.md`).
Status 2026-11-26: placement steps 1-2 and sessions AQ to QD ran 2026-11-09/13 (Qwen3-1.7B, Qwen3-4B, SmolLM2-1.7B,
Qwen2.5-Coder-14B); session QA (2026-11-26) ran the tuning on an AMD MI300X (§ Session QA).

Headline results (measured; one model, Qwen3-0.6B-Base; llama.cpp b11727 KLD on CPU, positions 256-510, five text
sets; ratios ours / llama.cpp's file of the same size; details and sources in `RESULTS.md`):

- Allocation with the embedding, against llama.cpp's default files: 0.57-0.75 of the KLD at the Q4_K_M size,
  0.76-0.88 at the Q6_K size (§ Session L run 2).
- With the k-quant tensors tuned (QAT): 0.42-0.61 at the Q4_K_M size (§ QAT run 3); 0.39-0.49 at the Q4_K_M size when
  both sides use the same mixed (C3) imatrix (§ Session M).
- Near 4 bits per weight: a 4.00-bpw file has 0.39-0.49 of the KLD of llama.cpp's Q3_K_S (4.25 bpw); most of the gain
  is the embedding's bits (§ Session N run 2).
- Targets: T1 met; T2 and T3 not met (`research/TARGETS.md`).

- On one GTX 1050 Ti the CUDA Q4_K/Q5_K kernels' min term adds most of the activation error at those types (§ Act
  floor on GPU).

Another model and back end (outside the scope above): Qwen2.5-Coder-14B, llama.cpp 8f97d82da KLD against BF16 on an AMD
MI300X GPU, 16 x 512 tokens (§ Session QA): a mixed-precision file (session QD's types), tuned as a whole, has 0.59-0.65
of the KLD of our untuned Q4_K_M with the same imatrix (0.73-0.76 of the tuned one), 0.35% larger; the tuning gives on the
MI300X what it gave on an A40 (tuned / untuned within 0.05 per text).

Method, data, hardware and how to reproduce: `METHODOLOGY.md`.
Targets (author, 2026-10-24) and where the work stands against them: `research/TARGETS.md`.
`INVENTORY.md` lists every session, its data and its status in date order; results are in `RESULTS.md`, predictions
and their checks in `PREDICTIONS.md`.

- `research/ANALYSIS.md`: the synthesis, the flaws found in the initial plan, the proposed staged method, the decisions open.
- `research/PLAN_ROUND1.md`: the round-1 plan (hypotheses H1–H9 with thresholds, three parallel tracks, decisions open).
- `research/review_2026-10-19/`: the four reviews (logic audit, evidence check against the primary texts, round-1 plan,
  hypotheses and alternatives).
- `research/literature_dense.md`, `research/literature_moe.md`, `research/methodology_review.md`: the reviews it rests on,
  each with its reading limits stated at the top.

Terminology: "mixed-precision quantization" is the term for different bit widths per part. "Asymmetric quantization"
(a zero-point offset) and "non-uniform quantization" (unequally spaced levels) name other things.

## How this was made
The code, docs and measurements of this repository are made largely with Claude Code (Anthropic) under the author's
direction; the literature reviews were written by Claude Code agents from the primary texts. Rules: `NORMS.md`;
reporting problems: `REPORTING.md`.
