# mixed-precision-quantization

Research on **sensitivity-aware mixed-precision weight quantization**: giving different parts of a model's weights
different bit widths (including BF16 or the project's lossless idx8 coding for the most sensitive parts) according to
measured sensitivity, to reduce size with the smallest loss. First a small dense model, then small mixture-of-experts
models. Private.

~~Status (2026-10-19): literature review, four independent reviews of it, and a round-1 plan waiting for the author's
decisions; no experiment has run.~~ Superseded 2026-10-24: sessions A-H, K and S, steps 0-3 and the adapter study have run (2026-10-19 to
2026-10-24); session I was planned and not run.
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
