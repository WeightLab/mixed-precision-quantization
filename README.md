# mixed-precision-quantization

Research on **sensitivity-aware mixed-precision weight quantization**: giving different parts of a model's weights
different bit widths (including BF16 or the project's lossless idx8 coding for the most sensitive parts) according to
measured sensitivity, to reduce size with the smallest loss. First a small dense model, then small mixture-of-experts
models. Private.

Status (2026-10-19): literature review and method design only; no experiment has run.

- `research/ANALYSIS.md`: the synthesis, the flaws found in the initial plan, the proposed staged method, the decisions open.
- `research/literature_dense.md`, `research/literature_moe.md`, `research/methodology_review.md`: the reviews it rests on,
  each with its reading limits stated at the top.

Terminology: "mixed-precision quantization" is the term for different bit widths per part. "Asymmetric quantization"
(a zero-point offset) and "non-uniform quantization" (unequally spaced levels) name other things.

## How this was made
The code, docs and measurements of this repository are made largely with Claude Code (Anthropic) under the author's
direction; the literature reviews were written by Claude Code agents from the primary texts. Rules: `NORMS.md`;
reporting problems: `REPORTING.md`.
