# Entropy of the RTN codes and the Shannon lower bound (Qwen3-0.6B-Base, 196 linear matrices)

Generated 2026-10-20 by `scripts/q8_entropy.py`; per-matrix values in `q8_entropy.json`. Weighted = by weight count.

| config | fixed bpw | H0 codes (weighted / median) | ideal bpw (H0) | centred H (weighted) | ideal bpw (centred) | rms err / std (median) | SLB bpw (weighted / median) | Gaussian rate (weighted) |
|---|---|---|---|---|---|---|---|---|
| b8_g128 | 8.1875 | 7.634 / 7.637 | 7.821 | 7.638 | 7.826 | 0.0061 | 7.086 / 7.089 | 7.355 |
| b8_g64 | 8.3750 | 7.711 / 7.713 | 8.086 | 7.795 | 8.170 | 0.0055 | 7.242 / 7.245 | 7.511 |
| b4_g128 | 4.1562 | 3.610 / 3.613 | 3.766 | 3.558 | 3.715 | 0.1032 | 2.999 / 3.002 | 3.268 |
| b4_g64 | 4.3125 | 3.738 / 3.740 | 4.051 | 3.714 | 4.026 | 0.0928 | 3.155 / 3.158 | 3.424 |

Weighted h(W): -3.367 bits (differential entropy, histogram bin sigma/200).
Run time 220 s, 196 matrices.
