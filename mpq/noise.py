"""Statistics for the noise floor and the sample-size check (round-1 task T9).

- ``design_effect``: how much the tokens of one sequence are correlated. With m scored tokens per sequence,
  ``deff = Var(sequence means) / (Var(tokens) / m)``; ``icc = (deff - 1) / (m - 1)`` (for the one-way random-effects
  model x_ij = u_i + e_ij, deff = 1 + (m - 1) icc). deff = 1 means tokens behave as independent; the effective number of
  tokens is n m / deff.
- ``ci_vs_n``: paired-bootstrap 95% CI half-width of the difference and the ratio of means on the first n sequences,
  for several n.
- ``compare``: exact equality and largest difference of two arrays (run-to-run and thread-count checks).
"""

from __future__ import annotations

import numpy as np

from mpq.eval import paired_bootstrap


def design_effect(tok: np.ndarray) -> dict:
    """``tok`` [n_seq, m] per-token values (e.g. KL). Returns per-sequence SD, token SD, deff, icc."""
    x = np.asarray(tok, dtype=np.float64)
    n, m = x.shape
    seq = x.mean(axis=1)
    var_tok = x.var(ddof=1)
    var_seq = seq.var(ddof=1)
    deff = var_seq / (var_tok / m)
    return {
        "n_seq": int(n),
        "tokens_per_seq": int(m),
        "mean": float(x.mean()),
        "sd_token": float(np.sqrt(var_tok)),
        "sd_seq_mean": float(np.sqrt(var_seq)),
        "cv_seq_mean": float(np.sqrt(var_seq) / x.mean())
        if x.mean() != 0
        else float("nan"),
        "deff": float(deff),
        "icc": float((deff - 1) / (m - 1)),
        "effective_tokens": float(n * m / deff) if deff > 0 else float("nan"),
    }


def ci_vs_n(
    a_seq, b_seq, ns=(16, 32, 64, 128), n_boot: int = 2000, seed: int = 0
) -> list[dict]:
    """Paired bootstrap on the first n sequences for each n: half-widths of the 95% CIs of diff and ratio."""
    a = np.asarray(a_seq, dtype=np.float64)
    b = np.asarray(b_seq, dtype=np.float64)
    out = []
    for n in ns:
        if n > len(a):
            raise ValueError(f"n={n} > {len(a)} sequences")
        r = paired_bootstrap(a[:n], b[:n], n=n_boot, seed=seed)
        r["diff_ci_halfwidth"] = (r["diff_ci"][1] - r["diff_ci"][0]) / 2
        r["ratio_ci_halfwidth"] = (r["ratio_ci"][1] - r["ratio_ci"][0]) / 2
        r["diff_ci_halfwidth_rel"] = (
            r["diff_ci_halfwidth"] / abs(r["mean_b"]) if r["mean_b"] else float("nan")
        )
        out.append(r)
    return out


def compare(x: np.ndarray, y: np.ndarray) -> dict:
    x, y = np.asarray(x), np.asarray(y)
    same_bytes = (
        x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
    )
    d = np.abs(x.astype(np.float64) - y.astype(np.float64))
    return {
        "byte_identical": bool(same_bytes),
        "max_abs_diff": float(d.max()),
        "n_different": int((d > 0).sum()),
        "n": int(d.size),
    }
