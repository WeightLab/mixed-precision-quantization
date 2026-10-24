"""T3: is the gain over llama.cpp uniform across sequences or carried by a few? Per-sequence KL (positions 1-510)
of each arm / llama.cpp's file at the same size, probe sets and held-out sets."""
import json

import numpy as np
from scipy.stats import spearmanr

from common import *  # noqa: F401,F403

ARMS = {
    "k/Q8_0/k-bf16": "k/ref/llama/Q8_0",
    "k/Q8_0/k-exact": "k/ref/llama/Q8_0",
    "k/Q6_K/k-only": "k/ref/llama/Q6_K-imat",
    "k/Q5_K_M/k-exact": "k/ref/llama/Q5_K_M-imat",
    "k/Q4_K_M/k-exact": "k/ref/llama/Q4_K_M-imat",
}


def seqs(arm, dom):
    if dom in ("C1p", "C2"):
        return np.array(R[arm]["domains"][dom]["kl_seq_pos1"])
    return sk.merge_heldout(R, arm, sets=(dom,))[dom]["kl_seq_pos1"]


out = {}
for arm, ref in ARMS.items():
    out[arm] = {}
    for dom in ("C1p", "C2", "E1", "E2", "E3"):
        a, r = seqs(arm, dom), seqs(ref, dom)
        q = a / r
        gain = r - a  # per-sequence KL reduction
        order = np.argsort(-gain)
        k10 = max(1, int(round(0.1 * len(q))))
        res = {
            "n": len(q),
            "ratio_of_means": float(a.mean() / r.mean()),
            "median_seq_ratio": float(np.median(q)),
            "p10_p90_seq_ratio": [float(np.percentile(q, 10)), float(np.percentile(q, 90))],
            "frac_seq_ratio_below_1": float((q < 1).mean()),
            "max_seq_ratio": float(q.max()),
            "top10pct_share_of_gain": float(gain[order[:k10]].sum() / gain.sum()),
            "top10pct_share_of_ref_kl": float(np.sort(r)[::-1][:k10].sum() / r.sum()),
            "spearman_ratio_vs_refKL": float(spearmanr(q, r).statistic),
        }
        out[arm][dom] = res
        print(f"{arm:18s} {dom:3s} n={res['n']:3d} mean-ratio {res['ratio_of_means']:.3f} median {res['median_seq_ratio']:.3f} "
              f"p10-p90 {res['p10_p90_seq_ratio'][0]:.3f}-{res['p10_p90_seq_ratio'][1]:.3f} <1: {res['frac_seq_ratio_below_1']:.3f} "
              f"max {res['max_seq_ratio']:.3f} top10%gain {res['top10pct_share_of_gain']:.3f} (top10% refKL {res['top10pct_share_of_ref_kl']:.3f}) "
              f"rho(ratio,refKL) {res['spearman_ratio_vs_refKL']:+.3f}")
(Path(__file__).parent / "t3.json").write_text(json.dumps(out, indent=1) + "\n")
