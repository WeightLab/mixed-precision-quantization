"""Shared loader for the review quick tests (read-only on the repository)."""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(".")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
import session_k as sk  # noqa: E402
from mpq import alloc  # noqa: E402

D = REPO / "results/desktop/session_k"
R = sk.load_records(D)
sizes = json.loads((REPO / "results/devbox/idx8_sizes/qwen3-0.6b-base.json").read_text())["matrices"]
lin = list(sizes)
n = np.array([sizes[m]["n"] for m in lin], np.float64)
idx8 = np.array([sizes[m]["bits"] for m in lin], np.float64)
fplan = json.loads((REPO / "results/desktop/session_f/f_plan.json").read_text())
BUDGETS = {t: fplan["llama"][t]["linear_bpw"] for t in ("Q8_0", "Q6_K", "Q5_K_M")}
BUDGETS["Q4_K_M"] = json.loads((D / "k_q4_plan.json").read_text())["llama_linear_bpw"]
REFS = {s: sk.mean_probe(R[sk.ref_key(s)]) for s in BUDGETS}
TIERS = (80, 60, 50, 40)
ALLT = (80, 60, 50, 40, 7)
NAMES = {80: "Q8_0", 60: "Q6_K", 50: "Q5_K", 40: "Q4_K", 7: "RTN7", 16: "exact"}


def dom_cost(t, dom, metric="mean_kl_pos1"):
    """Single-matrix cost at tier t on one domain."""
    z = R[sk.BASE]["domains"][dom][metric]
    return np.array([R[sk.single_key(m, t)]["domains"][dom][metric] - z for m in lin])


def mean_cost(t, metric="mean_kl_pos1"):
    return 0.5 * (dom_cost(t, "C1p", metric) + dom_cost(t, "C2", metric))


def seq_cost(t, dom, metric="kl_seq_pos1"):
    """[196, 16] per-sequence cost."""
    z = np.array(R[sk.BASE]["domains"][dom][metric])
    return np.array([np.array(R[sk.single_key(m, t)]["domains"][dom][metric]) - z for m in lin])


def base(dom=None, metric="mean_kl_pos1"):
    if dom is None:
        return sk.mean_probe(R[sk.BASE], metric)
    return R[sk.BASE]["domains"][dom][metric]


def solve(Scols: dict, tiers, budget_bpw, exact=None):
    """Scols: tier -> cost vector. exact: None (k-only), 'bf16' or 'idx8' (adds tier 16 at cost 0)."""
    tiers = tuple(tiers)
    if exact:
        tiers = (16,) + tiers
    S = np.stack([np.zeros(len(lin)) if t == 16 else Scols[t] for t in tiers], 1)
    C = sk.size_bits(n, idx8, tiers, exact or "bf16")
    a = alloc.allocate(S, C, budget_bpw * n.sum(), tiers)
    return a.bits.copy(), a


def predict(Scols, bits, b0):
    return b0 + float(sum(0.0 if t == 16 else Scols[int(t)][i] for i, t in enumerate(bits)))


def short(m):
    return m.replace("model.layers.", "L").replace("self_attn.", "").replace("mlp.", "")
