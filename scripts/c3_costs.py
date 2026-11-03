"""Review 2026-10-28 cheap check 3 (PREDICTIONS.md § Review 2026-10-28 cheap check 3): one tier's single-matrix costs
remeasured on C3 windows (English, Catalan, code), and session N's 4.00 arm re-planned with them.

Every allocation so far rests on costs measured on C1p[:16] and C2[:16] (about two WikiText articles and one Catalan
article; review 2026-10-24 finding 1). This measures the bg16 cost of every linear at IQ4_XS (tier 42, 98 of the 196
linears in session N's ``n/4.00/k-only/emb``) on C3[:30] (sequences 0-29: ten of each domain), and re-plans the 4.00 arm
with every tier's cost of matrix m scaled by r_m = (C3 cost at 42) / (old cost at 42). The scaling assumes a domain
changes a matrix's cost by the same factor at every tier (*hypothesis*, not measured); the embedding's costs are kept.

  measure  (GPU) ``c3/bg16`` (every linear BF16, embedding RTN 8, as session N's ``n/bg16``) and ``c3/bg16/<m>/42`` on
           C3[:30].
  plan     (no model) ``c3_plan.json``: the cost comparison (Spearman, top-20 overlap) and the arm ``c3/4.00/k-only/emb``
           at session N's 4.00 budget; ``c3_gguf_plan.json`` for scripts/session_h.py (h0, h1, h2).

    python scripts/c3_costs.py --stages measure --out results/desktop/c3_costs --arms-dir work/llamacpp_f \
        --machine desktop --device cuda --ref-cache --pos-chunk 128 --batch 1 --workers 1 --probe-seqs 30
    python scripts/c3_costs.py --stages plan --out results/desktop/c3_costs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_a as sa
import session_k as k
import session_n as sn

from mpq import alloc, data

TIER = 42
BASE = "c3/bg16"
ARM = "c3/4.00/k-only/emb"
OLD_ARM = "n/4.00/k-only/emb"
EPS = 1e-6  # floor on a cost before taking a ratio (costs of single matrices are about 1e-5 to 1e-3)


def single_key(m: str) -> str:
    return f"{BASE}/{m}/{TIER}"


def c3_mean(r) -> float:
    return float(np.mean([v[k.METRIC] for v in r["domains"].values()]))


def stage_measure(S):
    S.sets["probe"] = {"C3": np.ascontiguousarray(data.load_set("C3", S.a.data_tag)[: S.a.probe_seqs, : S.a.seq])}
    rtn8 = {sn.EMB: {"bits": 8, "group": 128}}
    S.evaluate(BASE, "measure", rtn8, "probe")
    d = sn.TIERS[TIER][0]
    for m in S.W.linears:
        S.evaluate(single_key(m), "measure", rtn8 | {m: {"file": str(S.arms_dir / d / f"{m}.npy"), "label": d}})


def scale(old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """r_m = max(new, EPS) / max(old, EPS): the factor applied to every tier's cost of matrix m."""
    return np.maximum(new, EPS) / np.maximum(old, EPS)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def plan_scaled(R, L, lin, n, n_emb, budget: float, r: np.ndarray) -> dict:
    """Session N's 4.00 allocation (embedding allocated) with the linears' cost rows scaled by r."""
    S, C = sn.unit_matrices(R, L, lin, n, n_emb, tuple(sn.LIN_TIERS))
    S[: len(lin)] *= r[:, None]
    a = alloc.allocate(S, C, budget, sn.ALL_TIERS)
    bits = a.bits.tolist()
    tiers, et = bits[: len(lin)], bits[len(lin)]
    if sn.EXACT in tiers or et == sn.EXACT:
        raise SystemExit("re-plan chose the exact tier: no allocation of the allowed tiers fits the budget")
    n = np.asarray(n, np.float64)
    return {
        "tiers": tiers,
        "embedding_tier": et,
        "counts": {str(t): tiers.count(t) for t in sn.LIN_TIERS},
        "bpw": float(sum(n[i] * sn.BITS[t] for i, t in enumerate(tiers)) / n.sum()),
        "total_bits": a.size_bits,
        "budget_bits": budget,
        "predicted_pos1": sn.predict(R, L, lin, tiers, et),  # with the old (unscaled) costs
        "exact_bits": 16,
        "same_as": None,
    }


def stage_plan(a):
    out = Path(a.out)
    sizes = json.loads(Path(a.idx8_sizes).read_text())["matrices"]
    lin = list(sizes)
    n = [sizes[m]["n"] for m in lin]
    nd = Path(a.n_dir)
    N = k.load_records(nd)
    R = k.load_records(Path(a.k_dir)) | {x: v for x, v in N.items() if x.startswith("k/")}
    Lr = k.load_records(Path(a.l_dir)) | {x: v for x, v in N.items() if x.startswith("l/emb/")}
    C3 = k.load_records(out)
    old = k.costs(R, lin, TIER)
    z = c3_mean(C3[BASE])
    new = np.array([c3_mean(C3[single_key(m)]) - z for m in lin])
    r = scale(old, new)
    P_old = json.loads((nd / "n_plan.json").read_text())
    budget = P_old["budgets"]["4.00"]
    n_emb = json.loads((Path(a.l_dir) / "prep.json").read_text())["n_emb"]
    arm = plan_scaled(R, Lr, lin, n, n_emb, budget, r)
    old_tiers = P_old["arms"][OLD_ARM]["tiers"]
    top = 20
    cmp = {
        "matrices": len(lin),
        "spearman_old_new": spearman(old, new),
        "top20_overlap": len(set(np.argsort(-old)[:top]) & set(np.argsort(-new)[:top])),
        "sum_old": float(old.sum()),
        "sum_new": float(new.sum()),
        "ratio_quantiles_5_25_50_75_95": [float(x) for x in np.quantile(r, [0.05, 0.25, 0.5, 0.75, 0.95])],
        "clipped_old": int((old < EPS).sum()),
        "clipped_new": int((new < EPS).sum()),
        "base_c3": z,
        "tiers_changed_vs_old_arm": int(sum(x != y for x, y in zip(old_tiers, arm["tiers"], strict=True))),
        "old_arm_counts": P_old["arms"][OLD_ARM]["counts"],
        "old_arm_embedding_tier": P_old["arms"][OLD_ARM]["embedding_tier"],
    }
    P = {"metric": "positions 1-510", "tier": TIER, "comparison": cmp, "budget_bits": budget, "arms": {ARM: arm}}
    (out / "c3_plan.json").write_text(json.dumps(P, indent=1) + "\n")
    g = sn.gguf_plan({"arms": {ARM: arm}}, Path(a.work), Path(a.arms_dir))
    g["source"] = "c3_plan.json"
    (out / "c3_gguf_plan.json").write_text(json.dumps(g, indent=1) + "\n")
    print(json.dumps(cmp, indent=1))
    print(ARM, arm["counts"], "emb", arm["embedding_tier"], round(arm["bpw"], 4))


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="measure")
    ap.add_argument("--arms-dir", default="work/llamacpp_f")
    ap.add_argument("--work", default="work/session_l")
    ap.add_argument("--k-dir", default="results/desktop/session_k")
    ap.add_argument("--l-dir", default="results/desktop/session_l")
    ap.add_argument("--n-dir", default="results/desktop/session_n")
    ap.add_argument("--idx8-sizes", default="results/devbox/idx8_sizes/qwen3-0.6b-base.json")
    args = ap.parse_args()
    if args.stages == "plan":
        stage_plan(args)
        return
    orig_init = sa.Session.__init__

    def init(self, a):
        orig_init(self, a)
        self.arms_dir = Path(a.arms_dir)
        self.work = Path(a.work)

    sa.Session.__init__ = init
    sa.run(args, {"measure": stage_measure}, "C3 COSTS DONE")


if __name__ == "__main__":
    main()
