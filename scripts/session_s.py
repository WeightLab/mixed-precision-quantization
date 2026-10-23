"""Session S: the second model (HuggingFaceTB/SmolLM2-360M, Llama architecture), to test which Qwen3-0.6B-Base findings
carry over (research/SESSION_S_PLAN.md; predictions in PREDICTIONS.md § Session S). Harness of scripts/session_a.py on
the desktop GPU (``--ref-cache --pos-chunk``, validated in RESULTS.md § GPU validation); probe sets only (16 + 16
sequences of 512 tokens; SmolLM2-360M uses the tokenizer of SmolLM2-135M, so the ``smollm2-135m`` data sets apply).
Every cost and comparison uses the KL over positions 1-510 (``mean_kl_pos1``); position 0 is recorded separately.
The embedding is RTN 8 g128 in every arm, as for Qwen3.

  u        bg16 base (linears BF16) and uniform RTN 4, 5, 6, 7, 8 on all linears; writes ``linears.json``.
  singles  bg16 single-matrix costs: one linear at RTN b (``--bits``), the rest BF16.
  plan     (no model) MILP over measured single costs at the sizes of uniform RTN 5, 6, 7, 8 (exact group counts).
           The exact tier is counted two ways: ``raw`` (16 bits per weight, a BF16 matrix) and, with --idx8-sizes,
           ``idx8`` (the matrix's estimated lossless idx8 size, scripts/idx8_sizes.py without --measured);
           ``s_plan.json``.
  alloc    evaluate the planned arms and one random control.

    python scripts/session_s.py --stages u,singles --out results/desktop/session_s --model HuggingFaceTB/SmolLM2-360M \
        --data-tag smollm2-135m --machine desktop --device cuda --ref-cache --pos-chunk 128 --batch 1 --workers 1
    python scripts/session_s.py --stages plan --out results/desktop/session_s \
        --idx8-sizes results/devbox/idx8_sizes/smollm2-360m.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_a as sa

from mpq import alloc

PROBE = ("C1p", "C2")
METRIC = "mean_kl_pos1"
EXACT = 16
UNIFORM = (4, 5, 6, 7, 8)
BASE = "s/bg16"
# (budget: the size of uniform RTN b, tiers)
ARMS = [
    (5, (6, 5, 4)),
    (5, (16, 6, 5, 4)),
    (6, (16, 6, 5)),
    (6, (16, 8, 6, 5)),
    (7, (16, 8, 6, 5)),
    (8, (16, 8, 6)),
]
RANDOM_FOR = [(6, (16, 6, 5))]


def mean_probe(r, metric: str = METRIC) -> float:
    return float(np.mean([r["domains"][d][metric] for d in PROBE]))


def uniform_key(b: int) -> str:
    return f"s/uniform{b}"


def single_key(m: str, b: int) -> str:
    return f"{BASE}/{m}/{b}"


def arm_key(b: int, tiers, acc: str = "raw") -> str:
    return f"s/B{b}/t{'-'.join(map(str, tiers))}/{acc}"


def singles(R: dict, lin, b: int, metric: str = METRIC) -> np.ndarray:
    """Measured increase over the bg16 base when one matrix is at RTN b and the rest BF16."""
    z = mean_probe(R[BASE], metric)
    return np.array([mean_probe(R[single_key(m, b)], metric) - z for m in lin])


def shapes(W) -> dict:
    return {
        m: {"rows": r, "cols": c, "n": r * c, "n_groups": r * (-(-c // 128))}
        for m in W.linears
        for r, c in [sa._W[m].shape]
    }


def size_tables(info: dict, lin, tiers, exact_bits=None):
    """Sizes in bits per matrix and tier; with ``exact_bits`` the exact tier costs those bits instead of 16 per weight."""
    n = np.array([info[m]["n"] for m in lin], np.float64)
    g = np.array([info[m]["n_groups"] for m in lin], np.float64)
    C = alloc.size_table(n, tiers, n_groups=g)
    if exact_bits is not None and EXACT in tiers:
        C[:, list(tiers).index(EXACT)] = exact_bits
    return n, C


def budget(info: dict, lin, b: int) -> float:
    """Exact size of uniform RTN b over the linears (codes + fp16 scale and b-bit zero per group)."""
    _n, C = size_tables(info, lin, (b,))
    return float(C.sum())


def cost_table(R, lin, tiers) -> np.ndarray:
    return np.stack([np.zeros(len(lin)) if t == EXACT else singles(R, lin, t) for t in tiers], axis=1)


def make_plan(R: dict, info: dict, idx8: dict | None = None) -> dict:
    lin = list(info)
    accs = {"raw": None}
    if idx8 is not None:
        accs["idx8"] = np.array([idx8[m]["bits"] for m in lin], np.float64)
    base = mean_probe(R[BASE])
    out = {"metric": "positions 1-510", "base_pos1": base, "uniform": {}, "arms": {}, "random": {}}
    for b in UNIFORM:
        out["uniform"][str(b)] = {
            "measured": mean_probe(R[uniform_key(b)]),
            "additive_prediction": base + float(singles(R, lin, b).sum()) if b != 7 else None,
            "bits": budget(info, lin, b),
        }
    for (b, tiers), (acc, xb) in [(t, a) for t in ARMS for a in accs.items()]:
        if acc != "raw" and EXACT not in tiers:
            continue
        n, C = size_tables(info, lin, tiers, xb)
        S = cost_table(R, lin, tiers)
        B = budget(info, lin, b)
        a = alloc.allocate(S, C, B, tiers)
        key = arm_key(b, tiers, acc)
        same = next((k for k, v in out["arms"].items() if v["tiers"] == a.bits.tolist()), None)
        out["arms"][key] = {
            "tiers": a.bits.tolist(),
            "counts": {str(t): int((a.bits == t).sum()) for t in tiers},
            "size_bits": a.size_bits,
            "budget_bits": B,
            "bpw": a.size_bits / n.sum(),
            "predicted_pos1": base + a.objective,
            "method": a.method,
            "same_as": same,
        }
        if (b, tiers) in RANDOM_FOR and acc == "raw":
            ra = alloc.random_alloc(a, C, n, 0, alloc.bpw_tolerance(int(n.sum()), 0.01), S=S)
            out["random"][key + "/random0"] = {
                "tiers": ra.bits.tolist(),
                "size_bits": ra.size_bits,
                "bpw": ra.size_bits / n.sum(),
                "predicted_pos1": base + ra.objective,
            }
    return out


def load_records(out: Path) -> dict:
    R = {}
    for line in (out / "evals.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            R[r["key"]] = r
    return R


def _plan(lin, tiers) -> dict:
    p = {m: {"bits": int(t), "group": 128} for m, t in zip(lin, tiers, strict=True) if int(t) != EXACT}
    p[sa.EMB] = {"bits": 8, "group": 128}
    return p


def stage_u(S):
    (S.out / "linears.json").write_text(json.dumps(shapes(S.W), indent=1) + "\n")
    S.evaluate(BASE, "u", {sa.EMB: {"bits": 8, "group": 128}}, "probe")
    for b in UNIFORM:
        S.evaluate(uniform_key(b), "u", sa.uniform_plan(S.W.linears, b), "probe")


def stage_singles(S):
    for b in S.a.bits:
        for m in S.W.linears:
            S.evaluate(single_key(m, b), "singles", {sa.EMB: {"bits": 8, "group": 128}, m: {"bits": b, "group": 128}})


def stage_alloc(S):
    P = json.loads((S.out / "s_plan.json").read_text())
    for k, v in [*P["arms"].items(), *P["random"].items()]:
        if v.get("same_as"):
            continue
        ex = {"bpw": v["bpw"], "predicted_pos1": v["predicted_pos1"]}
        S.evaluate(k, "alloc", _plan(S.W.linears, v["tiers"]), "probe", extra=ex)


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="u,singles")
    ap.add_argument("--bits", type=int, nargs="+", default=[4, 5, 6, 8])
    ap.add_argument("--idx8-sizes", help="plan stage: idx8_sizes.py output for the idx8 accounting of the exact tier")
    args = ap.parse_args()
    out = Path(args.out)
    if args.stages == "plan":
        info = json.loads((out / "linears.json").read_text())
        idx8 = json.loads(Path(args.idx8_sizes).read_text())["matrices"] if args.idx8_sizes else None
        P = make_plan(load_records(out), info, idx8)
        (out / "s_plan.json").write_text(json.dumps(P, indent=1) + "\n")
        for k, v in P["uniform"].items():
            print(f"uniform {k}: measured {v['measured']:.6f} additive {v['additive_prediction']}")
        for k, v in [*P["arms"].items(), *P["random"].items()]:
            print(
                f"{k:32s} bpw {v['bpw']:.4f} {v.get('counts', '')} predicted {v['predicted_pos1']:.6f}"
                f" same_as {v.get('same_as')}"
            )
        return
    sa.run(args, {"u": stage_u, "singles": stage_singles, "alloc": stage_alloc}, "SESSION S DONE")


if __name__ == "__main__":
    main()
