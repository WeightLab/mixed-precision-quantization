"""Session F (predictions in PREDICTIONS.md § Session F): our allocations against llama.cpp's Q8_0, Q6_K and Q5_K_M at
their sizes. Same harness and CPU as sessions C-E; probe sets only.

llama.cpp arms come from ``scripts/prep_baselines.py llamacpp --no-imatrix --types-plain Q8_0 Q6_K Q5_K_M`` (llama.cpp
b11727, dequantized with gguf-py). Sizes: the GGUF's non-embedding tensors minus its F32 norms, over the 440,401,920
linear weights (the same denominator as our arms; the norms are 0.0048 bits per weight).

  f0  llama.cpp arms with our RTN 8 g128 embedding (only the linears differ from our arms), and Q8_0 with its own
      q8_0 embedding (a check of how much the embedding choice moves KL).
  f1  our arms at each llama.cpp size S: exact + rest at RTN 7 ranked by session E's measured 7-bit costs per extra
      bit (where S >= uniform 7's size), and the same with the bits left filled in session D's d2 order (t16-7-fill);
      measured-cost MILP over {exact, 6, 5} and over {exact, 6, 5, 4} (as session C; the second is skipped when it
      equals the first).

    python scripts/session_f.py --prev results/rtx3090/session_a results/rtx3090/session_b results/desktop/session_c \
        --cost7 results/desktop/session_e/e1_costs.json --llama-manifest results/desktop/session_f/llamacpp.json \
        --idx8-sizes results/devbox/idx8_sizes/qwen3-0.6b-base.json --out results/desktop/session_f \
        --machine desktop --device cpu --workers 1 [--plan-only]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_a as sa
import session_b as sb
import session_c as sc

from mpq import alloc

TYPES = ("Q8_0", "Q6_K", "Q5_K_M")
# 7-bit / 6-bit cost assumed for matrices without a measured 7-bit cost: uniform 7's excess over uniform 6's (session C)
FILL_RATIO = 0.44


def linear_bpw(arm: dict, n_lin: int) -> float:
    """llama.cpp non-embedding bits minus its F32 tensors (norms), per linear weight."""
    b = arm["bpw"]
    f32 = b["by_type"].get("F32", {}).get("bytes", 0) * 8
    return (b["bpw_nonemb"] * b["n_nonemb"] - f32) / n_lin


def exact7_alloc(lin, n, idx8, cost7: dict, budget_bits: float) -> np.ndarray:
    """Bits per matrix (16 or 7): greedy by measured 7-bit cost (uniform-7 background) per extra bit; matrices without
    a measured cost are never made exact."""
    n = np.asarray(n, np.float64)
    s7 = alloc.unit_bits(n, 7)
    extra = np.asarray(idx8, np.float64) - s7
    c = np.array([cost7.get(m, -np.inf) for m in lin])
    order = [i for i in np.argsort(-(c / extra), kind="stable") if np.isfinite(c[i])]
    bits = np.full(len(lin), 7)
    size = s7.sum()
    for i in order:
        if c[i] > 0 and size + extra[i] <= budget_bits:
            bits[i] = 16
            size += extra[i]
    return bits


def fill_alloc(bits, lin, n, idx8, c6, budget_bits: float) -> np.ndarray:
    """Matrices still at 7 bits made exact, greedy by 6-bit cost per extra bit (session D's d2 order), within the bits
    left by ``exact7_alloc``."""
    n = np.asarray(n, np.float64)
    extra = np.asarray(idx8, np.float64) - alloc.unit_bits(n, 7)
    out = np.array(bits).copy()
    size = size_of(out, n, idx8)
    for i in np.argsort(-(np.asarray(c6) / extra), kind="stable"):
        if out[i] == 7 and size + extra[i] <= budget_bits:
            out[i] = 16
            size += extra[i]
    return out


def size_of(bits, n, idx8) -> float:
    n = np.asarray(n, np.float64)
    return float(sum(idx8[i] if b == 16 else alloc.unit_bits(n[i], int(b)) for i, b in enumerate(bits)))


def plan(R, lin, n, idx8, man: dict, cost7: dict) -> dict:
    n = np.asarray(n, np.float64)
    N = n.sum()
    base = sc.mean_probe(R["s2/bg16"])
    u7 = sc.mean_probe(R["c1/uniform7@probe"])
    out = {"llama": {}, "arms": {}}
    for t in TYPES:
        S = linear_bpw(man["arms"][t], int(N))
        out["llama"][t] = {"linear_bpw": S}
        if S >= sc.budget_bits(1, 7):
            b = exact7_alloc(lin, n, idx8, cost7, S * N)
            share = sum(cost7[m] for m, x in zip(lin, b, strict=True) if x == 16)
            out["arms"][f"f1/{t}/t16-7/idx8"] = {
                "bits": b.tolist(),
                "bpw": size_of(b, n, idx8) / N,
                "exact": int((b == 16).sum()),
                "predicted_probe_kl": u7 - share,
                "prediction": "uniform 7 minus the summed measured 7-bit costs of the exact matrices (additive)",
            }
            c6 = sc.singles(R, lin, 6)
            f = fill_alloc(b, lin, n, idx8, c6, S * N)
            if (f != b).any():
                added = sum(c6[i] for i in range(len(lin)) if f[i] == 16 and b[i] != 16)
                out["arms"][f"f1/{t}/t16-7-fill/idx8"] = {
                    "bits": f.tolist(),
                    "bpw": size_of(f, n, idx8) / N,
                    "exact": int((f == 16).sum()),
                    "predicted_probe_kl": u7 - share - FILL_RATIO * added,
                    "prediction": f"as t16-7, plus the filled matrices at {FILL_RATIO} x their 6-bit cost (bg16)",
                }
        seen = []
        for tiers in ((16, 6, 5), (16, 6, 5, 4)):
            a = alloc.allocate(sc.cost_table(R, lin, tiers), sc.size_table(n, tiers, idx8), S * N, tiers)
            if any((a.bits == x).all() for x in seen):
                continue  # same allocation as a smaller tier set (no matrix at the extra tier)
            seen.append(a.bits)
            out["arms"][f"f1/{t}/t{'-'.join(map(str, tiers))}/idx8"] = {
                "bits": a.bits.tolist(),
                "bpw": a.size_bits / N,
                "exact": int((a.bits == 16).sum()),
                "predicted_probe_kl": base + a.objective,
                "prediction": "additive model (measured costs)",
            }
    return out


def _plan_dict(S, bits) -> dict:
    p = {m: {"bits": int(b), "group": 128} for m, b in zip(S.W.linears, bits, strict=True)}
    p[sa.EMB] = {"bits": 8, "group": 128}
    return p


def stage_f0(S):
    for t in TYPES:
        d = Path(S.man["arms"][t]["dir"])
        S.evaluate(f"f0/llama/{t}/emb-rtn8", "f0", sb.file_plan(S.W.linears, d, t, None), "probe")
    d = Path(S.man["arms"]["Q8_0"]["dir"])
    S.evaluate("f0/llama/Q8_0/emb-own", "f0", sb.file_plan(S.W.linears, d, "Q8_0", d / f"{sa.EMB}.npy"), "probe")


def stage_f1(S):
    n = np.array([S.W.n[m] for m in S.W.linears], np.float64)
    P = plan(S.prev, S.W.linears, n, S.idx8, S.man, S.cost7)
    for key, v in P["arms"].items():
        ex = {"bpw": v["bpw"], "predicted_probe_kl": v["predicted_probe_kl"]}
        S.evaluate(key, "f1", _plan_dict(S, v["bits"]), "probe", extra=ex)
    (S.out / "f_allocations.json").write_text(json.dumps(P, indent=1) + "\n")


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="f0,f1")
    ap.add_argument("--prev", nargs="+", required=True)
    ap.add_argument("--cost7", required=True)
    ap.add_argument("--llama-manifest", required=True)
    ap.add_argument("--idx8-sizes", required=True)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    prev = sc.load_records(args.prev)
    sizes = json.loads(Path(args.idx8_sizes).read_text())["matrices"]
    man = json.loads(Path(args.llama_manifest).read_text())
    cost7 = {r["matrix"]: r["cost7_bg7"] for r in json.loads(Path(args.cost7).read_text())}
    if args.plan_only:
        lin = list(sizes)
        P = plan(prev, lin, [sizes[m]["n"] for m in lin], np.array([sizes[m]["bits"] for m in lin]), man, cost7)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "f_plan.json").write_text(json.dumps(P, indent=1) + "\n")
        print(P["llama"])
        for k, v in P["arms"].items():
            print(f"{k:26s} bpw {v['bpw']:.4f} exact {v['exact']:3d} predicted {v['predicted_probe_kl']:.5f}")
        return
    orig_init = sa.Session.__init__

    def init(self, a):
        orig_init(self, a)
        self.prev = prev
        self.idx8 = np.array([sizes[m]["bits"] for m in self.W.linears])
        self.man = man
        self.cost7 = cost7

    sa.Session.__init__ = init
    sa.run(args, {"f0": stage_f0, "f1": stage_f1}, "SESSION F DONE")


if __name__ == "__main__":
    main()
