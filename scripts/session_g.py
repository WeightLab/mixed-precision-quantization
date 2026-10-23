"""Session G (predictions in PREDICTIONS.md § Session G): llama.cpp with an imatrix, and our allocation over llama.cpp's
own tiers instead of RTN g128. Same harness and CPU as sessions C-F; probe sets only.

Inputs from ``scripts/prep_baselines.py llamacpp`` (llama.cpp b11727, imatrix from calibration set C1, 128 x 512
tokens): Q6_K and Q5_K_M with the imatrix, and the "pure" files Q6_K, Q5_K_S and Q4_K_S (every linear in one type) with
and without it; Q8_0 from session F (llama.cpp's Q8_0 does not use the imatrix). Per-matrix errors from
``scripts/kquant_errors.py``.

Cost of matrix m at tier t (estimated, no single-matrix run per tier): t's imatrix-weighted error placed on m's own RTN
4-8 bit error curve gives an equivalent width x; the cost is m's RTN cost curve (measured singles at 4/5/6 bits,
extended to 7/8 with uniform RTN's measured ratios) interpolated at x in log scale (``est_costs``). A first estimate
that scaled the nearest RTN cost linearly by the error ratio (``est_costs_linear``) failed the pre-run validation
(Q8_0 measured 2.9x its prediction): KL falls about 2.2x per bit above 6 bits while the weighted error falls 4x.
Both are checked before the run against the llama.cpp arms of session F (``g_validation.json``). The curve estimate is
then scaled by one factor per GGUF type, measured / estimated on those session F arms (``calibration``); the session G
arms (other tiers, with the imatrix) test it.

  g0  llama.cpp Q6_K and Q5_K_M with the imatrix, our RTN 8 g128 embedding.
  g1  at each llama.cpp size (Q8_0 8.5, Q6_K 6.5625, Q5_K_M 5.6417 bits per linear weight): MILP over
      {exact (idx8 size), Q8_0, Q6_K, Q5_K, Q4_K} (k-quants with the imatrix), and over the k-quants without the exact
      tier (Q6_K and Q5_K_M sizes; at Q8_0's size that set has only Q8_0).

    python scripts/session_g.py --prev results/rtx3090/session_a results/rtx3090/session_b results/desktop/session_c \
        --cost7 results/desktop/session_e/e1_costs.json --f-dir results/desktop/session_f \
        --llama-manifest results/desktop/session_g/llamacpp.json --errors results/desktop/session_g/kquant_errors.json \
        --arms-dir work/llamacpp_f --idx8-sizes results/devbox/idx8_sizes/qwen3-0.6b-base.json \
        --out results/desktop/session_g --machine desktop --device cpu --workers 1 [--plan-only]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_session_e as ae
import session_a as sa
import session_b as sb
import session_c as sc

from mpq import alloc

EXACT = 16
# tier code -> (dequantized arm directory, bits per weight)
TIERS = {
    80: ("Q8_0", 8.5),
    60: ("Q6_K-imat-pure", 6.5625),
    50: ("Q5_K_S-imat-pure", 5.5),
    40: ("Q4_K_S-imat-pure", 4.5),
}
PLAIN = {"Q8_0": "Q8_0", "Q6_K": "Q6_K-pure", "Q5_K": "Q5_K_S-pure", "Q4_K": "Q4_K_S-pure"}  # GGUF type -> arm
REF_BITS = (4, 5, 6)
CURVE_BITS = (4, 5, 6, 7, 8)
SIZES = ("Q8_0", "Q6_K", "Q5_K_M")
TYPE_OF = {80: "Q8_0", 60: "Q6_K", 50: "Q5_K", 40: "Q4_K"}  # tier -> GGUF type, for the calibration factors


def est_costs_linear(R, lin, err: dict, arm: str) -> np.ndarray:
    """First estimate (kept for the record; it fails the pre-run validation, 2.9x low on Q8_0): the measured RTN cost
    at the width with the closest weighted error, scaled linearly by the ratio of weighted errors."""
    c = {b: sc.singles(R, lin, b) for b in REF_BITS}
    out = np.empty(len(lin))
    for i, m in enumerate(lin):
        w = err[m]["weighted"]
        b = min(REF_BITS, key=lambda x: abs(np.log(w[arm] / w[f"rtn{x}"])))
        out[i] = c[b][i] * w[arm] / w[f"rtn{b}"]
    return out


def _interp(x: float, xs: np.ndarray, ys: np.ndarray) -> float:
    """Piecewise-linear interpolation through (xs, ys), xs increasing, extrapolated with the end segments."""
    j = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
    return float(ys[j] + (x - xs[j]) * (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]))


def rtn_cost_curve(R, lin) -> np.ndarray:
    """Single cost of each matrix at RTN 4-8 bits [matrix, bit]: measured at 4/5/6; 7 and 8 are the 6-bit cost
    divided by uniform RTN's measured excess ratios u6/u7 and u6/u8 (session C), as no single costs exist there."""
    base = sc.mean_probe(R["s2/bg16"])
    u = {
        b: sc.mean_probe(R[k]) - base
        for b, k in ((6, "c0/uniform6@probe"), (7, "c1/uniform7@probe"), (8, "c1/uniform8@probe"))
    }
    c6 = sc.singles(R, lin, 6)
    return np.stack([sc.singles(R, lin, 4), sc.singles(R, lin, 5), c6, c6 * u[7] / u[6], c6 * u[8] / u[6]], axis=1)


def est_costs(R, lin, err: dict, arm: str, curve: np.ndarray | None = None) -> np.ndarray:
    """Estimated single cost of each matrix at ``arm``: its equivalent RTN width x, where log weighted error of ``arm``
    falls on the matrix's own RTN 4-8 log-error curve, then the log cost interpolated at x on ``rtn_cost_curve``
    (costs floored at 1e-7 before the log; extrapolated with the end segments outside 4-8 bits)."""
    if curve is None:
        curve = rtn_cost_curve(R, lin)
    bits = np.array(CURVE_BITS, np.float64)
    out = np.empty(len(lin))
    for i, m in enumerate(lin):
        w = err[m]["weighted"]
        le = np.array([np.log(w[f"rtn{b}"]) for b in CURVE_BITS])
        x = _interp(-np.log(w[arm]), -le, bits)  # -log error increases with the bits
        out[i] = float(np.exp(_interp(x, bits, np.log(np.maximum(curve[i], 1e-7)))))
    return out


def gguf_to_hf(lin) -> dict:
    import gguf

    n_block = 1 + max(int(m.split(".")[2]) for m in lin)
    tmap = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, n_block)
    return {tmap.get_name(m + ".weight", try_suffixes=(".weight",)): m for m in lin}  # GGUF names end in .weight


def validation(R, lin, err, cost7: dict, f_evals: dict, man_f: dict) -> dict:
    """Checks of the cost estimate against measured KL, before the run."""
    base = sc.mean_probe(R["s2/bg16"])
    v: dict = {"base": base}
    curve = rtn_cost_curve(R, lin)
    c6 = sc.singles(R, lin, 6)
    lin7 = {m: c6[i] * err[m]["weighted"]["rtn7"] / err[m]["weighted"]["rtn6"] for i, m in enumerate(lin)}
    ms = list(cost7)
    v["rtn7_vs_session_e_linear"] = {
        "matrices": len(ms),
        "spearman": ae.spearman(np.array([cost7[m] for m in ms]), np.array([lin7[m] for m in ms])),
        "sum_measured": float(sum(cost7[m] for m in ms)),
        "sum_estimated": float(sum(lin7[m] for m in ms)),
    }
    v["uniform7_linear"] = {"measured": sc.mean_probe(R["c1/uniform7@probe"]), "predicted": base + sum(lin7.values())}
    g2h = gguf_to_hf(lin)
    for name, fn in (("linear", est_costs_linear), ("curve", lambda R_, l_, e_, a_: est_costs(R_, l_, e_, a_, curve))):
        v[f"llama_plain_{name}"] = {}
        for t in SIZES:
            types = {g2h[k]: x["type"] for k, x in man_f["arms"][t]["bpw"]["tensors"].items() if k in g2h}
            est = {a: dict(zip(lin, fn(R, lin, err, a), strict=True)) for a in {PLAIN[x] for x in types.values()}}
            pred = base + sum(est[PLAIN[types[m]]][m] for m in lin)
            meas = sc.mean_probe(f_evals[f"f0/llama/{t}/emb-rtn8"])
            v[f"llama_plain_{name}"][t] = {"measured": meas, "predicted": pred, "measured_over_predicted": meas / pred}
    return v


def calibration(R, lin, err, f_evals: dict, man_f: dict) -> dict:
    """Factor per GGUF type, measured excess KL / estimated excess (``est_costs``) on session F's llama.cpp arms
    (without imatrix): Q8_0 and Q6_K from their arms; Q5_K from Q5_K_M after its Q6_K tensors are counted with the Q6_K
    factor; Q4_K takes Q5_K's (no Q4_K arm was measured; an assumption)."""
    base = sc.mean_probe(R["s2/bg16"])
    curve = rtn_cost_curve(R, lin)
    g2h = gguf_to_hf(lin)
    part: dict = {}
    for t in SIZES:
        types = {g2h[k]: x["type"] for k, x in man_f["arms"][t]["bpw"]["tensors"].items() if k in g2h}
        part[t] = {}
        for x in sorted(set(types.values())):
            est = est_costs(R, lin, err, PLAIN[x], curve)
            part[t][x] = float(sum(e for m, e in zip(lin, est, strict=True) if types[m] == x))
    ex = {t: sc.mean_probe(f_evals[f"f0/llama/{t}/emb-rtn8"]) - base for t in SIZES}
    f = {"Q8_0": ex["Q8_0"] / part["Q8_0"]["Q8_0"], "Q6_K": ex["Q6_K"] / part["Q6_K"]["Q6_K"]}
    q5 = part["Q5_K_M"]
    f["Q5_K"] = (ex["Q5_K_M"] - f["Q6_K"] * q5.get("Q6_K", 0.0)) / q5["Q5_K"]
    f["Q4_K"] = f["Q5_K"]
    return {"factors": f, "estimated_parts": part, "measured_excess": ex}


def plan(R, lin, n, idx8, err, budgets: dict, factors: dict) -> dict:
    n = np.asarray(n, np.float64)
    N = n.sum()
    base = sc.mean_probe(R["s2/bg16"])
    curve = rtn_cost_curve(R, lin)
    S_all = {EXACT: np.zeros(len(lin))} | {
        t: factors[TYPE_OF[t]] * est_costs(R, lin, err, a, curve) for t, (a, _) in TIERS.items()
    }
    C_all = {EXACT: np.asarray(idx8, np.float64)} | {t: n * b for t, (_, b) in TIERS.items()}
    out = {"tiers": {str(t): a for t, (a, _) in TIERS.items()}, "factors": factors, "arms": {}}
    for s in SIZES:
        B = budgets[s] * N
        for name, tiers in (("k-exact", (EXACT, 80, 60, 50, 40)), ("k-only", (80, 60, 50, 40))):
            if name == "k-only" and s == "Q8_0":
                continue  # only Q8_0 fits; that is llama.cpp's Q8_0 itself
            S = np.stack([S_all[t] for t in tiers], axis=1)
            C = np.stack([C_all[t] for t in tiers], axis=1)
            a = alloc.allocate(S, C, B, tiers)
            bits = a.bits.tolist()
            out["arms"][f"g1/{s}/{name}"] = {
                "tiers": bits,
                "counts": {str(t): bits.count(t) for t in tiers},
                "bpw": a.size_bits / N,
                "predicted_probe_kl": base + a.objective,
                "prediction": "additive model, estimated tier costs x per-type factors from session F (module docstring)",
            }
    return out


def _plan_dict(lin, tiers, arms_dir: Path) -> dict:
    p = {}
    for m, t in zip(lin, tiers, strict=True):
        if t == EXACT:
            p[m] = {"bits": 16, "group": 128}
        else:
            a = TIERS[t][0]
            p[m] = {"file": str(arms_dir / a / f"{m}.npy"), "label": a}
    p[sa.EMB] = {"bits": 8, "group": 128}
    return p


def stage_g0(S):
    for t in ("Q6_K-imat", "Q5_K_M-imat"):
        d = S.arms_dir / t
        S.evaluate(f"g0/llama/{t}/emb-rtn8", "g0", sb.file_plan(S.W.linears, d, t, None), "probe")


def stage_g1(S):
    n = np.array([S.W.n[m] for m in S.W.linears], np.float64)
    P = plan(S.prev, S.W.linears, n, S.idx8, S.err, S.budgets, S.factors)
    for key, v in P["arms"].items():
        ex = {"bpw": v["bpw"], "predicted_probe_kl": v["predicted_probe_kl"]}
        S.evaluate(key, "g1", _plan_dict(S.W.linears, v["tiers"], S.arms_dir), "probe", extra=ex)
    (S.out / "g_allocations.json").write_text(json.dumps(P, indent=1) + "\n")


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="g0,g1")
    ap.add_argument("--prev", nargs="+", required=True)
    ap.add_argument("--cost7", required=True)
    ap.add_argument("--f-dir", required=True)
    ap.add_argument("--llama-manifest", required=True)
    ap.add_argument("--errors", required=True)
    ap.add_argument("--arms-dir", required=True)
    ap.add_argument("--idx8-sizes", required=True)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    prev = sc.load_records(args.prev)
    sizes = json.loads(Path(args.idx8_sizes).read_text())["matrices"]
    err = json.loads(Path(args.errors).read_text())["matrices"]
    fplan = json.loads((Path(args.f_dir) / "f_plan.json").read_text())
    budgets = {t: fplan["llama"][t]["linear_bpw"] for t in SIZES}
    f_evals = sc.load_records([args.f_dir])
    man_f = json.loads((Path(args.f_dir) / "llamacpp.json").read_text())
    cal = calibration(prev, list(sizes), err, f_evals, man_f)
    if args.plan_only:
        lin = list(sizes)
        cost7 = {r["matrix"]: r["cost7_bg7"] for r in json.loads(Path(args.cost7).read_text())}
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        V = validation(prev, lin, err, cost7, f_evals, man_f) | {"calibration": cal}
        (out / "g_validation.json").write_text(json.dumps(V, indent=1) + "\n")
        print(json.dumps({k: V[k] for k in ("llama_plain_curve",)} | {"factors": cal["factors"]}, indent=1))
        n = [sizes[m]["n"] for m in lin]
        P = plan(prev, lin, n, np.array([sizes[m]["bits"] for m in lin]), err, budgets, cal["factors"])
        (out / "g_plan.json").write_text(json.dumps(P, indent=1) + "\n")
        for k, v in P["arms"].items():
            print(f"{k:22s} bpw {v['bpw']:.4f} {v['counts']} predicted {v['predicted_probe_kl']:.5f}")
        return
    orig_init = sa.Session.__init__

    def init(self, a):
        orig_init(self, a)
        self.prev = prev
        self.idx8 = np.array([sizes[m]["bits"] for m in self.W.linears])
        self.err = err
        self.budgets = budgets
        self.factors = cal["factors"]
        self.arms_dir = Path(a.arms_dir)

    sa.Session.__init__ = init
    sa.run(args, {"g0": stage_g0, "g1": stage_g1}, "SESSION G DONE")


if __name__ == "__main__":
    main()
