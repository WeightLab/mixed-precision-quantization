"""Session QC, desktop part: layer types and -ngl chosen together for a model larger than the card (Qwen2.5-Coder-14B,
48 layers), with costs that do not need one KLD run per layer and type (session PT's 140 runs would be 245 here, each
on a 9-16 GB file).

Units: the 48 layers and the output matrix. Layer types as session PT (Q8_0, Q6_K, Q5_K+, Q5_K, Q4_K+, Q4_K; +:
attn_v and ffn_down at Q6_K); output Q8_0, Q6_K, Q5_K, Q4_K; the token embedding fixed (it is only looked up).

  proxy  per linear tensor and type: sum_j a_j sum_i (Q - W)_ij^2, W the BF16 weight, Q the dequantized tensor of a
         uniform --pure file of that type with the imatrix, a_j = in_sum2 / counts of the imatrix (column j = input j).
         The quantity llama.cpp's quantizers minimise with an imatrix. Read tensor by tensor (GGUFReader, memory-mapped).
  calib  KLD runs of a few files against one reference: all-Q4_K (base), the same with one group of layers (or the
         output) at Q8_0. A group's scale s_g = (KLD_base - KLD_g) / (proxy_g(Q4_K) - proxy_g(Q8_0)): KLD per unit of
         proxy, per depth. Predicted KLD of a file = KLD_base - sum_units s_g(unit) (proxy_unit(Q4_K) - proxy_unit(t)).
  time   ms per token = sum over units of weights x the step-1 cost per weight of (type, side) (placement step 1, run
         1c), times one factor fitted to a measured file (``--time-ref``), since step 1 timed a 1.7B model.
  VRAM   bytes of the GPU units' linears; placements -ngl can express (the output and the last n - 1 layers).
  plan   for each n, a mixed-integer program (scipy milp): one type per unit; GPU bytes <= budget; then
         eqtime: least predicted KLD with time <= the reference's; eqkld: least time with KLD <= the reference's.

    python scripts/placement_qc.py proxy --bf16 B.gguf --imatrix I.gguf --tier Q4_K=f.gguf ... --out proxy.json
    python scripts/placement_qc.py inputs --logs phase1_out --ref-gguf R.gguf --ngl 19 --ms M --out plan_dir
    python scripts/placement_qc.py plan  --proxy proxy.json --calib calib.json --ref ref.json --out plan_dir
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement_step2 as p2

LINEARS = (
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
)
PLUS = ("attn_v", "ffn_down")
LTYPES = ("Q8_0", "Q6_K", "Q5_K+", "Q5_K", "Q4_K+", "Q4_K")
OTYPES = ("Q8_0", "Q6_K", "Q5_K", "Q4_K")
TIERS = ("Q8_0", "Q6_K", "Q5_K", "Q4_K")
BYTES = {"Q8_0": 34 / 32, "Q6_K": 210 / 256, "Q5_K": 176 / 256, "Q4_K": 144 / 256}
LIN = re.compile(r"^blk\.(\d+)\.(" + "|".join(LINEARS) + r")\.weight$")


def tensor_types(t: str) -> dict[str, str]:
    """Layer type -> tier of each of its seven linears."""
    base = t.rstrip("+")
    return {
        lin: ("Q6_K" if t.endswith("+") and lin in PLUS else base) for lin in LINEARS
    }


def weighted_error(q: np.ndarray, w: np.ndarray, a: np.ndarray) -> float:
    """sum_j a_j sum_i (q - w)_ij^2 for matrices [rows, columns] and column weights a [columns]."""
    d = np.array(q, dtype=np.float32)  # a copy; then in place: one temporary, not two (2026-11-14: ~1.1 GB on the 14B)
    d -= w
    d *= d
    return float(d.sum(axis=0, dtype=np.float64) @ a.astype(np.float64))


def column_weights(imatrix: str) -> dict[str, np.ndarray]:
    import gguf

    r = gguf.GGUFReader(imatrix)
    t = {x.name: np.asarray(x.data, np.float64).reshape(-1) for x in r.tensors}
    out = {}
    for k, s2 in t.items():
        if k.endswith(".in_sum2"):
            g = k[: -len(".in_sum2")]
            c = t[g + ".counts"]
            if c.size != 1:
                raise ValueError(f"{g}: {c.size} counts (expert tensors not supported)")
            out[g] = s2 / c[0]
    return out


def proxy(a) -> dict:
    import gguf
    from gguf.quants import dequantize

    A = column_weights(a.imatrix)
    src = {t.name: t for t in gguf.GGUFReader(a.bf16).tensors}
    tiers = {}
    for spec in a.tier:
        name, path = spec.split("=", 1)
        tiers[name] = {t.name: t for t in gguf.GGUFReader(path).tensors}
    out = {
        "imatrix": Path(a.imatrix).name,
        "tiers": list(tiers),
        "unweighted": [],
        "tensors": {},
    }
    names = sorted(n for n in src if LIN.match(n)) + ["output.weight"]
    for i, n in enumerate(names):
        s = src[n]
        w = dequantize(s.data, s.tensor_type).reshape(-1, int(s.shape[0]))
        # llama-imatrix leaves out output.weight unless --process-output; the tier files then quantized it with no
        # importance, i.e. minimising the plain squared error, so a_j = 1 is the quantity their quantizer minimised
        # (2026-11-13: the 14B run stopped here with a KeyError after 868 s).
        if n in A:
            av = A[n]
        elif n == "output.weight":
            av = np.ones(w.shape[1])
            out["unweighted"].append(n)
        else:
            raise KeyError(f"{n} not in the imatrix")
        if av.shape[0] != w.shape[1]:
            raise ValueError(
                f"{n}: imatrix has {av.shape[0]} columns, weight {w.shape[1]}"
            )
        row = {"n": int(w.size), "err": {}}
        for tier, ts in tiers.items():
            q = ts[n]
            if q.tensor_type.name != tier:
                raise ValueError(f"{n}: {tier} file has {q.tensor_type.name}")
            row["err"][tier] = weighted_error(
                dequantize(q.data, q.tensor_type).reshape(w.shape), w, av
            )
        out["tensors"][n] = row
        if i % 50 == 0:
            print(f"{i}/{len(names)} {n}", flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    return out


def unit_of(name: str) -> str:
    m = LIN.match(name)
    return f"blk.{m.group(1)}" if m else "output"


def unit_proxy(px: dict, n_layer: int) -> tuple[dict, dict]:
    """(proxy per unit and unit type, weights per unit and linear: {unit: {linear | 'output': n}})."""
    T = px["tensors"]
    up, wn = {}, {}
    for i in range(n_layer):
        u = f"blk.{i}"
        wn[u] = {lin: T[f"{u}.{lin}.weight"]["n"] for lin in LINEARS}
        up[u] = {
            t: sum(
                T[f"{u}.{lin}.weight"]["err"][tt] for lin, tt in tensor_types(t).items()
            )
            for t in LTYPES
        }
    wn["output"] = {"output": T["output.weight"]["n"]}
    up["output"] = {t: T["output.weight"]["err"][t] for t in OTYPES}
    return up, wn


def unit_bytes(px: dict, n_layer: int) -> dict:
    T = px["tensors"]
    b = {}
    for i in range(n_layer):
        u = f"blk.{i}"
        b[u] = {
            t: sum(
                T[f"{u}.{lin}.weight"]["n"] * BYTES[tt]
                for lin, tt in tensor_types(t).items()
            )
            for t in LTYPES
        }
    b["output"] = {t: T["output.weight"]["n"] * BYTES[t] for t in OTYPES}
    return b


def scales(calib: dict, up: dict, groups: dict) -> dict:
    """Scale per unit: KLD per unit of proxy, from the group runs (calib: base KLD, and per group the KLD with that
    group at Q8_0; groups: group -> units)."""
    s = {}
    for g, units in groups.items():
        dp = sum(up[u]["Q4_K"] - up[u]["Q8_0"] for u in units)
        if dp <= 0:  # Q8_0 no closer to BF16 than Q4_K: a wrong tier file (until 2026-11-14 a silent scale of 0)
            raise SystemExit(f"group {g}: Q8_0 proxy not below Q4_K's ({dp}); check the tier files")
        k = (calib["base"] - calib["groups"][g]) / dp
        for u in units:
            s[u] = max(k, 0.0)
    # a unit in no group would get no scale (a KeyError later in plan); inputs makes groups of 12 layers only
    missing = sorted(set(up) - set(s))
    if missing:
        raise SystemExit(f"units in no calibration group: {missing[:5]}")
    return s


def predict_kld(types: dict, up: dict, sc: dict, base: float) -> float:
    return base - sum(sc[u] * (up[u]["Q4_K"] - up[u][types[u]]) for u in types)


def unit_ms(u: str, t: str, side: str, wn: dict, rates: dict) -> float:
    """ms per token of one unit at type t on one side: each tensor's weights x its tier's rate (a '+' layer's attn_v
    and ffn_down at Q6_K's)."""
    if u == "output":
        return wn[u]["output"] / 1e9 * rates[(t, side)]
    return sum(
        wn[u][lin] / 1e9 * rates[(tt, side)] for lin, tt in tensor_types(t).items()
    )


def time_ms(types: dict, gpu: set, wn: dict, rates: dict, factor: float = 1.0) -> float:
    return factor * sum(
        unit_ms(u, types[u], "gpu" if u in gpu else "cpu", wn, rates) for u in types
    )


def gpu_units(n: int, n_layer: int) -> set:
    if n <= 0:
        return set()
    k = min(n_layer, n - 1)
    return {f"blk.{i}" for i in range(n_layer - k, n_layer)} | {"output"}


def solve(
    n: int,
    n_layer: int,
    up,
    wn,
    ub,
    sc,
    base,
    rates,
    factor,
    budget,
    *,
    max_time=None,
    max_kld=None,
    kv_layer=0.0,
):
    """Least predicted KLD (max_time given) or least time (max_kld given) at -ngl n; None if infeasible. GPU bytes:
    the GPU units' weights plus kv_layer bytes of KV cache per repeating layer on the GPU, at most budget."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    units = [f"blk.{i}" for i in range(n_layer)] + ["output"]
    g = gpu_units(n, n_layer)
    var = [(u, t) for u in units for t in (OTYPES if u == "output" else LTYPES)]
    kl = np.array([-sc[u] * (up[u]["Q4_K"] - up[u][t]) for u, t in var])  # + base
    tm = np.array(
        [factor * unit_ms(u, t, "gpu" if u in g else "cpu", wn, rates) for u, t in var]
    )
    vb = np.array([ub[u][t] if u in g else 0.0 for u, t in var])
    A, lo, hi = [], [], []
    for u in units:
        A.append([1.0 if v[0] == u else 0.0 for v in var])
        lo.append(1)
        hi.append(1)
    A.append(vb)
    lo.append(-np.inf)
    hi.append(budget - kv_layer * sum(u != "output" for u in g))
    if max_time is not None:
        A.append(tm)
        lo.append(-np.inf)
        hi.append(max_time)
        obj = kl
    else:
        A.append(kl)
        lo.append(-np.inf)
        hi.append(max_kld - base)
        obj = tm
    r = milp(
        obj,
        constraints=LinearConstraint(np.array(A), lo, hi),
        integrality=np.ones(len(var)),
        bounds=Bounds(0, 1),
    )
    if not r.success:
        return None
    x = np.round(r.x).astype(int)
    types = {u: t for (u, t), xi in zip(var, x, strict=True) if xi}
    return {
        "ngl": n,
        "types": types,
        "kld": base + float(kl @ x),
        "time": float(tm @ x),
        "vram": float(vb @ x),
    }


def type_lines(types: dict) -> list[str]:
    return [
        f"^{re.escape(f'{u}.{lin}.weight')}$={tt.lower()}"
        for u in sorted(types)
        if u != "output"
        for lin, tt in tensor_types(types[u]).items()
    ]


def plan(a) -> dict:
    px = json.loads(Path(a.proxy).read_text())
    cal = json.loads(Path(a.calib).read_text())
    ref = json.loads(Path(a.ref).read_text())
    n_layer = cal["n_layer"]
    up, wn = unit_proxy(px, n_layer)
    ub = unit_bytes(px, n_layer)
    groups = {g: v for g, v in cal["units"].items()}
    sc = scales(cal, up, groups)
    rates = p2.load_rates()
    rtypes = ref[
        "types"
    ]  # the reference file's unit types (its layout read from the file)
    g_ref = gpu_units(ref["ngl"], n_layer)
    factor = ref["measured_ms"] / time_ms(rtypes, g_ref, wn, rates)
    # KV cache per repeating layer on the GPU (ref.json's kv_layer_bytes, from inputs --kv-ctx; 0 in plans made before
    # 2026-11-14): the reference's own KV is in the budget, each arm's is charged at its -ngl
    kv_layer = float(ref.get("kv_layer_bytes", 0))
    budget = sum(ub[u][rtypes[u]] for u in g_ref) + kv_layer * sum(u != "output" for u in g_ref)
    r_kld, r_time = (
        predict_kld(rtypes, up, sc, cal["base"]),
        time_ms(rtypes, g_ref, wn, rates, factor),
    )
    arms = {}
    for kind in ("eqtime", "eqkld"):
        best = None
        for n in range(max(0, ref["ngl"] - 6), min(n_layer + 1, ref["ngl"] + 15) + 1):
            s = solve(
                n,
                n_layer,
                up,
                wn,
                ub,
                sc,
                cal["base"],
                rates,
                factor,
                budget,
                kv_layer=kv_layer,
                **({"max_time": r_time} if kind == "eqtime" else {"max_kld": r_kld}),
            )
            if s and (
                best is None
                or (
                    s["kld"] < best["kld"]
                    if kind == "eqtime"
                    else s["time"] < best["time"]
                )
            ):
                best = s
        arms[kind] = best
    out = {
        "budget": budget,
        "kv_layer_bytes": kv_layer,
        "factor": factor,
        "ref": {"ngl": ref["ngl"], "kld": r_kld, "time": r_time},
        "scales": {g: sc[u[0]] for g, u in groups.items()},
        "arms": arms,
    }
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    for k, s in arms.items():
        if s:
            (od / f"types_{k}.txt").write_text("\n".join(type_lines(s["types"])) + "\n")
            s["output_type"] = s["types"]["output"]
    (od / "plan.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


KLD_LINE = re.compile(r"Mean +KLD: +(-?[0-9.]+)")


def kld_of(log: str) -> float:
    """Mean KLD of a llama-perplexity --kl-divergence log."""
    m = KLD_LINE.search(Path(log).read_text(errors="replace"))
    if not m:
        raise SystemExit(f"no Mean KLD in {log}")
    return float(m.group(1))


def unit_types(path: str, n_layer: int) -> dict[str, str]:
    """Unit types (LTYPES / OTYPES) of a GGUF file, read from its tensor types; error if a layer fits none."""
    from gguf import GGUFReader

    seen: dict[str, dict[str, str]] = {}
    out = {}
    for t in GGUFReader(path).tensors:
        m = LIN.match(t.name)
        if m:
            seen.setdefault(f"blk.{m.group(1)}", {})[m.group(2)] = t.tensor_type.name
        elif t.name == "output.weight":
            out["output"] = t.tensor_type.name
    for i in range(n_layer):
        u = f"blk.{i}"
        fit = [t for t in LTYPES if tensor_types(t) == seen.get(u)]
        if not fit:
            raise SystemExit(f"{u}: {seen.get(u)} fits no layer type")
        out[u] = fit[0]
    if out.get("output") not in OTYPES:
        raise SystemExit(f"output: {out.get('output')} not in {OTYPES}")
    return out


def kv_layer_bytes(path: str, ctx: int, bytes_per: float = 2.0) -> float:
    """f16 KV cache bytes of one layer at ctx tokens: kv heads x (key + value length) x 2 bytes (llama-kv-cache.cpp,
    full attention, no MLA). 0 when ctx is 0."""
    if not ctx:
        return 0.0
    from gguf import GGUFReader

    r = GGUFReader(path)

    def field(k):
        f = r.fields.get(k)
        return int(f.parts[f.data[0]][0]) if f else None

    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    heads, kvh, emb = (field(f"{arch}.attention.head_count"), field(f"{arch}.attention.head_count_kv"),
                       field(f"{arch}.embedding_length"))  # fmt: skip
    kvh = kvh or heads
    kl = field(f"{arch}.attention.key_length") or emb // heads
    vl = field(f"{arch}.attention.value_length") or emb // heads
    return float(kvh * (kl + vl) * bytes_per * ctx)


def inputs(a) -> dict:
    """calib.json and ref.json for plan, from phase 1's KLD logs and the reference file."""
    if a.n_layer % 12:
        raise SystemExit(
            f"--n-layer {a.n_layer}: groups of 12 layers (qc_desktop.sh's g0-g3) need a multiple of 12"
        )
    k = lambda f: kld_of(str(Path(a.logs) / f"kld_{f}_C1p.log"))
    units = {
        f"g{g}": [f"blk.{i}" for i in range(g * 12, g * 12 + 12)]
        for g in range(a.n_layer // 12)
    }
    units["gout"] = ["output"]
    cal = {
        "n_layer": a.n_layer,
        "base": k("Q4_K"),
        "groups": {g: k(g) for g in units},
        "units": units,
    }
    ref = {
        "types": unit_types(a.ref_gguf, a.n_layer),
        "ngl": a.ngl,
        "measured_ms": a.ms,
        "kld": k(a.ref_name),
        "kv_ctx": a.kv_ctx,
        "kv_layer_bytes": kv_layer_bytes(a.ref_gguf, a.kv_ctx),
    }
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "calib.json").write_text(json.dumps(cal, indent=1) + "\n")
    (od / "ref.json").write_text(json.dumps(ref, indent=1) + "\n")
    return {"calib": cal, "ref": ref}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("proxy")
    p.add_argument("--bf16", required=True)
    p.add_argument("--imatrix", required=True)
    p.add_argument("--tier", nargs="+", required=True)
    p.add_argument("--out", required=True)
    q = sub.add_parser("plan")
    for k in ("--proxy", "--calib", "--ref", "--out"):
        q.add_argument(k, required=True)
    i = sub.add_parser("inputs")
    i.add_argument("--logs", required=True, help="phase 1 out dir (kld_<file>_C1p.log)")
    i.add_argument("--ref-gguf", required=True)
    i.add_argument("--ref-name", default="Q4_K_M-C3")
    i.add_argument("--kv-ctx", type=int, default=0,
                   help="context whose f16 KV cache is charged to the GPU per layer (0: none, as before 2026-11-14)")  # fmt: skip
    i.add_argument("--ngl", type=int, required=True)
    i.add_argument(
        "--ms",
        type=float,
        required=True,
        help="measured ms per token of the reference at --ngl",
    )
    i.add_argument("--n-layer", type=int, default=48)
    i.add_argument("--out", required=True)
    a = ap.parse_args()
    r = {"proxy": proxy, "plan": plan, "inputs": inputs}[a.cmd](a)
    if a.cmd == "inputs":
        print(json.dumps(r, indent=1))
    if a.cmd == "plan":
        print(json.dumps({k: v for k, v in r.items() if k != "arms"}, indent=1))
        for k, s in r["arms"].items():
            print(
                k,
                None
                if s is None
                else {x: s[x] for x in ("ngl", "kld", "time", "vram")},
            )


if __name__ == "__main__":
    main()
