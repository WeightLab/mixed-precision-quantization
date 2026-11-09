"""Placement step 2 (PREDICTIONS PS1-PS7): choose each unit's type and side (CPU or GPU) together, under a VRAM budget,
against llama.cpp's -ngl placement of uniform files. Qwen3-1.7B, desktop.

Units: the 28 layers (their 7 linears) and the output matrix; the token embedding stays Q8_0 on the CPU (only looked up).
Types: Q8_0, Q6_K, Q5_K, Q4_K (llama-quantize --pure, no imatrix, as step 1).
  error  KLD(BF16 || file) from llama-perplexity, additive: KLD(all Q8_0) + sum over units of the measured increase when
         that unit alone moves from Q8_0 to its type (stage ``sens``).
  time   ms per token = sum over units of weights x the step-1 cost per weight of (type, side) (run 1c medians,
         ``results/desktop/placement/placement1c/analysis.json``, cpu_ms_per_Gw / gpu_ms_per_Gw); no fixed term
         (step 1: the sum of the two sides matched the -ngl sweep within -6.0% to +2.7%).
  VRAM   bytes of the GPU units' weights (KV cache and compute buffers not counted).

    python scripts/placement_step2.py sens-jobs  <out dir>                      # jobs for the desktop runner
    python scripts/placement_step2.py plan       <sens dir> <out dir>          # arms, predictions, eval jobs
    python scripts/placement_step2.py plan-ngl   <sens dir> <out dir>          # the same, placements -ngl can express
    python scripts/placement_step2.py analyze    <plan.json> <eval dir>        # measured against planned
    python scripts/placement_step2.py timing-jobs <plan.json> <out dir>        # run 2c: interleaved timing rounds
    python scripts/placement_step2.py timing     <eval dir>                    # run 2c analysis
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

N_LAYER = 28
LAYER_W = 50_331_648
OUT_W = 311_164_928
LINEARS = (
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
)
TYPES = ("Q8_0", "Q6_K", "Q5_K", "Q4_K")
BYTES = {"Q8_0": 34 / 32, "Q6_K": 210 / 256, "Q5_K": 176 / 256, "Q4_K": 144 / 256}
UNITS = [f"blk.{i}" for i in range(N_LAYER)] + ["output"]
WEIGHTS = {u: (OUT_W if u == "output" else LAYER_W) for u in UNITS}
SIDES = ("cpu", "gpu")
BUDGETS = (0.5e9, 1.0e9)
BASELINES = [
    ("Q6_K", 0.5e9),
    ("Q5_K", 0.5e9),
    ("Q4_K", 0.5e9),
    ("Q6_K", 1.0e9),
    ("Q5_K", 1.0e9),
]
RATES_FILE = (
    Path(__file__).resolve().parents[1]
    / "results/desktop/placement/placement1c/analysis.json"
)


def load_rates(path: Path = RATES_FILE) -> dict:
    r = json.loads(Path(path).read_text())["rates"]
    return {(t, "cpu"): r[t]["cpu_ms_per_Gw"] for t in TYPES} | {
        (t, "gpu"): r[t]["gpu_ms_per_Gw"] for t in TYPES
    }


def type_lines(types: dict[str, str]) -> list[str]:
    """--tensor-type-file lines for the 28 layers (the output's type goes in --output-tensor-type)."""
    return [
        f"^{re.escape(f'{u}.{lin}.weight')}$={types[u].lower()}"
        for u in UNITS
        if u != "output"
        for lin in LINEARS
    ]


def ngl_gpu_units(n: int) -> list[str]:
    """Units llama.cpp puts on the GPU with -ngl n: the output and the last n - 1 layers (i_gpu_start = n_layer + 1 - n)."""
    if n <= 0:
        return []
    k = min(N_LAYER, n - 1)
    return [f"blk.{i}" for i in range(N_LAYER - k, N_LAYER)] + ["output"]


def vram(types: dict, gpu: list[str]) -> float:
    return sum(WEIGHTS[u] * BYTES[types[u]] for u in gpu)


def total_bytes(types: dict) -> float:
    return sum(WEIGHTS[u] * BYTES[types[u]] for u in UNITS)


def time_ms(types: dict, gpu: list[str], rates: dict) -> float:
    g = set(gpu)
    return sum(
        WEIGHTS[u] / 1e9 * rates[(types[u], "gpu" if u in g else "cpu")] for u in UNITS
    )


def kld_pred(types: dict, base: float, delta: dict) -> float:
    return base + sum(delta[(u, types[u])] for u in UNITS)


def max_ngl(types: dict, budget: float) -> int:
    n = 0
    for m in range(1, N_LAYER + 2):
        if vram(types, ngl_gpu_units(m)) > budget:
            break
        n = m
    return n


def ot_regex(gpu: list[str]) -> str | None:
    """One -ot pattern sending every non-GPU unit to the CPU (with -ngl 99); None if all are on the GPU."""
    cpu = [u for u in UNITS if u not in set(gpu)]
    if not cpu:
        return None
    alts = (
        [f"blk\\.({'|'.join(u.split('.')[1] for u in cpu if u != 'output')})\\."]
        if any(u != "output" for u in cpu)
        else []
    )
    if "output" in cpu:
        alts.append("output\\.")
    return f"^({'|'.join(alts)})=CPU"


def solve(
    delta: dict,
    rates: dict,
    budget: float,
    *,
    kld_max=None,
    time_max=None,
    bytes_max=None,
    placement=True,
    gpu_fixed=None,
):
    """MILP over x[u, t, s]: one (type, side) per unit, GPU bytes <= budget.
    kld_max set: minimise time subject to the summed increase <= kld_max (increases over all-Q8_0).
    time_max set: minimise the summed increase subject to time <= time_max.
    bytes_max set (placement False): minimise the increase subject to total bytes <= bytes_max, types only.
    gpu_fixed set: the sides are given (those units on the GPU), only the types are chosen."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    if gpu_fixed is not None:
        g = set(gpu_fixed)
        var = [(u, t, "gpu" if u in g else "cpu") for u in UNITS for t in TYPES]
    else:
        sides = SIDES if placement else ("cpu",)
        var = [(u, t, s) for u in UNITS for t in TYPES for s in sides]
    nv = len(var)
    one = np.zeros((len(UNITS), nv))
    for j, (u, _, _) in enumerate(var):
        one[UNITS.index(u), j] = 1
    rows, lo, hi = [one], [np.ones(len(UNITS))], [np.ones(len(UNITS))]
    dvec = np.array([delta[(u, t)] for u, t, _ in var])
    tvec = np.array([WEIGHTS[u] / 1e9 * rates[(t, s)] for u, t, s in var])
    if placement:
        rows.append(
            np.array(
                [[WEIGHTS[u] * BYTES[t] if s == "gpu" else 0.0 for u, t, s in var]]
            )
        )
        lo.append([-np.inf]), hi.append([budget])
    if kld_max is not None:
        rows.append(dvec[None]), lo.append([-np.inf]), hi.append([kld_max])
        c = tvec
    else:
        c = dvec
    if time_max is not None:
        rows.append(tvec[None]), lo.append([-np.inf]), hi.append([time_max])
    if bytes_max is not None:
        rows.append(np.array([[WEIGHTS[u] * BYTES[t] for u, t, _ in var]]))
        lo.append([-np.inf]), hi.append([bytes_max])
    res = milp(
        c,
        constraints=LinearConstraint(
            np.vstack(rows), np.concatenate(lo), np.concatenate(hi)
        ),
        integrality=np.ones(nv),
        bounds=Bounds(0, 1),
    )
    if res.status != 0:
        raise RuntimeError(f"milp: {res.message}")
    types, gpu = {}, []
    for j, (u, t, s) in enumerate(var):
        if res.x[j] > 0.5:
            types[u] = t
            if s == "gpu":
                gpu.append(u)
    return types, gpu


def solve_ngl(delta: dict, rates: dict, budget: float, **kw):
    """Placements -ngl can express (the output and the last n - 1 layers on the GPU; run 2a found -ot splits 2.4x
    slower): for each n, the best types under the budget; the best n. Returns (types, gpu, n)."""
    best = None
    for n in range(N_LAYER + 2):
        try:
            ty, g = solve(delta, rates, budget, gpu_fixed=ngl_gpu_units(n), **kw)
        except RuntimeError:  # infeasible at this n
            continue
        obj = (
            time_ms(ty, g, rates)
            if "kld_max" in kw
            else sum(delta[(u, ty[u])] for u in UNITS)
        )
        if best is None or obj < best[0] - 1e-12:
            best = (obj, ty, g, n)
    if best is None:
        raise RuntimeError("no feasible -ngl")
    return best[1], best[2], best[3]


def parse_kld(log: Path) -> float:
    m = re.findall(r"Mean\s+KLD:\s+([-0-9.eE+]+)", log.read_text(errors="replace"))
    if not m:
        raise ValueError(f"no Mean KLD in {log}")
    return float(m[-1])


def sens_jobs(out: Path) -> None:
    """Desktop jobs: base logits (CPU, BF16) on C1p and E1; all-Q8_0 (KLD on C1p twice, E1 once); the uniform files
    (C1p, E1, kept for the eval stage); each unit alone at each lower type (C1p), file removed after."""
    out.mkdir(parents=True, exist_ok=True)
    jobs = ["base C1p", "base E1"]

    def quant(tag, types):
        (out / f"{tag}.types.txt").write_text("\n".join(type_lines(types)) + "\n")
        jobs.append(f"quant {tag} {types['output'].lower()} {tag}.types.txt")

    for t in TYPES:
        quant(f"u_{t}", dict.fromkeys(UNITS, t))
        jobs += [f"kld u_{t} C1p", f"kld u_{t} E1"]
    jobs.append("kld u_Q8_0 C1p r2")
    for u in UNITS:
        for t in TYPES[1:]:
            tag = f"s_{u.replace('.', '')}_{t}"
            quant(tag, dict.fromkeys(UNITS, "Q8_0") | {u: t})
            jobs += [f"kld {tag} C1p", f"rm {tag}"]
    (out / "jobs.txt").write_text("\n".join(jobs) + "\n")
    print(f"{len(jobs)} jobs in {out / 'jobs.txt'}")


def read_sens(d: Path) -> tuple[float, dict, dict]:
    q8 = [parse_kld(d / "kld_u_Q8_0_C1p.log"), parse_kld(d / "kld_u_Q8_0_C1p_r2.log")]
    base = float(np.mean(q8))
    raw = {(u, "Q8_0"): 0.0 for u in UNITS}
    for u in UNITS:
        for t in TYPES[1:]:
            raw[(u, t)] = (
                parse_kld(d / f"kld_s_{u.replace('.', '')}_{t}_C1p.log") - base
            )
    return base, raw, {"q8_repeats": q8}


def arm(name, types, gpu, rates, base, delta, budget, ngl=None):
    a = {
        "types": types,
        "gpu": gpu,
        "budget": budget,
        "vram": vram(types, gpu),
        "total_bytes": total_bytes(types),
        "time_ms": time_ms(types, gpu, rates),
        "kld_pred": kld_pred(types, base, delta),
    }
    a["ngl"] = ngl
    a["ot"] = None if ngl is not None else ot_regex(gpu)
    assert a["vram"] <= budget + 1, (name, a["vram"], budget)
    return a


def plan(
    sens: Path, out: Path, rates: dict | None = None, ngl_only: bool = False
) -> dict:
    rates = rates or load_rates()
    base, raw, extra = read_sens(sens)
    delta = {
        k: max(0.0, v) for k, v in raw.items()
    }  # a negative increase is noise; the optimiser must not seek it
    arms = {}
    for t0, budget in BASELINES:
        key = f"{t0}_{budget / 1e9:.1f}GB"
        bt = dict.fromkeys(UNITS, t0)
        n = max_ngl(bt, budget)
        b = arm(key, bt, ngl_gpu_units(n), rates, base, delta, budget, ngl=n)
        arms[f"base_{key}"] = b
        inc = b["kld_pred"] - base
        if ngl_only:
            ty, g, m = solve_ngl(delta, rates, budget, kld_max=inc + 1e-12)
            arms[f"eqkld_{key}"] = arm(key, ty, g, rates, base, delta, budget, ngl=m)
            ty, g, m = solve_ngl(delta, rates, budget, time_max=b["time_ms"])
            arms[f"eqtime_{key}"] = arm(key, ty, g, rates, base, delta, budget, ngl=m)
        else:
            ty, g = solve(delta, rates, budget, kld_max=inc + 1e-12)
            arms[f"eqkld_{key}"] = arm(key, ty, g, rates, base, delta, budget)
            ty, g = solve(delta, rates, budget, time_max=b["time_ms"])
            arms[f"eqtime_{key}"] = arm(key, ty, g, rates, base, delta, budget)
        ty, _ = solve(delta, rates, budget, bytes_max=b["total_bytes"], placement=False)
        n = max_ngl(ty, budget)
        arms[f"ctrl_{key}"] = arm(
            key, ty, ngl_gpu_units(n), rates, base, delta, budget, ngl=n
        )
    res = {
        "kld_q8_C1p": base,
        **extra,
        "delta_raw": {f"{u}|{t}": v for (u, t), v in raw.items()},
        "arms": arms,
    }
    out.mkdir(parents=True, exist_ok=True)
    jobs, seen = [], {}
    for name, a in arms.items():
        sig = json.dumps(a["types"], sort_keys=True)
        if sig in seen:  # same file as an earlier arm: bench only
            tag = seen[sig]
        else:
            tag = seen[sig] = f"a_{name}"
            (out / f"{tag}.types.txt").write_text(
                "\n".join(type_lines(a["types"])) + "\n"
            )
            jobs += [
                f"quant {tag} {a['types']['output'].lower()} {tag}.types.txt",
                f"kld {tag} C1p",
                f"kld {tag} E1",
            ]
        a["file_tag"] = tag
        bench = (
            f"-ngl {a['ngl']}"
            if a["ngl"] is not None
            else "-ngl 99" + (f" -ot {a['ot']}" if a["ot"] else "")
        )
        jobs.append(f"bench {tag} {name} {bench}")
        if (
            name.startswith("base_") and not ngl_only
        ):  # the same placement through -ot (PS7)
            jobs.append(f"bench {tag} {name}_ot -ngl 99 -ot {ot_regex(a['gpu'])}")
    (out / "plan.json").write_text(json.dumps(res, indent=1))
    (out / "jobs.txt").write_text("\n".join(jobs) + "\n")
    return res


def bench_ts(p: Path) -> dict:
    r = [json.loads(x) for x in p.read_text().splitlines() if x.strip()][-1]
    ts = sorted(r["samples_ts"])
    return {"ts": float(np.median(ts)), "min": ts[0], "max": ts[-1], "n": len(ts)}


def analyze(plan_path: Path, ev: Path) -> dict:
    p = json.loads(plan_path.read_text())
    q8 = (
        {t: parse_kld(ev / f"kld_u_Q8_0_{t}.log") for t in ("C1p", "E1")}
        if (ev / "kld_u_Q8_0_E1.log").exists()
        else {}
    )
    rows = {}
    for name, a in p["arms"].items():
        r = {
            "time_pred_ms": a["time_ms"],
            "kld_pred": a["kld_pred"],
            "vram": a["vram"],
            "total_bytes": a["total_bytes"],
        }
        for t in ("C1p", "E1"):
            f = ev / f"kld_{a['file_tag']}_{t}.log"
            if f.exists():
                r[f"kld_{t}"] = parse_kld(f)
        for b in (name, f"{name}_ot"):
            f = ev / f"bench_{b}.jsonl"
            if f.exists():
                r["bench" if b == name else "bench_ot"] = bench_ts(f)
        if "bench" in r:
            r["time_ms"] = 1e3 / r["bench"]["ts"]
            r["time_err"] = r["time_ms"] / a["time_ms"] - 1
        rows[name] = r
    for name, r in rows.items():
        if name.startswith("base_"):
            continue
        b = rows["base_" + name.split("_", 1)[1]]
        for k in ("kld_C1p", "kld_E1", "time_ms"):
            if k in r and k in b:
                r[f"{k}_over_base"] = r[k] / b[k]
    out = {"q8": q8, "rows": rows}
    (ev / "analysis_step2.json").write_text(json.dumps(out, indent=1))
    return out


TIMING_KEYS = ("Q5_K_0.5GB", "Q5_K_1.0GB", "Q6_K_0.5GB", "Q6_K_1.0GB")


def timing_jobs(plan_path: Path, out: Path, rounds: int = 5) -> None:
    """Run 2c: base, eqkld and eqtime of each key interleaved over rounds of -r 3 (run 2b's files, kept on the desktop),
    so drift and outside load fall on all three alike."""
    arms = json.loads(plan_path.read_text())["arms"]
    jobs = []
    for r in range(rounds):
        for key in TIMING_KEYS:
            for k in ("base", "eqkld", "eqtime"):
                a = arms[f"{k}_{key}"]
                jobs.append(
                    f"bench {a['file_tag']} {k}_{key}_r{r} -ngl {a['ngl']} -r 3"
                )
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobs.txt").write_text("\n".join(jobs) + "\n")


def timing(ev: Path, rounds: int = 5) -> dict:
    """Run 2c: per arm the median over all rounds' repetitions; per round the arm / base ratio of the round medians,
    and their median."""
    out = {}
    for key in TIMING_KEYS:
        samples = {k: [] for k in ("base", "eqkld", "eqtime")}
        per_round = {k: [] for k in samples}
        for r in range(rounds):
            for k in samples:
                rec = [
                    json.loads(x)
                    for x in (ev / f"bench_{k}_{key}_r{r}.jsonl")
                    .read_text()
                    .splitlines()
                    if x.strip()
                ][-1]
                samples[k] += rec["samples_ts"]
                per_round[k].append(float(np.median(rec["samples_ts"])))
        o = {
            k: {"median_ts": float(np.median(v)), "n": len(v)}
            for k, v in samples.items()
        }
        for k in ("eqkld", "eqtime"):
            ratios = [
                b / a for a, b in zip(per_round[k], per_round["base"])
            ]  # time arm / time base = ts base / ts arm
            o[k]["time_over_base_rounds"] = ratios
            o[k]["time_over_base"] = float(np.median(ratios))
            o[k]["time_over_base_pooled"] = o["base"]["median_ts"] / o[k]["median_ts"]
        out[key] = o
    (ev / "timing_2c.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "sens-jobs":
        sens_jobs(Path(sys.argv[2]))
    elif cmd in ("plan", "plan-ngl"):
        res = plan(Path(sys.argv[2]), Path(sys.argv[3]), ngl_only=cmd == "plan-ngl")
        print(
            f"KLD all Q8_0 on C1p: {res['kld_q8_C1p']:.6f} (repeats {res['q8_repeats']})"
        )
        for name, a in res["arms"].items():
            print(
                f"{name:22s} time {a['time_ms']:6.2f} ms  KLD pred {a['kld_pred']:.5f}  VRAM {a['vram'] / 1e9:.3f} GB  "
                f"total {a['total_bytes'] / 1e9:.3f} GB  ngl {a['ngl']}  GPU units {len(a['gpu'])}  "
                + " ".join(
                    f"{t}:{sum(1 for v in a['types'].values() if v == t)}"
                    for t in TYPES
                )
            )
    elif cmd == "timing-jobs":
        timing_jobs(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "timing":
        for key, o in timing(Path(sys.argv[2])).items():
            print(
                key,
                {k: round(v["median_ts"], 2) for k, v in o.items()},
                {
                    k: (
                        round(o[k]["time_over_base"], 4),
                        round(o[k]["time_over_base_pooled"], 4),
                    )
                    for k in ("eqkld", "eqtime")
                },
            )
    elif cmd == "analyze":
        out = analyze(Path(sys.argv[2]), Path(sys.argv[3]))
        for name, r in out["rows"].items():
            print(
                f"{name:22s} "
                + " ".join(f"{k} {v:.5g}" for k, v in r.items() if isinstance(v, float))
            )
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
