"""Session PT (research/PLACEMENT_TIERS_PLAN.md): placement step 2's joint choice of type and -ngl, redone over the
tiers llama.cpp users get (imatrix C3) and over the block-wise tuned tiers of session AQ, against llama.cpp's own mixes
(Q4_K_M, Q5_K_M, Q6_K, imatrix C3, plain and tuned) at the same VRAM budget. Qwen3-1.7B, desktop.

Units: the 28 layers and the output matrix. Layer types: Q8_0, Q6_K, Q5_K, Q4_K, and Q5_K+ / Q4_K+ (attn_v and
ffn_down at Q6_K, the pattern llama.cpp's Q5_K_M / Q4_K_M give some layers), so each mix lies in the search space.
Output: Q8_0, Q6_K, Q5_K, Q4_K. The token embedding takes the reference mix's type (it is only looked up; on the CPU).
  error  KLD(BF16 || file) on C1p, additive: all-Q8_0 + per unit the measured increase when that unit alone takes the
         type (imatrix C3), + the embedding's increase at its type. The tuned tier set takes the increase with the unit's
         tensors replaced by those of the tuned uniform file of each tensor's type (``splice``).
  time   ms per token = sum over tensors of weights x the step-1 cost per weight of (type, side) (run 1c).
  VRAM   bytes of the GPU units' linears (step 2's count); placements -ngl can express (the output and the last n - 1
         layers).

    python scripts/placement_tiers.py jobs     <out dir>                     # phase 1: tiers, tuning, costs
    python scripts/placement_tiers.py splice   <work dir> <name> <unit|all>  # tuned blocks into aq_<name>.gguf
    python scripts/placement_tiers.py plan     <costs dir> <out dir>         # arms, eval and timing jobs
    python scripts/placement_tiers.py analyze  <plan.json> <eval dir> <AQ run dir>
    python scripts/placement_tiers.py jobs-bf16  <out dir>                   # session PB phase 1: BF16 rates and costs
    python scripts/placement_tiers.py bf16-rates <PB log dir>                # rates_bf16.json
    python scripts/placement_tiers.py plan-bf16  <costs dir> <out dir> <PB log dir>  # BF16 among the types
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement_step2 as p2

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = ROOT / "results/desktop/placement_tiers/layout.json"
N_LAYER = 28
LINEARS = p2.LINEARS
PLUS = ("attn_v", "ffn_down")  # Q6_K in a "+" layer
LTYPES = ("Q8_0", "Q6_K", "Q5_K+", "Q5_K", "Q4_K+", "Q4_K")
OTYPES = ("Q8_0", "Q6_K", "Q5_K", "Q4_K")
ETYPES = ("Q6_K", "Q5_K", "Q4_K")  # the mixes' embedding types
TUNED = ("Q6_K", "Q5_K", "Q4_K")  # tensor types with a tuned uniform file
BYTES = dict(p2.BYTES) | {"BF16": 2.0}
BF16_NGL = 15  # the split timed for BF16's GPU rate (a BF16 file does not fit the card)
LAYERS = [f"blk.{i}" for i in range(N_LAYER)]
UNITS = LAYERS + ["output"]
MIXES = {"Q4_K_M": "aq_Q4_K_M-C3", "Q5_K_M": "aq_Q5_K_M-C3", "Q6_K": "aq_Q6_K-C3"}
BUDGETS = (0.5e9, 1.0e9)
SETS = ("imat", "tuned")
EVAL = ("C1p", "C2", "E1", "E2", "E3")
ROUNDS = 5
CALIB = "C3"


def tensor_types(t: str) -> dict[str, str]:
    """Layer type -> GGUF type of each of its seven linears."""
    base = t.rstrip("+")
    return {
        lin: ("Q6_K" if t.endswith("+") and lin in PLUS else base) for lin in LINEARS
    }


def layer_type(pattern: dict[str, str]) -> str:
    """Inverse of tensor_types; ValueError for a pattern outside LTYPES."""
    for t in LTYPES:
        if tensor_types(t) == pattern:
            return t
    raise ValueError(f"layer pattern not in {LTYPES}: {pattern}")


def tag(t: str) -> str:
    return t.replace("+", "p")


class Costs:
    """Weights of every linear (from the layout) and the step-1 rates: bytes and time of a unit at a type and side."""

    def __init__(self, layout: dict, rates: dict, extra: tuple[str, ...] = ()):
        q8 = layout["files"]["aq_Q8_0"]
        self.ltypes, self.otypes = LTYPES + extra, OTYPES + extra
        self.w = {
            (u, lin): q8[f"{u}.{lin}.weight"][1] for u in LAYERS for lin in LINEARS
        }
        self.w_out = q8["output.weight"][1]
        self.rates = rates

    def parts(self, u: str, t: str) -> list[tuple[int, str]]:
        if u == "output":
            return [(self.w_out, t)]
        return [(self.w[(u, lin)], ty) for lin, ty in tensor_types(t).items()]

    def bytes(self, u: str, t: str) -> float:
        return sum(n * BYTES[ty] for n, ty in self.parts(u, t))

    def time(self, u: str, t: str, side: str) -> float:
        return sum(n / 1e9 * self.rates[(ty, side)] for n, ty in self.parts(u, t))

    def types_of(self, u: str) -> tuple[str, ...]:
        return self.otypes if u == "output" else self.ltypes


def ngl_gpu_units(n: int) -> list[str]:
    return p2.ngl_gpu_units(n)


def vram(c: Costs, types: dict, gpu) -> float:
    return sum(c.bytes(u, types[u]) for u in gpu)


def time_ms(c: Costs, types: dict, gpu) -> float:
    g = set(gpu)
    return sum(c.time(u, types[u], "gpu" if u in g else "cpu") for u in UNITS)


def max_ngl(c: Costs, types: dict, budget: float) -> int:
    n = 0
    for m in range(1, N_LAYER + 2):
        if vram(c, types, ngl_gpu_units(m)) > budget:
            break
        n = m
    return n


def solve(
    c: Costs, delta: dict, gpu: list[str], budget: float, *, kld_max=None, time_max=None
):
    """MILP: one type per unit, the sides given (gpu). kld_max: minimise time with the summed increase <= kld_max;
    time_max: minimise the summed increase with time <= time_max. GPU bytes <= budget. Returns types or None."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    g = set(gpu)
    var = [(u, t) for u in UNITS for t in c.types_of(u)]
    nv = len(var)
    one = np.zeros((len(UNITS), nv))
    for j, (u, _) in enumerate(var):
        one[UNITS.index(u), j] = 1
    # KLD increases in units of 1e-6: HiGHS's absolute feasibility tolerance (1e-7) is not small next to them
    dvec = np.array([delta[(u, t)] for u, t in var]) * 1e6
    tvec = np.array([c.time(u, t, "gpu" if u in g else "cpu") for u, t in var])
    bvec = np.array([c.bytes(u, t) if u in g else 0.0 for u, t in var])
    rows, lo, hi = (
        [one, bvec[None]],
        [np.ones(len(UNITS)), [-np.inf]],
        [np.ones(len(UNITS)), [budget]],
    )
    if kld_max is not None:
        rows.append(dvec[None]), lo.append([-np.inf]), hi.append([kld_max * 1e6])
        obj = tvec
    else:
        obj = dvec
    if time_max is not None:
        rows.append(tvec[None]), lo.append([-np.inf]), hi.append([time_max])
    res = milp(
        obj,
        constraints=LinearConstraint(
            np.vstack(rows), np.concatenate(lo), np.concatenate(hi)
        ),
        integrality=np.ones(nv),
        bounds=Bounds(0, 1),
    )
    if res.status != 0:
        return None
    return {u: t for j, (u, t) in enumerate(var) if res.x[j] > 0.5}


def solve_ngl(c: Costs, delta: dict, budget: float, **kw) -> tuple[dict, int]:
    """The best (types, -ngl) over every n: lowest time (kld_max set) or lowest summed increase (time_max set); ties
    to the smaller n."""
    best = None
    for n in range(N_LAYER + 2):
        ty = solve(c, delta, ngl_gpu_units(n), budget, **kw)
        if ty is None:
            continue
        obj = (
            time_ms(c, ty, ngl_gpu_units(n))
            if kw.get("kld_max") is not None
            else sum(delta[(u, ty[u])] for u in UNITS)
        )
        if best is None or obj < best[0] - 1e-12:
            best = (obj, ty, n)
    if best is None:
        raise RuntimeError("no feasible -ngl")
    return best[1], best[2]


def mix_types(layout: dict, f: str) -> tuple[dict, str]:
    """(unit -> type, embedding type) of a llama.cpp mix, read from its layout."""
    ts = layout["files"][f]
    types = {
        u: layer_type({lin: ts[f"{u}.{lin}.weight"][0] for lin in LINEARS})
        for u in LAYERS
    }
    types["output"] = ts["output.weight"][0]
    return types, ts["token_embd.weight"][0]


def type_lines(types: dict) -> list[str]:
    """--tensor-type-file lines for the 28 layers' linears (output and embedding go in their own options)."""
    return [
        f"^{re.escape(f'{u}.{lin}.weight')}$={ty.lower()}"
        for u in LAYERS
        for lin, ty in tensor_types(types[u]).items()
    ]


def jobs(out: Path) -> list[str]:
    """Phase 1 (desktop, scripts/autoquant.sh job kinds): the uniform imatrix files and their tuning; all-Q8_0 twice;
    each unit alone at each lower type, untuned then with its tuned tensors; the embedding alone at the mixes' types."""
    out.mkdir(parents=True, exist_ok=True)
    j = []

    def pquant(name: str, types: dict, etype: str = "Q8_0") -> None:
        (out / f"{name}.types.txt").write_text("\n".join(type_lines(types)) + "\n")
        j.append(
            f"pquant {name} {types['output'].lower()} {etype.lower()} {name}.types.txt {CALIB}"
        )

    for t in ("Q8_0", *TUNED):
        pquant(f"pt_u_{t}", dict.fromkeys(LAYERS, t) | {"output": t})
    for t in TUNED:
        j += [
            f"qat pt_u_{t}-tuned pt_u_{t} {CALIB}",
            f"qatgguf pt_u_{t}-tuned pt_u_{t}",
            f"rmqat pt_u_{t}-tuned",
        ]
    j += ["kld pt_u_Q8_0 C1p", "kld pt_u_Q8_0 C1p r2"]
    q8 = dict.fromkeys(UNITS, "Q8_0")
    for u in LAYERS:
        for t in LTYPES[1:]:
            name = f"s_{u.replace('.', '')}_{tag(t)}"
            pquant(name, q8 | {u: t})
            j += [
                f"kld {name} C1p",
                f"splice {name} {u}",
                f"kld {name} C1p t",
                f"rm {name}",
            ]
    for t in OTYPES[1:]:
        name = f"s_output_{t}"
        pquant(name, q8 | {"output": t})
        j += [f"kld {name} C1p", f"rm {name}"]
    for t in ETYPES:
        name = f"s_embd_{t}"
        pquant(name, q8, etype=t)
        j += [f"kld {name} C1p", f"rm {name}"]
    (out / "jobs_pt1.txt").write_text("\n".join(j) + "\n")
    return j


def read_costs(d: Path, bf16: Path | None = None) -> dict:
    """KLD increases over all-Q8_0 on C1p: per set (imat, tuned) {(unit, type): increase}; the embedding's. bf16: the
    directory of session PB's logs, each unit alone at BF16 (no tuned form: the same change in both sets)."""
    k = lambda n: p2.parse_kld(d / f"kld_{n}.log")
    q8 = [k("pt_u_Q8_0_C1p"), k("pt_u_Q8_0_C1p_r2")]
    base = float(np.mean(q8))
    delta = {s: {(u, "Q8_0"): 0.0 for u in UNITS} for s in SETS}
    for u in LAYERS:
        for t in LTYPES[1:]:
            n = f"s_{u.replace('.', '')}_{tag(t)}"
            delta["imat"][(u, t)] = k(f"{n}_C1p") - base
            delta["tuned"][(u, t)] = k(f"{n}_C1p_t") - base
    for t in OTYPES[1:]:
        for s in SETS:
            delta[s][("output", t)] = k(f"s_output_{t}_C1p") - base
    emb = {"Q8_0": 0.0} | {t: k(f"s_embd_{t}_C1p") - base for t in ETYPES}
    if bf16 is not None:
        for u in UNITS:
            v = p2.parse_kld(bf16 / f"kld_s_{u.replace('.', '')}_BF16_C1p.log") - base
            for s in SETS:
                delta[s][(u, "BF16")] = v
    return {"base": base, "q8_repeats": q8, "delta": delta, "embd": emb}


def plan(
    costs_dir: Path,
    out: Path,
    layout: dict | None = None,
    rates: dict | None = None,
    bf16: tuple[Path, dict] | None = None,
) -> dict:
    """Per tier set, budget and mix: the mix at its largest -ngl (ref), the arm at the ref's predicted time with the
    least predicted KLD (eqtime), and the arm at the ref's predicted KLD with the least time (eqkld). bf16 (session
    PB): (its log directory, BF16 rates {side: ms per Gw}); BF16 joins the types, and the eval jobs cover only the
    arms that use it (the others are phase 2's)."""
    layout = layout or json.loads(LAYOUT.read_text())
    rates = dict(rates or p2.load_rates())
    if bf16:
        rates |= {("BF16", s): v for s, v in bf16[1].items()}
    c = Costs(layout, rates, ("BF16",) if bf16 else ())
    cs = read_costs(costs_dir, bf16[0] if bf16 else None)
    res = {
        "base": cs["base"],
        "q8_repeats": cs["q8_repeats"],
        "embd": cs["embd"],
        "costs": {},
        "arms": {},
    }
    for s in SETS:
        res["costs"][s] = {f"{u}|{t}": v for (u, t), v in cs["delta"][s].items()}
        # a negative increase of a quantized type is noise; BF16's is a decrease over Q8_0, kept with its sign
        delta = {
            k: v if k[1] == "BF16" else max(0.0, v) for k, v in cs["delta"][s].items()
        }
        for m, f in MIXES.items():
            mt, et = mix_types(layout, f)
            for b in BUDGETS:
                g = f"{b / 1e9:.1f}GB"
                n = max_ngl(c, mt, b)
                ref = {
                    "types": mt,
                    "ngl": n,
                    "time_ms": time_ms(c, mt, ngl_gpu_units(n)),
                    "kld_pred": cs["base"]
                    + sum(delta[(u, mt[u])] for u in UNITS)
                    + cs["embd"][et],
                    "vram": vram(c, mt, ngl_gpu_units(n)),
                }
                res["arms"][f"ref_{s}_{m}_{g}"] = ref | {
                    "set": s,
                    "mix": m,
                    "budget": b,
                    "etype": et,
                }
                inc = ref["kld_pred"] - cs["base"] - cs["embd"][et]
                for kind, kw in (
                    ("eqtime", {"time_max": ref["time_ms"] + 1e-9}),
                    ("eqkld", {"kld_max": inc + 1e-12}),
                ):
                    ty, n2 = solve_ngl(c, delta, b, **kw)
                    gpu = ngl_gpu_units(n2)
                    res["arms"][f"{kind}_{s}_{m}_{g}"] = {
                        "set": s,
                        "mix": m,
                        "budget": b,
                        "etype": et,
                        "types": ty,
                        "ngl": n2,
                        "time_ms": time_ms(c, ty, gpu),
                        "kld_pred": cs["base"]
                        + sum(delta[(u, ty[u])] for u in UNITS)
                        + cs["embd"][et],
                        "vram": vram(c, ty, gpu),
                    }
    out.mkdir(parents=True, exist_ok=True)
    jobs_eval, seen = [], {}
    used = {
        a["mix"]
        for n, a in res["arms"].items()
        if not n.startswith("ref_") and "BF16" in a["types"].values()
    }  # with bf16: the refs timed are those of the mixes some BF16 arm is compared with
    for name, a in res["arms"].items():
        if name.startswith("ref_"):
            a["file"] = MIXES[a["mix"]].removeprefix("aq_") + (
                "-tuned" if a["set"] == "tuned" else ""
            )
            continue
        if bf16 and "BF16" not in a["types"].values():
            a["file"] = None  # same types as phase 2's arm
            continue
        sig = json.dumps([a["set"], a["etype"], a["types"]], sort_keys=True)
        if sig not in seen:
            f = seen[sig] = f"{'pb' if bf16 else 'pa'}_{len(seen):02d}"
            (out / f"{f}.types.txt").write_text(
                "\n".join(type_lines(a["types"])) + "\n"
            )
            jobs_eval.append(
                f"pquant {f} {a['types']['output'].lower()} {a['etype'].lower()} {f}.types.txt {CALIB}"
            )
            if a["set"] == "tuned":
                jobs_eval.append(f"splice {f} all")
            jobs_eval += [f"kld {f} {t}" for t in EVAL]
        a["file"] = seen[sig]
    # a tuned mix has its source's layout and time: each mix is timed once, by its plain file
    bench = sorted(
        {
            (a["file"], a["ngl"], f"{a['budget'] / 1e9:.1f}GB")
            for a in res["arms"].values()
            if a["file"]
            and (not bf16 or a["file"].startswith("pb_") or a["mix"] in used)
        }
    )
    bench = [(f, n, g) for f, n, g in bench if not f.endswith("-tuned")]
    for r in range(ROUNDS):
        jobs_eval += [
            f"bench {f} {bench_tag(f, g, n, r)} -ngl {n} -r 3" for f, n, g in bench
        ]
    res["bench"] = bench
    (out / "plan.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / ("jobs_pb2.txt" if bf16 else "jobs_pt2.txt")).write_text(
        "\n".join(jobs_eval) + "\n"
    )
    return res


def jobs_bf16(out: Path, rounds: int = 3) -> list[str]:
    """Session PB phase 1: a uniform BF16 file and the all-Q8_0 file timed in interleaved rounds on the CPU and at
    -ngl BF16_NGL (BF16's rates, scaled by Q8_0's against step 1); all-Q8_0 KLD again (a check of phase 1's base);
    each unit alone at BF16."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "pt_u_BF16.types.txt").write_text(
        "\n".join(type_lines(dict.fromkeys(LAYERS, "BF16"))) + "\n"
    )
    j = [f"pquant pt_u_BF16 bf16 q8_0 pt_u_BF16.types.txt {CALIB}"]
    for r in range(rounds):
        for f in ("pt_u_BF16", "pt_u_Q8_0"):
            j += [
                f"benchcpu {f} {f}_cpu_r{r} -ngl 0 -r 3",
                f"bench {f} {f}_ngl{BF16_NGL}_r{r} -ngl {BF16_NGL} -r 3",
            ]
    j += ["kld pt_u_Q8_0 C1p r3"]
    q8 = dict.fromkeys(UNITS, "Q8_0")
    for u in UNITS:
        name = f"s_{u.replace('.', '')}_BF16"
        types = q8 | {u: "BF16"}
        (out / f"{name}.types.txt").write_text("\n".join(type_lines(types)) + "\n")
        j += [
            f"pquant {name} {types['output'].lower()} q8_0 {name}.types.txt {CALIB}",
            f"kld {name} C1p",
            f"rm {name}",
        ]
    (out / "jobs_pb1.txt").write_text("\n".join(j) + "\n")
    return j


def bf16_rates(
    d: Path, layout: dict | None = None, rates: dict | None = None, rounds: int = 3
) -> dict:
    """BF16 ms per Gw on each side, in step 1's frame. Per round: the CPU rate from the -ngl 0 time over all unit
    weights; the GPU rate from the -ngl BF16_NGL time less the CPU part of its CPU layers, over the GPU weights; BF16's
    rate = step 1's Q8_0 rate x (BF16's rate / Q8_0's, both measured here). Median over rounds."""
    c = Costs(layout or json.loads(LAYOUT.read_text()), rates or p2.load_rates())
    w_all = sum(n for n, _ in (p for u in UNITS for p in c.parts(u, "Q8_0"))) / 1e9
    gpu = set(ngl_gpu_units(BF16_NGL))
    w_gpu = sum(n for u in gpu for n, _ in c.parts(u, "Q8_0")) / 1e9
    w_cpu = w_all - w_gpu
    out = {"cpu": [], "gpu": []}
    for r in range(rounds):
        now = {}
        for f in ("pt_u_BF16", "pt_u_Q8_0"):
            t0 = bench_ms(d / f"bench_{f}_cpu_r{r}.jsonl")
            tn = bench_ms(d / f"bench_{f}_ngl{BF16_NGL}_r{r}.jsonl")
            cpu = t0 / w_all
            now[f] = {"cpu": cpu, "gpu": (tn - cpu * w_cpu) / w_gpu}
        for s in ("cpu", "gpu"):
            out[s].append(
                c.rates[("Q8_0", s)] * now["pt_u_BF16"][s] / now["pt_u_Q8_0"][s]
            )
    res = {s: float(statistics.median(v)) for s, v in out.items()}
    res["rounds"] = out
    (d / "rates_bf16.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def splice(work: Path, name: str, unit: str) -> dict:
    """Overwrite, in aq_<name>.gguf, the Q6_K/Q5_K/Q4_K linears of ``unit`` (blk.N, or all layers) with the tensors of
    the tuned uniform file of their type (aq_pt_u_<type>-tuned.gguf). Before writing, compare each with the untuned
    uniform file (aq_pt_u_<type>.gguf): llama-quantize codes a tensor from its own data, type and imatrix alone, so
    they should be equal byte for byte."""
    import gguf

    units = LAYERS if unit == "all" else [unit]
    pat = re.compile(
        r"^("
        + "|".join(re.escape(u) for u in units)
        + r")\.("
        + "|".join(LINEARS)
        + r")\.weight$"
    )
    r = gguf.GGUFReader(str(work / f"aq_{name}.gguf"), "r+")
    src: dict[str, dict] = {}
    rec = {
        "name": name,
        "unit": unit,
        "written": 0,
        "equal_before": 0,
        "differ_before": [],
    }
    for t in r.tensors:
        ty = t.tensor_type.name
        if not pat.match(t.name) or ty not in TUNED:
            continue
        for k in (ty, f"{ty}-tuned"):
            if k not in src:
                src[k] = {
                    x.name: x
                    for x in gguf.GGUFReader(str(work / f"aq_pt_u_{k}.gguf")).tensors
                }
        plain, tuned = src[ty][t.name], src[f"{ty}-tuned"][t.name]
        if (
            plain.tensor_type.name != ty
            or tuned.tensor_type.name != ty
            or tuned.data.size != t.data.size
        ):
            raise ValueError(f"{t.name}: source type or size differs")
        if np.array_equal(np.asarray(plain.data), np.asarray(t.data)):
            rec["equal_before"] += 1
        else:
            rec["differ_before"].append(t.name)
        t.data[...] = tuned.data
        rec["written"] += 1
    r.data.flush()
    return rec


def bench_tag(f: str, g: str, n: int, r: int) -> str:
    return f"{f}_{g}_n{n}_r{r}"


def bench_ms(p: Path) -> float:
    rec = [json.loads(x) for x in p.read_text().splitlines() if x.strip()][-1]
    return 1e3 / statistics.median(rec["samples_ts"])


def analyze(plan_path: Path, ev: Path, aq: Path) -> dict:
    """Each arm against its ref (same set, mix and budget): KLD on the five texts (refs from session AQ's logs: the
    same files, texts and binaries) and time (median over rounds of the per-round ratio)."""
    p = json.loads(plan_path.read_text())
    kld = lambda d, f, t: p2.parse_kld(d / f"kld_{f}_{t}.log")
    rows = {}
    for name, a in p["arms"].items():
        if name.startswith("ref_") or not a.get("file"):
            continue  # a ref, or (session PB) an arm without BF16, evaluated in phase 2
        ref = p["arms"]["ref_" + name.split("_", 1)[1]]
        g = f"{a['budget'] / 1e9:.1f}GB"
        refb = MIXES[a["mix"]].removeprefix("aq_")
        r = {
            "file": a["file"],
            "ngl": a["ngl"],
            "ref_ngl": ref["ngl"],
            "kld_pred": a["kld_pred"],
            "ref_kld_pred": ref["kld_pred"],
            "time_pred_over_ref": a["time_ms"] / ref["time_ms"],
            "kld": {},
            "kld_over_ref": {},
        }
        for t in EVAL:
            if (ev / f"kld_{a['file']}_{t}.log").exists():
                r["kld"][t] = kld(ev, a["file"], t)
                r["kld_over_ref"][t] = r["kld"][t] / kld(aq, ref["file"], t)
        held = [
            r["kld_over_ref"][t] for t in ("E1", "E2", "E3") if t in r["kld_over_ref"]
        ]
        if held:
            r["kld_over_ref_E_mean"] = float(np.mean(held))
        if "C1p" in r["kld"]:
            r["kld_pred_err"] = a["kld_pred"] / r["kld"]["C1p"] - 1
        ratios = []
        for k in range(ROUNDS):
            x = ev / f"bench_{bench_tag(a['file'], g, a['ngl'], k)}.jsonl"
            y = ev / f"bench_{bench_tag(refb, g, ref['ngl'], k)}.jsonl"
            if x.exists() and y.exists():
                ratios.append(bench_ms(x) / bench_ms(y))
        if ratios:
            r["time_over_ref"] = statistics.median(ratios)
            r["rounds"] = len(ratios)
        rows[name] = r
    refs = {}
    for name, a in p["arms"].items():
        if name.startswith("ref_") and (aq / f"kld_{a['file']}_C1p.log").exists():
            refs[name] = {
                "kld_pred": a["kld_pred"],
                "kld_C1p": kld(aq, a["file"], "C1p"),
            }
            refs[name]["kld_pred_err"] = a["kld_pred"] / refs[name]["kld_C1p"] - 1
    out = {"rows": rows, "refs": refs}
    (ev / "analysis_pt.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main() -> None:
    cmd, *args = sys.argv[1:]
    if cmd == "jobs":
        print(len(jobs(Path(args[0]))), "jobs")
    elif cmd == "splice":
        rec = splice(Path(args[0]), args[1], args[2])
        print(json.dumps(rec))
    elif cmd == "jobs-bf16":
        print(len(jobs_bf16(Path(args[0]))), "jobs")
    elif cmd == "bf16-rates":
        print(json.dumps(bf16_rates(Path(args[0]))))
    elif cmd in ("plan", "plan-bf16"):
        bf = None
        if cmd == "plan-bf16":  # plan-bf16 <costs dir> <out dir> <PB log dir>
            r = json.loads((Path(args[2]) / "rates_bf16.json").read_text())
            bf = (Path(args[2]), {"cpu": r["cpu"], "gpu": r["gpu"]})
        res = plan(Path(args[0]), Path(args[1]), bf16=bf)
        for name, a in res["arms"].items():
            cnt = " ".join(
                f"{t}:{sum(v == t for u, v in a['types'].items() if u != 'output')}"
                for t in (*LTYPES, "BF16")
            )
            print(
                f"{name:26s} ngl {a['ngl']:2d} time {a['time_ms']:6.2f} KLD pred {a['kld_pred']:.5f} "
                f"VRAM {a['vram'] / 1e9:.3f} out {a['types']['output']} {cnt} {a['file']}"
            )
    elif cmd == "analyze":
        out = analyze(Path(args[0]), Path(args[1]), Path(args[2]))
        for name, r in out["rows"].items():
            print(
                f"{name:26s} KLD/ref "
                + " ".join(f"{t} {v:.3f}" for t, v in r["kld_over_ref"].items())
                + f"  time/ref {r.get('time_over_ref', float('nan')):.3f} (pred {r['time_pred_over_ref']:.3f})"
            )
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
