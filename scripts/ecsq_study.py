"""H9 study (research/PLAN_ROUND1.md point 10): rate-distortion curves of ECSQ against
fixed-rate RTN g128 and llama.cpp k-quants, for every linear matrix of a model, one matrix at
a time (bf16 read from the safetensors file without torch; peak memory ~ a few hundred MB).

    python scripts/ecsq_study.py run --out results/devbox/ecsq/qwen3-0.6b-base [--hdir DIR]
    python scripts/ecsq_study.py summary --out results/devbox/ecsq/qwen3-0.6b-base

run: one JSON per matrix in <out>/matrices/ (existing files are skipped, so a stopped run
resumes). Per point: bits per weight under three index options (idx8-style index every 256
symbols = primary, every 64, none), the order-0 entropy bound, MSE, and with --hdir the
activation-weighted error d H d^T / n_weights (H from <hdir>/<matrix>.npy).
ECSQ grid: c = 2^e, e in E_GRID (step = c * rms of the scale unit), dead zone f in DZ_GRID,
modes g128 / row / tensor; with H also mode g128 with column factors (H_jj / mean H_jj)^-1/2.
summary: savings at equal distortion (see summary.md for the interpolation rule).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mpq import ecsq
from mpq import entropy_code as ec


def load_hessian(hdir, matrix: str) -> np.ndarray:
    """Input-side H of `matrix` from H/map.json (as mpq.proxies.load_hessian, without importing torch)."""
    mp = json.loads((Path(hdir) / "map.json").read_text())
    return np.load(Path(hdir) / mp[matrix])


MODEL = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
E_GRID = [x / 2 for x in range(3, -13, -1)]  # 1.5 .. -6.0 in steps of 0.5
DZ_GRID = [0.5]  # f = 0.35 was tried on layer 0 (trial_layer0_dz/) and lost at >= 3 bpw
MODES = ["g128", "row", "tensor"]
RTN_BITS = [2, 3, 4, 5, 6, 8]
KQ = ["Q3_K", "Q4_K", "Q5_K", "Q6_K"]
TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ------------------------------------------------------------------ input


def model_file():
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL, "model.safetensors", revision=REVISION)


def st_header(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(n)), 8 + n


def load_bf16(path, name):
    hdr, base = st_header(path)
    t = hdr[name]
    assert t["dtype"] == "BF16", t["dtype"]
    a, b = t["data_offsets"]
    raw = np.memmap(
        path, dtype=np.uint16, mode="r", offset=base + a, shape=((b - a) // 2,)
    )
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(t["shape"])


def linear_names(path):
    hdr, _ = st_header(path)
    names = [
        k[: -len(".weight")]
        for k in hdr
        if k.endswith(".weight")
        and len(hdr[k]["shape"]) == 2
        and any(k.endswith(t + ".weight") for t in TYPES)
    ]
    return sorted(
        names, key=lambda s: (int(s.split(".")[2]), TYPES.index(s.split(".")[-1]))
    )


def mtype(name):
    return name.split(".")[-1]


# ------------------------------------------------------------------ measurement


def rates(q, side, n):
    r256 = ec.rate_bits(q, block=256, blocks=(64,))
    return {
        "bpw": (r256["total"] + side) / n,
        "bpw_idx64": (r256["table"] + r256["stream"] + r256["index_64"] + side) / n,
        "bpw_noidx": (r256["table"] + r256["stream"] + side) / n,
        "bpw_entropy": (r256["entropy"] + side) / n,
        "side_bpw": side / n,
        "index_bpw": r256["index"] / n,
        "index64_bpw": r256["index_64"] / n,
    }


def dist(W, R, H):
    out = {"mse": ecsq.mse(W, R)}
    if H is not None:
        out["wd"] = ecsq.weighted_error(W, R, H)
    return out


def measure_matrix(W, H, verify):
    n = W.size
    res = {"ecsq": [], "rtn": [], "kquant": []}
    colw = None
    if H is not None:
        h = np.clip(np.diag(H).astype(np.float64), 1e-12, None)
        colw = (h / h.mean()) ** -0.5
    variants = [(m, None) for m in MODES] + (
        [("g128+colw", colw)] if colw is not None else []
    )
    for mode, cw in variants:
        base_mode = mode.split("+")[0]
        for dz in DZ_GRID:
            for e in E_GRID:
                q, R, side = ecsq.ecsq_quantize(W, 2.0**e, base_mode, dz, cw)
                row = {
                    "mode": mode,
                    "deadzone": dz,
                    "log2c": e,
                    **rates(q, side, n),
                    **dist(W, R, H),
                }
                res["ecsq"].append(row)
    for b in RTN_BITS:
        R, fl = ecsq.rtn_quantize(W, b)
        res["rtn"].append(
            {"bits": b, "bpw": ecsq.rtn_size_bits(fl) / n, **dist(W, R, H)}
        )
    for k in KQ:
        R = ecsq.kquant(W, k)
        res["kquant"].append({"kind": k, "bpw": ecsq.kquant_bpw(k), **dist(W, R, H)})
    if verify:  # real encode + decode at the g128, f = 0.5 point nearest 4 bpw
        pts = [r for r in res["ecsq"] if r["mode"] == "g128" and r["deadzone"] == 0.5]
        p = min(pts, key=lambda r: abs(r["bpw"] - 4))
        q, _, side = ecsq.ecsq_quantize(W, 2.0 ** p["log2c"], "g128", 0.5)
        enc = ec.encode(q, block=256)
        ok = bool(np.array_equal(ec.decode(enc), q.reshape(-1)))
        real = (enc.size_bits()["total"] + side) / n
        res["verify"] = {
            "log2c": p["log2c"],
            "roundtrip_equal": ok,
            "bpw_encoded": real,
            "bpw_counted": p["bpw"],
            "index_form": enc.index["form"],
        }
    return res


def env_info(args, extra=None):
    import importlib.metadata as md

    def git():
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "date": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "git_commit": git(),
        "git_dirty_note": "agent run on an uncommitted working tree (files of track B not yet committed)",
        "command": " ".join(["python"] + [os.path.relpath(sys.argv[0])] + sys.argv[1:]),
        "machine": "devbox",
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "huggingface_hub": md.version("huggingface_hub"),
        "model": MODEL,
        "revision": REVISION,
        "grid": {
            "log2c": E_GRID,
            "deadzone": DZ_GRID,
            "modes": MODES,
            "rtn_bits": RTN_BITS,
            "kquant": KQ,
        },
        "kquant_source": "numpy port of ggml-quants.c quantize_row_q*_K_ref at llama.cpp 098ce526b546b5a190327c1da82929cee051b9ac "
        "(no imatrix), checked in results/devbox/ecsq/kquant_crosscheck/; gguf-compression kquants.py has pack/unpack only, gguf-py 'quantize' raises "
        "NotImplementedError for Q3_K..Q6_K",
        **(extra or {}),
    }


def cmd_run(args):
    out = Path(args.out)
    (out / "matrices").mkdir(parents=True, exist_ok=True)
    path = model_file()
    names = linear_names(path)
    if args.limit:
        names = names[: args.limit]
    hnote = None
    if args.hdir:
        missing = [nm for nm in names if not (Path(args.hdir) / f"{nm}.npy").exists()]
        hnote = {"hdir": os.path.relpath(args.hdir), "missing": missing}
    info = env_info(
        args,
        {
            "n_matrices": len(names),
            "weighted": bool(args.hdir),
            "h": hnote,
            "safetensors_sha256": args.sha256,
        },
    )
    tag = "env_info_weighted.json" if args.hdir else "env_info.json"
    if not (out / tag).exists() or args.limit is None:
        (out / tag).write_text(json.dumps(info, indent=1))
    t0 = time.time()
    for i, nm in enumerate(names):
        f = out / "matrices" / (nm + (".w" if args.hdir else "") + ".json")
        if f.exists():
            continue
        t = time.time()
        W = np.ascontiguousarray(load_bf16(path, nm + ".weight"))
        H = None
        if args.hdir:
            try:  # follows H/map.json: k/v share q's input, up shares gate's
                H = load_hessian(args.hdir, nm).astype(np.float32)
            except (FileNotFoundError, KeyError):
                print(f"SKIP {nm}: no H file", flush=True)
                continue
        res = measure_matrix(W, H, verify=(i % args.verify_every == 0))
        res.update(
            {
                "matrix": nm,
                "type": mtype(nm),
                "shape": list(W.shape),
                "n": int(W.size),
                "seconds": round(time.time() - t, 2),
            }
        )
        f.write_text(json.dumps(res))
        v = res.get("verify")
        print(
            f"{i + 1}/{len(names)} {nm} {W.shape} {res['seconds']} s"
            + (
                f" verify={v['roundtrip_equal']} {v['bpw_encoded']:.6f}/{v['bpw_counted']:.6f}"
                if v
                else ""
            ),
            flush=True,
        )
        del W, H
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        f"done {len(names)} matrices in {time.time() - t0:.0f} s, peak RSS {ru / 1024:.0f} MiB",
        flush=True,
    )


# ------------------------------------------------------------------ summary


def front(points, rkey, dkey):
    """Lower envelope: points sorted by rate, keeping each that lowers the distortion."""
    pts = sorted(
        ((p[rkey], p[dkey]) for p in points if p[dkey] > 0), key=lambda t: (t[0], t[1])
    )
    out = []
    for r, d in pts:
        if not out or d < out[-1][1]:
            out.append((r, d))
    return out


def rate_at(fr, D):
    """Rate on a front at distortion D: linear interpolation of rate against log2 D between
    the two neighbouring front points; NaN outside the front (no extrapolation)."""
    if not fr:
        return math.nan
    r = np.array([p[0] for p in fr])
    ld = np.log2([p[1] for p in fr])
    x = math.log2(D)
    if x > ld[0] or x < ld[-1]:
        return math.nan
    return float(np.interp(-x, -ld, r))


def dist_at(fr, R):
    r = np.array([p[0] for p in fr])
    ld = np.log2([p[1] for p in fr])
    if R < r[0] or R > r[-1]:
        return math.nan
    return float(2 ** np.interp(R, r, ld))


FAMILIES = {
    "g128": ["g128"],
    "row": ["row"],
    "tensor": ["tensor"],
    "best": ["g128", "row", "tensor"],
    "g128+colw": ["g128+colw"],
    "best_w": ["g128", "row", "tensor", "g128+colw"],
}
ACCOUNTS = ["bpw", "bpw_idx64", "bpw_noidx", "bpw_entropy"]


def family_rate(m, modes, acc, dkey, D):
    """Rate of ECSQ at distortion D: each (mode, dead zone) curve is interpolated on its own
    c grid (rate_at); the family takes the lowest, i.e. the encoder picks the mode and dead
    zone per matrix. NaN if D is outside every curve."""
    best = math.nan
    for mode in modes:
        for dz in DZ_GRID:
            pts = [p for p in m["ecsq"] if p["mode"] == mode and p["deadzone"] == dz]
            if not pts or dkey not in pts[0]:
                continue
            r = rate_at(front(pts, acc, dkey), D)
            if not math.isnan(r) and (math.isnan(best) or r < best):
                best = r
    return best


def savings(m, dkey):
    """Per (family, rate accounting): fixed-rate bpw minus ECSQ bpw at the fixed-rate
    method's distortion. rtnB: at RTN's own operating point (B bits); atR: at exactly R bpw,
    the RTN distortion there interpolated (log2 D linear in bpw) between its neighbouring
    bit widths; Q*_K: at the k-quant's operating point."""
    rows = {}
    rtn = sorted(m["rtn"], key=lambda r: r["bpw"])
    rtn_fr = [(r["bpw"], r[dkey]) for r in rtn]
    present = {p["mode"] for p in m["ecsq"]}
    for fam, modes in FAMILIES.items():
        if not set(modes) <= present or dkey not in m["ecsq"][0]:
            continue
        for acc in ACCOUNTS:
            s = {}
            for r in rtn:
                if r["bits"] in (3, 4, 5):
                    s[f"rtn{r['bits']}"] = r["bpw"] - family_rate(
                        m, modes, acc, dkey, r[dkey]
                    )
            for R in (3.0, 4.0, 5.0):
                D = dist_at(rtn_fr, R)
                s[f"at{R:g}"] = (
                    R - family_rate(m, modes, acc, dkey, D)
                    if not math.isnan(D)
                    else math.nan
                )
            for k in m["kquant"]:
                s[k["kind"]] = k["bpw"] - family_rate(m, modes, acc, dkey, k[dkey])
            rows[(fam, acc)] = s
    return rows


def stats(v):
    v = np.array([x for x in v if not math.isnan(x)])
    if len(v) == 0:
        return None
    return {
        "n": len(v),
        "median": float(np.median(v)),
        "q25": float(np.percentile(v, 25)),
        "q75": float(np.percentile(v, 75)),
        "min": float(v.min()),
        "max": float(v.max()),
        "share_ge_0.2": float((v >= 0.2).mean()),
        "share_ge_0.1": float((v >= 0.1).mean()),
        "share_gt_0": float((v > 0).mean()),
    }


def cmd_summary(args):
    out = Path(args.out)
    weighted = args.weighted
    dkey = "wd" if weighted else "mse"
    files = sorted((out / "matrices").glob("*.w.json" if weighted else "*.json"))
    files = [f for f in files if weighted or not f.name.endswith(".w.json")]
    ms = [json.loads(f.read_text()) for f in files]
    per = {}
    for m in ms:
        per[m["matrix"]] = {
            f"{fam}|{acc}": s for (fam, acc), s in savings(m, dkey).items()
        }
    keys = sorted({k for v in per.values() for k in v})
    cols = ["rtn3", "rtn4", "rtn5", "at3", "at4", "at5", "Q3_K", "Q4_K", "Q5_K", "Q6_K"]
    agg = {}
    for k in keys:
        agg[k] = {c: stats([per[m][k][c] for m in per if k in per[m]]) for c in cols}
    bytype = {}
    for t in TYPES:
        sel = [m for m in ms if m["type"] == t]
        bytype[t] = {
            c: stats([per[m["matrix"]]["g128|bpw"][c] for m in sel]) for c in cols
        }
        bytype[t]["n"] = len(sel)
    ver = [m["verify"] for m in ms if "verify" in m]
    summ = {
        "distortion": dkey,
        "n_matrices": len(ms),
        "aggregate": agg,
        "by_type_g128_bpw": bytype,
        "per_matrix": per,
        "verify": {
            "n": len(ver),
            "all_equal": all(v["roundtrip_equal"] for v in ver),
            "max_abs_diff_encoded_vs_counted_bpw": max(
                (abs(v["bpw_encoded"] - v["bpw_counted"]) for v in ver), default=None
            ),
        },
    }
    # H9 tests: per matrix, the smallest saving over the three rates
    h9 = {}
    for fam in ("g128", "best"):
        for acc in ACCOUNTS:
            k = f"{fam}|{acc}"
            for grp in (("rtn3", "rtn4", "rtn5"), ("at3", "at4", "at5")):
                mins = [min(per[m][k][c] for c in grp) for m in per if k in per[m]]
                h9[f"{k}|min({','.join(grp)})"] = stats(mins)
    summ["h9_min_over_rates"] = h9
    # interpolation check: drop every other c (log2 c step 1 instead of 0.5), recompute
    half = []
    for m in ms:
        mh = dict(m, ecsq=[p for p in m["ecsq"] if float(p["log2c"]).is_integer()])
        a, b = savings(m, dkey)[("g128", "bpw")], savings(mh, dkey)[("g128", "bpw")]
        half += [
            abs(a[c] - b[c]) for c in cols if not (math.isnan(a[c]) or math.isnan(b[c]))
        ]
    summ["interpolation_check_g128_bpw"] = {
        "what": "abs change of the saving when every other c is dropped (step 1 in log2 c)",
        "median": float(np.median(half)) if half else None,
        "p95": float(np.percentile(half, 95)) if half else None,
        "max": float(max(half)) if half else None,
    }
    name = "summary_weighted.json" if weighted else "summary.json"
    (out / name).write_text(json.dumps(summ, indent=1))
    write_tables(summ, out / name.replace(".json", "_tables.md"), cols)
    print(f"wrote {out / name}: {len(ms)} matrices")


def write_tables(summ, path, cols):
    """Markdown tables generated from the summary JSON (no hand transcription)."""

    def cell(s, f):
        return "n/a" if s is None else f"{s[f]:.3f}"

    lines = [
        f"Generated by `scripts/ecsq_study.py summary` from `{Path(path).stem.replace('_tables', '')}.json`."
    ]
    lines += [f"Distortion: {summ['distortion']}; matrices: {summ['n_matrices']}.", ""]
    lines += [
        "Saving = fixed-rate bpw - ECSQ bpw at equal distortion (median [q25, q75]; share >= 0.2 bpw).",
        "",
    ]
    lines += [
        "| family / accounting | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for k, row in summ["aggregate"].items():
        lines.append(
            f"| {k} | "
            + " | ".join(
                "n/a"
                if row[c] is None
                else f"{row[c]['median']:.3f} [{row[c]['q25']:.3f}, {row[c]['q75']:.3f}]; {row[c]['share_ge_0.2']:.2f}"
                for c in cols
            )
            + " |"
        )
    lines += ["", "Per matrix type, ECSQ g128, primary accounting (median; min):", ""]
    lines += [
        "| type | n | " + " | ".join(cols) + " |",
        "|---|---|" + "---|" * len(cols),
    ]
    for t, row in summ["by_type_g128_bpw"].items():
        lines.append(
            f"| {t} | {row['n']} | "
            + " | ".join(
                "n/a"
                if row[c] is None
                else f"{row[c]['median']:.3f}; {row[c]['min']:.3f}"
                for c in cols
            )
            + " |"
        )
    lines += ["", "Smallest saving over the three rates, per matrix:", ""]
    lines += [
        "| key | median | min | max | share >= 0.2 | share >= 0.1 |",
        "|---|---|---|---|---|---|",
    ]
    for k, s in summ["h9_min_over_rates"].items():
        lines.append(
            f"| {k} | {cell(s, 'median')} | {cell(s, 'min')} | {cell(s, 'max')} | "
            f"{cell(s, 'share_ge_0.2')} | {cell(s, 'share_ge_0.1')} |"
        )
    ic = summ["interpolation_check_g128_bpw"]
    lines += [
        "",
        f"Interpolation check ({ic['what']}): median {ic['median']}, p95 {ic['p95']}, max {ic['max']} bpw.",
    ]
    v = summ["verify"]
    lines += [
        (
            f"Coder check: {v['n']} matrices really encoded and decoded block by block; "
            f"all equal: {v['all_equal']}; "
            f"max |encoded - counted| bpw: {v['max_abs_diff_encoded_vs_counted_bpw']}."
        )
    ]
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--hdir", default=None)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument(
        "--verify-every",
        type=int,
        default=1,
        help="real encode/decode on every k-th matrix",
    )
    r.add_argument(
        "--sha256",
        default=None,
        help="sha256 of model.safetensors, recorded in env_info",
    )
    s = sub.add_parser("summary")
    s.add_argument("--out", required=True)
    s.add_argument("--weighted", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
