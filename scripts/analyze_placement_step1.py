"""Placement step 1 (PREDICTIONS PL1-PL4): read rates by type on CPU and GPU, and a fit of the -ngl sweep.

Bytes read per generated token = the 28 layers + the output matrix (the token embedding is only looked up).
Qwen3-1.7B: 28 layers of 50,331,648 weights, embedding and output 311,164,928 each, 123,904 norm weights in F32
(sum 2,031,739,904 = llama-bench's model_n_params). Bytes per weight of a type = (model_size - norm bytes) / matrix weights.
With -ngl n >= 1, llama.cpp puts the output and layers 29 - n .. 27 on the GPU (i_gpu_start = n_layer + 1 - n).

    python3 scripts/analyze_placement_step1.py results/desktop/placement/placement1 [more run dirs]
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

N_LAYER = 28
LAYER_W = 50_331_648
EMB_W = 311_164_928
NORM_W = 123_904
MATRIX_W = N_LAYER * LAYER_W + 2 * EMB_W
TYPES = ["Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q4_0", "IQ4_XS", "Q3_K", "Q2_K"]
NGL = [0, 7, 14, 21, 28, 99]


def bench(d: Path, tag: str) -> dict:
    """Run 1c (jsonl): the median of the repetitions' tokens/s; runs 1, 2, 1b (csv): llama-bench's mean."""
    j = d / f"bench_{tag}.jsonl"
    if j.exists():
        r = [json.loads(line) for line in j.read_text().splitlines() if line.strip()][
            -1
        ]
        ts = sorted(r["samples_ts"])
        return {
            "ts": float(np.median(ts)),
            "sd": float(r["stddev_ts"]),
            "min": ts[0],
            "max": ts[-1],
            "n": len(ts),
            "size": int(r["model_size"]),
            "params": int(r["model_n_params"]),
        }
    with open(d / f"bench_{tag}.csv") as f:
        r = list(csv.DictReader(f))[-1]
    return {
        "ts": float(r["avg_ts"]),
        "sd": float(r["stddev_ts"]),
        "size": int(r["model_size"]),
        "params": int(r["model_n_params"]),
    }


def bytes_per_weight(size: int) -> float:
    return (size - 4 * NORM_W) / MATRIX_W


def split(n: int, bpw: float) -> tuple[float, float]:
    """(CPU, GPU) bytes read per token with -ngl n."""
    layer, out = LAYER_W * bpw, EMB_W * bpw
    if n <= 0:
        return N_LAYER * layer + out, 0.0
    gpu_layers = min(N_LAYER, n - 1)
    return (N_LAYER - gpu_layers) * layer, gpu_layers * layer + out


def analyze(d: Path) -> dict:
    """CPU rate: run 1c's --repack 0 (the layout of CPU layers in a split, PREDICTIONS note after run 1), else the CPU-only run."""
    c1 = (d / "bench_cpu_rp0_Q8_0.jsonl").exists()
    res = {"dir": str(d), "median": c1, "rates": {}, "fits": {}}
    for t in TYPES:
        c, g = bench(d, f"cpu_rp0_{t}" if c1 else f"cpu_{t}"), bench(d, f"gpu_{t}")
        assert c["params"] == MATRIX_W + NORM_W, c["params"]
        bpw = bytes_per_weight(c["size"])
        read = (N_LAYER * LAYER_W + EMB_W) * bpw
        res["rates"][t] = {
            "bytes_per_weight": bpw,
            "read_GB": read / 1e9,
            "cpu_ts": c["ts"],
            "cpu_sd": c["sd"],
            "cpu_GBps": read * c["ts"] / 1e9,
            "gpu_ts": g["ts"],
            "gpu_sd": g["sd"],
            "gpu_GBps": read * g["ts"] / 1e9,
            # time per token per 1e9 weights read, the cost an allocation pays per tensor on each side
            "cpu_ms_per_Gw": 1e3 * bpw / (read * c["ts"] / 1e9),
            "gpu_ms_per_Gw": 1e3 * bpw / (read * g["ts"] / 1e9),
        }
        if c1:
            r1 = bench(d, f"cpu_rp1_{t}")
            res["rates"][t].update(
                {
                    "cpu_rp1_ts": r1["ts"],
                    "cpu_rp1_GBps": read * r1["ts"] / 1e9,
                    "repack_speedup": r1["ts"] / c["ts"],
                    "cpu_range": [c["min"], c["max"]],
                    "cpu_rp1_range": [r1["min"], r1["max"]],
                    "gpu_range": [g["min"], g["max"]],
                }
            )
    for t in ["Q8_0", "Q4_K", "Q4_0"] if c1 else ["Q8_0", "Q4_K"]:
        bpw = res["rates"][t]["bytes_per_weight"]
        pts = []
        for n in NGL:
            b = bench(d, f"ngl{n}_{t}")
            cpu, gpu = split(n, bpw)
            pts.append(
                {
                    "ngl": n,
                    "ms": 1e3 / b["ts"],
                    "sd_ts": b["sd"],
                    "cpu_GB": cpu / 1e9,
                    "gpu_GB": gpu / 1e9,
                }
            )
        # CPU + GPU bytes are the same at every point, so only t = a + b * CPU bytes is identified (PL3); a 3-parameter fit
        # (fixed + CPU + GPU) has a rank-2 design (found by tests/test_analyze_placement_step1.py, 2026-11-09)
        A = np.array([[1.0, p["cpu_GB"]] for p in pts])
        y = np.array([p["ms"] for p in pts])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        for p, f in zip(pts, A @ coef):
            p["fit_ms"] = float(f)
            p["rel_err"] = float(f / p["ms"] - 1)
        # the additive model from the separate CPU-only and all-GPU rates, no fit
        rc, rg = res["rates"][t]["cpu_GBps"], res["rates"][t]["gpu_GBps"]
        for p in pts:
            p["additive_ms"] = p["cpu_GB"] / rc * 1e3 + p["gpu_GB"] / rg * 1e3
        res["fits"][t] = {
            "a_ms": float(coef[0]),
            "ms_per_cpu_GB": float(coef[1]),
            "max_abs_rel_err": max(abs(p["rel_err"]) for p in pts),
            "points": pts,
        }
    return res


def main() -> None:
    for arg in sys.argv[1:]:
        d = Path(arg)
        res = analyze(d)
        (d / "analysis.json").write_text(json.dumps(res, indent=1))
        print(
            f"== {d} ({'medians of repetitions; CPU = --repack 0' if res['median'] else 'llama-bench means; CPU = default (repack)'})"
        )
        print(
            "type     B/w     read GB  CPU t/s (sd)    CPU GB/s  GPU t/s (sd)    GPU GB/s"
        )
        for t, r in res["rates"].items():
            print(
                f"{t:7s} {r['bytes_per_weight']:.4f}  {r['read_GB']:.4f}   {r['cpu_ts']:6.2f} ({r['cpu_sd']:5.2f})  {r['cpu_GBps']:6.2f}    "
                f"{r['gpu_ts']:6.2f} ({r['gpu_sd']:5.2f})  {r['gpu_GBps']:6.2f}"
                + (
                    f"   repack 1: {r['cpu_rp1_ts']:6.2f} t/s, {r['cpu_rp1_GBps']:6.2f} GB/s, x{r['repack_speedup']:.3f}"
                    if "cpu_rp1_ts" in r
                    else ""
                )
            )
        print(
            "ms per token per 1e9 weights: "
            + ", ".join(
                f"{t} CPU {r['cpu_ms_per_Gw']:.1f} GPU {r['gpu_ms_per_Gw']:.1f}"
                for t, r in res["rates"].items()
            )
        )
        for t, f in res["fits"].items():
            print(
                f"fit {t}: t = {f['a_ms']:.2f} ms + {f['ms_per_cpu_GB']:.2f} ms per GB on the CPU; largest error {100 * f['max_abs_rel_err']:.1f}%"
            )
            for p in f["points"]:
                print(
                    f"  ngl {p['ngl']:3d}: CPU {p['cpu_GB']:.3f} GB, GPU {p['gpu_GB']:.3f} GB, {p['ms']:6.2f} ms (sd {p['sd_ts']:.2f} t/s), "
                    f"fit {p['fit_ms']:6.2f} ({100 * p['rel_err']:+.1f}%), additive {p['additive_ms']:6.2f}"
                )


if __name__ == "__main__":
    main()
