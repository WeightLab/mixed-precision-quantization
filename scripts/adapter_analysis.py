"""Analysis of the adapter study (research/ADAPTER_PROTOCOL.md): every number of the RESULTS.md section and of the
prediction check (PREDICTIONS.md, A1–A8) is computed here from the result files and written to
<out>/analysis.json and <out>/analysis.md.

Usage (repo root):
  .venv/bin/python scripts/adapter_analysis.py --out results/devbox/adapter [--score-plain]

--score-plain re-scores the plain (H = I) rank-16 adapters on the weighted error (needs the model file and the
C1 Hessians; a few minutes on the dev box); without it that part of A1 is reported as not checked.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter_study import GROUP, load_bf16, load_hessian, model_file

from mpq import quant

SESSION_A = Path("results/rtx3090/session_a/evals.jsonl")
SESSION_B = Path("results/rtx3090/session_b/evals.jsonl")
UNIFORM_NODES = {  # key in the GPU-session evals -> bits (the uniform curve on the probe sets)
    "s1/uniform3@probe": 3,
    "s1/uniform4@probe": 4,
    "b1/uniform5@probe": 5,
    "b1/uniform6@probe": 6,
}
GPTQ_NODES = {"b2/gptq/uniform4@probe": 4, "b2/gptq/uniform3@probe": 3}
DOMAINS = ("C1p", "C2")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def kl_of(rec: dict) -> dict[str, float]:
    return {d: rec["domains"][d]["mean_kl"] for d in DOMAINS}


def flips_of(rec: dict) -> dict[str, float]:
    return {d: rec["domains"][d]["flip_rate"] for d in DOMAINS}


def interp_log(nodes: list[tuple[float, float]], x: float) -> float:
    """Log-linear interpolation of (bpw, kl) nodes at bpw x; extrapolates with the nearest segment."""
    nodes = sorted(nodes)
    if x <= nodes[0][0]:
        (x0, y0), (x1, y1) = nodes[0], nodes[1]
    elif x >= nodes[-1][0]:
        (x0, y0), (x1, y1) = nodes[-2], nodes[-1]
    else:
        for (x0, y0), (x1, y1) in itertools.pairwise(nodes):
            if x0 <= x <= x1:
                break
    t = (x - x0) / (x1 - x0)
    return math.exp(math.log(y0) + t * (math.log(y1) - math.log(y0)))


def uniform_bpw(bits: int, shapes: dict[str, list]) -> float:
    from adapter_study import arm_bpw

    return arm_bpw({k: tuple(v) for k, v in shapes.items()}, bits, 0)["bpw_nonemb"]


def fit_times(run_log: Path) -> dict[str, dict]:
    """Seconds per matrix of each fit config from the run log lines 'fit <cfg> <name>: ... (<s> s)'."""
    pat = re.compile(r"fit (b\d/\w+) model\.[\w.]+: captured .* \(([\d.]+) s\)")
    per: dict[str, list[float]] = {}
    for ln in run_log.read_text().splitlines():
        m = pat.search(ln)
        if m:
            per.setdefault(m.group(1), []).append(float(m.group(2)))
    return {
        k: {
            "n": len(v),
            "median_s": statistics.median(v),
            "max_s": max(v),
            "total_s": sum(v),
        }
        for k, v in per.items()
    }


def peak_rss(run_log: Path) -> dict[str, float]:
    out = {}
    for ln in run_log.read_text().splitlines():
        m = re.search(r"\] (.*?)(?:, | )peak RSS (\d+) MB", ln)
        if m:
            out[m.group(1)[:60]] = float(m.group(2))
    return out


def score_plain(
    evals_dir: Path, bits: int, w_fit: dict, plain_fit: dict, rank: int = 16
) -> dict:
    """Weighted error of the plain rank-`rank` adapter, on the same H' as the weighted fit, per matrix."""
    path = model_file()
    out = {}
    for name, wrec in w_fit.items():
        prec = plain_fit[name]
        W = load_bf16(path, name)
        Q = quant.rtn(W, bits, GROUP)
        E = (W - Q).astype(np.float64)
        z = np.load(evals_dir / f"fits/b{bits}_plain/{name}.npz")
        A16, B16 = (
            z["A16"][:, :rank].astype(np.float64),
            z["B16"][:rank].astype(np.float64),
        )
        H = load_hessian(name).astype(np.float64)
        Hp = H + wrec["damp"] * np.eye(H.shape[0])
        err_rtn = float(np.einsum("ij,jk,ik->", E, Hp, E))
        D = E - A16 @ B16
        err_plain = float(np.einsum("ij,jk,ik->", D, Hp, D))
        cap_plain = 1.0 - err_plain / err_rtn
        cap_w = wrec["captured_fraction"][str(rank)]
        out[name] = {
            "weighted_error_rtn_here": err_rtn,
            "weighted_error_rtn_fit": wrec["total_weighted_error_rtn"],
            "captured_plain_on_weighted": cap_plain,
            "captured_weighted": cap_w,
            "ratio": cap_plain / cap_w if cap_w > 0 else None,
            "plain_captured_on_plain": prec["captured_fraction"][str(rank)],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/devbox/adapter")
    ap.add_argument("--score-plain", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    evals = {r["key"]: r for r in read_jsonl(out / "evals.jsonl")}
    gpu = {
        r["key"]: r for p in (SESSION_A, SESSION_B) for r in read_jsonl(p) if "key" in r
    }
    shapes = {
        n: v["shape"]
        for n, v in json.loads((out / "fits/b4_w/fit.json").read_text()).items()
    }

    # Uniform curve on the probe sets (GPU sessions) and the GPTQ reference.
    nodes = {d: [] for d in DOMAINS}
    for key, bits in UNIFORM_NODES.items():
        for d in DOMAINS:
            nodes[d].append((uniform_bpw(bits, shapes), kl_of(gpu[key])[d]))
    gptq = {
        key: {"bits": bits, "bpw": uniform_bpw(bits, shapes), **kl_of(gpu[key])}
        for key, bits in GPTQ_NODES.items()
    }

    # Arms table, A2 and A3.
    arms = {}
    for key, rec in evals.items():
        bpw = rec["bpw"]["bpw_nonemb"]
        kl, fl = kl_of(rec), flips_of(rec)
        base = evals[f"u{rec['bits']}"]
        row = {
            "bits": rec["bits"],
            "variant": rec["variant"],
            "rank": rec["rank"],
            "bpw": bpw,
            "bpw_adapter": rec["bpw"]["bpw_adapter"],
            "kl": kl,
            "flip_rate": fl,
            "seconds": rec.get("seconds"),
            "ratio_to_uniform_same_bits": {d: kl[d] / kl_of(base)[d] for d in DOMAINS},
            "uniform_curve_at_bpw": {d: interp_log(nodes[d], bpw) for d in DOMAINS},
        }
        row["ratio_to_uniform_curve"] = {
            d: kl[d] / row["uniform_curve_at_bpw"][d] for d in DOMAINS
        }
        arms[key] = row

    # A1: captured fractions (median over matrices), 4 vs 3 bits.
    fits = {}
    for cfg in ("b4_w", "b3_w", "b4_plain", "b3_plain", "b4_alt16", "b3_alt16"):
        p = out / f"fits/{cfg}/fit.json"
        if p.exists():
            fits[cfg] = json.loads(p.read_text())
    captured = {}
    for cfg, fj in fits.items():
        ranks = sorted(
            {r for v in fj.values() for r in v["captured_fraction"]}, key=int
        )
        captured[cfg] = {
            r: {
                "median": statistics.median(
                    v["captured_fraction"][r] for v in fj.values()
                ),
                "min": min(v["captured_fraction"][r] for v in fj.values()),
                "max": max(v["captured_fraction"][r] for v in fj.values()),
            }
            for r in ranks
        }
    a1_3_over_4 = {
        r: captured["b3_w"][r]["median"] / captured["b4_w"][r]["median"]
        for r in captured["b4_w"]
        if r in captured["b3_w"]
    }
    plain_scored = None
    if a.score_plain:
        plain_scored = {}
        for bits in (4, 3):
            per = score_plain(out, bits, fits[f"b{bits}_w"], fits[f"b{bits}_plain"])
            plain_scored[f"b{bits}"] = {
                "per_matrix": per,
                "median_ratio": statistics.median(v["ratio"] for v in per.values()),
                "min_ratio": min(v["ratio"] for v in per.values()),
                "max_ratio": max(v["ratio"] for v in per.values()),
                "median_captured_plain_on_weighted": statistics.median(
                    v["captured_plain_on_weighted"] for v in per.values()
                ),
            }

    # A4, A5 (KL ratios), A5 weighted error (alt16 final vs the single fit at r16, before its fp16 rounding).
    a4 = {
        b: {
            d: arms[f"b{b}/plain/r16"]["kl"][d] / arms[f"b{b}/w/r16"]["kl"][d]
            for d in DOMAINS
        }
        for b in (4, 3)
    }
    a5 = {
        b: {
            d: arms[f"b{b}/alt16/r16"]["kl"][d] / arms[f"b{b}/w/r16"]["kl"][d]
            for d in DOMAINS
        }
        for b in (4, 3)
    }
    a5_err = {}
    for b in (4, 3):
        ratios = []
        for name, wrec in fits[f"b{b}_w"].items():
            single_r16 = (1.0 - wrec["captured_fraction"]["16"]) * wrec[
                "total_weighted_error_rtn"
            ]
            ratios.append(
                fits[f"b{b}_alt16"][name]["weighted_error_final"] / single_r16
            )
        a5_err[b] = {
            "median": statistics.median(ratios),
            "min": min(ratios),
            "max": max(ratios),
        }

    # A6: fp16 rounding of A, B at rank 64 (weighted fits): |final - unrounded| / RTN error; overflow check.
    a6 = {}
    for b in (4, 3):
        rel, amax = [], 0.0
        for v in fits[f"b{b}_w"].values():
            unrounded = (1.0 - v["captured_fraction"]["64"]) * v[
                "total_weighted_error_rtn"
            ]
            rel.append(
                abs(v["weighted_error_final"] - unrounded)
                / v["total_weighted_error_rtn"]
            )
            amax = max(amax, v["max_abs_A16"], v["max_abs_B16"])
        a6[b] = {
            "max_rel_change": max(rel),
            "median_rel_change": statistics.median(rel),
            "max_abs_fp16": amax,
        }

    # A7: u4/u3 here vs session A.
    a7 = {
        f"u{b}": {
            d: arms[f"u{b}"]["kl"][d] / kl_of(gpu[f"s1/uniform{b}@probe"])[d] - 1.0
            for d in DOMAINS
        }
        for b in (4, 3)
    }

    # A8: cost.
    a8 = {
        "fit": fit_times(out / "run.log"),
        "arm_seconds": {k: v["seconds"] for k, v in arms.items()},
        "peak_rss_mb": peak_rss(out / "run.log"),
    }

    res = {
        "uniform_nodes_probe": {d: nodes[d] for d in DOMAINS},
        "gptq_probe": gptq,
        "arms": arms,
        "A1_captured": captured,
        "A1_3bit_over_4bit": a1_3_over_4,
        "A1_plain_scored_on_weighted": plain_scored,
        "A4_plain_over_w_kl": a4,
        "A5_alt16_over_w_kl": a5,
        "A5_alt16_over_single_weighted_error_r16": a5_err,
        "A6_fp16_rounding": a6,
        "A7_rel_diff_vs_session_a": a7,
        "A8_cost": a8,
    }
    (out / "analysis.json").write_text(json.dumps(res, indent=1))

    # Markdown.
    L = [
        "# Adapter study: analysis (generated by scripts/adapter_analysis.py from evals.jsonl, fits/*/fit.json, run.log)",
        "",
    ]
    L += [
        "| arm | bpw | KL C1p | KL C2 | flips C1p | flips C2 | / uniform same bits C1p | C2 | uniform curve at bpw C1p | C2 | / curve C1p | C2 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    order = sorted(
        arms,
        key=lambda k: (-arms[k]["bits"], arms[k]["variant"] or "", arms[k]["rank"]),
    )
    for k in order:
        r = arms[k]
        L.append(
            f"| {k} | {r['bpw']:.3f} | {r['kl']['C1p']:.4f} | {r['kl']['C2']:.4f} | {r['flip_rate']['C1p']:.3f} | {r['flip_rate']['C2']:.3f} | "
            f"{r['ratio_to_uniform_same_bits']['C1p']:.2f} | {r['ratio_to_uniform_same_bits']['C2']:.2f} | "
            f"{r['uniform_curve_at_bpw']['C1p']:.4f} | {r['uniform_curve_at_bpw']['C2']:.4f} | "
            f"{r['ratio_to_uniform_curve']['C1p']:.2f} | {r['ratio_to_uniform_curve']['C2']:.2f} |"
        )
    L += [
        "",
        "Uniform curve nodes (probe sets, GPU sessions A/B): "
        + "; ".join(
            f"{d}: " + ", ".join(f"{x:.3f}→{y:.4f}" for x, y in nodes[d])
            for d in DOMAINS
        ),
    ]
    L += [
        "GPTQ reference (session B): "
        + "; ".join(
            f"{k} bpw {v['bpw']:.3f} C1p {v['C1p']:.4f} C2 {v['C2']:.4f}"
            for k, v in gptq.items()
        ),
        "",
    ]
    L += [
        "## Captured weighted error (median / min / max over 196 matrices; plain fits are scored on the plain error)",
        "",
    ]
    for cfg, c in captured.items():
        L.append(
            f"- {cfg}: "
            + ", ".join(
                f"r{r} {v['median']:.3f} ({v['min']:.3f}–{v['max']:.3f})"
                for r, v in c.items()
            )
        )
    L.append(
        "- 3-bit / 4-bit median captured: "
        + ", ".join(f"r{r} {v:.3f}" for r, v in a1_3_over_4.items())
    )
    if plain_scored:
        for b, v in plain_scored.items():
            L.append(
                f"- plain r16 scored on the weighted error, {b}: median captured {v['median_captured_plain_on_weighted']:.3f}; ratio to the weighted fit median {v['median_ratio']:.3f} ({v['min_ratio']:.3f}–{v['max_ratio']:.3f})"
            )
    else:
        L.append(
            "- plain r16 scored on the weighted error: not computed (run with --score-plain)"
        )
    L += ["", "## Prediction checks", ""]
    L.append(
        "- A4 KL(plain r16)/KL(w r16): "
        + "; ".join(
            f"{b} bits C1p {v['C1p']:.2f}, C2 {v['C2']:.2f}" for b, v in a4.items()
        )
    )
    L.append(
        "- A5 KL(alt16)/KL(w r16): "
        + "; ".join(
            f"{b} bits C1p {v['C1p']:.2f}, C2 {v['C2']:.2f}" for b, v in a5.items()
        )
    )
    L.append(
        "- A5 weighted error alt16 / single fit at r16: "
        + "; ".join(
            f"{b} bits median {v['median']:.3f} ({v['min']:.3f}–{v['max']:.3f})"
            for b, v in a5_err.items()
        )
    )
    L.append(
        "- A6 fp16 rounding (rank 64): "
        + "; ".join(
            f"{b} bits max change {v['max_rel_change']:.2e} of the RTN error, max |A16|,|B16| {v['max_abs_fp16']:.3f}"
            for b, v in a6.items()
        )
    )
    L.append(
        "- A7 relative difference to session A: "
        + "; ".join(
            f"{k} C1p {v['C1p']:+.2e}, C2 {v['C2']:+.2e}" for k, v in a7.items()
        )
    )
    L.append(
        "- A8 fit seconds per matrix: "
        + "; ".join(
            f"{k} median {v['median_s']:.1f}, max {v['max_s']:.1f}, total {v['total_s'] / 60:.0f} min ({v['n']})"
            for k, v in a8["fit"].items()
        )
    )
    L.append(
        "- A8 arm evaluation seconds: "
        + ", ".join(f"{k} {v:.0f}" for k, v in a8["arm_seconds"].items() if v)
    )
    L.append(
        "- A8 peak RSS (MB): "
        + "; ".join(f"{k}: {v:.0f}" for k, v in a8["peak_rss_mb"].items())
    )
    (out / "analysis.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
