"""Analysis of session A (results/<machine>/session_a/) against PREDICTIONS.md, H1-H8 and the noise floor.

Reads evals.jsonl, s0_noise.json, s4_allocations.json, s5_top.json, bpw.json and the P1/P3/params proxies; writes
analysis.json (every number at full precision) and analysis.md (generated tables) next to them. No GPU, no model.

    python scripts/analyze_session_a.py --dir results/rtx3090/session_a \
        --proxies results/devbox/proxies/qwen3-0.6b-base

Definitions (fixed in research/SESSION_A_PROTOCOL.md):
- full-set arms are scored on E1 and E2 (E3 reported, informational); probe arms on C1p and C2.
- single-matrix ΔKL = KL(arm) - KL(background), mean over the two probe domains, as the allocator's cost model.
- ratios are KL(arm) / KL(reference) with a paired percentile bootstrap over sequences (mpq.eval.paired_bootstrap).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mpq.eval import paired_bootstrap

TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
FULL = ("E1", "E2")
PROBE = ("C1p", "C2")
NBOOT = 10000
SINGLE = re.compile(r"^s2/(bg16|bg3)/(model\.layers\.\d+\.\w+\.\w+)/(\d+)$")


def mtype(m: str) -> str:
    return m.rsplit(".", 1)[1]


def rho(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return None
    return float(spearmanr(a, b).statistic)


def load(d: Path):
    E = {}
    for line in (d / "evals.jsonl").read_text().splitlines():
        r = json.loads(line)
        E[r["key"]] = r
    return E


def mkl(r, doms) -> float:
    return float(np.mean([r["domains"][x]["mean_kl"] for x in doms]))


def ratio(E, a, b, doms=FULL) -> dict:
    out = {}
    for x in doms + (("E3",) if doms == FULL and "E3" in E[a]["domains"] else ()):
        bs = paired_bootstrap(E[a]["domains"][x]["kl_seq"], E[b]["domains"][x]["kl_seq"], n=NBOOT, seed=0)
        out[x] = {"kl": bs["mean_a"], "kl_ref": bs["mean_b"], "ratio": bs["ratio"], "ratio_ci": bs["ratio_ci"]}
    return out


def singles(E):
    """{(bg, bits): {matrix: {"C1p": ΔKL, "C2": ΔKL, "mean": ΔKL}}}"""
    out: dict = {}
    for k, r in E.items():
        m = SINGLE.match(k)
        if not m:
            continue
        bg, mat, b = m.group(1), m.group(2), int(m.group(3))
        base = E[f"s2/{bg}"]
        dd = {x: r["domains"][x]["mean_kl"] - base["domains"][x]["mean_kl"] for x in PROBE}
        dd["mean"] = float(np.mean([dd[x] for x in PROBE]))
        out.setdefault((bg, b), {})[mat] = dd
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--proxies", required=True, help="dir with p1_C1.json, p3_none.json, params_none.json")
    a = ap.parse_args()
    d = Path(a.dir)
    E = load(d)
    S = singles(E)
    lin = sorted(S[("bg16", 3)])
    A: dict = {"n_evals": len(E), "n_boot": NBOOT}

    # ---- noise floor
    s0 = json.loads((d / "s0_noise.json").read_text())
    u4 = mkl(E["s1/uniform4"], FULL)
    A["noise"] = {**s0, "uniform4_mean_kl_E1E2": u4, "uniform4_over_bf16_compute": u4 / s0["bf16_compute_mean_kl"]}

    # ---- sizes
    bpw = json.loads((d / "bpw.json").read_text())
    A["bpw_nonemb"] = {k: v.get("bpw_nonemb") for k, v in bpw.items()}

    # ---- H1 / H1c / H2: allocations vs uniform at the same budget
    h1 = {}
    for k in sorted(E):
        if not k.startswith("s4/"):
            continue
        B = k.split("/")[1]
        uni = "s1/uniform3" if B == "B3" else "s1/uniform4"
        sizekey = k.rsplit("/", 1)[0] if k.endswith("/sens") else k
        h1[k] = {
            "vs": uni,
            "bpw_nonemb": A["bpw_nonemb"].get(sizekey),
            "bpw_uniform": A["bpw_nonemb"][uni.split("/")[1]],
            **ratio(E, k, uni),
        }
    A["allocations"] = h1
    groups = {}
    for k in h1:
        p = k.split("/")
        if p[-1] == "sens" or p[-1] == "inverted" or p[-1].startswith("random"):
            g = "/".join(p[:-1])
            groups.setdefault(g, {}).setdefault("random" if p[-1].startswith("random") else p[-1], []).append(k)
    h2 = {}
    for g, v in groups.items():
        row = {}
        for x in FULL:
            sens = [E[k]["domains"][x]["mean_kl"] for k in v.get("sens", [])]
            inv = [E[k]["domains"][x]["mean_kl"] for k in v.get("inverted", [])]
            rnd = [E[k]["domains"][x]["mean_kl"] for k in v.get("random", [])]
            row[x] = {
                "sens": sens[0] if sens else None,
                "inverted": inv[0] if inv else None,
                "random": rnd,
                "order_holds": bool(sens and rnd and (not inv or inv[0] > max(rnd)) and sens[0] < min(rnd)),
                "sens_below_random_mean": bool(sens and rnd and sens[0] < np.mean(rnd)),
            }
        h2[g] = row
    A["h2"] = h2

    # ---- H3: proxy vs measured singles (bg16)
    p1 = json.loads((Path(a.proxies) / "p1_C1.json").read_text())
    p3 = json.loads((Path(a.proxies) / "p3_none.json").read_text())
    par = json.loads((Path(a.proxies) / "params_none.json").read_text())
    h3 = {}
    for b in (2, 3, 4):
        y = [S[("bg16", b)][m]["mean"] for m in lin]
        row = {
            "all_P1": rho([p1[m][f"b{b}"] for m in lin], y),
            "all_P3_unweighted": rho([p3[m][f"b{b}"] for m in lin], y),
            "all_params": rho([par[m]["params"] for m in lin], y),
            "within_type_P1": {},
            "within_type_P3": {},
        }
        for t in TYPES:
            ms = [m for m in lin if mtype(m) == t]
            yy = [S[("bg16", b)][m]["mean"] for m in ms]
            row["within_type_P1"][t] = rho([p1[m][f"b{b}"] for m in ms], yy)
            row["within_type_P3"][t] = rho([p3[m][f"b{b}"] for m in ms], yy)
        row["within_type_P1_median"] = float(np.median([v for v in row["within_type_P1"].values() if v is not None]))
        row["within_type_P3_median"] = float(np.median([v for v in row["within_type_P3"].values() if v is not None]))
        h3[f"b{b}"] = row
    A["h3"] = h3

    # ---- H4: additivity and background agreement
    add = {}
    for k, r in E.items():
        m = re.match(r"^s2/add/(pair|set)(\d+)/(\d+)$", k)
        if not m:
            continue
        b = int(m.group(3))
        meas = mkl(r, PROBE) - mkl(E["s2/bg16"], PROBE)
        pred = float(np.sum([S[("bg16", b)][x]["mean"] for x in r["members"]]))
        add.setdefault(f"{m.group(1)}_b{b}", []).append(
            {"key": k, "measured": meas, "sum_singles": pred, "ratio": meas / pred}
        )
    A["h4_additivity"] = {
        g: {
            "n": len(v),
            "ratio_median": float(np.median([x["ratio"] for x in v])),
            "ratio_min": float(np.min([x["ratio"] for x in v])),
            "ratio_max": float(np.max([x["ratio"] for x in v])),
            "items": v,
        }
        for g, v in sorted(add.items())
    }
    A["h4_rankings"] = {
        "bg16_2_vs_bg3_2": rho([S[("bg16", 2)][m]["mean"] for m in lin], [S[("bg3", 2)][m]["mean"] for m in lin]),
        "bg16_4_vs_bg3_4_gain": rho([S[("bg16", 4)][m]["mean"] for m in lin], [-S[("bg3", 4)][m]["mean"] for m in lin]),
        "bg16_3_vs_bg3_2": rho([S[("bg16", 3)][m]["mean"] for m in lin], [S[("bg3", 2)][m]["mean"] for m in lin]),
        "bg16_3_vs_bg3_8_gain": rho([S[("bg16", 3)][m]["mean"] for m in lin], [-S[("bg3", 8)][m]["mean"] for m in lin]),
    }
    drift = {}
    for bg in ("bg16", "bg3"):
        base = mkl(E[f"s2/{bg}"], PROBE)
        drift[bg] = {
            "base": base,
            "repeats": {k: mkl(E[k], PROBE) - base for k in E if k.startswith(f"s2/{bg}/repeat")},
        }
    A["s2_background_drift"] = drift
    cf = [k for k in E if k.endswith("/3@calib_full") and SINGLE.match(k.removesuffix("@calib_full"))]
    base_cf = mkl(E["s2/bg16@calib_full"], ("C1p",)) if "C1p" in E["s2/bg16@calib_full"]["domains"] else None
    if cf and base_cf is not None:
        full = [mkl(E[k], ("C1p",)) - base_cf for k in cf]
        probe = [S[("bg16", 3)][SINGLE.match(k.removesuffix("@calib_full")).group(2)]["C1p"] for k in cf]
        A["s2_top20_probe_vs_128seq"] = {
            "n": len(cf),
            "spearman": rho(probe, full),
            "ratio_median": float(np.median(np.array(full) / np.array(probe))),
        }

    # ---- H5: deciles at 2 bits vs U4 (probe sets)
    u4p = mkl(E["s1/uniform4@probe"], PROBE)
    h5 = {"U4_probe": u4p}
    for kind in ("row", "col", "hidden", "kvgroup"):
        dk = [mkl(E[f"s3/{kind}/decile{i}"], PROBE) for i in range(10)]
        rk = [mkl(E[f"s3/{kind}/random10_{i}"], PROBE) for i in range(3)]
        h5[kind] = {
            "deciles": dk,
            "random10": rk,
            "decile0_over_U4": dk[0] / u4p,
            "spearman_decile_vs_kl": rho(range(10), dk),
            "decile0_below_random_min": dk[0] < min(rk),
        }
    h5["emb8_only_probe"] = mkl(E["s1/emb8_only"], FULL)
    A["h5"] = h5

    # ---- H6: concentration and dip test (bg16 singles at 4 and 3 bits)
    import diptest

    h6 = {}
    for b in (4, 3, 2):
        dk = np.array([S[("bg16", b)][m]["mean"] for m in lin])
        n = np.array([par[m]["params"] for m in lin], float)
        per_w = dk / n
        order = np.argsort(-per_w)
        cum = np.cumsum(n[order]) / n.sum()
        k5 = int(np.searchsorted(cum, 0.05) + 1)
        pos = dk > 0
        lg = np.log10(per_w[pos])
        dip, p = diptest.diptest(lg)
        h6[f"b{b}"] = {
            "top_matrices_for_5pct": k5,
            "top_weight_share": float(cum[k5 - 1]),
            "top_share_of_sum_dkl": float(dk[order[:k5]].sum() / dk.sum()),
            "n_nonpositive": int((~pos).sum()),
            "dip": float(dip),
            "dip_p": float(p),
            "top10_share_of_sum_dkl": float(np.sort(dk)[::-1][:10].sum() / dk.sum()),
        }
    A["h6"] = h6

    # ---- H7: top tier at BF16 / RTN8 / m4
    h7 = {}
    for rest in ("rest3", "rest4"):
        ref = f"s5/{rest}/top_bf16"
        uni = "s1/uniform3" if rest == "rest3" else "s1/uniform4"
        h7[rest] = {q: ratio(E, f"s5/{rest}/top_{q}", ref) for q in ("rtn8", "m4")}
        h7[rest]["bf16_vs_uniform"] = ratio(E, ref, uni)
    h7["top"] = json.loads((d / "s5_top.json").read_text())
    A["h7"] = h7

    # ---- H8: C1p vs C2 rankings
    A["h8"] = {
        f"{bg}_b{b}": rho([S[(bg, b)][m]["C1p"] for m in lin], [S[(bg, b)][m]["C2"] for m in lin]) for (bg, b) in S
    }

    (d / "analysis.json").write_text(json.dumps(A, indent=1, default=float) + "\n")
    write_md(d, A)


def f(x, p=4):
    return "—" if x is None else (f"{x:.{p}g}" if isinstance(x, float) else str(x))


def write_md(d: Path, A: dict):
    L = ["# Session A analysis (generated by scripts/analyze_session_a.py; numbers from analysis.json)", ""]
    n = A["noise"]
    L += [
        "## Noise floor (s0)",
        (
            f"identity KL max {n['identity_max_seq_kl']}; repeat identical {n['repeat_identical_tokens']}; "
            f"TF32 mutant {f(n['tf32_mutant_mean_kl'])}; bf16 compute {f(n['bf16_compute_mean_kl'])}; device vs CPU "
            f"{f(n['device_vs_cpu_mean_kl'])}; uniform-4 (E1/E2 mean) / bf16 compute = {f(n['uniform4_over_bf16_compute'])}"
        ),
        "",
    ]
    L += [
        "## Allocations vs uniform at the same budget (H1, H1c); ratio = KL(arm)/KL(uniform), 95% CI",
        "",
        "| arm | bpw non-emb | uniform bpw | E1 ratio [CI] | E2 ratio [CI] | E3 ratio |",
        "|---|---|---|---|---|---|",
    ]
    for k, v in A["allocations"].items():
        cells = " | ".join(f"{v[x]['ratio']:.3f} [{v[x]['ratio_ci'][0]:.3f}, {v[x]['ratio_ci'][1]:.3f}]" for x in FULL)
        e3 = f"{v['E3']['ratio']:.3f}" if "E3" in v else "—"
        L.append(f"| {k} | {f(v['bpw_nonemb'], 6)} | {f(v['bpw_uniform'], 6)} | {cells} | {e3} |")
    L += [
        "",
        "## H2: sensitivity < random < inverted (E1 / E2 KL)",
        "",
        "| group | sens | random (min–max) | inverted | order holds |",
        "|---|---|---|---|---|",
    ]
    for g, v in A["h2"].items():
        for x in FULL:
            r = v[x]
            L.append(
                f"| {g} {x} | {f(r['sens'])} | {f(min(r['random']) if r['random'] else None)}–"
                f"{f(max(r['random']) if r['random'] else None)} | {f(r['inverted'])} | {r['order_holds']} |"
            )
    L += [
        "",
        "## H3: Spearman, proxy vs measured single ΔKL (bg16)",
        "",
        "| bits | P1 all | P3 all | params all | P1 within type (median) | P3 within type (median) |",
        "|---|---|---|---|---|---|",
    ]
    for b, v in A["h3"].items():
        L.append(
            f"| {b} | {f(v['all_P1'], 3)} | {f(v['all_P3_unweighted'], 3)} | {f(v['all_params'], 3)} | "
            f"{f(v['within_type_P1_median'], 3)} | {f(v['within_type_P3_median'], 3)} |"
        )
    L += [
        "",
        "## H4: additivity, measured ΔKL / Σ singles (bg16)",
        "",
        "| group | n | median | min | max |",
        "|---|---|---|---|---|",
    ]
    for g, v in A["h4_additivity"].items():
        L.append(f"| {g} | {v['n']} | {f(v['ratio_median'], 3)} | {f(v['ratio_min'], 3)} | {f(v['ratio_max'], 3)} |")
    L += [
        "",
        "Ranking agreement bg16 vs bg3 (Spearman): " + ", ".join(f"{k} {f(v, 3)}" for k, v in A["h4_rankings"].items()),
    ]
    L += [
        "",
        "Background drift (probe KL repeat − first): "
        + "; ".join(
            f"{bg}: " + ", ".join(f"{f(x, 3)}" for x in v["repeats"].values()) + f" (base {f(v['base'])})"
            for bg, v in A["s2_background_drift"].items()
        ),
    ]
    if "s2_top20_probe_vs_128seq" in A:
        t = A["s2_top20_probe_vs_128seq"]
        L.append(
            f"Top {t['n']} singles, 16 vs 128 C1p sequences: Spearman {f(t['spearman'], 3)}, median ratio {f(t['ratio_median'], 3)}"
        )
    h5 = A["h5"]
    L += [
        "",
        f"## H5: one decile of units at 2 bits, rest BF16 (probe KL; U₄ probe = {f(h5['U4_probe'])})",
        "",
        "| kind | decile 0 (least sensitive) | decile 0 / U₄ | deciles 0..9 | random 10% | Spearman(decile, KL) |",
        "|---|---|---|---|---|---|",
    ]
    for kind in ("row", "col", "hidden", "kvgroup"):
        v = h5[kind]
        L.append(
            f"| {kind} | {f(v['deciles'][0])} | {f(v['decile0_over_U4'], 3)} | {', '.join(f(x, 3) for x in v['deciles'])} | "
            f"{', '.join(f(x, 3) for x in v['random10'])} | {f(v['spearman_decile_vs_kl'], 3)} |"
        )
    L += [
        "",
        "## H6: concentration of single ΔKL (bg16)",
        "",
        (
            "| bits | matrices for ≥5% of weights | their weight share | "
            "share of Σ ΔKL | top-10 matrices share | dip | dip p | ΔKL ≤ 0 |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for b, v in A["h6"].items():
        L.append(
            f"| {b} | {v['top_matrices_for_5pct']} | {f(v['top_weight_share'], 3)} | {f(v['top_share_of_sum_dkl'], 3)} | "
            f"{f(v['top10_share_of_sum_dkl'], 3)} | {f(v['dip'], 3)} | {f(v['dip_p'], 3)} | {v['n_nonpositive']} |"
        )
    L += [
        "",
        "## H7: top tier (s5), KL ratio to the BF16 top tier",
        "",
        "| rest | top | E1 [CI] | E2 [CI] |",
        "|---|---|---|---|",
    ]
    for rest in ("rest3", "rest4"):
        for q in ("rtn8", "m4", "bf16_vs_uniform"):
            v = A["h7"][rest][q]
            L.append(
                f"| {rest} | {q} | "
                + " | ".join(
                    f"{v[x]['ratio']:.4f} [{v[x]['ratio_ci'][0]:.4f}, {v[x]['ratio_ci'][1]:.4f}]" for x in FULL
                )
                + " |"
            )
    L += [
        "",
        "## H8: Spearman of single ΔKL, C1p vs C2",
        "",
        ", ".join(f"{k} {f(v, 3)}" for k, v in sorted(A["h8"].items())),
    ]
    (d / "analysis.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
