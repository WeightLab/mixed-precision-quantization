"""Size against accuracy for every whole-model arm evaluated on the probe sets (sessions A-G, Qwen3-0.6B-Base).

x: bits per linear weight (440,401,920 weights; norms and embedding excluded; exact matrices at their idx8 size).
y: mean of the probe-set KL on C1p and C2 (16 x 512 tokens each), against BF16, embedding RTN 8 g128 in every arm.
Left out: single-matrix and decile/unit probes (not whole-model quantizations), session B's llama.cpp arms (evaluated on
E1-E3 only, not on the probe sets), and Q8_0 with its own embedding (same linears as Q8_0).

Uniform RTN g128 asymmetric stores per 128 weights an fp16 scale and a b-bit zero: b + 16/128 + b/128 bits per weight
(equal to session B's bpw.json linears to the byte); GPTQ uses the same container.

    python scripts/plot_size_vs_kl.py --out docs/size_vs_kl.png --points docs/size_vs_kl.json
Needs matplotlib (not in the project requirements).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

N_LIN = 440401920
R = Path(__file__).resolve().parents[1] / "results"


def load(p: Path) -> dict:
    out = {}
    for line in p.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["key"]] = r
    return out


def mkl(r) -> float:
    return (r["domains"]["C1p"]["mean_kl"] + r["domains"]["C2"]["mean_kl"]) / 2


def rtn_bpw(b: int) -> float:
    return b + 16 / 128 + b / 128


def points() -> list[dict]:
    A = load(R / "rtx3090/session_a/evals.jsonl")
    B = load(R / "rtx3090/session_b/evals.jsonl")
    C, D = (load(R / f"desktop/session_{s}/evals.jsonl") for s in "cd")
    F, G = (load(R / f"desktop/session_{s}/evals.jsonl") for s in "fg")
    b8 = json.loads((R / "rtx3090/session_b/b8_allocations.json").read_text())
    lin = {
        k: v["linear_bpw"] for k, v in json.loads((R / "desktop/session_f/f_plan.json").read_text())["llama"].items()
    }
    P = []

    def add(group, label, bpw, r, src):
        P.append({"group": group, "label": label, "bpw": bpw, "kl": mkl(r), "source": src, "key": r["key"]})

    uni = {2: (A, "s1/uniform2@probe", "a"), 3: (A, "s1/uniform3@probe", "a"), 4: (B, "b0/uniform4@probe", "b")}
    uni |= {5: (B, "b1/uniform5@probe", "b"), 6: (C, "c0/uniform6@probe", "c")}
    uni |= {7: (C, "c1/uniform7@probe", "c"), 8: (C, "c1/uniform8@probe", "c")}
    for b, (E, k, s) in uni.items():
        add("uniform RTN g128", f"RTN {b}", rtn_bpw(b), E[k], s)
    for b in (2, 3, 4):
        add("uniform GPTQ g128", f"GPTQ {b}", rtn_bpw(b), B[f"b2/gptq/uniform{b}@probe"], "b")
    for k in (
        "B3/t4-3-2",
        "B3/t5-4-3-2",
        "B3/t16-4-3-2",
        "B4/t6-4-3",
        "B4/t5-4-3",
        "B4/t6-5-4-3",
        "Q4_K_M-imat/t6-5-4-3",
    ):
        add("ours: RTN tiers", k, b8[f"b8/{k}"]["size_bits"] / N_LIN, B[f"b8/{k}/sens@probe"], "b")
    for k in ("c2/B5/t6-5-4/raw", "c2/B6/t16-6-5/raw"):
        add("ours: RTN tiers", k, C[k]["bpw"], C[k], "c")
    for E, ks, s in (
        (C, ("c2/B5/t16-6-5-4/idx8", "c2/B6/t16-6-5/idx8", "c2/B7/t16-6-5/idx8"), "c"),
        (D, tuple(D), "d"),
        (F, tuple(k for k in F if k.startswith("f1/")), "f"),
    ):
        for k in ks:
            add("ours: RTN tiers + exact (idx8)", k, E[k]["bpw"], E[k], s)
    for k in G:
        if k.startswith("g1/"):
            grp = "ours: llama.cpp tiers + exact (idx8)" if k.endswith("k-exact") else "ours: llama.cpp tiers only"
            add(grp, k, G[k]["bpw"], G[k], "g")
    for t in ("Q8_0", "Q6_K", "Q5_K_M"):
        add("llama.cpp, no imatrix", t, lin[t], F[f"f0/llama/{t}/emb-rtn8"], "f")
    for t in ("Q6_K", "Q5_K_M"):
        add("llama.cpp, imatrix", f"{t}-imat", lin[t], G[f"g0/llama/{t}-imat/emb-rtn8"], "g")
    add(
        "control: random allocation",
        "c3/B6 random0",
        C["c3/B6/t16-6-5/idx8/random0"]["bpw"],
        C["c3/B6/t16-6-5/idx8/random0"],
        "c",
    )
    return P


# (colour, marker, filled); hue = family (baselines grey/aqua, llama.cpp orange, ours blue), shape = variant
STYLE = {
    "uniform RTN g128": ("#8a8984", "o", True),
    "uniform GPTQ g128": ("#1baf7a", "^", True),
    "llama.cpp, no imatrix": ("#eb6834", "s", False),
    "llama.cpp, imatrix": ("#eb6834", "s", True),
    "ours: RTN tiers": ("#2a78d6", "o", False),
    "ours: RTN tiers + exact (idx8)": ("#2a78d6", "o", True),
    "ours: llama.cpp tiers only": ("#2a78d6", "D", False),
    "ours: llama.cpp tiers + exact (idx8)": ("#2a78d6", "D", True),
    "control: random allocation": ("#8a8984", "x", True),
}


def plot(P, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    u = sorted((p for p in P if p["group"] == "uniform RTN g128"), key=lambda p: p["bpw"])
    ax.plot([p["bpw"] for p in u], [p["kl"] for p in u], color="#8a8984", lw=1.5, zorder=1)
    for g, (c, m, filled) in STYLE.items():
        q = [p for p in P if p["group"] == g]
        colour = {"color": c} if m == "x" else {"facecolors": c if filled else "#fcfcfb", "edgecolors": c}
        ax.scatter(
            [p["bpw"] for p in q],
            [p["kl"] for p in q],
            marker=m,
            s=46,
            linewidths=1.6,
            label=f"{g} ({len(q)})",
            zorder=3,
            **colour,
        )
    bf = 0.000198
    ax.axhline(bf, color="#52514e", lw=1, ls=(0, (4, 3)), zorder=0)
    ax.text(2.05, bf * 1.12, "BF16 linears, RTN 8 embedding (0.000198)", fontsize=8, color="#52514e")
    lab = {
        "Q8_0": (7, 2),
        "Q6_K": (7, 2),
        "Q5_K_M": (7, 2),
        "Q6_K-imat": (7, -3),
        "Q5_K_M-imat": (7, -4),
        "g1/Q8_0/k-exact": (7, -7),
        "g1/Q6_K/k-exact": (7, -4),
        "g1/Q6_K/k-only": (7, -4),
        "g1/Q5_K_M/k-exact": (-92, -6),
        "f1/Q8_0/t16-7-fill/idx8": (7, 0),
        "RTN 4": (7, 2),
        "RTN 8": (-12, 8),
        "GPTQ 4": (7, -4),
        "Q4_K_M-imat/t6-5-4-3": (-128, -4),
    }
    names = {
        "g1/Q8_0/k-exact": "k-exact",
        "g1/Q6_K/k-exact": "k-exact",
        "g1/Q6_K/k-only": "k-only",
        "g1/Q5_K_M/k-exact": "k-exact, k-only",
        "f1/Q8_0/t16-7-fill/idx8": "exact + RTN 7",
        "Q4_K_M-imat/t6-5-4-3": "RTN tiers @ Q4_K_M size",
    }
    for p in P:
        if p["label"] in lab:
            ax.annotate(
                names.get(p["label"], p["label"]),
                (p["bpw"], p["kl"]),
                xytext=lab[p["label"]],
                textcoords="offset points",
                fontsize=7.5,
                color="#0b0b0b",
            )
    ax.set_yscale("log")
    ax.set_xlim(2, 9.3)
    ax.set_xlabel("bits per linear weight (size)", color="#0b0b0b")
    ax.set_ylabel("KL divergence to BF16, mean of probe sets C1p and C2 (lower = more accurate)", color="#0b0b0b")
    ax.set_title(
        "Qwen3-0.6B-Base: size against accuracy, all whole-model arms on the probe sets (sessions A-G)",
        fontsize=10.5,
        color="#0b0b0b",
        loc="left",
    )
    ax.grid(True, which="major", color="#e4e3df", lw=0.8)
    ax.grid(True, which="minor", axis="y", color="#f0efec", lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b5b4ae")
    ax.tick_params(colors="#52514e", labelsize=8)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.text(
        0.01,
        0.005,
        "Measured. One model, CPU/GPU harness of sessions A-G, 16 x 512 tokens per probe domain. "
        "Exact matrices counted at idx8 size; ours are size accountings, no runtime. Data: docs/size_vs_kl.json",
        fontsize=6.5,
        color="#52514e",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, facecolor=fig.get_facecolor())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--points", required=True)
    a = ap.parse_args()
    P = points()
    Path(a.points).write_text(json.dumps(P, indent=1) + "\n")
    plot(P, a.out)
    print(len(P), "points")


if __name__ == "__main__":
    main()
