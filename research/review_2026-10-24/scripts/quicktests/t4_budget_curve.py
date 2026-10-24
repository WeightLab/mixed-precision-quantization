"""T4: MILP predicted probe KL (positions 1-510, additive model, measured costs) against the linear budget, k-only
(llama.cpp's four tiers) and k-bf16; local slope d ln KL / d bpw and the KL cost of a 1% size cut at each
llama.cpp size. Predictions only (additive model), not measurements."""
import json

import numpy as np

from common import *  # noqa: F401,F403

M = {t: mean_cost(t) for t in TIERS}
z = base()
grid = np.round(np.concatenate([np.arange(4.50, 8.50, 0.05), [8.5]]), 4)
curve = {}
for name, ex in (("k-only", None), ("k-bf16", "bf16")):
    rows = []
    for b in grid:
        bits, a = solve(M, TIERS, b, ex)
        rows.append((float(b), z + a.objective, a.size_bits / n.sum()))
    curve[name] = rows

uni = {t: z + M[t].sum() for t in TIERS}
print("uniform tiers, additive:", {NAMES[t]: round(v, 6) for t, v in uni.items()})
print("\nbudget  k-only_pred  k-bf16_pred")
for (b, k1, _), (_, k2, _) in zip(curve["k-only"], curve["k-bf16"]):
    if abs((b * 20) - round(b * 20)) < 1e-6 and round(b * 100) % 25 == 0:
        print(f"{b:.2f}  {k1:.6f}  {k2:.6f}")

# slope: d ln KL / d bpw (central difference over +-0.1 bpw) along k-only
kb = np.array([r[0] for r in curve["k-only"]])
kl = np.array([r[1] for r in curve["k-only"]])
sl = np.gradient(np.log(kl), kb)
print("\nslope d lnKL/d bpw (k-only), and factor per bit = exp(-slope):")
for b in (4.6, 5.0, 5.5, 5.65, 6.0, 6.5, 7.0, 7.5, 8.0, 8.3):
    i = int(np.argmin(abs(kb - b)))
    print(f"  {kb[i]:.2f}: {sl[i]:+.3f}  (x{np.exp(-sl[i]):.2f} per bit)")

cut = {}
print("\n1% and 3% smaller linears than llama.cpp's file, predicted KL ratio to the same-size allocation, and to llama.cpp's file:")
for size, B in BUDGETS.items():
    ex = "bf16" if size == "Q8_0" else None
    tiers = TIERS
    r = {}
    _, a0 = solve(M, tiers, B, ex)
    for f in (1.00, 0.99, 0.97, 0.95, 1.01, 1.03):
        _, a = solve(M, tiers, B * f, ex)
        r[f"{f:.2f}"] = {"pred": z + a.objective, "over_same_size": (z + a.objective) / (z + a0.objective),
                          "over_llama": (z + a.objective) / REFS[size]}
    cut[size] = r
    print(size, {k: (round(v["over_same_size"], 4), round(v["over_llama"], 4)) for k, v in r.items()})

(Path(__file__).parent / "t4.json").write_text(json.dumps({"grid": curve, "uniform_additive": {NAMES[t]: v for t, v in uni.items()},
                                                            "slope_konly": dict(zip(kb.tolist(), sl.tolist())), "cuts": cut, "refs": REFS,
                                                            "budgets": BUDGETS}, indent=1) + "\n")

# plot
try:
    import matplotlib
except ImportError:
    raise SystemExit("matplotlib not installed: no plot")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 4.5))
for name in curve:
    ax.semilogy([r[0] for r in curve[name]], [r[1] for r in curve[name]], label=f"MILP {name} (predicted)")
for size, B in BUDGETS.items():
    ax.plot(B, REFS[size], "k^")
    ax.annotate(size + " imat" if size != "Q8_0" else size, (B, REFS[size]), fontsize=8)
for t in TIERS:
    from session_g import TIERS as GT
    ax.plot(GT[t][1], uni[t], "x", color="gray")
ax.set_xlabel("linear bits per weight"); ax.set_ylabel("probe KL, positions 1-510"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(Path(__file__).parent / "t4_budget_curve.png", dpi=110)
