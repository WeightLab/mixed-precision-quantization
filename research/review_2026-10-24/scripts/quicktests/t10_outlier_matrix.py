"""T10: share of layers.2.mlp.down_proj in the summed cost per tier, its tier in each committed plan, and an
upper-bound estimate (hypothesis, additive model) of what the allocation would gain if that matrix cost what
layers.3.mlp.down_proj (same shape) costs at every tier."""
import json
import numpy as np
from common import *  # noqa
i2, i3 = lin.index("model.layers.2.mlp.down_proj"), lin.index("model.layers.3.mlp.down_proj")
out = {"share": {}, "plans": {}, "swap": {}}
for t in ALLT:
    c = mean_cost(t)
    out["share"][NAMES[t]] = float(c[i2] / c.sum())
    print(f"{NAMES[t]}: L2.down {c[i2]:.3e} = {c[i2]/c.sum():.3f} of summed; L3.down {c[i3]:.3e}; ratio {c[i2]/c[i3]:.1f}")
for f in ("k_plan.json", "k_q4_plan.json", "k_r7_plan.json"):
    for k, v in json.loads((D / f).read_text())["arms"].items():
        out["plans"][k] = int(v["tiers"][i2])
print("tier of L2.down_proj in plans:", out["plans"])
M = {t: mean_cost(t) for t in TIERS}
Ms = {t: M[t].copy() for t in TIERS}
for t in TIERS:
    Ms[t][i2] = M[t][i3]
b0s = base()
for size in ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"):
    ex = "bf16" if size == "Q8_0" else None
    b1, _ = solve(M, TIERS, BUDGETS[size], ex)
    b2, _ = solve(Ms, TIERS, BUDGETS[size], ex)
    p1, p2 = predict(M, b1, b0s), predict(Ms, b2, b0s)
    out["swap"][size] = {"pred": p1, "pred_swapped": p2, "ratio": p2 / p1, "over_llama": p2 / REFS[size], "L2_tier": int(b1[i2]), "L2_tier_swapped": int(b2[i2])}
    print(size, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["swap"][size].items()})
# uniform llama files: how much of their KL would that matrix explain (additive, tier = file's tier for the pure arms)
for t in TIERS:
    print(f"pure {NAMES[t]}: L2.down share of predicted uniform KL above base {M[t][i2]/M[t].sum():.3f}")
(Path(__file__).parent / "t10.json").write_text(json.dumps(out, indent=1) + "\n")
