"""T8: matrices whose cost is not monotone in the tier bits (fewer bits, lower measured cost), with per-domain values
and the per-sequence standard error, to tell noise from a real inversion."""
import json
import numpy as np
from common import *  # noqa
order = [80, 7, 60, 50, 40]  # bits 8.5, 7.18, 6.5625, 5.5, 4.5
out = []
for i, m in enumerate(lin):
    for hi, lo in zip(order, order[1:]):
        a, b = mean_cost(hi)[i], mean_cost(lo)[i]
        if b < a:
            d = {}
            for dom in ("C1p", "C2"):
                sh, sl = seq_cost(hi, dom)[i], seq_cost(lo, dom)[i]
                diff = sl - sh
                d[dom] = {NAMES[hi]: float(sh.mean()), NAMES[lo]: float(sl.mean()),
                          "diff_mean": float(diff.mean()), "diff_se": float(diff.std(ddof=1) / 4)}
            row = {"matrix": m, "higher": NAMES[hi], "lower": NAMES[lo], "cost_higher": a, "cost_lower": b, "domains": d}
            out.append(row)
            print(short(m), f"{NAMES[hi]} {a:.3e} > {NAMES[lo]} {b:.3e}",
                  {k: (round(v['diff_mean'] / v['diff_se'], 2)) for k, v in d.items()}, "(lower-higher)/se per domain")
print(len(out), "inversions")
i = lin.index("model.layers.2.mlp.down_proj")
print("L2.down_proj all tiers:", {NAMES[t]: [round(dom_cost(t, d)[i], 7) for d in ("C1p", "C2")] for t in order})
(Path(__file__).parent / "t8.json").write_text(json.dumps(out, indent=1) + "\n")
