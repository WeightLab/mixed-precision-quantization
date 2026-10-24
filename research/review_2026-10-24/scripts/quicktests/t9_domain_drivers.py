"""T9: which matrices make C2's summed cost exceed C1p's; and the weighted error of L2.down_proj per k-quant tier
(session G's kquant_errors.json) to see whether the Q6_K > Q5_K cost inversion shows in the proxy."""
import json
import numpy as np
from common import *  # noqa
out = {}
for t in (40, 50, 60):
    a, b = dom_cost(t, "C1p"), dom_cost(t, "C2")
    d = b - a
    o = np.argsort(-d)[:5]
    out[NAMES[t]] = {"sum_diff": float(d.sum()), "top5": [(short(lin[i]), float(a[i]), float(b[i]), float(d[i] / d.sum())) for i in o]}
    print(NAMES[t], "C2-C1p summed", f"{d.sum():.3e}", [(x[0], f"{x[1]:.2e}", f"{x[2]:.2e}", f"share {x[3]:.2f}") for x in out[NAMES[t]]["top5"]])
E = json.loads((REPO / "results/desktop/session_g/kquant_errors.json").read_text())
print(list(E.keys())[:5])
m = E["matrices"]
k = "model.layers.2.mlp.down_proj"
print(k, json.dumps(m[k])[:800])
k2 = "model.layers.3.mlp.down_proj"
print(k2, json.dumps(m[k2])[:800])
out["kquant_errors_L2down"] = m[k]
(Path(__file__).parent / "t9.json").write_text(json.dumps(out, indent=1) + "\n")
