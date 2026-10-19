"""Extra statistics for summary.md, from summary.json and matrices/*.json.
Run from the repo root: python results/devbox/ecsq/qwen3-0.6b-base/extra_stats.py > .../extra_stats.txt"""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, "scripts")
import ecsq_study as E  # noqa: E402

d = "results/devbox/ecsq/qwen3-0.6b-base"
s = json.load(open(f"{d}/summary.json"))
for fam in ("g128|bpw", "best|bpw"):
    v = np.array([s["per_matrix"][m][fam]["Q4_K"] for m in s["per_matrix"]])
    print(fam, "Q4_K saving: share in [0.1, 0.3] =", round(float(((v >= 0.1) & (v <= 0.3)).mean()), 3),
          "share > 0.3 =", round(float((v > 0.3).mean()), 3), "min", round(float(v.min()), 4), "max", round(float(v.max()), 4))
rows, win = [], {}
for f in sorted(glob.glob(f"{d}/matrices/*.json")):
    m = json.load(open(f))
    p = min((p for p in m["ecsq"] if p["mode"] == "g128"), key=lambda p: abs(p["bpw"] - 4))
    rows.append((p["bpw"], p["side_bpw"], p["index_bpw"], p["index64_bpw"], p["bpw_noidx"] - p["side_bpw"],
                 p["bpw_entropy"] - p["side_bpw"]))
    D = [k for k in m["kquant"] if k["kind"] == "Q4_K"][0]["mse"]
    r = {mo: E.family_rate(m, [mo], "bpw", "mse", D) for mo in E.MODES}
    w = min(r, key=r.get)
    win[w] = win.get(w, 0) + 1
r = np.median(np.array(rows), 0)
print("ECSQ g128 point nearest 4 bpw, medians over %d matrices: total %.4f, scales %.4f, index(256) %.4f, "
      "index(64) %.4f, codes+table %.4f, codes entropy %.4f" % (len(rows), *r))
print("mode with the lowest rate at Q4_K's MSE:", win)
