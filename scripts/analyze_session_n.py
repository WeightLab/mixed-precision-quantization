"""Analysis of session N run 1 (research/SESSION_N_PLAN.md; predictions PREDICTIONS.md § Session N run 1): the bg16 base
against session K's, the summed and per-matrix bg16 costs of the IQ4_XS (42) and Q3_K (30) tiers against Q4_K_S (40),
the pure arms' additive prediction against their measured KL, llama.cpp's three default files on the probe sets and
E1-E3, and the plan's predicted KL against those files. Harness KL over positions 1-510. Writes
``analysis_n1.json`` in ``--dir``; with run 2's data (``<dir>/run2/``), each arm's harness and llama.cpp ratios to
its llama.cpp file in ``run2/analysis_n2.json``.

    python scripts/analyze_session_n.py --dir results/desktop/session_n
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_k as k
import session_l as sl
import session_n as sn


def same_base(a: dict, b: dict) -> bool:
    """Every stored number of the two base records' domains equal."""
    return a["domains"] == b["domains"]


def tier_summary(R: dict, lin) -> dict:
    c = {t: k.costs(R, lin, t) for t in (40, 42, 30)}
    return {
        "summed": {str(t): float(v.sum()) for t, v in c.items()},
        "q3k_above_q4k": int((c[30] > c[40]).sum()),
        "iq4xs_over_q4k_median": float(np.median(c[42] / c[40])),
    }


def pure_additive(R: dict, lin) -> dict:
    return {str(t): k.predict(R, lin, [t] * len(lin)) / k.mean_probe(R[k.pure_key(t)]) for t in (42, 30)}


def refs(R: dict) -> dict:
    out = {}
    for f in sn.STOCK:
        key = sl.ref_key(f)
        out[f] = {"probe": k.mean_probe(R[key])} | {s: v["mean"] for s, v in k.merge_heldout(R, key).items()}
    return out


def ref_of(arm: str) -> str:
    """llama.cpp file an arm is compared with: the one whose size it was planned at; the 4.00 arm against Q3_K_S."""
    return next((f for f in sn.STOCK if f"/{f}/" in arm), "Q3_K_S-imat-defemb")


def run2(d: Path) -> dict:
    """Run 2: harness KL (positions 1-510) and llama.cpp KLD (256-510) of each planned arm / its llama.cpp file."""
    N1, N2 = k.load_records(d), k.load_records(d / "run2")
    h2 = json.loads((d / "run2" / "gguf" / "h2_kld.json").read_text())["arms"]
    P = json.loads((d / "n_plan.json").read_text())["arms"]
    out = {}
    for arm, v in P.items():
        if v.get("infeasible"):
            continue
        f, rk = ref_of(arm), sl.ref_key(ref_of(arm))
        m = {"probe": k.mean_probe(N2[arm])} | {s: x["mean"] for s, x in k.merge_heldout(N2, arm).items()}
        r = {"probe": k.mean_probe(N1[rk])} | {s: x["mean"] for s, x in k.merge_heldout(N1, rk).items()}
        out[arm] = {
            "reference": f,
            "harness": m,
            "harness_ratio": {s: m[s] / r[s] for s in m},
            "predicted_over_measured": v["predicted_pos1"] / m["probe"],
            "llamacpp_ratio": {s: h2[arm][s]["mean_kld"][0] / h2[f"llama/{f}"][s]["mean_kld"][0] for s in h2[arm]},
        }
    return out


def analyse(d: Path, k_dir: Path, idx8_sizes: Path) -> dict:
    N, K = k.load_records(d), k.load_records(k_dir)
    R = K | {x: v for x, v in N.items() if x.startswith("k/")}
    lin = list(json.loads(idx8_sizes.read_text())["matrices"])
    A = {
        "base_equal_session_k": same_base(N[sn.BASE_N], K[k.BASE]),
        "tiers": tier_summary(R, lin),
        "pure_additive_over_measured": pure_additive(R, lin),
        "refs": refs(N),
    }
    P = json.loads((d / "n_plan.json").read_text())
    A["plan"] = {
        key: {"predicted_pos1": v["predicted_pos1"], "bpw": v["bpw"], "embedding_tier": v["embedding_tier"]}
        for key, v in P["arms"].items()
        if not v.get("infeasible")
    }
    return A


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default="results/desktop/session_n")
    ap.add_argument("--k-dir", default="results/desktop/session_k")
    ap.add_argument("--idx8-sizes", default="results/devbox/idx8_sizes/qwen3-0.6b-base.json")
    a = ap.parse_args()
    d = Path(a.dir)
    A = analyse(d, Path(a.k_dir), Path(a.idx8_sizes))
    (d / "analysis_n1.json").write_text(json.dumps(A, indent=1) + "\n")
    print(json.dumps(A, indent=1))
    if (d / "run2" / "gguf" / "h2_kld.json").exists():
        B = run2(d)
        (d / "run2" / "analysis_n2.json").write_text(json.dumps(B, indent=1) + "\n")
        print(json.dumps(B, indent=1))


if __name__ == "__main__":
    main()
