"""Step 2 (research/REVIEW_2026-10-23.md § 3, predictions in PREDICTIONS.md § Step 2): single-matrix costs over
positions 1-510, from the all-position costs of sessions A and B and the position-0 costs of step 0, without
re-measuring them. A record's all-position KL is (KL at position 0 + 510 x KL over positions 1-510) / 511, so the
increase over the bg16 base over positions 1-510 is

    cost_pos1 = (511 x cost_all - cost_pos0) / 510

with cost_pos0 = single_on - emb_only of ``pos0_sensitivity.py`` (same probe sequences, same bg16 background).

  check  direct measurement, with the position split recorded by the harness, of the bg16 base and a few bg16 singles
         (--check matrix:bits ...), to compare with the corrected values (desktop CPU).
  table  corrected cost table (bits 4, 5, 6) for all linears, and the check's comparison: ``corrected_costs.json``.

    python scripts/step2_costs.py --stages check --out results/desktop/step2 --machine desktop --device cpu \
        --workers 1 --check model.layers.27.mlp.up_proj:6 model.layers.2.mlp.down_proj:5 model.layers.13.self_attn.o_proj:4
    python scripts/step2_costs.py --stages table --out results/desktop/step2 --prev results/rtx3090/session_a \
        results/rtx3090/session_b --pos0 results/desktop/step0/pos0_tiers.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_a as sa
import session_c as sc

N_POS = 511
BITS = (4, 5, 6)


def corrected(cost_all, cost_pos0, n_pos: int = N_POS):
    """Increase over positions 1 .. n_pos-1 from the increase over all n_pos positions and the increase at position 0."""
    return (n_pos * np.asarray(cost_all, np.float64) - np.asarray(cost_pos0, np.float64)) / (n_pos - 1)


def check_key(m: str, b: int) -> str:
    return f"s2check/bg16/{m}/{b}"


def stage_check(S):
    lin = S.W.linears
    base16 = sa.uniform_plan(lin, 16)
    S.evaluate("s2check/bg16", "s2check", base16, "probe")
    for spec in S.a.check:
        m, b = spec.split(":")
        S.evaluate(check_key(m, int(b)), "s2check", {**base16, m: {"bits": int(b), "group": 128}}, "probe")


def table(prev_dirs, pos0_path, out: Path) -> dict:
    R = sc.load_records(prev_dirs)
    P = json.loads(Path(pos0_path).read_text())
    lin = P["linears"]
    e0 = P["emb_only"]["probe32"]
    res: dict = {"n_pos": N_POS, "linears": lin, "bits": {}}
    for b in BITS:
        c_all = sc.singles(R, lin, b)
        c0 = np.array([P["tiers"][f"rtn{b}"]["single_on"][m]["probe32"] - e0 for m in lin])
        c1 = corrected(c_all, c0)
        res["bits"][str(b)] = {
            "cost_all": c_all.tolist(),
            "cost_pos0": c0.tolist(),
            "cost_pos1": c1.tolist(),
            "pos0_term_share": (c0 / N_POS / np.where(c_all > 0, c_all, np.nan)).tolist(),
        }
    chk = out / "evals.jsonl"
    if chk.exists():
        C = sc.load_records([out])
        base = C["s2check/bg16"]
        rows = []
        for k, r in C.items():
            if k == "s2check/bg16":
                continue
            _, _, m, b = k.split("/")
            i = lin.index(m)
            direct = sc.mean_probe(r, "mean_kl_pos1") - sc.mean_probe(base, "mean_kl_pos1")
            direct_all = sc.mean_probe(r) - sc.mean_probe(base)
            c = res["bits"][b]
            rows.append(
                {
                    "matrix": m,
                    "bits": int(b),
                    "direct_pos1": direct,
                    "corrected_pos1": c["cost_pos1"][i],
                    "corrected_over_direct": c["cost_pos1"][i] / direct,
                    "direct_all": direct_all,
                    "previous_all": c["cost_all"][i],
                }
            )
        res["check"] = rows
    (out / "corrected_costs.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="check")
    ap.add_argument("--check", nargs="*", default=[])
    ap.add_argument("--prev", nargs="*", default=[])
    ap.add_argument("--pos0")
    args = ap.parse_args()
    if args.stages == "table":
        res = table(args.prev, args.pos0, Path(args.out))
        for b, v in res["bits"].items():
            s = np.array(v["pos0_term_share"], np.float64)
            print(f"bits {b}: pos0 term under 5% of the cost for {np.nanmean(s < 0.05):.3f} of matrices")
        for row in res.get("check", []):
            print(row)
        return
    sa.run(args, {"check": stage_check}, "STEP 2 CHECK DONE")


if __name__ == "__main__":
    main()
