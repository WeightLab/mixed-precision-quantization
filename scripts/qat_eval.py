"""QAT pilot evaluation (research/QAT_PLAN.md): harness KL (positions 1-510) of every linear at the tuned Q4_K tensors
(``--qat-dir``, from scripts/qat_blockwise.py) against every linear at llama.cpp's Q4_K_S-imat-pure tensors (session
G's tier; session K's ``k/pure/40``), embedding RTN 8 in both, on the probe sets and on E1, E2, E3 (blocks of 32 as
session K).

    python scripts/qat_eval.py --stages eval --out results/desktop/qat/run1 --arms-dir work/llamacpp_f \
        --qat-dir work/qat/q4k --machine desktop --device cuda --ref-cache --pos-chunk 128 --batch 1 --workers 1
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_a as sa
import session_g as sg
import session_k as k

BASE_KEY = "q/pure/40"
QAT_KEY = "q/pure/40-qat"


def qat_plan(lin, qat_dir: Path) -> dict:
    p = {m: {"file": str(qat_dir / f"{m}.npy"), "label": "q4k-qat"} for m in lin}
    p[sa.EMB] = {"bits": 8, "group": 128}
    return p


def stage_eval(S):
    lin = S.W.linears
    missing = [m for m in lin if not (S.qat_dir / f"{m}.npy").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} tuned tensors missing, first {missing[0]}")
    plans = {BASE_KEY: sg._plan_dict(lin, [40] * len(lin), S.arms_dir), QAT_KEY: qat_plan(lin, S.qat_dir)}
    for key, p in plans.items():
        S.evaluate(key, "eval", p, "probe")
    k.heldout(S, plans)


STAGES = {"eval": stage_eval}


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="eval")
    ap.add_argument("--arms-dir", required=True)
    ap.add_argument("--qat-dir", required=True)
    args = ap.parse_args()
    orig_init = sa.Session.__init__

    def init(self, a):
        orig_init(self, a)
        self.arms_dir = Path(a.arms_dir)
        self.qat_dir = Path(a.qat_dir)

    sa.Session.__init__ = init
    sa.run(args, STAGES, "QAT EVAL DONE")


if __name__ == "__main__":
    main()
