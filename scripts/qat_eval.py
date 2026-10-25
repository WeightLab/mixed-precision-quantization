"""QAT pilot evaluation (research/QAT_PLAN.md): harness KL (positions 1-510) of every linear at the tuned Q4_K tensors
(``--qat-dir``, from scripts/qat_blockwise.py) against every linear at llama.cpp's Q4_K_S-imat-pure tensors (session
G's tier; session K's ``k/pure/40``), embedding RTN 8 in both, on the probe sets and on E1, E2, E3 (blocks of 32 as
session K).

With ``--plan`` and ``--arm`` (a session L arm): the arm as planned (``q/<arm>``, llama.cpp's tier tensors and the
arm's embedding) against the same arm with the tuned tensors (``q/<arm>-qat``, every linear from ``--qat-dir``, which
holds the frozen ones too), same embedding.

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
    """Every linear from qat_dir; the embedding RTN 8 as session K's pure arms."""
    p = {m: {"file": str(qat_dir / f"{m}.npy"), "label": "qat"} for m in lin}
    p[sa.EMB] = {"bits": 8, "group": 128}
    return p


def arm_plans(lin, v: dict, qat_dir: Path, work: Path, arms_dir: Path) -> tuple[dict, dict]:
    """(the session L arm as planned, the same arm with every linear from qat_dir), with the arm's embedding."""
    import session_l as sl

    base = sl.arm_plan(lin, v, work, arms_dir)
    q = {m: {"file": str(qat_dir / f"{m}.npy"), "label": "qat"} for m in lin}
    return base, sl.with_emb(q, base.get(sa.EMB))


def stage_eval(S):
    lin = S.W.linears
    missing = [m for m in lin if not (S.qat_dir / f"{m}.npy").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} tuned tensors missing, first {missing[0]}")
    if S.a.plan:
        import json

        v = json.loads(Path(S.a.plan).read_text())["arms"][S.a.arm]
        b, q = arm_plans(lin, v, S.qat_dir, Path(S.a.work), S.arms_dir)
        plans = {f"q/{S.a.arm}": b, f"q/{S.a.arm}-qat": q}
    else:
        t = S.a.pure_tier
        plans = {
            f"q/pure/{t}": sg._plan_dict(lin, [t] * len(lin), S.arms_dir),
            f"q/pure/{t}-qat": qat_plan(lin, S.qat_dir),
        }
    for key, p in plans.items():
        S.evaluate(key, "eval", p, "probe")
    k.heldout(S, plans)


STAGES = {"eval": stage_eval}


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="eval")
    ap.add_argument("--arms-dir", required=True)
    ap.add_argument("--qat-dir", required=True)
    ap.add_argument("--pure-tier", type=int, default=40, help="without --plan: every linear at this tier (40, 50)")
    ap.add_argument("--plan")
    ap.add_argument("--arm")
    ap.add_argument("--work", default="work/session_l")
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
