"""Session M (research/SESSION_M_PLAN.md; predictions PREDICTIONS.md § Session M): the comparison of session L and the
QAT runs redone with a mixed calibration set (C3: English, Catalan, code) for both sides, llama.cpp's imatrix and our
tuning. The tier files and llama.cpp's own files are scripts/prep_m.py's (``--arms-dir work/llamacpp_m3``).

  refs       llama.cpp's default-embedding Q6_K, Q5_K_M, Q4_K_M with the C3 imatrix, own embedding, on the probe sets
             and on E1, E2, E3 (``l/ref/<file>``, as session L).
  gguf-plan  (no model) ``m_gguf_plan.json``: session L's ``l/Q4_K_M-def/k-only/emb`` allocation (or ``--arms``,
             each keyed ``m/<arm>``; file name ``--gguf-out``) built from the C3 tier files, for
             scripts/session_h.py (h0 with ``--imatrix``, h1), the source of the tuned file.

    python scripts/session_m.py --stages refs --out results/desktop/session_m --arms-dir work/llamacpp_m3 \
        --machine desktop --device cuda --ref-cache --pos-chunk 128 --batch 1 --workers 1
    python scripts/session_m.py --stages gguf-plan --out results/desktop/session_m
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep_m
import session_a as sa
import session_b as sb
import session_k as k
import session_l as sl

ARM = "l/Q4_K_M-def/k-only/emb"
M_KEY = "m/" + ARM  # the same allocation from the C3 tier files


def ref_plans(lin, arms_dir: Path) -> dict:
    return {sl.ref_key(f): sb.file_plan(lin, arms_dir / f, f, arms_dir / f / f"{sl.EMB}.npy") for f in prep_m.DEFEMB}


def stage_refs(S):
    plans = ref_plans(S.W.linears, S.arms_dir)
    for key, p in plans.items():
        S.evaluate(key, "refs", p, "probe")
    k.heldout(S, plans)


def gguf_plan(P: dict, work: Path, arms_dir: Path, arms: tuple[str, ...] = (ARM,)) -> dict:
    out = {}
    for arm in arms:
        v = dict(P["arms"][arm])
        v["embedding_file"] = (
            None if v["embedding_tier"] == sl.EXACT else str(sl.emb_file(work, arms_dir, v["embedding_tier"]))
        )
        v.pop("same_as", None)
        out["m/" + arm] = v
    return {"source": "l_plan.json (session L), tiers from the C3 tier files", "arms": out}


STAGES = {"refs": stage_refs}


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="refs")
    ap.add_argument("--arms-dir", default="work/llamacpp_m3")
    ap.add_argument("--l-plan", default="results/desktop/session_l/l_plan.json")
    ap.add_argument("--work", default="work/session_l")
    ap.add_argument("--arms", nargs="+", default=[ARM], help="gguf-plan: session L arms (key m/<arm>)")
    ap.add_argument("--gguf-out", default="m_gguf_plan.json", help="gguf-plan: file name in --out")
    args = ap.parse_args()
    out = Path(args.out)
    if args.stages == "gguf-plan":
        out.mkdir(parents=True, exist_ok=True)
        G = gguf_plan(json.loads(Path(args.l_plan).read_text()), Path(args.work), Path("work/llamacpp_f"), args.arms)
        (out / args.gguf_out).write_text(json.dumps(G, indent=1) + "\n")
        print({x: v["counts"] for x, v in G["arms"].items()})
        return
    orig_init = sa.Session.__init__

    def init(self, a):
        orig_init(self, a)
        self.arms_dir = Path(a.arms_dir)

    sa.Session.__init__ = init
    sa.run(args, STAGES, "SESSION M DONE")


if __name__ == "__main__":
    main()
