"""Session TA (research/TUNE_AFTER_PLACEMENT_PLAN.md): types and placement chosen first, then the chosen file tuned as a
whole. Session PT's six eqtime arms over the imatrix tiers (Qwen3-1.7B) are rebuilt, each tuned block-wise like
llama.cpp's mixes in session AQ, and scored against the tuned mix of the same reference (same time: the arm's types and
-ngl are unchanged, so its time is session PT's).

    python scripts/tune_after.py jobs    <out dir>                          # jobs_ta.txt
    python scripts/tune_after.py analyze <TA run dir> <PT eval dir> <AQ run dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement_step2 as p2

# session PT's eqtime arms over the imatrix tiers: arm -> (file, pquant arguments, reference mix)
ARMS = {
    "eqtime_imat_Q4_K_M_0.5GB": ("pa_00", "q5_k q4_k", "Q4_K_M"),
    "eqtime_imat_Q4_K_M_1.0GB": ("pa_02", "q5_k q4_k", "Q4_K_M"),
    "eqtime_imat_Q5_K_M_0.5GB": ("pa_04", "q5_k q5_k", "Q5_K_M"),
    "eqtime_imat_Q5_K_M_1.0GB": ("pa_06", "q5_k q5_k", "Q5_K_M"),
    "eqtime_imat_Q6_K_0.5GB": ("pa_08", "q6_k q6_k", "Q6_K"),
    "eqtime_imat_Q6_K_1.0GB": ("pa_10", "q6_k q6_k", "Q6_K"),
}
CONTROLS = ("pa_00", "pa_08")  # untuned, rebuilt: their KLD must equal session PT's
EVAL = ("C1p", "C2", "E1", "E2", "E3")
HELD = ("E1", "E2", "E3")


def jobs(out: Path) -> list[str]:
    """Model, texts and base logits as session AQ (the imatrix file is copied in, not recomputed); per arm: the file,
    its tuning, the tuned file and its KLD; the controls' KLD before their tuning."""
    j = ["fetch", "convert", "texts", "tokcheck"] + [f"base {t}" for t in EVAL]
    for f, q, _ in ARMS.values():
        j.append(f"pquant {f} {q} {f}.types.txt C3")
        if f in CONTROLS:
            j += [f"kld {f} {t}" for t in EVAL]
        j += [
            f"qat {f}-tuned {f} C3",
            f"qatgguf {f}-tuned {f}",
            f"rmqat {f}-tuned",
        ]
        j += [f"kld {f}-tuned {t}" for t in EVAL]
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobs_ta.txt").write_text("\n".join(j) + "\n")
    return j


def analyze(ta: Path, pt: Path, aq: Path) -> dict:
    """Per arm and text: tuned arm / untuned arm (session PT's file), tuned arm / tuned mix (session AQ's), untuned arm
    / untuned mix (session PT's result, for comparison); means over the held-out texts E1-E3; block 2's record."""
    kld = lambda d, f, t: p2.parse_kld(d / f"kld_{f}_{t}.log")
    pt_rows = json.loads((pt / "analysis_pt.json").read_text())["rows"]
    rows = {}
    for arm, (f, _, mix) in ARMS.items():
        if not (ta / f"kld_{f}-tuned_C1p.log").exists():
            continue
        r = {"file": f, "mix": mix, "time_over_ref": pt_rows[arm]["time_over_ref"]}
        for key, num, den in (
            ("tuned_over_untuned", (ta, f"{f}-tuned"), (pt, f)),
            ("tuned_over_tuned_mix", (ta, f"{f}-tuned"), (aq, f"{mix}-C3-tuned")),
            ("untuned_over_mix", (pt, f), (aq, f"{mix}-C3")),
        ):
            r[key] = {t: kld(*num, t) / kld(*den, t) for t in EVAL}
            r[key + "_E_mean"] = float(np.mean([r[key][t] for t in HELD]))
        r["kld"] = {t: kld(ta, f"{f}-tuned", t) for t in EVAL}
        blocks = ta / f"qat_{f}-tuned" / "blocks.jsonl"
        if blocks.exists():
            recs = [json.loads(x) for x in blocks.read_text().splitlines() if x.strip()]
            b2 = next(x for x in recs if x["block"] == 2)
            r["block2_kept_epoch"] = b2["kept_epoch"]
            r["minutes"] = sum(x["seconds"] for x in recs) / 60
        rows[arm] = r
    controls = {}
    for f in CONTROLS:
        if (ta / f"kld_{f}_C1p.log").exists():
            controls[f] = {t: [kld(ta, f, t), kld(pt, f, t)] for t in EVAL}
    res = {"rows": rows, "controls": controls}
    (ta / "analysis_ta.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def main():
    cmd, *args = sys.argv[1:]
    if cmd == "jobs":
        print(len(jobs(Path(args[0]))), "jobs")
    elif cmd == "analyze":
        res = analyze(*(Path(a) for a in args))
        for arm, r in res["rows"].items():
            print(
                f"{arm:26s} tuned/untuned {r['tuned_over_untuned_E_mean']:.3f}  "
                f"tuned/tuned mix {r['tuned_over_tuned_mix_E_mean']:.3f}  "
                f"(untuned/mix {r['untuned_over_mix_E_mean']:.3f})  time {r['time_over_ref']:.3f}  "
                f"block 2 kept epoch {r.get('block2_kept_epoch')}"
            )
        for f, c in res["controls"].items():
            print(f, "rebuilt / PT:", {t: v[0] / v[1] for t, v in c.items()})
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
