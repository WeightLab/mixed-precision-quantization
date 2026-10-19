"""Session B of round 1 (protocol in research/SESSION_B_PROTOCOL.md): baselines and the cost-model questions left by
session A, on the same harness (scripts/session_a.py: two fp32 copies, TF32 off, evals.jsonl, resumable).

Inputs precomputed by scripts/prep_baselines.py: llama.cpp arms (``--llama-manifest``), GPTQ matrices (``--gptq-dir``).
Session A's records (``--prev``) are read, never written: its single-matrix costs (bg16 at 2/3/4 bits) are reused.

Stages (``--stages``, in this order):
  b0  cross-session check: uniform RTN 4 on the full and probe sets must equal session A's values exactly.
  b1  baselines on the full sets: llama.cpp arms (as dequantized by gguf-py, their own q8_0 embedding); GPTQ uniform
      2/3/4 bits g128 (embedding RTN 8 as every arm of ours).
  b2  2-bit interaction: the k least sensitive matrices per weight (session A, bg16, 2 bits) at 2 bits, k = 10, 20,
      40, 80, 120, rest BF16 and rest RTN 4; random sets of 40 and 80 (2 seeds); probe sets.
  b3  measured costs: single matrices from BF16 at 5, 6, 8 bits; from a uniform-4 background at 3 and 6 bits.
  b4  matrix-level allocations with measured costs (no estimated width) at B4 and at the non-embedding bpw of
      llama.cpp Q3_K_M / Q4_K_M with imatrix; RTN and, where every width exists, GPTQ; random x 2 controls.
  bpw byte-exact container sizes of the b4 RTN allocations.

Usage: see pod/run_session_b.sh.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_a as sa

from mpq import alloc

EMB = sa.EMB
PROBE = ("C1p", "C2")
log = sa.log


def prev_records(path) -> dict:
    out = {}
    p = Path(path) / "evals.jsonl"
    for line in p.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["key"]] = r
    return out


def mean_probe(r) -> float:
    return float(np.mean([r["domains"][d]["mean_kl"] for d in PROBE]))


def delta(recs: dict, base_key: str, key_fmt: str, lin, b) -> dict:
    """Mean probe ΔKL of each single-matrix record against its background."""
    base = mean_probe(recs[base_key])
    return {m: mean_probe(recs[key_fmt.format(m=m, b=b)]) - base for m in lin}


def all_records(S) -> dict:
    return {**S.prev, **S.rec.done}


# ------------------------------------------------------------------------------------------------------------- b0
def stage_b0(S):
    lin = S.W.linears
    out = {}
    for which, key in (("full", "s1/uniform4"), ("probe", "s1/uniform4@probe")):
        r = S.evaluate(f"b0/{key.split('/')[1]}", "b0", sa.uniform_plan(lin, 4), which)
        a = S.prev[key]
        same = all(r["domains"][d]["kl_seq"] == a["domains"][d]["kl_seq"] for d in a["domains"])
        out[key] = {
            "identical_kl_seq": same,
            **{d: (r["domains"][d]["mean_kl"], a["domains"][d]["mean_kl"]) for d in a["domains"]},
        }
        log(f"b0 {key}: per-sequence KL identical to session A: {same}")
    (S.out / "b0_cross_session.json").write_text(json.dumps(out, indent=1) + "\n")


# ------------------------------------------------------------------------------------------------------------- b1
def file_plan(lin, d: Path, label: str, emb_file: Path | None) -> dict:
    p = {m: {"file": str(d / f"{m}.npy"), "label": label} for m in lin}
    p[EMB] = {"file": str(emb_file), "label": label} if emb_file else {"bits": 8, "group": 128}
    return p


def stage_b1(S):
    lin = S.W.linears
    if S.a.llama_manifest and Path(S.a.llama_manifest).exists():
        man = json.loads(Path(S.a.llama_manifest).read_text())
        for arm, v in man["arms"].items():
            d = Path(v["dir"])
            S.evaluate(
                f"b1/llama/{arm}", "b1", file_plan(lin, d, arm, d / f"{EMB}.npy"), "full", extra={"bpw": v["bpw"]}
            )
    else:
        log(f"SKIP llama.cpp arms: manifest {S.a.llama_manifest} not present")
    if S.a.gptq_dir and Path(S.a.gptq_dir).exists():
        for b in (4, 3, 2):
            d = Path(S.a.gptq_dir) / f"gptq{b}"
            S.evaluate(f"b1/gptq/uniform{b}", "b1", file_plan(lin, d, f"gptq{b}", None), "full")
            S.evaluate(f"b1/gptq/uniform{b}@probe", "b1", file_plan(lin, d, f"gptq{b}", None), "probe")
    else:
        log(f"SKIP GPTQ arms: {S.a.gptq_dir} not present")


# ------------------------------------------------------------------------------------------------------------- b2
def stage_b2(S):
    lin = S.W.linears
    S.W.fill([2, 4])
    d2 = delta(S.prev, "s2/bg16", "s2/bg16/{m}/{b}", lin, 2)
    order = sorted(lin, key=lambda m: d2[m] / S.W.n[m])
    sets = {f"low{k}": order[:k] for k in (10, 20, 40, 80, 120)}
    rng = np.random.default_rng(4321)
    for k in (40, 80):
        for sd in range(2):
            sets[f"rand{k}_{sd}"] = [lin[i] for i in rng.choice(len(lin), k, replace=False)]
    (S.out / "b2_sets.json").write_text(json.dumps(sets, indent=1) + "\n")
    for bgb in (16, 4):
        base = sa.uniform_plan(lin, bgb)
        S.evaluate(f"b2/bg{bgb}", "b2", base, "probe")
        for name, ms in sets.items():
            plan = {**base, **{m: {"bits": 2, "group": 128} for m in ms}}
            S.evaluate(
                f"b2/bg{bgb}/{name}",
                "b2",
                plan,
                "probe",
                extra={"members": ms, "sum_singles_bg16": float(sum(d2[m] for m in ms))},
            )


# ------------------------------------------------------------------------------------------------------------- b3
def stage_b3(S):
    lin = S.W.linears
    S.W.fill([4, 5, 6, 8, 3])
    base16 = sa.uniform_plan(lin, 16)
    base4 = sa.uniform_plan(lin, 4)
    S.evaluate("b3/bg16", "b3", base16, "probe")
    S.evaluate("b3/bg4", "b3", base4, "probe")
    for i, m in enumerate(lin):
        for b in (5, 6, 8):
            S.evaluate(f"b3/bg16/{m}/{b}", "b3", {**base16, m: {"bits": b, "group": 128}}, "probe")
        for b in (3, 6):
            S.evaluate(f"b3/bg4/{m}/{b}", "b3", {**base4, m: {"bits": b, "group": 128}}, "probe")
        if i % 50 == 49:
            S.evaluate(f"b3/bg16/repeat{i}", "b3", base16, "probe")
            S.evaluate(f"b3/bg4/repeat{i}", "b3", base4, "probe")


def cost_measured(S, model: str, tiers) -> np.ndarray:
    """Per-matrix cost at each tier width, every width measured (no estimate). bg16: ΔKL from all-BF16 (session A at
    2/3/4 bits, b3 at 5/6/8, 0 at 16). bg4: ΔKL from all-RTN4 (0 at 4, b3 at 3 and 6)."""
    lin = S.W.linears
    R = all_records(S)
    if model == "bg16":
        src = {
            2: ("s2/bg16", "s2/bg16/{m}/{b}"),
            3: ("s2/bg16", "s2/bg16/{m}/{b}"),
            4: ("s2/bg16", "s2/bg16/{m}/{b}"),
            5: ("b3/bg16", "b3/bg16/{m}/{b}"),
            6: ("b3/bg16", "b3/bg16/{m}/{b}"),
            8: ("b3/bg16", "b3/bg16/{m}/{b}"),
        }
        fixed = {16: 0.0}
    else:
        src = {3: ("b3/bg4", "b3/bg4/{m}/{b}"), 6: ("b3/bg4", "b3/bg4/{m}/{b}")}
        fixed = {4: 0.0}
    out = np.zeros((len(lin), len(tiers)))
    for j, b in enumerate(tiers):
        if b in fixed:
            continue
        if b not in src:
            raise KeyError(f"width {b} not measured for cost model {model}")
        d = delta(R, src[b][0], src[b][1], lin, b)
        out[:, j] = [d[m] for m in lin]
    return out


# ------------------------------------------------------------------------------------------------------------- b4
GPTQ_WIDTHS = (2, 3, 4, 6, 8)


def budgets(S) -> dict[str, float]:
    out = {"B4": sa.budget_bits(S, 4)}
    if S.a.llama_manifest and Path(S.a.llama_manifest).exists():
        man = json.loads(Path(S.a.llama_manifest).read_text())
        for arm in ("Q3_K_M-imat", "Q4_K_M-imat"):
            if arm in man["arms"]:
                out[arm] = float(man["arms"][arm]["bpw"]["bpw_nonemb"]) * S.n_lin
    return out


def stage_b4(S):
    lin = S.W.linears
    n = np.array([S.W.n[m] for m in lin], np.float64)
    tol = alloc.bpw_tolerance(int(n.sum()), 0.01)
    S.W.fill([3, 4, 6])
    record = {}
    configs = [
        ("bg16", (8, 4, 3)),
        ("bg16", (6, 4, 3)),
        ("bg16", (6, 5, 4, 3)),
        ("bg16", (5, 4, 3)),
        ("bg16", (3, 4, 5, 6, 8)),
        ("bg16", (2, 3, 4, 5, 6, 8)),
        ("bg4", (6, 4, 3)),
    ]
    for bname, budget in budgets(S).items():
        for cm, tiers in configs:
            if cm == "bg4" and bname != "B4":
                continue
            tiers = tuple(sorted(tiers, reverse=True))
            Cs = cost_measured(S, cm, tiers)
            C = alloc.size_table(n, tiers)
            key = f"b4/{bname}/{cm}/t{'-'.join(map(str, tiers))}"
            try:
                a = alloc.allocate(Cs, C, budget, tiers)
            except alloc.Infeasible as e:
                record[key] = f"infeasible: {e}"
                log(f"{key}: {e}")
                continue
            record[key] = {
                "bits": a.bits.tolist(),
                "objective": a.objective,
                "size_bits": a.size_bits,
                "budget_bits": budget,
            }
            if len(set(a.bits.tolist())) == 1:
                log(f"{key}: allocation is uniform ({a.bits[0]} bits)")
                continue
            S.evaluate(key + "/sens", "b4", sa.alloc_plan(S, a), "full", extra={"size_bits": a.size_bits})
            if set(a.bits.tolist()) <= set(GPTQ_WIDTHS) and S.a.gptq_dir and Path(S.a.gptq_dir).exists():
                plan = {
                    m: {"file": str(Path(S.a.gptq_dir) / f"gptq{int(b)}" / f"{m}.npy"), "label": f"gptq{int(b)}"}
                    for m, b in zip(lin, a.bits, strict=True)
                }
                plan[EMB] = {"bits": 8, "group": 128}
                S.evaluate(key + "/gptq", "b4", plan, "full", extra={"size_bits": a.size_bits})
            if bname == "B4" and cm == "bg16" and tiers == (6, 4, 3):
                for sd in range(2):
                    try:
                        ra = alloc.random_alloc(a, C, n, sd, tol, S=Cs)
                    except alloc.Infeasible as e:
                        record[f"{key}/random{sd}"] = f"infeasible: {e}"
                        continue
                    record[f"{key}/random{sd}"] = {"bits": ra.bits.tolist(), "size_bits": ra.size_bits}
                    S.evaluate(
                        f"{key}/random{sd}", "b4", sa.alloc_plan(S, ra), "full", extra={"size_bits": ra.size_bits}
                    )
    (S.out / "b4_allocations.json").write_text(json.dumps(record, indent=1) + "\n")


def stage_bpw(S):
    """Container sizes of the uniform arms and of the b4 RTN allocations (session A's bpw stage on b4's record)."""
    sa.stage_bpw(S, record_file="b4_allocations.json", prefix="b4/", out_name="bpw.json")


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="b0,b1,b2,b3,b4,bpw")
    ap.add_argument("--prev", required=True, help="session A output dir (read only)")
    ap.add_argument("--llama-manifest")
    ap.add_argument("--gptq-dir")
    args = ap.parse_args()
    prev = prev_records(args.prev)
    orig_init = sa.Session.__init__

    def init(self, a):
        orig_init(self, a)
        self.prev = prev

    sa.Session.__init__ = init
    fns = {"b0": stage_b0, "b1": stage_b1, "b2": stage_b2, "b3": stage_b3, "b4": stage_b4, "bpw": stage_bpw}
    sa.run(args, fns, "SESSION B DONE")


if __name__ == "__main__":
    main()
