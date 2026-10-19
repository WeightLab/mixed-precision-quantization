"""Session B of round 1 (protocol research/SESSION_B_PROTOCOL.md, predictions in PREDICTIONS.md § Session B): baselines
and the questions left by session A and its review, on the same harness (scripts/session_a.py: two fp32 copies, TF32
off, evals.jsonl, resumable by key).

Inputs precomputed by scripts/prep_baselines.py: llama.cpp arms (``--llama-manifest``), GPTQ matrices (``--gptq-dir``).
Session A's records (``--prev``) are read, never written; its single-matrix costs (bg16 at 2/3/4 bits) are reused.

Stages (``--stages``, in this order):
  b0  cross-session check: uniform RTN 4 (full and probe sets) must equal session A's per-sequence values exactly.
  b1  uniform RTN g128 at 5 and 6 bits, full and probe sets.
  b2  baselines, full sets: GPTQ uniform 2/3/4 (and probe sets); llama.cpp arms as dequantized by gguf-py, with their
      own q8_0 embedding.
  b3  within-matrix deciles at 3 bits, rest BF16, ranked by P1 at 3 bits (rows, cols, MLP hidden), 3 random-10% controls
      per kind; probe sets.
  b4  superadditivity: random sets of 20, 50, 100 matrices at 3 bits and at 2 bits, rest BF16, 3 seeds; probe sets.
  b5  single matrices from BF16 at 5 and 6 bits (all 196); probe sets.
  b6  cost generalisation: 30 most sensitive (bg16, 3 bits) + 30 random matrices at 3 and 4 bits from BF16 on 64
      sequences per probe domain.
  b7  4-bit background: 40 most sensitive + 20 random matrices at 3 and 6 bits from uniform RTN 4; probe sets.
  b8  allocations with measured bg16 costs (2-6 bits measured, 16 = 0), full sets: matrix level at B3 {4,3,2},
      {5,4,3,2}, {16,4,3,2}; at B4 {6,4,3}, {5,4,3}, {6,5,4,3}; at the llama.cpp Q4_K_M-imatrix size {6,5,4,3};
      GPTQ versions where every width exists; unit level (MLP hidden + KV groups) at B3 {4,3}, {5,4,3} and B4 {5,4,3}
      with 2 random controls each; 2 random controls for the matrix-level B3 {5,4,3,2} and B4 {6,4,3}. Each arm records
      the additive model's predicted KL.
  bpw byte-exact container sizes of the b8 matrix-level RTN allocations and of uniform 5/6.

Usage: see pod/run_session_b.sh.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_a as sa

from mpq import alloc, data

EMB = sa.EMB
PROBE = ("C1p", "C2")
log = sa.log
GPTQ_WIDTHS = (2, 3, 4, 6, 8)


def prev_records(path) -> dict:
    out = {}
    for line in (Path(path) / "evals.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["key"]] = r
    return out


def mean_probe(r) -> float:
    return float(np.mean([r["domains"][d]["mean_kl"] for d in PROBE]))


def recs(S) -> dict:
    return {**S.prev, **S.rec.done}


def singles16(S, b: int) -> dict[str, float]:
    """bg16 single-matrix ΔKL (probe sets, mean of the two domains): session A at 2/3/4 bits, b5 at 5/6 bits."""
    R = recs(S)
    if b in (2, 3, 4):
        base, fmt = "s2/bg16", "s2/bg16/{m}/{b}"
    else:
        base, fmt = "b5/bg16", "b5/bg16/{m}/{b}"
    z = mean_probe(R[base])
    return {m: mean_probe(R[fmt.format(m=m, b=b)]) - z for m in S.W.linears}


def file_plan(lin, d: Path, label: str, emb_file: Path | None) -> dict:
    p = {m: {"file": str(d / f"{m}.npy"), "label": label} for m in lin}
    p[EMB] = {"file": str(emb_file), "label": label} if emb_file else {"bits": 8, "group": 128}
    return p


def gptq_plan(S, bits) -> dict:
    p = {
        m: {"file": str(Path(S.a.gptq_dir) / f"gptq{int(b)}" / f"{m}.npy"), "label": f"gptq{int(b)}"}
        for m, b in zip(S.W.linears, bits, strict=True)
        if int(b) != 16
    }
    p[EMB] = {"bits": 8, "group": 128}
    return p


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
            "mean_kl_b_vs_a": {d: [r["domains"][d]["mean_kl"], a["domains"][d]["mean_kl"]] for d in a["domains"]},
        }
        log(f"b0 {key}: per-sequence KL identical to session A: {same}")
    (S.out / "b0_cross_session.json").write_text(json.dumps(out, indent=1) + "\n")


# ------------------------------------------------------------------------------------------------------------- b1
def stage_b1(S):
    lin = S.W.linears
    for b in (5, 6):
        S.evaluate(f"b1/uniform{b}", "b1", sa.uniform_plan(lin, b), "full")
        S.evaluate(f"b1/uniform{b}@probe", "b1", sa.uniform_plan(lin, b), "probe")


# ------------------------------------------------------------------------------------------------------------- b2
def stage_b2(S):
    lin = S.W.linears
    if S.a.gptq_dir and Path(S.a.gptq_dir).exists():
        for b in (4, 3, 2):
            p = gptq_plan(S, [b] * len(lin))
            S.evaluate(f"b2/gptq/uniform{b}", "b2", p, "full")
            S.evaluate(f"b2/gptq/uniform{b}@probe", "b2", p, "probe")
    else:
        log(f"SKIP GPTQ arms: {S.a.gptq_dir} not present")
    if S.a.llama_manifest and Path(S.a.llama_manifest).exists():
        man = json.loads(Path(S.a.llama_manifest).read_text())
        for arm, v in man["arms"].items():
            d = Path(v["dir"])
            S.evaluate(
                f"b2/llama/{arm}", "b2", file_plan(lin, d, arm, d / f"{EMB}.npy"), "full", extra={"bpw": v["bpw"]}
            )
    else:
        log(f"SKIP llama.cpp arms: manifest {S.a.llama_manifest} not present")


# ------------------------------------------------------------------------------------------------------------- b3
def stage_b3(S):
    P = sa.load_proxies(S.a.proxies)
    base16 = sa.uniform_plan(S.W.linears, 16)
    for kind in ("row", "col", "hidden"):
        owners = sa.decile_units(S, P, kind, key="units")
        for d in range(10):
            plan = dict(base16)
            for owner, sc in owners:
                rank = np.argsort(np.argsort(sc, kind="stable"), kind="stable")  # 0 = least sensitive
                bits = np.where(rank * 10 // len(sc) == d, 3, 16)
                if (bits == 3).any():
                    plan.update(sa.unit_plan(kind, owner, bits))
            S.evaluate(f"b3/{kind}/decile{d}", "b3", plan, "probe")
        for seed in range(3):
            rng = np.random.default_rng(seed)
            plan = dict(base16)
            for owner, sc in owners:
                bits = np.full(len(sc), 16)
                bits[rng.permutation(len(sc))[: max(1, len(sc) // 10)]] = 3
                plan.update(sa.unit_plan(kind, owner, bits))
            S.evaluate(f"b3/{kind}/random10_{seed}", "b3", plan, "probe")


# ------------------------------------------------------------------------------------------------------------- b4
def stage_b4(S):
    lin = S.W.linears
    base16 = sa.uniform_plan(lin, 16)
    rng = np.random.default_rng(2468)
    sets = {
        f"k{k}_s{sd}": [lin[i] for i in rng.choice(len(lin), min(k, len(lin)), replace=False)]
        for k in (20, 50, 100)
        for sd in range(3)
    }
    (S.out / "b4_sets.json").write_text(json.dumps(sets, indent=1) + "\n")
    for b in (3, 2):
        d = singles16(S, b)
        for name, ms in sets.items():
            plan = {**base16, **{m: {"bits": b, "group": 128} for m in ms}}
            S.evaluate(
                f"b4/b{b}/{name}",
                "b4",
                plan,
                "probe",
                extra={"members": ms, "sum_singles": float(sum(d[m] for m in ms))},
            )


# ------------------------------------------------------------------------------------------------------------- b5
def stage_b5(S):
    lin = S.W.linears
    S.W.fill([5, 6])
    base16 = sa.uniform_plan(lin, 16)
    S.evaluate("b5/bg16", "b5", base16, "probe")
    for i, m in enumerate(lin):
        for b in (5, 6):
            S.evaluate(f"b5/bg16/{m}/{b}", "b5", {**base16, m: {"bits": b, "group": 128}}, "probe")
        if i % 50 == 49:
            S.evaluate(f"b5/bg16/repeat{i}", "b5", base16, "probe")


# ------------------------------------------------------------------------------------------------------------- b6
def stage_b6(S):
    lin = S.W.linears
    a = S.a
    S.sets["probe64"] = {d: np.ascontiguousarray(data.load_set(d, a.data_tag)[:64, : a.seq]) for d in PROBE}
    d3 = singles16(S, 3)
    top = sorted(lin, key=d3.get, reverse=True)[:30]
    rest = [m for m in lin if m not in top]
    rnd = [rest[i] for i in np.random.default_rng(1357).choice(len(rest), min(30, len(rest)), replace=False)]
    (S.out / "b6_matrices.json").write_text(json.dumps({"top30": top, "random30": rnd}, indent=1) + "\n")
    base16 = sa.uniform_plan(lin, 16)
    S.evaluate("b6/bg16", "b6", base16, "probe64")
    for m in [*top, *rnd]:
        for b in (3, 4):
            S.evaluate(f"b6/bg16/{m}/{b}", "b6", {**base16, m: {"bits": b, "group": 128}}, "probe64")


# ------------------------------------------------------------------------------------------------------------- b7
def stage_b7(S):
    lin = S.W.linears
    d3 = singles16(S, 3)
    top = sorted(lin, key=d3.get, reverse=True)[:40]
    rest = [m for m in lin if m not in top]
    rnd = [rest[i] for i in np.random.default_rng(97531).choice(len(rest), min(20, len(rest)), replace=False)]
    (S.out / "b7_matrices.json").write_text(json.dumps({"top40": top, "random20": rnd}, indent=1) + "\n")
    base4 = sa.uniform_plan(lin, 4)
    S.evaluate("b7/bg4", "b7", base4, "probe")
    for m in [*top, *rnd]:
        for b in (3, 6):
            S.evaluate(f"b7/bg4/{m}/{b}", "b7", {**base4, m: {"bits": b, "group": 128}}, "probe")


# ------------------------------------------------------------------------------------------------------------- b8
def cost16(S, tiers) -> np.ndarray:
    """Measured bg16 costs (session A 2/3/4, b5 5/6; 16 bits = 0) for every tier width; any other width raises."""
    out = np.zeros((len(S.W.linears), len(tiers)))
    for j, b in enumerate(tiers):
        if b == 16:
            continue
        if b not in (2, 3, 4, 5, 6):
            raise KeyError(f"width {b} has no measured bg16 cost")
        d = singles16(S, b)
        out[:, j] = [d[m] for m in S.W.linears]
    return out


def predicted(S, total_cost: float) -> float:
    """Additive model: KL(all BF16 + RTN8 embedding, probe sets) + Σ single costs."""
    return mean_probe(recs(S)["s2/bg16"]) + total_cost


def budgets(S) -> dict[str, float]:
    out = {"B3": sa.budget_bits(S, 3), "B4": sa.budget_bits(S, 4)}
    if S.a.llama_manifest and Path(S.a.llama_manifest).exists():
        man = json.loads(Path(S.a.llama_manifest).read_text())
        if "Q4_K_M-imat" in man["arms"]:
            out["Q4_K_M-imat"] = float(man["arms"]["Q4_K_M-imat"]["bpw"]["bpw_nonemb"]) * S.n_lin
    return out


MATRIX_CONFIGS = {
    "B3": [(4, 3, 2), (5, 4, 3, 2), (16, 4, 3, 2)],
    "B4": [(6, 4, 3), (5, 4, 3), (6, 5, 4, 3)],
    "Q4_K_M-imat": [(6, 5, 4, 3)],
}
RANDOM_FOR = {("B3", (5, 4, 3, 2)), ("B4", (6, 4, 3))}
UNIT_CONFIGS = {"B3": [(4, 3), (5, 4, 3)], "B4": [(5, 4, 3)]}


def stage_b8(S):
    lin = S.W.linears
    n = np.array([S.W.n[m] for m in lin], np.float64)
    tol = alloc.bpw_tolerance(int(n.sum()), 0.01)
    S.W.fill([3, 4, 5, 6])
    record = {}
    unif_pred = {B: predicted(S, sum(singles16(S, B).values())) for B in (3, 4)}
    for bname, budget in budgets(S).items():
        for tiers in MATRIX_CONFIGS.get(bname, []):
            Cs = cost16(S, tiers)
            C = alloc.size_table(n, tiers)
            key = f"b8/{bname}/t{'-'.join(map(str, tiers))}"
            try:
                a = alloc.allocate(Cs, C, budget, tiers)
            except alloc.Infeasible as e:
                record[key] = f"infeasible: {e}"
                log(f"{key}: {e}")
                continue
            pk = predicted(S, a.objective)
            record[key] = {
                "bits": a.bits.tolist(),
                "objective": a.objective,
                "predicted_probe_kl": pk,
                "uniform_predicted_probe_kl": unif_pred.get(int(bname[1]) if bname in ("B3", "B4") else 0),
                "size_bits": a.size_bits,
                "budget_bits": budget,
            }
            if len(set(a.bits.tolist())) == 1:
                log(f"{key}: allocation is uniform ({a.bits[0]} bits)")
                continue
            ex = {"size_bits": a.size_bits, "predicted_probe_kl": pk}
            S.evaluate(key + "/sens", "b8", sa.alloc_plan(S, a), "full", extra=ex)
            S.evaluate(key + "/sens@probe", "b8", sa.alloc_plan(S, a), "probe", extra=ex)
            if {int(b) for b in a.bits} <= set(GPTQ_WIDTHS) | {16} and S.a.gptq_dir and Path(S.a.gptq_dir).exists():
                S.evaluate(key + "/gptq", "b8", gptq_plan(S, a.bits), "full", extra=ex)
            if (bname, tiers) in RANDOM_FOR:
                for sd in range(2):
                    try:
                        ra = alloc.random_alloc(a, C, n, sd, tol, S=Cs)
                    except alloc.Infeasible as e:
                        record[f"{key}/random{sd}"] = f"infeasible: {e}"
                        continue
                    record[f"{key}/random{sd}"] = {"bits": ra.bits.tolist(), "size_bits": ra.size_bits}
                    S.evaluate(
                        f"{key}/random{sd}", "b8", sa.alloc_plan(S, ra), "full", extra={"size_bits": ra.size_bits}
                    )
        for tiers in UNIT_CONFIGS.get(bname, []):
            units_alloc(S, bname, budget, tiers, record)
    (S.out / "b8_allocations.json").write_text(json.dumps(record, indent=1) + "\n")


def units_alloc(S, bname: str, budget: float, tiers, record: dict) -> None:
    """Unit-level allocation (MLP hidden units + KV groups) as session A's s4 units, with tiers from 2-5 bits. Unit
    costs: P1 of the unit at 2/3/4 bits scaled per layer group so that the group sums to the measured bg16 singles of
    its matrices; 5 bits: the scaled 4-bit cost / 4 (the 4^-Δb rule, which holds between measured widths, review §12)."""
    from mpq.proxies import layer_units

    P = sa.load_proxies(S.a.proxies)
    lin = S.W.linears
    sub = {m: v for m, v in P.items() if m in set(lin)}
    meas = {b: singles16(S, b) for b in (2, 3, 4)}
    units, owners = [], []
    for kind in ("hidden", "kvgroup"):
        per_b = {b: layer_units(sub, kind, {2: "units_b2", 3: "units", 4: "units_b4"}[b]) for b in (2, 3, 4)}
        for layer in per_b[3]:
            mats = [m for m in lin if m.startswith(layer + ".") and (("mlp" in m) == (kind == "hidden"))]
            sc = {}
            for b in (2, 3, 4):
                u = np.asarray(per_b[b][layer])
                sc[b] = u * sum(meas[b][m] for m in mats) / max(u.sum(), 1e-30)
            w_per_unit = sum(S.W.n[m] for m in mats) // len(sc[3])
            for j in range(len(sc[3])):
                units.append((sc[2][j], sc[3][j], sc[4][j], sc[4][j] / 4.0, w_per_unit))
                owners.append((kind, layer, j, len(sc[3])))
    U = np.array(units)
    n = U[:, 4]
    Ssens = np.stack([U[:, (2, 3, 4, 5).index(b)] for b in tiers], 1)
    C = alloc.size_table(n, tiers)
    key = f"b8/{bname}/units/t{'-'.join(map(str, tiers))}"
    try:
        a = alloc.allocate(Ssens, C, budget, tiers, method="greedy", map_units=len(n))
    except alloc.Infeasible as e:
        record[key] = f"infeasible: {e}"
        return
    record[key] = {
        "objective": a.objective,
        "predicted_probe_kl": predicted(S, a.objective),
        "size_bits": a.size_bits,
        "overhead_bits": a.overhead_bits,
    }
    if len(set(a.bits.tolist())) == 1:
        log(f"{key}: uniform, skipped")
        return
    tol = alloc.bpw_tolerance(int(n.sum()), 0.01)
    arms = [("sens", a)]
    for sd in range(2):
        try:
            arms.append((f"random{sd}", alloc.random_alloc(a, C, n, sd, tol)))
        except alloc.Infeasible as e:
            record[f"{key}/random{sd}"] = f"infeasible: {e}"
    for name, al in arms:
        plan = {EMB: {"bits": 8, "group": 128}}
        by = {}
        for (kind, layer, j, k), b in zip(owners, al.bits, strict=True):
            by.setdefault((kind, layer), np.zeros(k, np.int64))[j] = b
        for (kind, layer), bits in by.items():
            plan.update(sa.unit_plan(kind, layer, bits))
        S.evaluate(f"{key}/{name}", "b8", plan, "full", extra={"size_bits": al.size_bits, "map_bits": al.overhead_bits})
        record[f"{key}/{name}"] = {
            "size_bits": al.size_bits,
            "bits_hist": np.unique(al.bits, return_counts=True)[1].tolist(),
        }


def stage_bpw(S):
    """Container sizes of uniform 2-8 bits and of the b8 matrix-level RTN allocations."""
    sa.stage_bpw(
        S, record_file="b8_allocations.json", prefix="b8/", out_name="bpw.json", uniform_bits=(2, 3, 4, 5, 6, 8)
    )


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="b0,b1,b2,b3,b4,b5,b6,b7,b8,bpw")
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
    fns = {
        "b0": stage_b0,
        "b1": stage_b1,
        "b2": stage_b2,
        "b3": stage_b3,
        "b4": stage_b4,
        "b5": stage_b5,
        "b6": stage_b6,
        "b7": stage_b7,
        "b8": stage_b8,
        "bpw": stage_bpw,
    }
    sa.run(args, fns, "SESSION B DONE")


if __name__ == "__main__":
    main()
