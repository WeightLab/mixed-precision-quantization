"""Session N (research/SESSION_N_PLAN.md; predictions PREDICTIONS.md § Session N): files near 4 bits per weight
overall. Two tiers below Q4_K are added to session K's (llama.cpp's IQ4_XS, 4.25 bits per weight, and Q3_K, 3.4375;
pure files with the C1 imatrix, as session G's tiers), with measured bg16 single-matrix costs; the embedding gets the
same two tiers (session L's measure). Harness KL over positions 1-510; llama.cpp KLD through scripts/session_h.py.

  prep     (CPU, llama.cpp) the pure tier files ``IQ4_XS-imat-pure``, ``Q3_K_S-imat-pure`` (every linear one type,
           embedding q8_0) and llama.cpp's own default-embedding ``Q3_K_S``, ``Q3_K_M``, ``IQ4_XS`` with the C1
           imatrix (``<name>-imat-defemb``), in ``--arms-dir``; the embedding alone at IQ4_XS and Q3_K into
           ``<work>/emb/<tier>/`` (session L's layout); each dequantized with gguf-py. ``prep_n.json``.
  measure  the bg16 base again (``n/bg16``, must equal session K's), every linear's bg16 cost at the two tiers
           (``k/bg16/<m>/<tier>``, session K's key), the pure arms (``k/pure/<tier>``), the embedding alone at the two
           tiers (``l/emb/<tier>``, session L's key); llama.cpp's three default files with their own embedding
           (``l/ref/<file>``) on the probe sets and E1, E2, E3.
  plan     (no model) ``n_plan.json``: MILP over the 196 linears and the embedding, tiers Q8_0, Q6_K, Q5_K, IQ4_XS,
           Q4_K, Q3_K, at the linear-plus-embedding size of each of llama.cpp's three files and at 4.00 bits per
           weight; each with a control whose embedding is fixed at the file's Q6_K. ``n_gguf_plan.json``.
  eval     the planned arms on the probe sets and on E1, E2, E3.

    python scripts/session_n.py --stages prep --out results/desktop/session_n --arms-dir work/llamacpp_f
    python scripts/session_n.py --stages measure --out results/desktop/session_n --arms-dir work/llamacpp_f \
        --machine desktop --device cuda --ref-cache --pos-chunk 128 --batch 1 --workers 1
    python scripts/session_n.py --stages plan --out results/desktop/session_n
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_a as sa
import session_b as sb
import session_g as sg
import session_k as k
import session_l as sl

from mpq import alloc

EMB = sa.EMB
EXACT = sg.EXACT
NEW = {42: ("IQ4_XS-imat-pure", 4.25), 30: ("Q3_K_S-imat-pure", 3.4375)}  # tier -> (directory, bits per weight)
TIERS = {**sg.TIERS, **NEW}  # 80, 60, 50, 40 (session G) + 42, 30
LIN_TIERS = (80, 60, 50, 42, 40, 30)
ALL_TIERS = (EXACT, *LIN_TIERS)
BITS = {EXACT: 16.0} | {t: v[1] for t, v in TIERS.items()}
GGML = {42: "iq4_xs", 30: "q3_k"}
STOCK = {"Q3_K_S-imat-defemb": "Q3_K_S", "Q3_K_M-imat-defemb": "Q3_K_M", "IQ4_XS-imat-defemb": "IQ4_XS"}
PURE = {"IQ4_XS-imat-pure": "IQ4_XS", "Q3_K_S-imat-pure": "Q3_K_S"}
BASE_N = "n/bg16"
WHOLE_BPW = 4.0
REF_EMB = 60  # llama.cpp's default type for this model's tied embedding below Q8_0


def plan_dict(lin, tiers, arms_dir: Path) -> dict:
    """Harness plan of a tier list over TIERS (sg._plan_dict for session G's tiers only)."""
    p = {}
    for m, t in zip(lin, tiers, strict=True):
        if t == EXACT:
            p[m] = {"bits": 16, "group": 128}
        else:
            p[m] = {"file": str(arms_dir / TIERS[t][0] / f"{m}.npy"), "label": TIERS[t][0]}
    p[EMB] = {"bits": 8, "group": 128}
    return p


def emb_spec(work: Path, arms_dir: Path, t: int) -> dict | None:
    return sl.emb_spec(work, arms_dir, t)


# ------------------------------------------------------------------------------------------------------------ prep
def linear_and_embedding_bits(types: dict) -> int:
    """Bits of a GGUF's quantized weight matrices (the blocks' linears and the token embedding); the F32 norms are
    left out (the same in every file)."""
    return 8 * sum(
        v["n_bytes"]
        for x, v in types.items()
        if x.endswith(".weight") and ("blk." in x or x == "token_embd.weight") and v["type"] != "F32"
    )


def stage_prep(a):
    import torch
    from prep_baselines import _count_types, linear_names, model_dir, save_arm

    from mpq.baselines import llamacpp as lc

    out, arms, work = Path(a.out), Path(a.arms_dir), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    logf = str(out / "llamacpp_commands.log")
    md = model_dir(a.model, None)
    keys = lc.hf_keys_from_dir(md)
    lin = linear_names(keys)
    bf16, imat = str(arms / "model-bf16.gguf"), str(arms / "imatrix-C1.gguf")
    rec = {"files": {}, "embedding": {}}
    jobs = [(n, t, True, "q8_0") for n, t in PURE.items()] + [(n, t, False, None) for n, t in STOCK.items()]
    for name, qt, pure, emb in jobs:
        path = arms / f"{name}.gguf"
        if not path.exists():
            lc.quantize(
                bf16,
                str(path),
                qt,
                imatrix_path=imat,
                pure=pure,
                embedding_type=emb,
                output_type=emb,
                threads=a.threads,
                log=logf,
            )
        types = lc.tensor_types(str(path))
        if not (arms / name / f"{EMB}.npy").exists():
            sd = lc.load_state_dict(str(path), keys)
            save_arm(arms / name, sd, [*lin, EMB])
            del sd
        rec["files"][name] = {
            "bytes": path.stat().st_size,
            "embedding_type": types["token_embd.weight"]["type"],
            "linear_and_embedding_bits": linear_and_embedding_bits(types),
            "tensor_type_counts": _count_types(types),
        }
    for t, g in GGML.items():
        path = work / f"emb_{g}.gguf"
        work.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            lc._run(
                [
                    lc.bin_path("llama-quantize"),
                    "--pure",
                    "--imatrix",
                    imat,
                    "--token-embedding-type",
                    g,
                    "--output-tensor-type",
                    g,
                    bf16,
                    str(path),
                    "Q8_0",
                    str(a.threads),
                ],
                logf,
            )
        ty = lc.tensor_types(str(path))["token_embd.weight"]
        f = sl.emb_file(work, arms, t)
        f.parent.mkdir(parents=True, exist_ok=True)
        if not f.exists():
            sd = lc.load_state_dict(str(path), keys)
            np.save(f, sd[EMB + ".weight"].to(torch.float32).numpy())
            del sd
        rec["embedding"][str(t)] = {"type": ty["type"], "n_bytes": ty["n_bytes"]}
    (out / "prep_n.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


# --------------------------------------------------------------------------------------------------------- measure
def stage_measure(S):
    lin, work = S.W.linears, S.work
    rtn8 = {EMB: {"bits": 8, "group": 128}}
    S.evaluate(BASE_N, "measure", rtn8, "probe")
    for t in NEW:
        S.evaluate(k.pure_key(t), "measure", plan_dict(lin, [t] * len(lin), S.arms_dir), "probe")
        S.evaluate(sl.emb_key(t), "measure", sl.with_emb({}, emb_spec(work, S.arms_dir, t)), "probe")
    for t in NEW:
        d = TIERS[t][0]
        for m in lin:
            S.evaluate(
                k.single_key(m, t), "measure", rtn8 | {m: {"file": str(S.arms_dir / d / f"{m}.npy"), "label": d}}
            )
    plans = {sl.ref_key(f): sb.file_plan(lin, S.arms_dir / f, f, S.arms_dir / f / f"{EMB}.npy") for f in STOCK}
    for key, p in plans.items():
        S.evaluate(key, "measure", p, "probe")
    k.heldout(S, plans)


# ------------------------------------------------------------------------------------------------------------ plan
def emb_costs(L: dict) -> dict:
    z = k.mean_probe(L[sl.ALL_BF16])
    return {EXACT: 0.0} | {t: k.mean_probe(L[sl.emb_key(t)]) - z for t in LIN_TIERS}


def unit_matrices(R, L, lin, n, n_emb, emb_allowed):
    n = np.asarray(n, np.float64)
    S = np.full((len(lin) + 1, len(ALL_TIERS)), sl.BIG)
    C = np.zeros_like(S)
    ce = emb_costs(L)
    for j, t in enumerate(ALL_TIERS):
        if t != EXACT:
            S[: len(lin), j] = k.costs(R, lin, t)
        C[: len(lin), j] = n * BITS[t]
        if t in emb_allowed:
            S[len(lin), j] = ce[t]
        C[len(lin), j] = n_emb * BITS[t]
    return S, C


def predict(R, L, lin, tiers, emb_tier) -> float:
    C = {t: k.costs(R, lin, t) for t in {int(t) for t in tiers}}
    return k.mean_probe(L[sl.ALL_BF16]) + emb_costs(L)[emb_tier] + float(sum(C[int(t)][i] for i, t in enumerate(tiers)))


def make_plan(R, L, lin, n, n_emb, budgets: dict) -> dict:
    """``budgets``: size name -> linear-plus-embedding bits. Arms ``n/<size>/k-only/emb`` (embedding allocated) and,
    for llama.cpp's sizes, ``.../emb60`` (embedding fixed at Q6_K, as in llama.cpp's file)."""
    n = np.asarray(n, np.float64)
    out = {"metric": "positions 1-510", "emb_costs": {str(t): c for t, c in emb_costs(L).items()}, "arms": {}}
    for size, B in budgets.items():
        tags = [("emb", tuple(LIN_TIERS))] + ([] if size == "4.00" else [("emb60", (REF_EMB,))])
        for tag, allowed in tags:
            S, C = unit_matrices(R, L, lin, n, n_emb, allowed)
            a = alloc.allocate(S, C, B, ALL_TIERS)
            bits = a.bits.tolist()
            tiers, et = bits[: len(lin)], bits[len(lin)]
            if et not in allowed or EXACT in tiers:  # a BIG-cost choice: no allowed allocation fits the budget
                out["arms"][f"n/{size}/k-only/{tag}"] = {"infeasible": True, "budget_bits": B, "same_as": None}
                continue
            out["arms"][f"n/{size}/k-only/{tag}"] = {
                "tiers": tiers,
                "embedding_tier": et,
                "counts": {str(t): tiers.count(t) for t in LIN_TIERS},
                "bpw": float(sum(n[i] * BITS[t] for i, t in enumerate(tiers)) / n.sum()),
                "total_bits": a.size_bits,
                "budget_bits": B,
                "predicted_pos1": predict(R, L, lin, tiers, et),
                "exact_bits": 16,
                "same_as": None,
            }
    return out


def gguf_plan(P: dict, work: Path, arms_dir: Path) -> dict:
    arms = {}
    for key, v in P["arms"].items():
        if v.get("infeasible"):
            continue
        w = dict(v)
        t = w["embedding_tier"]
        w["embedding_file"] = None if t == EXACT else str(sl.emb_file(work, arms_dir, t))
        arms[key] = w
    return {"source": "n_plan.json", "arms": arms}


# ------------------------------------------------------------------------------------------------------------ eval
def arm_plan(lin, v: dict, work: Path, arms_dir: Path) -> dict:
    return sl.with_emb(plan_dict(lin, v["tiers"], arms_dir), emb_spec(work, arms_dir, v["embedding_tier"]))


def stage_eval(S):
    P = json.loads((S.out / "n_plan.json").read_text())
    plans = {}
    for key, v in P["arms"].items():
        if v.get("infeasible"):
            continue
        plans[key] = arm_plan(S.W.linears, v, S.work, S.arms_dir)
        ex = {"bpw": v["bpw"], "embedding_tier": v["embedding_tier"], "predicted_pos1": v["predicted_pos1"]}
        S.evaluate(key, "eval", plans[key], "probe", extra=ex)
    k.heldout(S, plans)


STAGES = {"measure": stage_measure, "eval": stage_eval}


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="measure")
    ap.add_argument("--arms-dir", default="work/llamacpp_f")
    ap.add_argument("--work", default="work/session_l")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--k-dir", default="results/desktop/session_k")
    ap.add_argument("--l-dir", default="results/desktop/session_l")
    ap.add_argument("--idx8-sizes", default="results/devbox/idx8_sizes/qwen3-0.6b-base.json")
    args = ap.parse_args()
    out = Path(args.out)
    if args.stages == "prep":
        stage_prep(args)
        return
    if args.stages == "plan":
        sizes = json.loads(Path(args.idx8_sizes).read_text())["matrices"]
        lin = list(sizes)
        n = [sizes[m]["n"] for m in lin]
        N = k.load_records(out)
        R = k.load_records(Path(args.k_dir)) | {x: v for x, v in N.items() if x.startswith("k/")}
        Lr = k.load_records(Path(args.l_dir)) | {x: v for x, v in N.items() if x.startswith("l/emb/")}
        if abs(k.mean_probe(N[BASE_N]) - k.mean_probe(R[k.BASE])) > 1e-9:
            raise SystemExit("session N's bg16 base differs from session K's: the costs cannot be merged")
        prep = json.loads((out / "prep_n.json").read_text())
        n_emb = json.loads((Path(args.l_dir) / "prep.json").read_text())["n_emb"]
        budgets = {f: prep["files"][f]["linear_and_embedding_bits"] for f in STOCK}
        budgets["4.00"] = WHOLE_BPW * (sum(n) + n_emb)
        P = make_plan(R, Lr, lin, n, n_emb, budgets)
        P["budgets"] = budgets
        (out / "n_plan.json").write_text(json.dumps(P, indent=1) + "\n")
        (out / "n_gguf_plan.json").write_text(
            json.dumps(gguf_plan(P, Path(args.work), Path(args.arms_dir)), indent=1) + "\n"
        )
        print("emb costs", P["emb_costs"])
        for key, v in P["arms"].items():
            if v.get("infeasible"):
                print(key, "infeasible")
                continue
            print(key, v["counts"], "emb", v["embedding_tier"], round(v["bpw"], 4), v["predicted_pos1"])
        return
    orig_init = sa.Session.__init__

    def init(self, a):
        orig_init(self, a)
        self.arms_dir = Path(a.arms_dir)
        self.work = Path(a.work)

    sa.Session.__init__ = init
    sa.run(args, STAGES, "SESSION N DONE")


if __name__ == "__main__":
    main()
