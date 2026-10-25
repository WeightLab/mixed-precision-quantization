"""Session L (plan research/SESSION_L_PLAN.md; predictions in PREDICTIONS.md § Session L): the tied embedding as an
allocatable tensor, a look at ``layers.2.mlp.down_proj`` (cheaper at Q5_K than at Q6_K, review 2026-10-24 finding 5),
and the targets of research/TARGETS.md. Qwen3-0.6B-Base on the desktop GPU as session K (``--ref-cache --pos-chunk``);
harness KL over positions 1-510; the single-matrix costs of the linears are session K's (``--k-dir``).

  prep     (CPU, llama.cpp) the token embedding at Q6_K, Q5_K, Q4_K: llama-quantize of the BF16 GGUF with
           ``--token-embedding-type``, the tensor dequantized with gguf-py to ``<work>/emb/<tier>/``; the down_proj
           variants: llama.cpp's Q6_K-imat (and Q5_K-imat) tensor with its largest-magnitude weights (fractions
           OUTLIER_FRACS) or its largest-error weights set back to BF16; the per-linear types of llama.cpp's stock
           Q6_K-imat and Q4_K_M-imat files (``stock_types.json``).
  measure  everything BF16 (``l/bf16``); the embedding alone at each tier, linears BF16 (``l/emb/<tier>``);
           llama.cpp's Q8_0, Q6_K-imat and Q4_K_M-imat files with their own Q8_0 embedding (``l/ref/<file>``;
           session K scored them with the harness's RTN 8 embedding); the down_proj variants as bg16 single-matrix
           costs (``l/down2/<variant>``, embedding RTN 8 as session K's base); the stock files with down_proj moved to
           Q8_0 or Q5_K (``l/recipe/<file>/down2-<tier>``). Refs and recipes also on E1, E2, E3.
  prep-stock (CPU, llama.cpp) llama.cpp's Q6_K and Q4_K_M files with the imatrix and llama.cpp's default type for
           the tied embedding (Q6_K; session F's files forced q8_0), dequantized into ``<arms-dir>/<file>-defemb/``.
  plan     (no model) ``l_plan.json``: MILP over 197 units (196 linears + the embedding) at the total size of
           llama.cpp's files (linear bits + the embedding at the file's type: q8_0, or Q6_K for the "-def" sizes) and
           at 9 bits per linear weight (target T1); each arm also with the embedding fixed at the file's type as a
           control. ``l_gguf_plan.json``: the planned arms (not the q8_0-embedding controls, equal in tiers to session
           K's arms) and the Q6_K-imat recipes for scripts/session_h.py (``embedding_tier``).
  eval     the default-embedding files (``l/ref/<file>-defemb``) and the planned arms on the probe sets and on E1, E2,
           E3.

    python scripts/session_l.py --stages prep --out results/desktop/session_l --arms-dir work/llamacpp_f \
        --work work/session_l
    python scripts/session_l.py --stages measure --out results/desktop/session_l --arms-dir work/llamacpp_f \
        --work work/session_l --machine desktop --device cuda --ref-cache --pos-chunk 128 --batch 1 --workers 1
    python scripts/session_l.py --stages plan --out results/desktop/session_l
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

from mpq import alloc

EMB = sa.EMB
EXACT = sg.EXACT
TIERS = k.TIERS  # 80, 60, 50, 40
EMB_TIERS = (EXACT, *TIERS)
EMB_GGML = {EXACT: "bf16", 80: "q8_0", 60: "q6_k", 50: "q5_k", 40: "q4_k"}
EMB_BITS = {EXACT: 16.0} | {t: sg.TIERS[t][1] for t in TIERS}
DOWN2 = "model.layers.2.mlp.down_proj"
OUTLIER_FRACS = (1e-4, 1e-3, 1e-2)
STOCK = ("Q8_0", "Q6_K-imat", "Q4_K_M-imat")
RECIPE_FILES = ("Q6_K-imat", "Q4_K_M-imat")
RECIPE_TIERS = (80, 50)
RECIPE_GGUF = ("Q6_K-imat",)  # in the harness the Q4_K_M-imat recipes moved the KL by under 1% (run 1)
ALL_BF16 = "l/bf16"
BIG = 1.0  # cost of a tier a unit may not take (1 nat per token: never chosen while any allowed choice fits)
T1_BPW = 9.0
GGML_TIER = {"Q8_0": 80, "Q6_K": 60, "Q5_K": 50, "Q4_K": 40, "BF16": EXACT}


def emb_key(t: int) -> str:
    return f"l/emb/{t}"


def ref_key(f: str) -> str:
    return f"l/ref/{f}"


def recipe_key(f: str, t: int) -> str:
    return f"l/recipe/{f}/down2-{t}"


def emb_file(work: Path, arms_dir: Path, t: int) -> Path:
    return arms_dir / "Q8_0" / f"{EMB}.npy" if t == 80 else work / "emb" / str(t) / f"{EMB}.npy"


def emb_spec(work: Path, arms_dir: Path, t: int) -> dict | None:
    """Plan entry of the embedding at tier t; None for BF16 (the harness keeps the original weight)."""
    if t == EXACT:
        return None
    return {"file": str(emb_file(work, arms_dir, t)), "label": f"emb{t}"}


def with_emb(p: dict, spec: dict | None) -> dict:
    p = dict(p)
    p.pop(EMB, None)
    if spec is not None:
        p[EMB] = spec
    return p


# ------------------------------------------------------------------------------------------------------------ prep
def restore(w: np.ndarray, q: np.ndarray, frac: float, by: str) -> tuple[np.ndarray, int]:
    """``q`` with the ``frac`` share of its weights set back to ``w``: the largest |w| (``by="mag"``) or the largest
    |q - w| (``by="err"``). Returns the array and the number of weights restored."""
    score = np.abs(w) if by == "mag" else np.abs(q - w)
    n = round(frac * w.size)
    out = q.copy()
    if n:
        idx = np.argpartition(score.ravel(), w.size - n)[w.size - n :]
        out.ravel()[idx] = w.ravel()[idx]
    return out, n


DOWN2_VARIANTS = (
    *((f"q6i_mag_{f:g}", 60, f, "mag") for f in OUTLIER_FRACS),
    ("q6i_err_0.001", 60, 1e-3, "err"),
    ("q5i_mag_0.001", 50, 1e-3, "mag"),
)
DOWN2_PLAIN = {"q6pure": "Q6_K-pure", "q5pure": "Q5_K_S-pure", "q4pure": "Q4_K_S-pure"}  # no imatrix


def stock_tiers(types: dict, lin, gguf_of: dict) -> list[int]:
    """Tier of each linear in a llama.cpp file, from lc.tensor_types; raises on a type the tiers do not cover."""
    return [GGML_TIER[types[gguf_of[m]]["type"]] for m in lin]


def stage_prep(a):
    import gguf
    import torch
    from prep_baselines import model_dir
    from safetensors import safe_open
    from session_h import model_order

    from mpq.baselines import llamacpp as lc

    out, work, arms = Path(a.out), Path(a.work), Path(a.arms_dir)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    md = model_dir(a.model, None)
    lin = model_order(md)
    keys = lc.hf_keys_from_dir(md)
    tmap = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, 1 + max(int(m.split(".")[2]) for m in lin))
    gguf_of = {m: tmap.get_name(m + ".weight", try_suffixes=(".weight",)) for m in lin}
    rec = {"embedding": {}, "down2": {}, "lin_order": lin}
    for t in TIERS[1:]:
        g = work / f"emb_{EMB_GGML[t]}.gguf"
        if not g.exists():
            cmd = [lc.bin_path("llama-quantize"), "--pure", "--token-embedding-type", EMB_GGML[t]]
            cmd += ["--output-tensor-type", EMB_GGML[t], str(arms / "model-bf16.gguf"), str(g), "Q8_0", str(a.threads)]
            lc._run(cmd, str(out / "llamacpp_commands.log"))
        ty = lc.tensor_types(str(g))["token_embd.weight"]
        f = emb_file(work, arms, t)
        f.parent.mkdir(parents=True, exist_ok=True)
        sd = lc.load_state_dict(str(g), keys)
        np.save(f, sd[EMB + ".weight"].to(torch.float32).numpy())
        del sd
        rec["n_emb"] = int(ty["n_elements"])
        rec["embedding"][str(t)] = {"gguf": g.name, "type": ty["type"], "n_bytes": ty["n_bytes"], "file": str(f)}
    W = None
    for fh in sorted(Path(md).glob("*.safetensors")):
        with safe_open(str(fh), "pt") as h:
            if DOWN2 + ".weight" in h.keys():  # noqa: SIM118 (safe_open has no iterator)
                W = h.get_tensor(DOWN2 + ".weight").to(torch.float32).numpy()
    d = work / "down2"
    d.mkdir(parents=True, exist_ok=True)
    for name, t, frac, by in DOWN2_VARIANTS:
        q = np.load(arms / sg.TIERS[t][0] / f"{DOWN2}.npy").astype(np.float32)
        v, n = restore(W, q, frac, by)
        np.save(d / f"{name}.npy", v)
        rec["down2"][name] = {"tier": t, "frac": frac, "by": by, "restored": n, "mse": float(np.mean((v - W) ** 2))}
    for name, t in (("q6i", 60), ("q5i", 50), ("q8", 80)):
        q = np.load(arms / sg.TIERS[t][0] / f"{DOWN2}.npy").astype(np.float32)
        e = (q - W) ** 2
        top = np.sort(e.ravel())[::-1]
        rec["down2"][name] = {
            "mse": float(e.mean()),
            "share_of_sq_error_top_1e-3": float(top[: int(1e-3 * e.size)].sum() / e.sum()),
        }
    rec["down2"]["weight"] = {
        "absmax": float(np.abs(W).max()),
        "std": float(W.std()),
        "kurtosis": float(np.mean(((W - W.mean()) / W.std()) ** 4)),
    }
    rec["stock_types"] = {f: stock_tiers(lc.tensor_types(str(arms / f"{f}.gguf")), lin, gguf_of) for f in STOCK}
    (out / "prep.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k not in ("stock_types", "lin_order")}, indent=1))


def stage_prep_stock(a):
    """llama.cpp's Q6_K and Q4_K_M files with the imatrix and its default (tied) embedding type, dequantized for the
    harness into ``<arms-dir>/<file>/`` like scripts/prep_baselines.py; ``prep_stock.json`` with the types."""
    import gguf
    from prep_baselines import model_dir, save_arm
    from session_h import model_order

    from mpq.baselines import llamacpp as lc

    out, arms = Path(a.out), Path(a.arms_dir)
    md = model_dir(a.model, None)
    lin = model_order(md)
    keys = lc.hf_keys_from_dir(md)
    tmap = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, 1 + max(int(m.split(".")[2]) for m in lin))
    gguf_of = {m: tmap.get_name(m + ".weight", try_suffixes=(".weight",)) for m in lin}
    prep = json.loads((out / "prep.json").read_text())
    rec = {}
    for f, ftype in DEF_STOCK.items():
        g = arms / f"{f}.gguf"
        if not g.exists():
            cmd = [lc.bin_path("llama-quantize"), "--imatrix", str(arms / "imatrix-C1.gguf")]
            cmd += [str(arms / "model-bf16.gguf"), str(g), ftype, str(a.threads)]
            lc._run(cmd, str(out / "llamacpp_commands.log"))
        types = lc.tensor_types(str(g))
        tiers = stock_tiers(types, lin, gguf_of)
        same = f.replace("-defemb", "")
        rec[f] = {
            "file_bytes": g.stat().st_size,
            "embedding_type": types["token_embd.weight"]["type"],
            "embedding_bytes": types["token_embd.weight"]["n_bytes"],
            "linears_as_q8_0_embedding_file": tiers == prep["stock_types"][same],
            "tiers": tiers,
        }
        if not (arms / f / f"{EMB}.npy").exists():
            sd = lc.load_state_dict(str(g), keys)
            save_arm(arms / f, sd, [*lin, EMB])
            del sd
    (out / "prep_stock.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({f: {x: v[x] for x in v if x != "tiers"} for f, v in rec.items()}, indent=1))


# --------------------------------------------------------------------------------------------------------- measure
def recipe_plan(lin, arms_dir: Path, f: str, t: int) -> dict:
    """llama.cpp's stock file ``f`` (its own Q8_0 embedding) with down_proj of layer 2 at tier t (session G's tier
    tensors, as session_h builds it)."""
    p = sb.file_plan(lin, arms_dir / f, f, arms_dir / f / f"{EMB}.npy")
    p[DOWN2] = {"file": str(arms_dir / sg.TIERS[t][0] / f"{DOWN2}.npy"), "label": sg.TIERS[t][0]}
    return p


def stage_measure(S):
    lin, work = S.W.linears, S.work
    S.evaluate(ALL_BF16, "measure", {}, "probe")
    for t in TIERS:
        S.evaluate(emb_key(t), "measure", with_emb({}, emb_spec(work, S.arms_dir, t)), "probe")
    rtn8 = {EMB: {"bits": 8, "group": 128}}
    for name, d in DOWN2_PLAIN.items():
        S.evaluate(f"l/down2/{name}", "measure", rtn8 | {DOWN2: {"file": str(S.arms_dir / d / f"{DOWN2}.npy")}})
    for name, *_ in DOWN2_VARIANTS:
        S.evaluate(f"l/down2/{name}", "measure", rtn8 | {DOWN2: {"file": str(work / "down2" / f"{name}.npy")}})
    plans = {}
    for f in STOCK:
        plans[ref_key(f)] = sb.file_plan(lin, S.arms_dir / f, f, S.arms_dir / f / f"{EMB}.npy")
    for f in RECIPE_FILES:
        for t in RECIPE_TIERS:
            plans[recipe_key(f, t)] = recipe_plan(lin, S.arms_dir, f, t)
    for key, p in plans.items():
        S.evaluate(key, "measure", p, "probe")
    k.heldout(S, plans)


# ------------------------------------------------------------------------------------------------------------ plan
def emb_costs(L: dict) -> dict:
    """Cost of the embedding at each tier, linears BF16, over the everything-BF16 arm; 0 for BF16."""
    z = k.mean_probe(L[ALL_BF16])
    return {EXACT: 0.0} | {t: k.mean_probe(L[emb_key(t)]) - z for t in TIERS}


def unit_matrices(R, L, lin, n, n_emb, lin_tiers, emb_allowed):
    """Cost and size of the 197 units over the tiers EMB_TIERS: the linears (session K's bg16 costs; a tier not in
    ``lin_tiers`` costs BIG), then the embedding (its tiers in ``emb_allowed``)."""
    n = np.asarray(n, np.float64)
    S = np.full((len(lin) + 1, len(EMB_TIERS)), BIG)
    C = np.zeros_like(S)
    ce = emb_costs(L)
    for j, t in enumerate(EMB_TIERS):
        if t in lin_tiers:
            S[: len(lin), j] = k.costs(R, lin, t)
        C[: len(lin), j] = n * EMB_BITS[t]
        if t in emb_allowed:
            S[len(lin), j] = ce[t]
        C[len(lin), j] = n_emb * EMB_BITS[t]
    return S, C


def predict(R, L, lin, tiers, emb_tier) -> float:
    """Additive prediction: everything-BF16 + the embedding's cost at its tier + session K's linear costs (measured
    with the RTN 8 embedding: a model assumption the eval stage checks)."""
    C = {t: k.costs(R, lin, t) for t in {int(t) for t in tiers}}
    return k.mean_probe(L[ALL_BF16]) + emb_costs(L)[emb_tier] + float(sum(C[int(t)][i] for i, t in enumerate(tiers)))


def find_same(arms: dict, size: str, tiers: list, et: int) -> str | None:
    """The first arm of ``size`` with the same linear tiers and the same embedding tier, or None."""
    for k_, v in arms.items():
        if k_.startswith(f"l/{size}/") and v["tiers"] == tiers and v["embedding_tier"] == et:
            return k_
    return None


LIN_SETS = {"k-only": TIERS, "k-bf16": (EXACT, *TIERS)}
# (size, linear tier set, embedding tier of the reference file, size whose linear bits the budget takes); the "-def"
# sizes are llama.cpp's own files with its default embedding type for a tied embedding (Q6_K below Q8_0;
# src/llama-quant.cpp, b11727), 1.9375 bits per embedding weight smaller than the q8_0-embedding files of session F
PLAN_SIZES = (
    ("Q8_0", "k-bf16", 80, "Q8_0"),
    ("Q6_K", "k-only", 80, "Q6_K"),
    ("Q4_K_M", "k-only", 80, "Q4_K_M"),
    ("T1", "k-bf16", 80, "T1"),
    ("Q6_K-def", "k-only", 60, "Q6_K"),
    ("Q4_K_M-def", "k-only", 60, "Q4_K_M"),
)
DEF_STOCK = {"Q6_K-imat-defemb": "Q6_K", "Q4_K_M-imat-defemb": "Q4_K_M"}  # file -> llama-quantize type


def make_plan(R, L, lin, n, n_emb, linear_bpw: dict) -> dict:
    """``linear_bpw``: size -> bits per linear weight of llama.cpp's file (T1: T1_BPW). The budget is those linear
    bits plus the embedding at the reference file's type; arms ``l/<size>/<set>/emb`` (embedding allocated) and
    ``.../emb<tier>`` (fixed at the reference's type, the control). An arm equal to an earlier one of the same size is
    marked ``same_as``."""
    n = np.asarray(n, np.float64)
    out = {"metric": "positions 1-510", "all_bf16_pos1": k.mean_probe(L[ALL_BF16]), "emb_costs": {}, "arms": {}}
    out["emb_costs"] = {str(t): c for t, c in emb_costs(L).items()}
    for size, name, ref_emb, lin_size in PLAN_SIZES:
        B = linear_bpw[lin_size] * n.sum() + EMB_BITS[ref_emb] * n_emb
        for tag, allowed in (("emb", EMB_TIERS), (f"emb{ref_emb}", (ref_emb,))):
            S, C = unit_matrices(R, L, lin, n, n_emb, LIN_SETS[name], allowed)
            a = alloc.allocate(S, C, B, EMB_TIERS)
            bits = a.bits.tolist()
            tiers, et = bits[: len(lin)], bits[len(lin)]
            if et not in allowed or not set(tiers) <= set(LIN_SETS[name]):  # a BIG-cost choice: nothing fits
                raise alloc.Infeasible(f"l/{size}/{name}/{tag}: no allowed allocation within {B} bits")
            same = find_same(out["arms"], size, tiers, et)
            out["arms"][f"l/{size}/{name}/{tag}"] = {
                "tiers": tiers,
                "embedding_tier": et,
                "counts": {str(t): tiers.count(t) for t in LIN_SETS[name]},
                "bpw": float(sum(n[i] * EMB_BITS[t] for i, t in enumerate(tiers)) / n.sum()),
                "total_bits": a.size_bits,
                "budget_bits": B,
                "predicted_pos1": predict(R, L, lin, tiers, et),
                "exact_bits": 16,
                "same_as": same,
            }
    return out


def gguf_plan(P: dict, stock_types: dict, lin, n, work: Path, arms_dir: Path) -> dict:
    """session_h plan: the allocated arms, and the recipes (stock types with down_proj of layer 2 moved); each with
    the embedding tensor its h1 check compares with (``embedding_file``, null for BF16)."""
    n = np.asarray(n, np.float64)
    arms = {k_: dict(v) for k_, v in P["arms"].items() if not v["same_as"] and not k_.endswith("/emb80")}
    i = lin.index(DOWN2)
    for f in RECIPE_GGUF:
        for t in RECIPE_TIERS:
            tiers = list(stock_types[f])
            tiers[i] = t
            arms[recipe_key(f, t)] = {
                "tiers": tiers,
                "embedding_tier": 80,
                "bpw": float(sum(n[j] * EMB_BITS[x] for j, x in enumerate(tiers)) / n.sum()),
                "exact_bits": 16,
            }
    for v in arms.values():
        t = v["embedding_tier"]
        v["embedding_file"] = None if t == EXACT else str(emb_file(work, arms_dir, t))
    return {"source": "l_plan.json", "arms": arms}


# ------------------------------------------------------------------------------------------------------------ eval
def arm_plan(lin, v: dict, work: Path, arms_dir: Path) -> dict:
    return with_emb(sg._plan_dict(lin, v["tiers"], arms_dir), emb_spec(work, arms_dir, v["embedding_tier"]))


def stage_eval(S):
    P = json.loads((S.out / "l_plan.json").read_text())
    plans = {}
    for f in DEF_STOCK:
        plans[ref_key(f)] = sb.file_plan(S.W.linears, S.arms_dir / f, f, S.arms_dir / f / f"{EMB}.npy")
        S.evaluate(ref_key(f), "eval", plans[ref_key(f)], "probe")
    for key, v in P["arms"].items():
        if v["same_as"]:
            continue
        plans[key] = arm_plan(S.W.linears, v, S.work, S.arms_dir)
        ex = {"bpw": v["bpw"], "embedding_tier": v["embedding_tier"], "predicted_pos1": v["predicted_pos1"]}
        S.evaluate(key, "eval", plans[key], "probe", extra=ex)
    k.heldout(S, plans)


STAGES = {"measure": stage_measure, "eval": stage_eval}


def main():
    ap = sa.build_parser(__doc__)
    ap.add_argument("--stages", default="measure")
    ap.add_argument("--arms-dir")
    ap.add_argument("--work", default="work/session_l")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--k-dir", default="results/desktop/session_k")
    ap.add_argument("--idx8-sizes", default="results/devbox/idx8_sizes/qwen3-0.6b-base.json")
    ap.add_argument("--f-dir", default="results/desktop/session_f")
    args = ap.parse_args()
    out = Path(args.out)
    if args.stages == "prep":
        stage_prep(args)
        return
    if args.stages == "prep-stock":
        stage_prep_stock(args)
        return
    if args.stages == "plan":
        sizes = json.loads(Path(args.idx8_sizes).read_text())["matrices"]
        lin = list(sizes)
        n = [sizes[m]["n"] for m in lin]
        prep = json.loads((out / "prep.json").read_text())
        if prep["lin_order"] != lin:
            raise SystemExit("model order of the prep stage and the idx8 sizes differ")
        fplan = json.loads((Path(args.f_dir) / "f_plan.json").read_text())
        bpw = {t: fplan["llama"][t]["linear_bpw"] for t in ("Q8_0", "Q6_K")}
        bpw["Q4_K_M"] = json.loads((Path(args.k_dir) / "k_q4_plan.json").read_text())["llama_linear_bpw"]
        bpw["T1"] = T1_BPW
        n_emb = prep["n_emb"]
        P = make_plan(k.load_records(Path(args.k_dir)), k.load_records(out), lin, n, n_emb, bpw)
        P["linear_bpw"] = bpw
        P["n_emb"] = n_emb
        (out / "l_plan.json").write_text(json.dumps(P, indent=1) + "\n")
        G = gguf_plan(P, prep["stock_types"], lin, n, Path(args.work), Path(args.arms_dir or "work/llamacpp_f"))
        (out / "l_gguf_plan.json").write_text(json.dumps(G, indent=1) + "\n")
        print("emb costs", P["emb_costs"])
        for key, v in P["arms"].items():
            print(key, v["counts"], "emb", v["embedding_tier"], round(v["bpw"], 4), v["predicted_pos1"], v["same_as"])
        return
    orig_init = sa.Session.__init__

    def init(self, a):
        orig_init(self, a)
        self.arms_dir = Path(a.arms_dir)
        self.work = Path(a.work)

    sa.Session.__init__ = init
    sa.run(args, STAGES, "SESSION L DONE")


if __name__ == "__main__":
    main()
