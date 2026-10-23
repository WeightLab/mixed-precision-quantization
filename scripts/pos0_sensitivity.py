"""Session H follow-up: which linears make position 0 diverge. Position 0's logits (the prediction after one token of
context) depend only on the first token, so the harness KL at position 0 is computed from 2-token inputs (the first two
tokens of each probe sequence; ``log_probs`` scores position 0 only), fp32 PyTorch, RTN 8 g128 embedding in every arm,
reference = the BF16 model in fp32, as sessions C-H.

For each tier (``rtn<b>``: RTN b g128; ``q8_0``: llama.cpp's dequantized Q8_0 tensors from --arms-dir; ``llama:<dir>``:
the dequantized tensors in --arms-dir/<dir>) it measures, per --modes:
``full`` (all 196 linears at the tier), ``emb_only`` (all linears BF16), ``single_on`` (one linear at the tier, the rest
BF16; its cost is the increase over ``emb_only``) and ``leave_one_out`` (all at the tier but one linear BF16). Means over the first tokens of the 16 + 16 probe
sequences of C1p and C2 (``probe32``, as position_split.py) and of all 128 + 128 (``all256``; skipped with
--probe-only). ``--pairs a,b`` adds, per tier, ``pair_bf16`` (all at the tier but a and b BF16) and ``pair_only`` (a and
b at the tier, the rest BF16).

    python scripts/pos0_sensitivity.py --arms-dir work/llamacpp_f --out results/desktop/session_h/pos0_sensitivity.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prep_baselines import KNOWN_REVISIONS, LINEAR_SUFFIXES

from mpq import data, quant
from mpq.eval import log_probs, token_metrics

PROBE = ("C1p", "C2")


def concentration(costs: dict[str, float], ks=(1, 3, 5, 10)) -> dict:
    """Matrices ranked by cost, highest first, and the share of the summed cost held by the top k."""
    ranked = sorted(costs.items(), key=lambda kv: kv[1], reverse=True)
    total = sum(costs.values())
    return {"ranked": ranked, "total": total, "top_share": {k: sum(v for _, v in ranked[:k]) / total for k in ks}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--data-tag", default="qwen3-0.6b-base")
    ap.add_argument("--probe-seqs", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tiers", nargs="+", default=["rtn8", "q8_0"])
    ap.add_argument(
        "--modes", nargs="+", default=["single_on", "leave_one_out"], choices=["single_on", "leave_one_out"]
    )
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--probe-only", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoModelForCausalLM

    kw = {"revision": KNOWN_REVISIONS[a.model], "dtype": torch.float32}
    ref = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
    qm = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
    sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    lin = [n.removesuffix(".weight") for n in sd if n.endswith(".weight") and n.split(".")[-2] in LINEAR_SUFFIXES]
    params = dict(qm.named_parameters())
    emb = quant.rtn(sd["model.embed_tokens.weight"].numpy().astype(np.float64), 8, 128).astype(np.float32)
    with torch.no_grad():
        params["model.embed_tokens.weight"].copy_(torch.from_numpy(emb))

    sets = {d: np.asarray(data.load_set(d, a.data_tag))[:, :2] for d in PROBE}
    # rows 0..15 of C1p, 0..15 of C2 first, so probe32 is the first 32 rows
    order = [(d, i) for d in PROBE for i in range(a.probe_seqs)]
    if not a.probe_only:
        order += [(d, i) for d in PROBE for i in range(a.probe_seqs, len(sets[d]))]
    ids = torch.as_tensor(np.stack([sets[d][i] for d, i in order]), dtype=torch.long)
    n32 = 2 * a.probe_seqs
    lp_ref = log_probs(ref, ids)
    del ref

    def kl() -> np.ndarray:
        lq = log_probs(qm, ids)
        return token_metrics(lp_ref, lq, ids[:, 1:])["kl"][:, 0].numpy().astype(np.float64)

    def means(k: np.ndarray) -> dict:
        return {"probe32": float(k[:n32].mean())} | ({} if a.probe_only else {"all256": float(k.mean())})

    def put(m, w):
        params[m + ".weight"].copy_(torch.from_numpy(np.asarray(w, np.float32)))

    bf16 = {m: sd[m + ".weight"].numpy() for m in lin}
    ad = Path(a.arms_dir)

    def tier_fn(name):
        if name.startswith("rtn"):
            b = int(name[3:])
            return lambda m: quant.rtn(bf16[m].astype(np.float64), b, 128).astype(np.float32)
        d = "Q8_0" if name == "q8_0" else name.removeprefix("llama:")
        return lambda m: np.load(ad / d / f"{m}.npy")

    tiers = {t: tier_fn(t) for t in a.tiers}
    pairs = [tuple(x.split(",")) for x in a.pairs]
    assert all(len(pr) == 2 and set(pr) <= set(lin) for pr in pairs), pairs
    keys = ["probe32"] + ([] if a.probe_only else ["all256"])
    res = {
        "model": a.model,
        "n_tokens": {"probe32": n32} | ({} if a.probe_only else {"all256": len(ids)}),
        "args": {"tiers": a.tiers, "modes": a.modes, "pairs": a.pairs, "probe_only": a.probe_only},
        "first_tokens_sha256": hashlib.sha256(ids.numpy().astype(np.int32).tobytes()).hexdigest(),
        "linears": lin,
        "tiers": {},
    }
    t0 = time.time()
    with torch.no_grad():
        for m in lin:
            put(m, bf16[m])
        res["emb_only"] = means(kl())
        for tn, f in tiers.items():
            W = {m: f(m) for m in lin}
            r = {"single_on": {}, "leave_one_out": {}, "pair_only": {}, "pair_bf16": {}}
            for m in lin if "single_on" in a.modes else []:  # background BF16
                put(m, W[m])
                r["single_on"][m] = means(kl())
                put(m, bf16[m])
            for pr in pairs:
                for m in pr:
                    put(m, W[m])
                r["pair_only"][",".join(pr)] = means(kl())
                for m in pr:
                    put(m, bf16[m])
            for m in lin:
                put(m, W[m])
            k = kl()
            r["full"] = means(k) | {"per_token_probe32": [float(x) for x in k[:n32]]}
            for m in lin if "leave_one_out" in a.modes else []:  # background all at the tier
                put(m, bf16[m])
                r["leave_one_out"][m] = means(kl())
                put(m, W[m])
            for pr in pairs:
                for m in pr:
                    put(m, bf16[m])
                r["pair_bf16"][",".join(pr)] = means(kl())
                for m in pr:
                    put(m, W[m])
            for m in lin:
                put(m, bf16[m])
            for s in keys if r["single_on"] else []:
                base = res["emb_only"][s]  # single-matrix cost = increase over the BF16-linears arm
                c = concentration({m: v[s] - base for m, v in r["single_on"].items()})
                r[f"single_on_concentration_{s}"] = {"top10": c["ranked"][:10], "total": c["total"]} | {
                    "top_share": c["top_share"]
                }
            for s in keys if r["leave_one_out"] else []:
                lo = sorted(r["leave_one_out"].items(), key=lambda kv: kv[1][s])[:10]
                r[f"leave_one_out_lowest10_{s}"] = [(m, v[s]) for m, v in lo]
            res["tiers"][tn] = r
            res["seconds"] = time.time() - t0
            Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
            print(tn, "full", r["full"]["probe32"], r["full"].get("all256"), flush=True)
            if r["single_on"]:
                print(tn, "single_on top5", r["single_on_concentration_probe32"]["top10"][:5], flush=True)
            if r["leave_one_out"]:
                print(tn, "leave_one_out lowest5", r["leave_one_out_lowest10_probe32"][:5], flush=True)
            for x in ("pair_only", "pair_bf16"):
                if r[x]:
                    print(tn, x, r[x], flush=True)
    print("ALL DONE")


if __name__ == "__main__":
    main()
