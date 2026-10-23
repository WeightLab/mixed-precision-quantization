"""Session H follow-up: harness KL by position. llama-perplexity scores only the second half of each 512-token chunk
(positions 256-510 of the logits); the harness averages all 511. This evaluates llama.cpp's files and session G's
k-exact arms in the harness (fp32 PyTorch, RTN 8 g128 embedding, reference = the BF16 model in fp32, as sessions C-G)
and reports the mean KL over all positions (to check against the harness records), over positions 0-255 and 256-510,
per 64-position bucket, and per position for the first 64.

    python scripts/position_split.py --arms-dir work/llamacpp_f --out results/desktop/session_h/position_split.json \
        --arms llama:Q8_0 uniform:8 results/desktop/session_g/g_plan.json#g1/Q8_0/k-exact ...

Arm specs: ``llama:<name>`` (the dequantized llama.cpp arm in --arms-dir), ``uniform:<b>`` (RTN b g128 on every linear),
``<plan.json>#<key>`` (a plan's arm: ``tiers`` as session G, or ``bits`` with 16 = exact and b = RTN b g128).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import session_g as sg
from prep_baselines import KNOWN_REVISIONS, LINEAR_SUFFIXES

from mpq import data, quant
from mpq.eval import log_probs, token_metrics

DEFAULT_ARMS = [
    "llama:Q8_0",
    "llama:Q6_K-imat",
    "llama:Q5_K_M-imat",
    *(f"results/desktop/session_g/g_plan.json#g1/{s}/k-exact" for s in ("Q8_0", "Q6_K", "Q5_K_M")),
]


def summary(kl: np.ndarray) -> dict:
    """kl [n_seq, 511] -> means over all positions, 0-255, 256-510 (llama-perplexity's), and 64-position buckets."""
    kl = kl.astype(np.float64)
    return {
        "all": float(kl.mean()),
        "first_half": float(kl[:, :256].mean()),
        "second_half": float(kl[:, 256:].mean()),
        "buckets64": [float(kl[:, i : i + 64].mean()) for i in range(0, kl.shape[1], 64)],
        "positions_0_63": [float(x) for x in kl[:, :64].mean(axis=0)],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms-dir", required=True)
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--data-tag", default="qwen3-0.6b-base")
    ap.add_argument("--probe-seqs", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoModelForCausalLM

    kw = {"revision": KNOWN_REVISIONS[a.model], "dtype": torch.float32}
    ref = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
    qm = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
    sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    lin = [n.removesuffix(".weight") for n in sd if n.endswith(".weight") and n.split(".")[-2] in LINEAR_SUFFIXES]
    emb = quant.rtn(sd["model.embed_tokens.weight"].numpy().astype(np.float64), 8, 128).astype(np.float32)
    ad = Path(a.arms_dir)
    rtn_cache: dict = {}

    def rtn(m, b):
        if (m, b) not in rtn_cache:
            w = sd[m + ".weight"].numpy().astype(np.float64)
            rtn_cache[(m, b)] = quant.rtn(w, b, 128).astype(np.float32)
        return rtn_cache[(m, b)]

    def weights(spec):
        if spec.startswith("llama:"):
            return {m: np.load(ad / spec[6:] / f"{m}.npy") for m in lin}
        if spec.startswith("uniform:"):
            return {m: rtn(m, int(spec[8:])) for m in lin}
        f, key = spec.split("#")
        obj = json.loads(Path(f).read_text())
        v = obj.get("arms", obj)[key]  # session C files hold the arms at the top level
        if "tiers" in v:
            return {
                m: (sd[m + ".weight"].numpy() if t == sg.EXACT else np.load(ad / sg.TIERS[t][0] / f"{m}.npy"))
                for m, t in zip(lin, v["tiers"], strict=True)
            }
        return {
            m: (sd[m + ".weight"].numpy() if b == 16 else rtn(m, int(b))) for m, b in zip(lin, v["bits"], strict=True)
        }

    def name(spec):
        return "llama/" + spec[6:] if spec.startswith("llama:") else spec.split("#")[-1]

    params = dict(qm.named_parameters())
    res = {"model": a.model, "probe_seqs": a.probe_seqs, "arms": {}}
    for d in ("C1p", "C2"):
        ids = torch.as_tensor(np.asarray(data.load_set(d, a.data_tag)[: a.probe_seqs]), dtype=torch.long)
        t = time.time()
        with torch.no_grad():
            lps = [log_probs(ref, ids[i : i + 1]) for i in range(len(ids))]
        print(f"{d}: reference in {time.time() - t:.0f} s", flush=True)
        for spec in a.arms:
            key = name(spec)
            W = weights(spec)
            with torch.no_grad():
                for m in lin:
                    params[m + ".weight"].copy_(torch.from_numpy(np.asarray(W[m], np.float32)))
                params["model.embed_tokens.weight"].copy_(torch.from_numpy(emb))
                kl = np.empty((len(ids), ids.shape[1] - 1), np.float32)
                for i in range(len(ids)):
                    lq = log_probs(qm, ids[i : i + 1])
                    kl[i] = token_metrics(lps[i], lq, ids[i : i + 1, 1:])["kl"][0].numpy()
            res["arms"].setdefault(key, {})[d] = summary(kl)
            Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
            print(key, d, {k: v for k, v in res["arms"][key][d].items() if not isinstance(v, list)}, flush=True)
    print("ALL DONE")


if __name__ == "__main__":
    main()
