"""Precompute baseline weights for session B: llama.cpp k-quants, input Hessians, GPTQ.

Each subcommand writes dequantized fp32 matrices as ``<out>/<arm>/<matrix>.npy`` (HF module names, no ``.weight``)
plus a manifest JSON; ``scripts/session_b.py`` evaluates them with ``{"file": ...}`` plan entries.

    llamacpp  convert the HF model to a BF16 GGUF, write the calibration text (C1, HF-decoded), run llama-imatrix,
              llama-quantize each type with and without the imatrix (embedding/output q8_0), dequantize every GGUF
              (gguf-py, as mpq.baselines.llamacpp.load_state_dict) and save the linears and the embedding;
              bpw from the tensor types (mpq.baselines.llamacpp.bpw).
    hessians  X^T X / n of the input of every linear, teacher forced on C1 (fp32 forward, TF32 off, products in fp32
              per batch, accumulated in fp64), stored in the mpq.proxies format (one file per shared input + map.json).
    gptq      mpq.baselines.gptq.gptq for every matrix and width (g128 asymmetric, block 128, damp 0.01, columns in
              order), from the stored Hessians, in a process pool (float64 on the CPU).

Usage (pod, from the repo root):
    python scripts/prep_baselines.py llamacpp --out work/b_llama --manifest results/rtx3090/session_b/llamacpp.json
    python scripts/prep_baselines.py hessians --out work/b_H --device cuda
    python scripts/prep_baselines.py gptq --hdir work/b_H --out work/b_gptq --bits 2 3 4 6 8 \
        --manifest results/rtx3090/session_b/gptq.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mpq import data

KNOWN_REVISIONS = {
    "Qwen/Qwen3-0.6B-Base": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
    "HuggingFaceTB/SmolLM2-135M": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",  # read 2026-11-09 (session AQ)
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",  # read 2026-11-10 (session AQ4)
    "HuggingFaceTB/SmolLM2-1.7B": "effd688a12921b4cc83e3312b6feb579f70f9c71",  # read 2026-11-10 (session AX)
    "Qwen/Qwen2.5-Coder-0.5B-Instruct": "ea3f2471cf1b1f0db85067f1ef93848e38e88c25",  # read 2026-11-13 (session QC)
    "Qwen/Qwen2.5-Coder-14B-Instruct": "aedcc2d42b622764e023cf882b6652e646b95671",  # read 2026-11-13 (session QC)
    "Qwen/Qwen2.5-Coder-1.5B-Instruct": "2e1fd397ee46e1388853d2af2c993145b0f1098a",  # read 2026-11-13 (session QC)
    "Qwen/Qwen2.5-Coder-32B-Instruct": "381fc969f78efac66bc87ff7ddeadb7e73c218a7",  # read 2026-11-26 (session QA, MI300X)
}
LINEAR_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
EMB = "model.embed_tokens"
T0 = time.time()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.0f}s]", *a, flush=True)


def model_dir(model: str, revision: str | None) -> str:
    if Path(model).is_dir():
        return model
    from huggingface_hub import snapshot_download

    return snapshot_download(model, revision=revision or KNOWN_REVISIONS.get(model))


def save_arm(out: Path, sd: dict, names: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        np.save(out / f"{n}.npy", sd[n + ".weight"].float().numpy())


def linear_names(keys) -> list[str]:
    return [
        k.removesuffix(".weight")
        for k in keys
        if k.endswith(".weight") and k.split(".")[-2] in LINEAR_SUFFIXES
    ]


# ------------------------------------------------------------------------------------------------------- llama.cpp
def cmd_llamacpp(a):
    from transformers import AutoTokenizer

    from mpq.baselines import llamacpp as lc

    if not lc.available():
        raise SystemExit(
            "llama.cpp binaries missing: run scripts/build_llamacpp.sh first"
        )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = str(out / "llamacpp_commands.log")
    md = model_dir(a.model, a.revision)
    keys = lc.hf_keys_from_dir(md)
    lin = linear_names(keys)
    bf16 = str(out / "model-bf16.gguf")
    if not Path(bf16).exists():
        lc.convert_hf(md, bf16, "bf16", log=logf)
        log("converted", bf16)
    man = {
        "versions": lc.versions(),
        "model_dir_revision": a.revision or KNOWN_REVISIONS.get(a.model),
        "arms": {},
    }
    if Path(a.manifest).exists():  # a later call adds arms to the same manifest
        man["arms"] = json.loads(Path(a.manifest).read_text())["arms"]
    imat = None
    if a.imatrix:
        tok = AutoTokenizer.from_pretrained(md)
        ids = data.load_set(a.calib, a.data_tag)[: a.calib_seqs, : a.seq]
        txt = str(out / f"{a.calib}.txt")
        man["imatrix_text_chars"] = lc.write_imatrix_text(ids, tok, txt)
        man["retokenize"] = lc.retokenize_check(bf16, txt, ids, log=logf)
        imat = str(out / f"imatrix-{a.calib}.gguf")
        if not Path(imat).exists():
            lc.imatrix(bf16, txt, imat, ctx=a.seq, threads=a.threads, log=logf)
        man["imatrix"] = {
            "calib": a.calib,
            "n_seq": int(ids.shape[0]),
            "seq": int(ids.shape[1]),
            "ctx": a.seq,
        }
        log("imatrix done", man["retokenize"])
    n_nonemb = None
    jobs = [(t, None, False) for t in a.types_plain] + [
        (t, imat, False) for t in (a.types if imat else [])
    ]
    jobs += [
        (t, im, True) for t in a.types_pure for im in ([None, imat] if imat else [None])
    ]
    for qt, im, pure in jobs:
        arm = qt + ("-imat" if im else "") + ("-pure" if pure else "")
        path = str(out / f"{arm}.gguf")
        if (
            arm in man["arms"]
            and Path(path).exists()
            and (out / arm / f"{EMB}.npy").exists()
        ):
            log(arm, "already done")
            continue
        if not Path(path).exists():
            lc.quantize(
                bf16, path, qt, imatrix_path=im, pure=pure, threads=a.threads, log=logf
            )
        sd = lc.load_state_dict(path, keys)
        if n_nonemb is None:
            n_nonemb = int(sum(sd[n + ".weight"].numel() for n in lin))
        save_arm(out / arm, sd, [*lin, EMB])
        b = lc.bpw(path, n_nonemb=n_nonemb)
        types = lc.tensor_types(path)
        man["arms"][arm] = {
            "gguf": os.path.basename(path),
            "qtype": qt,
            "imatrix": bool(im),
            "pure": pure,
            "bpw": b,
            "tensor_type_counts": _count_types(types),
            "dir": str(out / arm),
        }
        del sd
        log(arm, {k: b.get(k) for k in ("bpw_nonemb", "bpw_total") if k in b})
    Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(a.manifest).write_text(json.dumps(man, indent=1, default=str) + "\n")


def _count_types(types: dict) -> dict:
    c: dict = {}
    for v in types.values():
        c[str(v["type"])] = c.get(str(v["type"]), 0) + int(v["n_elements"])
    return c


# -------------------------------------------------------------------------------------------------------- Hessians
@torch.no_grad()
def cmd_hessians(a):
    from transformers import AutoModelForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(a.device)
    rev = a.revision or KNOWN_REVISIONS.get(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, revision=rev, dtype=torch.float32, device_map=str(dev)
    ).eval()
    mods = {
        n: m for n, m in model.named_modules() if n.split(".")[-1] in LINEAR_SUFFIXES
    }
    # q/k/v and gate/up read the same tensor: one H per input, as mpq.proxies
    lead = {}
    for n in mods:
        p, s = n.rsplit(".", 1)
        lead[n] = (
            f"{p}.q_proj"
            if s in ("k_proj", "v_proj")
            else f"{p}.gate_proj"
            if s == "up_proj"
            else n
        )
    acc = {n: None for n in set(lead.values())}
    cnt = {n: 0 for n in acc}

    def hook(name):
        def f(_m, inp, _o):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            h = (x.T @ x).double()
            acc[name] = h if acc[name] is None else acc[name] + h
            cnt[name] += x.shape[0]

        return f

    hs = [mods[n].register_forward_hook(hook(n)) for n in acc]
    ids = torch.from_numpy(
        np.ascontiguousarray(
            data.load_set(a.calib, a.data_tag)[: a.calib_seqs, : a.seq]
        )
    ).long()
    try:
        for b0 in range(0, len(ids), a.batch):
            model(input_ids=ids[b0 : b0 + a.batch].to(dev))
    finally:
        for h in hs:
            h.remove()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for n, h in acc.items():
        np.save(out / f"{n}.npy", (h / cnt[n]).float().cpu().numpy())
    (out / "map.json").write_text(
        json.dumps({m: f"{lead[m]}.npy" for m in mods}, indent=1, sort_keys=True)
    )
    meta = {
        "calib": a.calib,
        "n_seq": int(ids.shape[0]),
        "seq": int(ids.shape[1]),
        "tokens": int(next(iter(cnt.values()))),
        "forward": "fp32, TF32 off, x^T x per batch in fp32, accumulated in fp64, stored fp32 (/ n tokens)",
        "device": str(dev),
        "revision": rev,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"hessians: {len(acc)} files for {len(mods)} matrices, {meta['tokens']} tokens")


# ------------------------------------------------------------------------------------------------------------ GPTQ
def _gptq_job(args):
    torch.set_num_threads(1)
    from safetensors import safe_open

    from mpq.baselines import gptq as G

    st, hdir, out, m, bits_list = args
    with safe_open(st, "pt") as f:
        W = f.get_tensor(m + ".weight").float()
    H = G.load_hessian(hdir, m)
    res = {}
    for b in bits_list:
        p = Path(out) / f"gptq{b}" / f"{m}.npy"
        t = time.time()
        Q = G.gptq(W, H, b, group=128)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, Q.numpy().astype(np.float32))
        res[f"b{b}"] = {
            "proxy_error": G.proxy_error(W, Q, H),
            "rtn_proxy_error": G.proxy_error(W, G.rtn(W, b, 128), H),
            "seconds": round(time.time() - t, 2),
        }
    return m, res


def cmd_gptq(a):
    md = model_dir(a.model, a.revision)
    st = str(Path(md) / "model.safetensors")
    hmap = json.loads((Path(a.hdir) / "map.json").read_text())
    mats = sorted(hmap)
    if a.limit:
        mats = mats[: a.limit]
    jobs = [(st, a.hdir, a.out, m, a.bits) for m in mats]
    man = {
        "group": 128,
        "sym": False,
        "block": 128,
        "damp": 0.01,
        "act_order": False,
        "bits": a.bits,
        "matrices": {},
    }
    man["hessians"] = (
        json.loads((Path(a.hdir) / "meta.json").read_text())
        if (Path(a.hdir) / "meta.json").exists()
        else {}
    )
    t = time.time()
    with get_context("spawn").Pool(a.workers) as pool:
        for i, (m, r) in enumerate(pool.imap_unordered(_gptq_job, jobs, chunksize=1)):
            man["matrices"][m] = r
            if i % 20 == 0:
                log(f"gptq {i + 1}/{len(jobs)} {m} {r}")
    man["seconds"] = round(time.time() - t, 1)
    Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(a.manifest).write_text(json.dumps(man, indent=1) + "\n")
    log(f"gptq done: {len(jobs)} matrices x {len(a.bits)} widths in {man['seconds']} s")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("llamacpp", "hessians", "gptq"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
        p.add_argument("--revision")
        p.add_argument("--data-tag", default="qwen3-0.6b-base")
        p.add_argument("--calib", default="C1")
        p.add_argument("--calib-seqs", type=int, default=128)
        p.add_argument("--seq", type=int, default=512)
        p.add_argument("--out", required=True)
        if name == "llamacpp":
            p.add_argument("--manifest", required=True)
            p.add_argument("--threads", type=int, default=os.cpu_count() or 1)
            p.add_argument("--no-imatrix", dest="imatrix", action="store_false")
            p.add_argument(
                "--types",
                nargs="*",
                default=[
                    "Q2_K",
                    "Q3_K_S",
                    "Q3_K_M",
                    "Q3_K_L",
                    "Q4_K_S",
                    "Q4_K_M",
                    "Q5_K_M",
                    "IQ3_XXS",
                    "IQ4_XS",
                ],
                help="quantized with the imatrix",
            )
            p.add_argument(
                "--types-plain",
                nargs="*",
                default=["Q3_K_M", "Q4_K_M"],
                help="quantized without it",
            )
            p.add_argument(
                "--types-pure",
                nargs="*",
                default=[],
                help="--pure (one type for every tensor), +/- imatrix",
            )
        if name == "hessians":
            p.add_argument("--device", default="cuda")
            p.add_argument("--batch", type=int, default=4)
        if name == "gptq":
            p.add_argument("--hdir", required=True)
            p.add_argument("--manifest", required=True)
            p.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4, 6, 8])
            p.add_argument(
                "--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2)
            )
            p.add_argument(
                "--limit", type=int, default=0, help="first N matrices only (dry runs)"
            )
    a = ap.parse_args()
    {"llamacpp": cmd_llamacpp, "hessians": cmd_hessians, "gptq": cmd_gptq}[a.cmd](a)


if __name__ == "__main__":
    main()
