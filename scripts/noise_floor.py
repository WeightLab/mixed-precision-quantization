"""Noise floor and sample-size check on the CPU (round-1 task T9, CPU parts) with HuggingFaceTB/SmolLM2-135M.

    flock /tmp/mpq_heavy.lock .venv/bin/python scripts/noise_floor.py --out results/devbox/noise_floor_smollm2 \\
        2>&1 | tee results/devbox/noise_floor_smollm2/run.log

Only one model is in RAM at a time: the fp32 reference is written to a RefStore (fp16, all n_main sequences; fp32,
the first n_small) under --work (ignored by git, deleted at the end unless --keep), and every other configuration is
scored against the stores. Parts (each writes its JSON as soon as it is done):
  determinism  fp32 log-probs computed twice (same threads): byte comparison.
  threads      fp32 log-probs with 1 thread vs --threads: byte comparison and KL.
  bf16         KL(fp32 compute || bf16 compute), same (bf16-native) weights, against the fp32 store (= live values);
               also the fp32 vs fp64 arithmetic of the KL itself on the same logits.
  store_floor  KL against the fp16 store vs against the fp32 store, for bf16 compute and both RTN configurations.
  rtn          RTN 4-bit g128 and g64 (mpq.quant.rtn) of every linear weight in the decoder layers (embedding / tied
               head and norms unchanged), scored on n_main sequences against the fp16 store; per-sequence SD,
               design effect, paired bootstrap g64 vs g128, CI half-width vs n.
  throughput   tokens/s of every forward pass type (wall time; the machine is shared, load average recorded).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mpq import data as D
from mpq.eval import RefStore, evaluate_many, log_probs, token_metrics
from mpq.noise import ci_vs_n, compare, design_effect

REPO = Path(__file__).resolve().parent.parent
MODEL, REV = D.TOKENIZERS["smollm2-135m"]
LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return Path(p).name


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (no commit yet)"


def git_dirty(paths) -> list[str]:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain", "--", *paths],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return [ln for ln in out.splitlines() if ln.strip()]
    except (OSError, subprocess.CalledProcessError):
        return ["unknown"]


def _proc(path: str) -> list[str]:
    try:
        with open(path) as f:
            return f.read().splitlines()
    except OSError:
        return []


def env_info(args) -> dict:
    import transformers

    cpu = next(
        (
            ln.split(":", 1)[1].strip()
            for ln in _proc("/proc/cpuinfo")
            if ln.startswith("model name")
        ),
        "",
    )
    mem = {
        k: v.strip()
        for k, v in (ln.split(":", 1) for ln in _proc("/proc/meminfo"))
        if k in ("MemTotal", "MemAvailable")
    }
    files = [
        "mpq/eval.py",
        "mpq/noise.py",
        "mpq/quant.py",
        "mpq/data.py",
        "scripts/noise_floor.py",
    ]
    return {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "uncommitted_files_used": git_dirty(files),
        "file_sha256": {f: sha256_file(REPO / f) for f in files},
        "command": " ".join(["scripts/noise_floor.py"] + sys.argv[1:]),
        "machine": "devbox",
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "memory": mem,
        "load_average_start": os.getloadavg(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "transformers": transformers.__version__,
        "torch_config": torch.__config__.parallel_info().splitlines()[:6],
        "model": {"repo": MODEL, "revision": REV, "checkpoint_dtype": "bfloat16"},
        "data": {
            "tag": "smollm2-135m",
            "set": args.set,
            "sha256": D.load_manifest("smollm2-135m")["sets"][args.set]["sha256"],
        },
        "args": vars(args),
    }


def load_model(dtype=torch.float32):
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=dtype).eval()
    return m


def quantize_model(m, bits: int, group: int) -> dict:
    from mpq.quant import rtn

    n = 0
    with torch.no_grad():
        for name, mod in m.named_modules():
            if isinstance(mod, torch.nn.Linear) and name.split(".")[-1] in LINEAR:
                w = mod.weight.detach().float().numpy()
                mod.weight.copy_(torch.from_numpy(rtn(w, bits, group)))
                n += w.size
    return {
        "bits": bits,
        "group": group,
        "params_quantized": n,
        "quantizer": "mpq.quant.rtn",
        "scope": "q,k,v,o,gate,up,down of every decoder layer; embedding/tied head and norms unchanged",
    }


class Out:
    def __init__(self, d: Path):
        self.d = d
        d.mkdir(parents=True, exist_ok=True)

    def json(self, name, obj):
        (self.d / name).write_text(json.dumps(obj, indent=1) + "\n")
        print(f"[saved] {rel(self.d / name)}", flush=True)


def timed_lp(model, x):
    t = time.perf_counter()
    lp = log_probs(model, x)
    return lp, time.perf_counter() - t


def per_token_stats(r: dict) -> dict:
    return {
        **r["summary"],
        "kl_min_token": float(r["kl"].min()),
        "kl_max_token": float(r["kl"].max()),
        "kl_seq_sd": float(np.std(r["kl_seq"], ddof=1))
        if len(r["kl_seq"]) > 1
        else None,
    }


def floor_compare(r16: dict, r32: dict) -> dict:
    a, b = r16["kl"].astype(np.float64), r32["kl"].astype(np.float64)
    m16, m32 = a.mean(), b.mean()
    return {
        "mean_kl_fp32_store": m32,
        "mean_kl_fp16_store": m16,
        "abs_diff_of_means": abs(m16 - m32),
        "rel_diff_of_means": abs(m16 - m32) / m32 if m32 else None,
        "max_abs_diff_token": float(np.abs(a - b).max()),
        "flip_identical": bool((r16["flip"] == r32["flip"]).all()),
        "dce_identical": bool(r16["dce"].tobytes() == r32["dce"].tobytes()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/devbox/noise_floor_smollm2")
    ap.add_argument("--work", default="work/noise_floor_smollm2")
    ap.add_argument("--set", default="E1")
    ap.add_argument("--n-main", type=int, default=128)
    ap.add_argument("--n-small", type=int, default=8)
    ap.add_argument("--n-det", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    out = Out(REPO / args.out)
    work = REPO / args.work
    info = env_info(args)
    out.json("env_info.json", info)
    ids = D.load_set(args.set, "smollm2-135m")[: args.n_main]
    T = ids.shape[1]
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    tput = {}

    def add_tput(key, secs, n_seq):
        e = tput.setdefault(key, {"seconds": 0.0, "tokens": 0})
        e["seconds"] += secs
        e["tokens"] += n_seq * T
        e["tokens_per_s"] = e["tokens"] / e["seconds"]

    ref = load_model(torch.float32)
    x_det = torch.as_tensor(ids[: args.n_det], dtype=torch.long)

    # determinism and threads
    det, thr = [], []
    for i in range(args.n_det):
        x = x_det[i : i + 1]
        a, ta = timed_lp(ref, x)
        b, tb = timed_lp(ref, x)
        add_tput(f"fp32_{args.threads}threads", ta + tb, 2)
        det.append(compare(a.numpy(), b.numpy()))
        torch.set_num_threads(1)
        c, tc = timed_lp(ref, x)
        torch.set_num_threads(args.threads)
        add_tput("fp32_1thread", tc, 1)
        m = token_metrics(a, c, x[:, 1:])
        thr.append(
            {
                **compare(a.numpy(), c.numpy()),
                "mean_kl_4t_vs_1t": float(m["kl"].double().mean()),
                "max_kl_token": float(m["kl"].max()),
                "min_kl_token": float(m["kl"].min()),
                "flips": int(m["flip"].sum()),
            }
        )
        del a, b, c, m
    out.json(
        "determinism.json",
        {
            "what": f"fp32 log-probs, {args.threads} threads, computed twice per sequence",
            "set": args.set,
            "sequences": list(range(args.n_det)),
            "per_sequence": det,
        },
    )
    out.json(
        "threads.json",
        {
            "what": f"fp32 log-probs, 1 thread vs {args.threads} threads (KL(P_{args.threads}t || "
            "P_1t))",
            "set": args.set,
            "sequences": list(range(args.n_det)),
            "per_sequence": thr,
        },
    )

    # reference stores
    if work.exists():
        shutil.rmtree(work)
    t = time.perf_counter()
    s16 = RefStore.build(
        work / "ref_fp16",
        ref,
        ids,
        dtype="float16",
        meta={"model": MODEL, "revision": REV},
    )
    add_tput(f"fp32_{args.threads}threads", time.perf_counter() - t, len(ids))
    print(f"[store] fp16 store of {len(ids)} sequences built", flush=True)
    s32 = RefStore.build(work / "ref_fp32", ref, ids[: args.n_small], dtype="float32")
    small = ids[: args.n_small]

    # bf16 compute (same weights: the checkpoint is bf16, the fp32 model holds them exactly)
    bf = ref.to(torch.bfloat16)
    del ref
    t = time.perf_counter()
    rb = evaluate_many({"fp16_store": s16, "fp32_store": s32}, bf, small)
    add_tput(f"bf16_{args.threads}threads", time.perf_counter() - t, len(small))
    # fp32 vs fp64 arithmetic of the KL on the same logits (first sequence)
    x0 = torch.as_tensor(small[:1], dtype=torch.long)
    lq = log_probs(bf, x0)[0]
    lp = s32.get(0)[0]
    kl32 = token_metrics(lp, lq, x0[0, 1:])["kl"].double()
    lp64 = torch.log_softmax(lp.double(), -1)
    lq64 = torch.log_softmax(lq.double(), -1)
    kl64 = (lp64.exp() * (lp64 - lq64)).sum(-1)
    del lq, lp, lp64, lq64
    out.json(
        "bf16.json",
        {
            "what": "KL(P_fp32 compute || P_bf16 compute) per token, same bf16-native weights; reference = fp32 store "
            "(byte-identical to live fp32 values, tests/test_eval.py::test_refstore_fp32_is_exact)",
            "set": args.set,
            "n_seq": len(small),
            "result": per_token_stats(rb["fp32_store"]),
            "kl_seq": rb["fp32_store"]["kl_seq"].tolist(),
            "kl_arithmetic_fp32_vs_fp64_seq0": {
                "mean_kl_fp32": float(kl32.mean()),
                "mean_kl_fp64": float(kl64.mean()),
                "max_abs_diff_token": float((kl32 - kl64).abs().max()),
            },
        },
    )
    floor = {"bf16": floor_compare(rb["fp16_store"], rb["fp32_store"])}
    np.savez_compressed(
        out.d / "tokens_bf16.npz",
        kl=rb["fp32_store"]["kl"],
        flip=rb["fp32_store"]["flip"],
        dce=rb["fp32_store"]["dce"],
    )
    del bf, rb

    # RTN g128 and g64
    rtn = {}
    for g in (128, 64):
        q = load_model(torch.float32)
        qi = quantize_model(q, args.bits, g)
        t = time.perf_counter()
        r = evaluate_many({"fp16_store": s16}, q, ids)["fp16_store"]
        add_tput(f"fp32_{args.threads}threads", time.perf_counter() - t, len(ids))
        rs = evaluate_many({"fp16_store": s16, "fp32_store": s32}, q, small)
        floor[f"rtn{args.bits}_g{g}"] = floor_compare(
            rs["fp16_store"], rs["fp32_store"]
        )
        key = f"rtn{args.bits}_g{g}"
        rtn[key] = {
            "config": qi,
            "result": per_token_stats(r),
            "design_effect": design_effect(r["kl"]),
            "kl_seq": r["kl_seq"].tolist(),
            "flip_seq": r["flip_seq"].tolist(),
            "dce_seq": r["dce_seq"].tolist(),
        }
        np.savez_compressed(
            out.d / f"tokens_{key}.npz",
            kl=r["kl"],
            flip=r["flip"],
            dce=r["dce"],
            ce_ref=r["ce_ref"],
            ce_q=r["ce_q"],
        )
        out.json(f"{key}.json", rtn[key])
        del q, r, rs
    a = np.array(rtn[f"rtn{args.bits}_g64"]["kl_seq"])
    b = np.array(rtn[f"rtn{args.bits}_g128"]["kl_seq"])
    ns = [n for n in (16, 32, 64, 128) if n <= len(ids)]
    d = a - b
    out.json(
        "paired_g64_vs_g128.json",
        {
            "what": f"paired bootstrap over sequences, a = RTN{args.bits} g64, b = RTN{args.bits} g128 (per-sequence mean KL "
            "vs the fp16 store); diff = mean(a) - mean(b), ratio = mean(a) / mean(b); 2000 resamples, seed 0",
            "sd_seq_diff": float(d.std(ddof=1)),
            "corr_seq": float(np.corrcoef(a, b)[0, 1]),
            "design_effect_of_token_diff": design_effect(
                np.load(out.d / f"tokens_rtn{args.bits}_g64.npz")["kl"].astype(
                    np.float64
                )
                - np.load(out.d / f"tokens_rtn{args.bits}_g128.npz")["kl"].astype(
                    np.float64
                )
            ),
            "ci_vs_n": ci_vs_n(a, b, ns=ns),
        },
    )
    out.json(
        "store_floor.json",
        {
            "what": "mean KL against the fp16 RefStore (re-normalized) vs against the fp32 store (exact), first "
            f"{len(small)} sequences of {args.set}",
            "per_config": floor,
        },
    )
    out.json(
        "throughput.json",
        {
            "what": "wall-clock tokens/s of forward + metrics; shared machine (other jobs "
            "running), load averages recorded",
            "per_type": tput,
            "load_average_end": os.getloadavg(),
        },
    )
    info["load_average_end"] = os.getloadavg()
    info["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    out.json("env_info.json", info)
    if not args.keep:
        shutil.rmtree(work)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
