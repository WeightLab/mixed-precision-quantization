"""Low-rank fp16 adapters on RTN-quantized Qwen3-0.6B-Base, measured by KL on the probe sets, on the CPU dev box.

Protocol: research/ADAPTER_PROTOCOL.md. Predictions: PREDICTIONS.md § Adapter study.

Stages (resumable; every result is appended to <out>/evals.jsonl or written under <out>/fits as soon as it exists):
  ref   reference log-probs of the BF16 model (bf16 embedding, fp32 body) on C1p[:16] and C2[:16], fp16 on disk
        (mpq.lowmem.build_store, the mpq.eval.RefStore layout).
  fit   for each (bits, variant): RTN quantize every linear, fit the adapter on the error with the C1 Hessians
        (mpq.adapter), store A16/B16 at rank 64 (truncations give the lower ranks) and the captured fractions.
  eval  for each arm: body = RTN(W) + A16[:, :r] B16[:r] (fp32), embedding RTN8; KL against the stores.

Usage (repo root):
  flock /tmp/mpq_heavy.lock .venv/bin/python scripts/adapter_study.py --out results/devbox/adapter --stages ref,fit,eval \
      2>&1 | tee -a results/devbox/adapter/run.log
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mpq import adapter, data

MODEL = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
DATA_TAG = "qwen3-0.6b-base"
HDIR = Path("results/devbox/proxies/qwen3-0.6b-base/H")
TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GROUP = 128
R_MAX = 64
RANKS = (8, 16, 32, 64)
PROBE_SEQS = 16

# (bits, variant): variant "w" = C1-Hessian-weighted fit, "plain" = data-free SVD, "alt16" = weighted, rank 16,
# ALT_ROUNDS alternating rounds (rank-specific).
FITS = [(4, "w"), (3, "w"), (4, "plain"), (3, "plain"), (4, "alt16"), (3, "alt16")]
# 2026-10-20 10:55 UTC: the weighted fits take 29 s per matrix (95 min per config) on this CPU, not the 5-40 s
# predicted; alt16 was cut from 3 extra rounds to 1 so the study ends within a day (research/ADAPTER_PROTOCOL.md).
ALT_ROUNDS = 1
# evaluation order: most informative first
ARMS = [
    ("u4", 4, None, 0),
    ("u3", 3, None, 0),
    ("b4/w/r16", 4, "w", 16),
    ("b3/w/r16", 3, "w", 16),
    ("b4/w/r64", 4, "w", 64),
    ("b3/w/r64", 3, "w", 64),
    ("b4/w/r32", 4, "w", 32),
    ("b3/w/r32", 3, "w", 32),
    ("b4/w/r8", 4, "w", 8),
    ("b3/w/r8", 3, "w", 8),
    ("b4/plain/r16", 4, "plain", 16),
    ("b3/plain/r16", 3, "plain", 16),
    ("b4/alt16/r16", 4, "alt16", 16),
    ("b3/alt16/r16", 3, "alt16", 16),
]

T0 = time.time()


def log(*a):
    el = time.time() - T0
    print(f"[{datetime.now(UTC).strftime('%H:%M:%S')} + {el:6.0f}s]", *a, flush=True)


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ------------------------------------------------------------------------------------------------- checkpoint access
def model_file() -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL, "model.safetensors", revision=REVISION)


def st_header(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(n)), 8 + n


def load_bf16(path, name) -> np.ndarray:
    """bf16 weight ``name`` (module path) as fp32 (exact)."""
    hdr, base = st_header(path)
    t = hdr[name + ".weight"]
    assert t["dtype"] == "BF16", t["dtype"]
    a, b = t["data_offsets"]
    raw = np.memmap(
        path, dtype=np.uint16, mode="r", offset=base + a, shape=((b - a) // 2,)
    )
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(t["shape"])


def linear_names(path) -> list[str]:
    hdr, _ = st_header(path)
    names = [
        k[: -len(".weight")]
        for k in hdr
        if k.endswith(".weight")
        and len(hdr[k]["shape"]) == 2
        and any(k.endswith(t + ".weight") for t in TYPES)
    ]
    return sorted(
        names, key=lambda s: (int(s.split(".")[2]), TYPES.index(s.split(".")[-1]))
    )


def load_hessian(name: str) -> np.ndarray:
    mp = json.loads((HDIR / "map.json").read_text())
    return np.load(HDIR / mp[name])


# ----------------------------------------------------------------------------------------------------- accounting
def rtn_bits(n: int, bits: int) -> float:
    """RTN g128 container bits of n weights: b-bit codes + fp16 scale + b-bit zero per group (docs/INTERFACES.md)."""
    return n * (bits + (16 + bits) / GROUP)


def arm_bpw(shapes: dict[str, tuple], bits: int, rank: int) -> dict:
    n = sum(o * i for o, i in shapes.values())
    base = sum(rtn_bits(o * i, bits) for o, i in shapes.values())
    ad = sum(adapter.adapter_bits(s, rank) for s in shapes.values()) if rank else 0
    return {
        "n_nonemb": n,
        "bits_rtn": base,
        "bits_adapter": ad,
        "bpw_nonemb": (base + ad) / n,
        "bpw_adapter": ad / n,
    }


# ----------------------------------------------------------------------------------------------------------- stages
def stage_ref(a, out: Path):
    import torch

    from mpq import lowmem

    sets = probe_sets(a)
    if all((out / f"ref_{d}" / "ref.npz").exists() for d in sets):
        log("ref: stores exist, skipped")
        return
    m = lowmem.LowMemModel.load(MODEL, REVISION, threads=a.threads)
    m.set_embedding(16)
    log(
        f"model loaded ({len(m.linears)} linears), threads {torch.get_num_threads()}, peak RSS {rss_mb():.0f} MB"
    )
    for d, ids in sets.items():
        t = time.time()
        lowmem.build_store(
            m,
            out / f"ref_{d}",
            ids,
            meta={"set": d, "model": MODEL, "revision": REVISION},
            log=log,
        )
        log(
            f"ref {d}: {ids.shape} in {time.time() - t:.0f} s, peak RSS {rss_mb():.0f} MB"
        )


def probe_sets(a) -> dict[str, np.ndarray]:
    return {
        d: np.ascontiguousarray(data.load_set(d, DATA_TAG)[: a.probe_seqs])
        for d in ("C1p", "C2")
    }


def stage_fit(a, out: Path):
    path = model_file()
    names = linear_names(path)
    if a.limit_matrices:
        names = names[: a.limit_matrices]
    for bits, variant in FITS:
        fdir = out / "fits" / f"b{bits}_{variant}"
        fdir.mkdir(parents=True, exist_ok=True)
        rec_path = fdir / "fit.json"
        rec = json.loads(rec_path.read_text()) if rec_path.exists() else {}
        for name in names:
            if name in rec and (fdir / f"{name}.npz").exists():
                continue
            t = time.time()
            W = load_bf16(path, name)
            H = None if variant == "plain" else load_hessian(name)
            if variant == "alt16":
                Q, f, A16, B16 = adapter.fit_rtn(
                    W, bits, H, r_max=16, alternate=ALT_ROUNDS
                )
            else:
                Q, f, A16, B16 = adapter.fit_rtn(W, bits, H, r_max=R_MAX)
            Hd = (
                None if H is None else H + f.damp * np.eye(H.shape[0], dtype=np.float32)
            )
            e_q = adapter.weighted_error(W - Q, Hd)
            e_final = adapter.weighted_error(W - adapter.apply(Q, A16, B16), Hd)
            np.savez(fdir / f"{name}.npz", A16=A16, B16=B16)
            rec[name] = {
                "shape": list(W.shape),
                "damp": f.damp,
                "total_weighted_error_rtn": f.total_weighted_error
                if variant != "alt16"
                else None,
                "weighted_error_rtn_of_final_Q": e_q,
                "weighted_error_final": e_final,
                "captured_fraction": {
                    str(r): f.captured_fraction(r) for r in RANKS if r <= f.A.shape[1]
                },
                "singular_top": f.singular[:R_MAX].tolist(),
                "singular_sum_sq": float((f.singular**2).sum()),
                "max_abs_A16": float(np.abs(A16).max()),
                "max_abs_B16": float(np.abs(B16).max()),
                "seconds": round(time.time() - t, 2),
            }
            rec_path.write_text(json.dumps(rec, indent=1) + "\n")
            log(
                f"fit b{bits}/{variant} {name}: captured {rec[name]['captured_fraction']} ({rec[name]['seconds']} s)"
            )
        log(f"fit b{bits}/{variant}: {len(rec)} matrices, peak RSS {rss_mb():.0f} MB")


def stage_eval(a, out: Path):
    import torch

    from mpq import lowmem, quant

    path = model_file()
    names = linear_names(path)
    if a.limit_matrices:
        names = names[: a.limit_matrices]
    sets = probe_sets(a)
    ev_path = out / "evals.jsonl"
    done = (
        {json.loads(ln)["key"] for ln in ev_path.read_text().splitlines()}
        if ev_path.exists()
        else set()
    )
    arms = [
        x
        for x in ARMS
        if x[0] not in done and (not a.arms or x[0] in a.arms.split(","))
    ]
    if not arms:
        log("eval: nothing to do")
        return
    m = lowmem.LowMemModel.load(MODEL, REVISION, threads=a.threads)
    m.set_embedding(8)
    m.emb_bf16 = None  # 311 MB not needed in this stage
    assert m.linears == names or a.limit_matrices, (
        "linear order differs between the model and the checkpoint"
    )
    shapes = {n: tuple(st_header(path)[0][n + ".weight"]["shape"]) for n in names}
    log(
        f"model loaded, embedding RTN8, threads {torch.get_num_threads()}, peak RSS {rss_mb():.0f} MB"
    )
    for key, bits, variant, rank in arms:
        t = time.time()
        fdir = out / "fits" / f"b{bits}_{variant}" if variant else None
        for name in names:
            W = load_bf16(path, name)
            Q = quant.rtn(W, bits, GROUP)
            if rank:
                z = np.load(fdir / f"{name}.npz")
                Q = adapter.apply(Q, z["A16"][:, :rank], z["B16"][:rank])
            m.set_weight(name, Q)
            del W, Q
        tq = time.time() - t
        res = {}
        for d, ids in sets.items():
            res[d] = lowmem.evaluate_store(
                m, out / f"ref_{d}", ids, log=log if a.verbose else None
            )
            res[d]["set"] = f"{d}[:{len(ids)}]x{ids.shape[1]}"
        rec = {
            "key": key,
            "bits": bits,
            "variant": variant,
            "rank": rank,
            "embedding_bits": 8,
            "bpw": arm_bpw(shapes, bits, rank),
            "domains": res,
            "seconds": round(time.time() - t, 1),
            "seconds_quantize": round(tq, 1),
            "peak_rss_mb": round(rss_mb()),
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        with ev_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        log(
            f"{key}: "
            + ", ".join(f"{d} KL {r['mean_kl']:.6g}" for d, r in res.items())
            + f" bpw {rec['bpw']['bpw_nonemb']:.4f} ({rec['seconds']} s)"
        )


# -------------------------------------------------------------------------------------------------------------- main
def env_info(a) -> dict:
    def sh(c):
        try:
            return subprocess.run(
                c, check=False, shell=True, capture_output=True, text=True, timeout=10
            ).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"ERR {e}"

    import scipy
    import torch
    import transformers

    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": sh("git rev-parse HEAD")
        + ("-dirty" if sh("git status --porcelain") else ""),
        "command": " ".join(sys.argv),
        "machine": a.machine,
        "cpu": platform.processor()
        or sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2").strip(),
        "cores": os.cpu_count(),
        "threads": a.threads,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "model": MODEL,
        "revision": REVISION,
        "hessians": str(HDIR),
        "hessians_sha256_file": str(HDIR.parent / "H_sha256.txt"),
        "mem_total_kb": sh("grep MemTotal /proc/meminfo | awk '{print $2}'"),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", default="ref,fit,eval")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--probe-seqs", type=int, default=PROBE_SEQS)
    ap.add_argument(
        "--arms", default="", help="comma-separated arm keys (eval stage); default all"
    )
    ap.add_argument("--limit-matrices", type=int, default=0, help="dry runs only")
    ap.add_argument("--machine", default="devbox")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = env_info(a)
    ei = out / "env_info.json"
    runs = json.loads(ei.read_text())["runs"] if ei.exists() else []
    runs.append(info)
    ei.write_text(json.dumps({"runs": runs}, indent=1) + "\n")
    log(f"start: {info['command']} @ {info['git_commit']}")
    for st in a.stages.split(","):
        log(f"=== stage {st}")
        {"ref": stage_ref, "fit": stage_fit, "eval": stage_eval}[st](a, out)
    log("ALL DONE")


if __name__ == "__main__":
    main()
