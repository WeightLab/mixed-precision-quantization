"""Session H (plan research/STEP3_RUNTIME.md, predictions PREDICTIONS.md § Session H): session G's allocations built as
GGUF files and run in stock llama.cpp b11727.

  h0  one llama-quantize call per allocation of g_plan.json: ``--tensor-type-file`` gives each linear its type (exact
      -> bf16, the tiers -> q8_0 / q6_k / q5_k / q4_k), ``--imatrix`` the session C1 imatrix, ``--pure`` keeps any
      tensor not named at the base type, token embedding q8_0 as in llama.cpp's own files, or the arm's
      ``embedding_tier`` (session L).
  h1  ground truth: every linear of each file, dequantized with gguf-py, equals the tensor session G evaluated (the
      tier's ``.npy``, or the BF16 weight for exact matrices), compared as float32 bit patterns; with an
      ``embedding_tier`` in the plan, the embedding too (``embedding_file``, or the BF16 weight when it is null).
  h2  KL inside llama.cpp: ``llama-perplexity --kl-divergence-base`` on the BF16 GGUF, then ``--kl-divergence`` for each
      file, on the probe texts C1p and C2 (16 x 512 tokens; scored on the second half of each chunk), or on the first
      ``--text-seqs`` sequences of the sets ``--texts``. Our files and llama.cpp's Q8_0, Q6_K, Q5_K_M with and without
      the imatrix.
      With ``--gpu``: llama.cpp's CUDA build, every layer on the GPU, base logits from the same back-end.
  h3  speed: ``llama-bench -p 512 -n 128 -r 3 -t <threads> -o json`` for every file and the BF16 GGUF.

    python scripts/session_h.py --plan results/desktop/session_g/g_plan.json --llama-dir work/llamacpp_f \
        --idx8-sizes results/devbox/idx8_sizes/qwen3-0.6b-base.json \
        --out results/desktop/session_h --work work/session_h --threads 4 --machine desktop [--stages h0 h1 h2 h3]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prep_baselines import KNOWN_REVISIONS, LINEAR_SUFFIXES, model_dir

from mpq import data
from mpq.baselines import llamacpp as lc

EXACT = 16
GGML_TYPE = {
    EXACT: "bf16",
    80: "q8_0",
    60: "q6_k",
    50: "q5_k",
    40: "q4_k",
    42: "iq4_xs",
    30: "q3_k",
}  # 42, 30: session N
EMB = "model.embed_tokens"
TIER_ARM = {80: "Q8_0", 60: "Q6_K-imat-pure", 50: "Q5_K_S-imat-pure", 40: "Q4_K_S-imat-pure"}  # as session G
TIER_ARM |= {42: "IQ4_XS-imat-pure", 30: "Q3_K_S-imat-pure"}  # session N
STOCK = ("Q8_0", "Q6_K", "Q5_K_M", "Q6_K-imat", "Q5_K_M-imat")
PROBE = ("C1p", "C2")
T0 = time.time()


def log(out: Path, *a):
    s = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.0f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(out / "run.log", "a") as f:
        f.write(s + "\n")


def type_lines(lin: list[str], tiers: list[int], gguf_of: dict[str, str]) -> list[str]:
    """``--tensor-type-file`` lines: an anchored regex on the GGUF name of each linear, ``=`` its ggml type."""
    return [f"^{re.escape(gguf_of[m])}$={GGML_TYPE[t]}" for m, t in zip(lin, tiers, strict=True)]


def embedding_type(v: dict) -> str:
    """ggml type of the token embedding of a plan arm: its ``embedding_tier`` (session L), q8_0 by default."""
    return GGML_TYPE[v.get("embedding_tier", 80)]


def model_order(md: str) -> list[str]:
    """Linears in the model's state_dict order, the order of the ``tiers`` lists in g_plan.json (session G took them
    from the loaded model; the safetensors key order is alphabetical and differs)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(md))
    return [
        n.removesuffix(".weight")
        for n in m.state_dict()
        if n.endswith(".weight") and n.split(".")[-2] in LINEAR_SUFFIXES
    ]


def planned_bpw(lin, n, tiers, idx8_bits, exact_bits: int | None = None) -> float:
    """Session G's size accounting: exact matrices at their idx8 size (or at ``exact_bits`` per weight, session I's
    BF16 arms), the tiers at their GGUF bits per weight."""
    bits = {80: 8.5, 60: 6.5625, 50: 5.5, 40: 4.5, 42: 4.25, 30: 3.4375}

    def size(m, t):
        if t != EXACT:
            return n[m] * bits[t]
        return idx8_bits[m] if exact_bits is None else n[m] * exact_bits

    return sum(size(m, t) for m, t in zip(lin, tiers, strict=True)) / sum(n.values())


def arm_file(key: str) -> str:
    return key.replace("/", "_") + ".gguf"


def stage_h0(a, out, work, plan, lin, gguf_of):
    built = {}
    for key, v in plan["arms"].items():
        path = work / arm_file(key)
        tf = work / (arm_file(key)[:-5] + ".types.txt")
        tf.write_text("\n".join(type_lines(lin, v["tiers"], gguf_of)) + "\n")
        if not path.exists():
            cmd = [lc.bin_path("llama-quantize"), "--imatrix", a.imatrix or str(Path(a.llama_dir) / "imatrix-C1.gguf")]
            cmd += ["--pure"]
            et = embedding_type(v)
            cmd += ["--token-embedding-type", et, "--output-tensor-type", et, "--tensor-type-file", str(tf)]
            cmd += [str(Path(a.llama_dir) / "model-bf16.gguf"), str(path), "Q6_K", str(a.threads)]
            lc._run(cmd, str(out / "llamacpp_commands.log"))
        types = lc.tensor_types(str(path))
        n_lin = sum(types[gguf_of[m]]["n_elements"] for m in lin)
        lin_bytes = sum(types[gguf_of[m]]["n_bytes"] for m in lin)
        got = {m: types[gguf_of[m]]["type"] for m in lin}
        want = {m: GGML_TYPE[t].upper() for m, t in zip(lin, v["tiers"], strict=True)}
        built[key] = {
            "file": path.name,
            "file_bytes": path.stat().st_size,
            "linear_bpw_exact_bf16": 8 * lin_bytes / n_lin,
            "planned_bpw": v["bpw"],
            "planned_exact_bits": v.get("exact_bits", "idx8"),
            "types_as_planned": got == want and types["token_embd.weight"]["type"] == embedding_type(v).upper(),
            "type_mismatches": {m: [got[m], want[m]] for m in lin if got[m] != want[m]},
            "embedding_type": types["token_embd.weight"]["type"],
        }
        log(out, key, {k: built[key][k] for k in ("file_bytes", "linear_bpw_exact_bf16", "types_as_planned")})
    (out / "h0_files.json").write_text(json.dumps(built, indent=1) + "\n")


def stage_h1(a, out, work, plan, lin, keys, W):
    res = {}
    for key, v in plan["arms"].items():
        sd = lc.load_state_dict(str(work / arm_file(key)), keys)
        bad = []
        for m, t in zip(lin, v["tiers"], strict=True):
            got = sd[m + ".weight"].to(torch.float32).numpy()
            ref = W[m] if t == EXACT else np.load(Path(a.llama_dir) / TIER_ARM[t] / f"{m}.npy").astype(np.float32)
            if got.shape != ref.shape or not np.array_equal(got.view(np.uint32), ref.view(np.uint32)):
                bad.append(m)
        if "embedding_tier" in v:
            got = sd[EMB + ".weight"].to(torch.float32).numpy()
            f = v.get("embedding_file")
            ref = W[EMB] if f is None else np.load(f).astype(np.float32)
            if got.shape != ref.shape or not np.array_equal(got.view(np.uint32), ref.view(np.uint32)):
                bad.append(EMB)
        res[key] = {"linears": len(lin), "equal": len(lin) - len([m for m in bad if m != EMB]), "differ": bad}
        if "embedding_tier" in v:
            res[key]["embedding_equal"] = EMB not in bad
        log(out, key, "h1", res[key]["equal"], "/", len(lin), "linears equal")
        del sd
    (out / "h1_ground_truth.json").write_text(json.dumps(res, indent=1) + "\n")


KLD_RE = {
    "mean_kld": r"Mean\s+KLD:\s+([-\d.]+)\s+±\s+([-\d.]+)",
    "median_kld": r"Median\s+KLD:\s+([-\d.]+)",
    "same_top_p": r"Same top p:\s+([-\d.]+)\s+±\s+([-\d.]+)",
    "ppl_q": r"Mean PPL\(Q\)\s+:\s+([-\d.]+)\s+±\s+([-\d.]+)",
    "ppl_base": r"Mean PPL\(base\)\s+:\s+([-\d.]+)\s+±\s+([-\d.]+)",
}


def parse_kld(text: str) -> dict:
    out = {}
    for k, rx in KLD_RE.items():
        m = re.search(rx, text)
        if m:
            out[k] = [float(x) for x in m.groups()] if len(m.groups()) > 1 else float(m.group(1))
    return out


def backend(gpu: bool) -> tuple[str, list[str], str]:
    """llama-perplexity binary, extra arguments and base-logits file prefix: the CPU build (``build/``), or with
    ``gpu`` the CUDA build (``build-cuda/``, every layer offloaded) with base logits of its own."""
    if gpu:
        return os.path.join(lc.LLAMA_DIR, "build-cuda", "bin", "llama-perplexity"), ["-ngl", "99"], "base_gpu_"
    return lc.bin_path("llama-perplexity"), [], "base_"


def _perplexity(args: list[str], logpath: Path, binary: str | None = None) -> str:
    cmd = [binary or lc.bin_path("llama-perplexity"), *args]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    logpath.write_text(" ".join(cmd) + "\n" + r.stdout + r.stderr)
    if r.returncode:
        raise RuntimeError(f"llama-perplexity exit {r.returncode}, see {logpath.name}")
    return r.stdout + r.stderr


def files(a, work, plan) -> dict[str, Path]:
    f = {f"llama/{t}": Path(a.llama_dir) / f"{t}.gguf" for t in a.stock}
    return f | {k: work / arm_file(k) for k in plan["arms"]}


def stage_h2(a, out, work, plan):
    from transformers import AutoTokenizer

    md = model_dir(a.model, None)
    tok = AutoTokenizer.from_pretrained(md)
    bf16 = str(Path(a.llama_dir) / "model-bf16.gguf")
    logs = out / "kld_logs"
    logs.mkdir(exist_ok=True)
    resf = out / "h2_kld.json"
    res = json.loads(resf.read_text()) if resf.exists() else {"texts": {}, "arms": {}}
    binary, extra, prefix = backend(a.gpu)
    common = ["-c", str(a.ctx), "-t", str(a.threads), "-b", str(min(a.ctx, 2048)), *extra]
    for d in a.texts:
        ids = data.load_set(d, a.data_tag)[: a.text_seqs or a.probe_seqs]  # the first sequences of each set
        txt = work / f"{d}.txt"
        n = lc.write_imatrix_text(ids, tok, str(txt))
        res["texts"][d] = {
            "tokens": n,
            **lc.retokenize_check(bf16, str(txt), ids, log=str(out / "llamacpp_commands.log")),
        }
        base = work / f"{prefix}{d}.kld"
        if not base.exists():
            _perplexity(
                ["-m", bf16, "-f", str(txt), "--kl-divergence-base", str(base), *common],
                logs / f"bf16_{d}.log",
                binary,
            )
        log(out, "h2 base", d, res["texts"][d])
        for key, path in files(a, work, plan).items():
            if d in res["arms"].get(key, {}):
                continue
            t = time.time()
            txt_out = _perplexity(
                ["-m", str(path), "--kl-divergence-base", str(base), "--kl-divergence", *common],
                logs / f"{key.replace('/', '_')}_{d}.log",
                binary,
            )
            res["arms"].setdefault(key, {})[d] = parse_kld(txt_out) | {"seconds": time.time() - t}
            resf.write_text(json.dumps(res, indent=1) + "\n")
            log(out, "h2", key, d, res["arms"][key][d])


def stage_h3(a, out, work, plan):
    resf = out / "h3_bench.json"
    res = json.loads(resf.read_text()) if resf.exists() else {}
    todo = {"bf16": Path(a.llama_dir) / "model-bf16.gguf"} | files(a, work, plan)
    for key, path in todo.items():
        if key in res:
            continue
        cmd = [lc.bin_path("llama-bench"), "-m", str(path), "-p", "512", "-n", "128", "-r", "3"]
        cmd += ["-t", str(a.threads), "-o", "json"]
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        with open(out / "bench_commands.log", "a") as f:
            f.write(" ".join(cmd) + f"\nexit {r.returncode}\n" + r.stderr[-4000:] + "\n")
        if r.returncode:
            raise RuntimeError(f"llama-bench exit {r.returncode} on {key}")
        res[key] = json.loads(r.stdout)
        resf.write_text(json.dumps(res, indent=1) + "\n")
        log(out, "h3", key, [(x["n_prompt"], x["n_gen"], round(x["avg_ts"], 2)) for x in res[key]])


def env_info(a) -> dict:
    def sh(c):
        return subprocess.run(c, check=False, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()

    return {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": sh("git rev-parse HEAD"),
        "git_dirty": sh("git status --porcelain | head -20"),
        "command": " ".join(sys.argv),
        "machine": a.machine,
        "platform": platform.platform(),
        "cpu": sh("lscpu | grep 'Model name' | head -1"),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "llamacpp": lc.versions(),
        "model": a.model,
        "revision": KNOWN_REVISIONS.get(a.model),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--llama-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--idx8-sizes", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--probe-seqs", type=int, default=16)
    ap.add_argument("--machine", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--data-tag", default="qwen3-0.6b-base")
    ap.add_argument("--stock", nargs="+", default=list(STOCK), help="llama.cpp's own files to score in h2 and h3")
    ap.add_argument("--texts", nargs="+", default=list(PROBE), help="h2: the sets to score (default the probe sets)")
    ap.add_argument("--text-seqs", type=int, help="h2: sequences per set (default --probe-seqs)")
    ap.add_argument("--stages", nargs="+", default=["h0", "h1", "h2", "h3"])
    ap.add_argument("--imatrix", help="h0: imatrix file (default <llama-dir>/imatrix-C1.gguf)")
    ap.add_argument("--gpu", action="store_true", help="h2: CUDA build (build-cuda, -ngl 99), base logits on the GPU")
    ap.add_argument("--ctx", type=int, default=512, help="h2: llama-perplexity context (scored on its second half)")
    a = ap.parse_args()
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    (out / f"env_info_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(env_info(a), indent=1) + "\n")
    plan = json.loads(Path(a.plan).read_text())
    # session I's plan marks infeasible arms and arms equal to another (``same_as``): nothing to build for them
    plan["arms"] = {k: v for k, v in plan["arms"].items() if not (v.get("infeasible") or v.get("same_as"))}
    md = model_dir(a.model, None)
    keys = lc.hf_keys_from_dir(md)
    lin = model_order(md)
    if sorted(lin) != sorted(k.removesuffix(".weight") for k in keys if k.split(".")[-2] in LINEAR_SUFFIXES):
        raise SystemExit("model order and safetensors keys name different linears")
    idx8 = json.loads(Path(a.idx8_sizes).read_text())["matrices"]
    n = {m: idx8[m]["n"] for m in lin}
    for key, v in plan["arms"].items():  # the tier lists must reproduce the planned sizes in this order
        got = planned_bpw(lin, n, v["tiers"], {m: idx8[m]["bits"] for m in lin}, v.get("exact_bits"))
        if abs(got - v["bpw"]) > 1e-9:
            raise SystemExit(f"{key}: tiers in model order give {got} bpw, plan says {v['bpw']}")
    import gguf

    n_block = 1 + max(int(m.split(".")[2]) for m in lin)
    tmap = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, n_block)
    gguf_of = {m: tmap.get_name(m + ".weight", try_suffixes=(".weight",)) for m in lin}
    for s in a.stages:
        log(out, "=== stage", s)
        if s == "h0":
            stage_h0(a, out, work, plan, lin, gguf_of)
        elif s == "h1":
            from safetensors import safe_open

            W = {}
            for f in sorted(Path(md).glob("*.safetensors")):
                with safe_open(str(f), "pt") as h:
                    for m in [*lin, EMB]:
                        if m + ".weight" in h.keys():  # noqa: SIM118 (safe_open has no iterator)
                            W[m] = h.get_tensor(m + ".weight").to(torch.float32).numpy()
            stage_h1(a, out, work, plan, lin, keys, W)
        elif s == "h2":
            stage_h2(a, out, work, plan)
        elif s == "h3":
            stage_h3(a, out, work, plan)
    log(out, "SESSION H DONE")


if __name__ == "__main__":
    main()
