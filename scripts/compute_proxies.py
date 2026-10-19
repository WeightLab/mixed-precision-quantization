#!/usr/bin/env python
"""Compute sensitivity proxies (P1, P3, controls, optional P2 Fisher) and the input-side Hessians of a causal LM.

Writes results/<machine>/proxies/<model-tag>/: p1[_bgB]_<calib>.json, p3_none.json, params_none.json,
typemean-p1[_bgB]_<calib>.json, [p2_<calib>.json], H[_bgB]/<matrix>.npy + H[_bgB]/map.json (shared inputs stored once),
env_info.json (merged per run). Definitions: mpq/proxies.py. Run anything over ~400 MB under `flock /tmp/mpq_heavy.lock`.

Example (development box):
  flock /tmp/mpq_heavy.lock .venv/bin/python scripts/compute_proxies.py --model HuggingFaceTB/SmolLM2-135M \
      --model-tag smollm2-135m --calib data/smollm2-135m/C1.npy --calib-tag C1 --machine devbox \
      2>&1 | tee results/devbox/proxies/smollm2-135m/run_C1.log
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from mpq import proxies as P

KNOWN_REVISIONS = {
    "HuggingFaceTB/SmolLM2-135M": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "Qwen/Qwen3-0.6B-Base": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
}


def log(msg: str) -> None:
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return Path(p).name


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True,
                               check=False)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def dump(path: Path, obj) -> None:
    P.dump_json(path, obj)
    log(f"wrote {rel(path)} ({path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None, help="commit hash (default: pinned in KNOWN_REVISIONS)")
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--machine", required=True, help="machine tag for results/<machine>/ (no host or user names)")
    ap.add_argument("--calib", default=None, help="int32 token ids [n_seq, seq] (.npy)")
    ap.add_argument("--calib-tag", default=None, help="name of the calibration set in output names (e.g. C1)")
    ap.add_argument("--random-tokens", type=int, nargs=2, metavar=("N_SEQ", "SEQ"), default=None,
                    help="use uniform random token ids instead of --calib (development only; recorded in env_info)")
    ap.add_argument("--max-seqs", type=int, default=None, help="use only the first N sequences of the set")
    ap.add_argument("--forward-dtype", choices=["bf16", "fp32"], default="fp32",
                    help="dtype of the layer-by-layer forward (weights are loaded in bf16 either way)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--background-bits", type=int, default=16,
                    help="quantize every decoder linear to this RTN width while collecting inputs (16 = BF16 background)")
    ap.add_argument("--no-save-h", action="store_true", help="do not write the Hessian files")
    ap.add_argument("--fisher", action="store_true",
                    help="also compute P2 (diagonal Fisher, fp32 model + grads); refused if the estimate exceeds free RAM")
    ap.add_argument("--fisher-seqs", type=int, default=None, help="sequences for the Fisher (default: all)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out-root", default=str(REPO / "results"))
    args = ap.parse_args()

    t_start = time.time()
    if args.threads:
        torch.set_num_threads(args.threads)
    revision = args.revision or KNOWN_REVISIONS.get(args.model)
    if revision is None:
        sys.exit("no pinned revision for this model: pass --revision <commit hash>")

    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(args.model, revision=revision)

    # ---- calibration ids (a missing file is an error, never a silent fallback: NORMS 5.2)
    if args.calib:
        ids_np = np.load(args.calib)
        calib_tag = args.calib_tag or Path(args.calib).stem
        calib_info = {"path": rel(Path(args.calib)), "sha256": P.sha256_file(args.calib), "shape": list(ids_np.shape)}
    elif args.random_tokens:
        n, s = args.random_tokens
        ids_np = np.random.default_rng(0).integers(0, config.vocab_size, size=(n, s), dtype=np.int64)
        calib_tag = args.calib_tag or "random"
        calib_info = {"random_tokens": [n, s], "rng": "numpy default_rng(0).integers(0, vocab)", "shape": [n, s]}
        log("WARNING: random token ids, not a calibration set (development run)")
    else:
        sys.exit("need --calib PATH or --random-tokens N_SEQ SEQ")
    if args.max_seqs:
        ids_np = ids_np[: args.max_seqs]
    ids = torch.from_numpy(np.ascontiguousarray(ids_np)).long()
    n_seq, seq = ids.shape
    fdtype = torch.float32 if args.forward_dtype == "fp32" else torch.bfloat16
    fbytes = 4 if fdtype == torch.float32 else 2
    bg = "" if args.background_bits >= 16 else f"_bg{args.background_bits}"

    out = Path(args.out_root) / args.machine / "proxies" / args.model_tag
    out.mkdir(parents=True, exist_ok=True)
    hdir = out / f"H{bg}"

    log(f"model {args.model} @ {revision}; calib {calib_tag} {n_seq} x {seq}; forward {args.forward_dtype}; "
        f"background {args.background_bits} bits; bits {args.bits}; group {args.group}")

    model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, dtype=torch.bfloat16)
    model.eval()
    n_params_cfg = sum(p.numel() for p in model.parameters())
    est = P.estimate_peak_bytes(config, n_params_cfg, n_seq, seq, args.batch, fbytes)
    log("estimated peak RSS of the Hessian pass (estimate, from shapes): "
        + ", ".join(f"{k} {v / 2**20:.0f} MiB" for k, v in est.items()))
    log(f"after load: peak RSS {P.rss_peak_mb():.0f} MB (measured)")

    geo = P.attn_geometry(config)
    p1: dict = {}
    p3: dict = {}

    def on_layer(li, lprefix, layer, H, lmap, n_tokens):
        mods = P.linear_modules(layer)
        for sub, m in mods.items():
            name = f"{lprefix}.{sub}"
            res = P.matrix_proxies(m.weight.detach(), H[lmap[name]], name, geo, args.bits, args.group)
            p1[name] = res["p1"]
            if not bg:
                p3[name] = res["p3"]
        if not args.no_save_h:
            P.save_hessians(hdir, H, lmap)

    t_h = time.time()
    _, n_tokens = P.collect_hessians(model, ids, batch=args.batch, dtype=fdtype,
                                     background_bits=args.background_bits, group=args.group,
                                     on_layer=on_layer, free_layers=True, log=log)
    t_h = time.time() - t_h
    peak_h = P.rss_peak_mb()
    log(f"Hessian + proxy pass: {t_h:.1f} s, measured peak RSS {peak_h:.0f} MB")
    del model
    gc.collect()

    tag = f"p1{bg}_{calib_tag}"
    dump(out / f"{tag}.json", p1)
    params, typemean = P.control_proxies(p1, args.bits)
    dump(out / f"typemean-{tag}.json", typemean)
    if not bg:
        dump(out / "p3_none.json", p3)
        dump(out / "params_none.json", params)
    if not args.no_save_h:
        (hdir / "meta.json").write_text(json.dumps({
            "definition": "H = X^T X / n_tokens, X = input of the matrix (pre-hook), fp32 accumulation",
            "n_tokens": n_tokens, "calib": calib_tag, "forward_dtype": args.forward_dtype,
            "background_bits": args.background_bits, "files": "map.json maps matrix -> file (shared inputs stored once)",
        }, indent=1))

    fisher_info = None
    if args.fisher:
        fids = ids[: args.fisher_seqs] if args.fisher_seqs else ids
        n_lin = sum(v["params"] for v in p1.values())
        need = P.fisher_estimate_bytes(n_params_cfg, n_lin, seq, config.vocab_size, config.hidden_size,
                                       config.num_hidden_layers)
        avail = P.mem_available_bytes()
        log(f"Fisher: estimated {need / 2**20:.0f} MiB, MemAvailable {avail / 2**20:.0f} MiB")
        if need > avail:
            log("Fisher: REFUSED (estimate exceeds free RAM); P2 not computed")
            fisher_info = {"status": "refused", "estimate_bytes": need, "mem_available_bytes": avail}
        else:
            t_f = time.time()
            model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, dtype=torch.float32)
            F = P.fisher_diagonal(model, fids, seed=0, log=log)
            _, layers = P.find_layers(model)
            pref, _ = P.find_layers(model)
            p2 = {}
            for li, layer in enumerate(layers):
                for sub, m in P.linear_modules(layer).items():
                    name = f"{pref}.{li}.{sub}"
                    p2[name] = P.matrix_proxies(m.weight.detach(), None, name, geo, args.bits, args.group,
                                                fisher=F[name])["p2"]
            dump(out / f"p2_{calib_tag}.json", p2)
            fisher_info = {"status": "done", "n_seq": int(fids.shape[0]), "seconds": time.time() - t_f,
                           "estimate_bytes": need, "peak_rss_mb": P.rss_peak_mb()}
            del model, F

    import transformers

    run = {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "command": " ".join([rel(Path(sys.argv[0]))] + sys.argv[1:]).replace(str(Path.home()), "~"),
        "machine": args.machine, "cpu": cpu_name(), "threads": torch.get_num_threads(),
        "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
        "numpy": np.__version__,
        "model": args.model, "revision": revision, "calib": calib_info, "calib_tag": calib_tag, "n_tokens": n_tokens,
        "forward_dtype": args.forward_dtype, "background_bits": args.background_bits, "bits": args.bits,
        "group": args.group, "batch": args.batch,
        "rtn": "mpq.quant.rtn",
        "estimated_peak_bytes": est, "measured_peak_rss_mb_hessian_pass": peak_h,
        "seconds_hessian_pass": t_h, "seconds_total": time.time() - t_start, "fisher": fisher_info,
        "outputs": sorted(p.name for p in out.iterdir() if p.is_file() and p.suffix == ".json"),
    }
    ei = out / "env_info.json"
    allruns = json.loads(ei.read_text()) if ei.exists() else {"runs": []}
    allruns["runs"].append(run)
    ei.write_text(json.dumps(allruns, indent=1))
    log(f"done in {time.time() - t_start:.1f} s; measured peak RSS {P.rss_peak_mb():.0f} MB")


if __name__ == "__main__":
    main()
