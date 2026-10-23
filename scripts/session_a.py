"""Session A of round 1 (research/PLAN_ROUND1.md points 15-18; protocol in research/SESSION_A_PROTOCOL.md).

One model is evaluated against a live reference copy of itself on the same device, both computed in fp32 with TF32
off. The test copy's linear weights are overwritten in place by dequantized tensors (mpq.quant), so every arm is a
weight-only change of the same network. Every evaluation appends one line to ``evals.jsonl`` (key, stage, plan
summary, per-domain summary and per-sequence means); full-set evaluations also save per-token KL to ``tokens/``.
A key already in ``evals.jsonl`` is skipped, so a stopped session resumes where it stopped.

Stages (``--stages``, in this order):
  s0  noise and determinism on the device: q = ref gives KL 0; a repeated RTN4 evaluation gives identical arrays;
      TF32 mutant (TF32 on in the test copy only) must give KL > 0; bf16 compute vs fp32 compute; device vs CPU.
  s1  uniform RTN g128 at 2, 3, 4, 8 bits on all linears (embedding at 8 bits in every arm, also alone), full sets.
  s2  single-matrix probes on the probe sets: from BF16 at 2/3/4 bits, from a uniform-3-bit background at 2/4/8
      bits; top 20 re-run on the full calibration-domain set; additivity (30 pairs, 10 sets of 10) at 2 and 4 bits.
  s3  within-matrix decile probes at 2 bits per unit kind (row, col, hidden, kvgroup) ranked by the P1 proxy, with
      3 random-10% controls per kind, on the probe sets.
  s4  matrix-level allocations at the uniform-3 and uniform-4 budgets: tier sets, k = 2/3/4 tiers, continuous;
      controls random x 5 and inverted; unit-level (hidden + kvgroup) allocations; full sets.
  s5  top tier: the most sensitive 5% of linear weights (whole matrices) at BF16 / RTN8 / m4, rest uniform 3 or 4.
  bpw byte-exact container size (mpq.pack + mpq.bpw) of the uniform arms and of each stage-4 sensitivity allocation.

Usage (pod): see pod/run_session_a.sh. Dry run (CPU, SmolLM2, tiny):
  .venv/bin/python scripts/session_a.py --model HuggingFaceTB/SmolLM2-135M --data-tag smollm2-135m \
      --proxies results/devbox/proxies/smollm2-135m/p1_C1.json --out work/dry_a --device cpu --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections import OrderedDict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mpq import alloc, bpw, data, pack, quant

KNOWN_REVISIONS = {
    "Qwen/Qwen3-0.6B-Base": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
    "HuggingFaceTB/SmolLM2-135M": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "HuggingFaceTB/SmolLM2-360M": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
}
EMB = "model.embed_tokens"
LINEAR_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
M4_BPW_ASSUMED = 7.83  # measured on Qwen3-14B (mantissa_compression); an assumption for this model, not measured here

T0 = time.time()


def _trim_host_memory():
    """Return freed heap pages to the OS (glibc), so a capped container sees the real footprint."""
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.0f}s]", *a, flush=True)


# ------------------------------------------------------------------------------------------------ weights and plans

_W: dict[str, np.ndarray] = {}  # original weights (fp32 numpy)
POOL = None  # worker pool, forked in main() before any model is loaded so the workers stay small


def _q_worker(args):
    name, w, spec = args
    return name, quant.quantize_matrix(name, w, spec)


class Weights:
    """Original weights, an LRU cache of uniform RTN versions (bounded in bytes: rented containers may cap host RAM
    well below the advertised size), and a process pool for quantizing many matrices at once."""

    def __init__(self, sd: dict, linears: list[str], workers: int, cache_gb: float = 4.0):
        global _W
        self.linears = linears
        # copy: on a CPU device the state dict aliases the parameters, which the test copy overwrites
        _W = {n: sd[n + ".weight"].float().numpy().copy() for n in [*linears, EMB]}
        self.n = {n: int(_W[n].size) for n in _W}
        self.cache: OrderedDict[tuple[str, int], torch.Tensor] = OrderedDict()
        self.cache_bytes = 0
        self.cache_max = int(cache_gb * 2**30)
        self.pool = POOL if workers > 1 else None

    def quantize_many(self, items: list[tuple[str, dict]]) -> dict[str, np.ndarray]:
        jobs = [(n, _W[n], spec) for n, spec in items]
        if self.pool is None or len(jobs) == 1:
            return dict(map(_q_worker, jobs))
        return dict(self.pool.imap_unordered(_q_worker, jobs, chunksize=1))

    def _put(self, key, t: torch.Tensor):
        self.cache[key] = t
        self.cache_bytes += t.numel() * 4
        while self.cache_bytes > self.cache_max and len(self.cache) > 1:
            _k, old = self.cache.popitem(last=False)
            self.cache_bytes -= old.numel() * 4

    def ensure(self, pairs) -> dict:
        """{(name, bits): tensor} for every pair; misses are quantized together in the pool."""
        out, todo = {}, []
        for n, b in pairs:
            if b == 16:
                out[(n, b)] = torch.from_numpy(_W[n])
            elif (n, b) in self.cache:
                self.cache.move_to_end((n, b))
                out[(n, b)] = self.cache[(n, b)]
            else:
                todo.append((n, b))
        if todo:
            t = time.time()
            for b in sorted({b for _, b in todo}):
                items = [(n, {"bits": b, "group": 128}) for n, bb in todo if bb == b]
                for n, w in self.quantize_many(items).items():
                    out[(n, b)] = torch.from_numpy(w)
                    self._put((n, b), out[(n, b)])
            if len(todo) > 10:
                log(
                    f"RTN: {len(todo)} matrices quantized in {time.time() - t:.1f} s (cache {self.cache_bytes / 2**30:.2f} GiB)"
                )
        return out

    def uniform(self, name: str, bits: int) -> torch.Tensor:
        return self.ensure([(name, bits)])[(name, bits)]

    def fill(self, bits_list, names=None):
        """Prefill only what fits in the cache (the rest is quantized on demand)."""
        names = names or [*self.linears, EMB]
        per = sum(self.n[n] for n in names) * 4
        keep = [b for b in bits_list if b != 16][: max(1, self.cache_max // max(per, 1))]
        self.ensure([(n, b) for b in keep for n in names])

    def resolve(self, plan: dict) -> dict[str, tuple]:
        """plan {name: spec} -> {name: (key, tensor)}; uniform specs come from the cache, mapped specs are quantized."""
        out, mapped, uni = {}, [], []
        for name, spec in plan.items():
            if spec.get("maps"):
                mapped.append((name, spec))
            elif spec.get("m4"):
                out[name] = (("m4",), m4_round(torch.from_numpy(_W[name])))
            elif spec.get("file"):  # precomputed dequantized weights (GPTQ, llama.cpp; session B)
                w = np.load(spec["file"]).astype(np.float32, copy=False)
                if w.shape != _W[name].shape:
                    raise ValueError(f"{spec['file']}: shape {w.shape} != {_W[name].shape}")
                out[name] = (("file", spec["file"]), torch.from_numpy(w))
            else:
                uni.append((name, int(spec["bits"])))
        got = self.ensure(uni)
        for name, b in uni:
            out[name] = ((b,), got[(name, b)])
        if mapped:
            for n, w in self.quantize_many(mapped).items():
                out[n] = (("map", id(plan)), torch.from_numpy(w))
        return out


def m4_round(w: torch.Tensor) -> torch.Tensor:
    """BF16 value with its 7-bit mantissa rounded to 4 bits, round-to-nearest-even on the raw bits (carry into the
    exponent), as mantissa_compression/side_quests/eight_bits_twelve_bits_of_precision/ppl.py. Returned as fp32."""
    u = w.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    drop = 3
    half = 1 << (drop - 1)
    odd = (u >> drop) & 1
    r = ((u + half - 1 + odd) >> drop) << drop
    return r.to(torch.int16).view(torch.bfloat16).float()


class TestModel:
    """The test copy: tracks which version of each matrix is loaded and copies only the ones that change."""

    def __init__(self, model, W: Weights, device):
        self.m = model
        self.W = W
        self.params = {n: model.get_submodule(n).weight for n in [*W.linears, EMB]}
        self.cur = {n: ("orig",) for n in self.params}
        self.device = device

    @torch.no_grad()
    def load(self, plan: dict):
        """Set every linear and the embedding: names in ``plan`` get their spec, the others the original weights."""
        res = self.W.resolve(plan)
        for n, p in self.params.items():
            if n in res:
                key, t = res[n]
            else:
                key, t = ("orig",), torch.from_numpy(_W[n])
            if key[0] == "map" or key != self.cur[n]:
                # dtype on the host, then one host-to-device copy: no second device copy of the 0.6 GB embedding
                p.data.copy_(t.to(p.dtype))
                self.cur[n] = key


def uniform_plan(names, bits, emb_bits=8) -> dict:
    p = {n: {"bits": bits, "group": 128} for n in names}
    if emb_bits is not None:
        p[EMB] = {"bits": emb_bits, "group": 128}
    return p


def plan_summary(plan: dict, W: Weights) -> dict:
    """Weights per bit width over the linears (maps expanded), for the record."""
    cnt: dict[str, int] = {}
    for n in W.linears:
        spec = plan.get(n, {"bits": 16})
        if spec.get("m4") or spec.get("file"):
            k = "m4" if spec.get("m4") else spec.get("label", "file")
            cnt[k] = cnt.get(k, 0) + W.n[n]
            continue
        m = quant.spec_map(n, spec, _W[n].shape)
        if m is None:
            cnt[str(spec["bits"])] = cnt.get(str(spec["bits"]), 0) + W.n[n]
        else:
            _k, axis, per = m
            other = _W[n].shape[1 - axis]
            for b, c in zip(*np.unique(per, return_counts=True), strict=True):
                cnt[str(int(b))] = cnt.get(str(int(b)), 0) + int(c) * other
    emb = plan.get(EMB, {"bits": 16})
    return {"weights_per_bits": cnt, "embedding_bits": emb.get("bits", emb.get("label", 16))}


# ------------------------------------------------------------------------------------------------------- evaluation


def _lp_chunks(model, x: torch.Tensor, chunk: int):
    """Log-probs at positions 0 .. T-2 as (first position, tensor) pieces. ``chunk`` 0: one piece from the model's own
    forward (the harness until 2026-10-23); otherwise the decoder runs once and the head is applied to ``chunk``
    positions at a time, so the full-vocabulary logits of a whole sequence never sit on the device at once."""
    if not chunk:
        yield 0, torch.log_softmax(model(input_ids=x).logits[:, :-1].float(), -1)
        return
    h = model.model(input_ids=x).last_hidden_state
    head = model.get_output_embeddings()
    n = x.shape[1] - 1
    for p in range(0, n, chunk):
        yield p, torch.log_softmax(head(h[:, p : min(p + chunk, n)]).float(), -1)


@torch.no_grad()
def ref_log_probs(ref, ids: np.ndarray, batch: int, device, chunk: int = 0) -> torch.Tensor:
    """The reference's log-probs for ``ids`` (n, T-1, vocab) in host memory, computed exactly as ``kl_eval`` computes
    them for a live reference (same batches, same chunks), so passing this tensor as ``ref`` gives the same KL."""
    n, T = ids.shape
    out = None
    for s in range(0, n, batch):
        x = torch.as_tensor(ids[s : s + batch], dtype=torch.long, device=device)
        for p, lp in _lp_chunks(ref, x, chunk):
            if out is None:
                out = torch.empty((n, T - 1, lp.shape[-1]), dtype=lp.dtype)
            out[s : s + len(x), p : p + lp.shape[1]] = lp.cpu()
    return out


@torch.no_grad()
def kl_eval(ref, q, ids: np.ndarray, batch: int, device, keep_tokens: bool = False, chunk: int = 0) -> dict:
    """Same definitions as mpq.eval.token_metrics (KL(P_ref || Q) per scored position, first token not scored),
    computed on ``device``. Returns per-sequence means (float64) and optionally per-token KL (float32). ``ref`` is the
    live reference model or its log-probs from ``ref_log_probs`` (same ``batch`` and ``chunk``).

    Besides the mean over all T - 1 positions (``kl_seq``), per sequence: position 0 alone (``kl_seq_pos0``, the
    prediction after one token), positions 1 .. T-2 (``kl_seq_pos1``, the primary metric since 2026-10-23, RESULTS.md
    § Session H) and positions T//2 .. T-2 (``kl_seq_half2``, the window llama-perplexity scores)."""
    n, T = ids.shape
    kl_seq = np.empty(n)
    kl_pos0, kl_pos1, kl_half2 = np.empty(n), np.empty(n), np.empty(n)
    flip_seq = np.empty(n)
    dce_seq = np.empty(n)
    tok = np.empty((n, T - 1), np.float32) if keep_tokens else None
    cached = isinstance(ref, torch.Tensor)
    for s in range(0, n, batch):
        x = torch.as_tensor(ids[s : s + batch], dtype=torch.long, device=device)
        b = len(x)
        kl = torch.empty((b, T - 1), device=device)
        flip = torch.empty((b, T - 1), dtype=torch.bool, device=device)
        dce = torch.empty((b, T - 1), device=device)
        ref_chunks = None if cached else _lp_chunks(ref, x, chunk)
        for p, lq in _lp_chunks(q, x, chunk):
            L = lq.shape[1]
            lp = ref[s : s + b, p : p + L].to(device) if cached else next(ref_chunks)[1]
            kl[:, p : p + L] = (lp.exp() * (lp - lq)).sum(-1)
            flip[:, p : p + L] = lp.argmax(-1) != lq.argmax(-1)
            tg = x[:, 1 + p : 1 + p + L, None]
            dce[:, p : p + L] = (lp.gather(-1, tg) - lq.gather(-1, tg))[..., 0]
            del lp, lq
        kd = kl.double()
        kl_seq[s : s + b] = kd.mean(1).cpu().numpy()
        kl_pos0[s : s + b] = kd[:, 0].cpu().numpy()
        kl_pos1[s : s + b] = kd[:, 1:].mean(1).cpu().numpy()
        kl_half2[s : s + b] = kd[:, T // 2 :].mean(1).cpu().numpy()
        flip_seq[s : s + b] = flip.double().mean(1).cpu().numpy()
        dce_seq[s : s + b] = dce.double().mean(1).cpu().numpy()
        if tok is not None:
            tok[s : s + b] = kl.cpu().numpy()
        del kl, kd
    return {
        "kl_seq": kl_seq,
        "kl_seq_pos0": kl_pos0,
        "kl_seq_pos1": kl_pos1,
        "kl_seq_half2": kl_half2,
        "flip_seq": flip_seq,
        "dce_seq": dce_seq,
        "tokens": tok,
    }


def build_ref(tm: TestModel, sets: dict, batch: int, device, chunk: int) -> dict:
    """Reference log-probs of each set from the test copy itself with every matrix restored to the original weights
    (``--ref-cache``: one model on the device instead of two)."""
    tm.load({})
    return {d: ref_log_probs(tm.m, ids, batch, device, chunk) for d, ids in sets.items()}


class Recorder:
    def __init__(self, out: Path):
        self.out = out
        (out / "tokens").mkdir(parents=True, exist_ok=True)
        self.path = out / "evals.jsonl"
        self.done: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.done[r["key"]] = r

    def has(self, key):
        return key in self.done

    def add(self, key, stage, sets, results: dict, extra: dict):
        rec = {"key": key, "stage": stage, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra, "domains": {}}
        toks = {}
        for dom, r in results.items():
            rec["domains"][dom] = {
                "set": sets[dom],
                "n_seq": len(r["kl_seq"]),
                "mean_kl": float(r["kl_seq"].mean()),
                "flip_rate": float(r["flip_seq"].mean()),
                "mean_dce": float(r["dce_seq"].mean()),
                "kl_seq": r["kl_seq"].tolist(),
                "flip_seq": r["flip_seq"].tolist(),
                "dce_seq": r["dce_seq"].tolist(),
            }
            for k in ("pos0", "pos1", "half2"):  # absent in records written before 2026-10-23
                if f"kl_seq_{k}" in r:
                    rec["domains"][dom][f"mean_kl_{k}"] = float(r[f"kl_seq_{k}"].mean())
                    rec["domains"][dom][f"kl_seq_{k}"] = r[f"kl_seq_{k}"].tolist()
            if r["tokens"] is not None:
                toks[dom] = r["tokens"]
        if toks:
            np.savez_compressed(self.out / "tokens" / f"{key.replace('/', '_')}.npz", **toks)
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        self.done[key] = rec
        return rec


class Session:
    def __init__(self, args):
        self.a = args
        self.dev = torch.device(args.device)
        self.out = Path(args.out)
        self.rec = Recorder(self.out)
        from transformers import AutoModelForCausalLM

        rev = args.revision or KNOWN_REVISIONS.get(args.model)
        # loaded straight onto the device: a CPU staging copy of each model costs host RAM a rented container may not have
        kw = {"revision": rev, "dtype": torch.float32, "device_map": str(self.dev)}
        # --ref-cache: no live reference; its log-probs are computed once per set from the test copy at the original
        # weights and kept in host RAM (n x (T-1) x vocab fp32: 9.9 GB for the 2 x 16 x 512 probe sets of Qwen3-0.6B)
        self.ref = None if args.ref_cache else AutoModelForCausalLM.from_pretrained(args.model, **kw).eval()
        self.qm = AutoModelForCausalLM.from_pretrained(args.model, **kw).eval()
        self.ref_lp: dict[str, dict] = {}
        sd = {k: v.detach().to("cpu", copy=True) for k, v in self.qm.state_dict().items()}
        linears = [
            n.removesuffix(".weight") for n in sd if n.endswith(".weight") and n.split(".")[-2] in LINEAR_SUFFIXES
        ]
        if args.limit_matrices:
            linears = linears[: args.limit_matrices]
        self.W = Weights(sd, linears, args.workers, args.cache_gb)
        del sd
        _trim_host_memory()
        self.q = TestModel(self.qm, self.W, self.dev)
        self.cfg = self.qm.config
        self.sets = self._load_sets()
        self.n_lin = sum(self.W.n[n] for n in linears)
        log(f"model {args.model}@{rev}: {len(linears)} linears, {self.n_lin} linear weights, device {self.dev}")

    def _load_sets(self):
        a = self.a
        seq = a.seq
        tag = a.data_tag

        def ld(name, k):
            x = data.load_set(name, tag)[:k, :seq]
            return np.ascontiguousarray(x)

        return {
            "probe": {"C1p": ld("C1p", a.probe_seqs), "C2": ld("C2", a.probe_seqs)},
            "full": {"E1": ld("E1", a.eval_seqs), "E2": ld("E2", a.eval_seqs), "E3": ld("E3", a.e3_seqs)},
            "calib_full": {"C1p": ld("C1p", a.eval_seqs)},
        }

    def evaluate(self, key, stage, plan, which="probe", extra=None, tokens=None):
        if self.rec.has(key):
            return self.rec.done[key]
        sets = self.sets[which]
        if self.ref is None and which not in self.ref_lp:
            t = time.time()
            self.ref_lp[which] = build_ref(self.q, sets, self.a.batch, self.dev, self.a.pos_chunk)
            gb = sum(v.numel() * v.element_size() for v in self.ref_lp[which].values()) / 1e9
            log(f"reference log-probs for {which}: {gb:.2f} GB host RAM ({time.time() - t:.1f} s)")
        t = time.time()
        self.q.load(plan)
        keep = (which != "probe") if tokens is None else tokens
        res = {
            d: kl_eval(
                self.ref if self.ref is not None else self.ref_lp[which][d],
                self.qm,
                ids,
                self.a.batch,
                self.dev,
                keep,
                self.a.pos_chunk,
            )
            for d, ids in sets.items()
        }
        names = {d: f"{d}[:{len(ids)}]x{ids.shape[1]}" for d, ids in sets.items()}
        ex = {"plan": plan_summary(plan, self.W), "seconds": round(time.time() - t, 2), **(extra or {})}
        if self.dev.type == "cuda":
            ex["cuda_max_allocated_gb"] = torch.cuda.max_memory_allocated(self.dev) / 1e9
        r = self.rec.add(key, stage, names, res, ex)
        log(
            f"{key}: "
            + ", ".join(f"{d} KL {v['mean_kl']:.6g}" for d, v in r["domains"].items())
            + f" ({ex['seconds']} s)"
        )
        return r


# ----------------------------------------------------------------------------------------------------------- stages


def stage_s0(S: Session):
    assert S.ref is not None, "stage s0 needs the live reference (run without --ref-cache)"
    lin = S.W.linears
    e1 = {"E1": S.sets["full"]["E1"][: S.a.probe_seqs]}
    # q == ref: exact zero
    S.q.load({})
    r = kl_eval(S.ref, S.qm, e1["E1"], S.a.batch, S.dev)
    res = {"identity_max_seq_kl": float(np.abs(r["kl_seq"]).max()), "identity_flip": float(r["flip_seq"].max())}
    # repeat
    S.q.load(uniform_plan(lin, 4))
    r1 = kl_eval(S.ref, S.qm, e1["E1"], S.a.batch, S.dev, True)
    r2 = kl_eval(S.ref, S.qm, e1["E1"], S.a.batch, S.dev, True)
    res["repeat_identical_tokens"] = bool(np.array_equal(r1["tokens"], r2["tokens"]))
    res["rtn4_mean_kl_E1_probe"] = float(r1["kl_seq"].mean())
    # TF32 mutant: TF32 on for the test copy only must change the result (shows the check above can fail)
    S.q.load({})
    if S.dev.type == "cuda":
        try:
            res["tf32_mutant_mean_kl"] = kl_eval_tf32(S, e1["E1"])
        except Exception as e:  # noqa: BLE001  (recorded; the session goes on)
            res["tf32_mutant_mean_kl"] = f"ERROR: {e!r}"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        res["tf32_mutant_mean_kl"] = "SKIP: not a CUDA device"
    # bf16 compute of the same (bf16-exact) weights vs fp32 compute
    qb = S.qm.to(torch.bfloat16)
    r = kl_eval(S.ref, qb, e1["E1"], S.a.batch, S.dev)
    res["bf16_compute_mean_kl"] = float(r["kl_seq"].mean())
    res["bf16_compute_flip"] = float(r["flip_seq"].mean())
    S.qm.to(torch.float32)
    S.q.cur = {n: ("stale",) for n in S.q.cur}
    S.q.load({})
    # device vs CPU (fp32 both), 2 sequences
    if S.dev.type != "cpu":
        try:
            x = torch.as_tensor(e1["E1"][:2], dtype=torch.long)
            with torch.no_grad():
                lg = torch.log_softmax(S.ref(input_ids=x.to(S.dev)).logits[:, :-1].float(), -1).cpu()
                S.ref.to("cpu")  # moved, not copied: host RAM is capped
                try:
                    lc = torch.log_softmax(S.ref(input_ids=x).logits[:, :-1].float(), -1)
                finally:
                    S.ref.to(S.dev)
            res["device_vs_cpu_mean_kl"] = float((lg.exp() * (lg - lc)).sum(-1).double().mean())
            res["device_vs_cpu_flip"] = float((lg.argmax(-1) != lc.argmax(-1)).double().mean())
            del lg, lc
        except Exception as e:  # noqa: BLE001
            res["device_vs_cpu"] = f"ERROR: {e!r}"
    (S.out / "s0_noise.json").write_text(json.dumps(res, indent=1) + "\n")
    log("s0", res)
    if res["identity_max_seq_kl"] != 0.0 or not res["repeat_identical_tokens"]:
        log("WARNING: identity KL not exactly 0 or repeat not identical; see s0_noise.json")


def kl_eval_tf32(S, ids):
    # the reference forward must stay in exact fp32: compute it first with TF32 off, then the test copy with TF32 on
    with torch.no_grad():
        out = []
        for s in range(0, len(ids), S.a.batch):
            x = torch.as_tensor(ids[s : s + S.a.batch], dtype=torch.long, device=S.dev)
            torch.backends.cuda.matmul.allow_tf32 = False
            lp = torch.log_softmax(S.ref(input_ids=x).logits[:, :-1].float(), -1)
            torch.backends.cuda.matmul.allow_tf32 = True
            lq = torch.log_softmax(S.qm(input_ids=x).logits[:, :-1].float(), -1)
            out.append(float((lp.exp() * (lp - lq)).sum(-1).double().mean()))
    return float(np.mean(out))


def stage_s1(S: Session):
    lin = S.W.linears
    S.W.fill([2, 3, 4, 8])
    S.evaluate("s1/emb8_only", "s1", {EMB: {"bits": 8, "group": 128}}, "full")
    for b in (8, 4, 3, 2):
        S.evaluate(f"s1/uniform{b}", "s1", uniform_plan(lin, b), "full")
        S.evaluate(f"s1/uniform{b}@probe", "s1", uniform_plan(lin, b), "probe")


def stage_s2(S: Session):
    lin = S.W.linears
    S.W.fill([2, 3, 4, 8])
    base16 = uniform_plan(lin, 16)
    base3 = uniform_plan(lin, 3)
    S.evaluate("s2/bg16", "s2", base16, "probe")
    S.evaluate("s2/bg3", "s2", base3, "probe")
    for i, m in enumerate(lin):
        for b in (2, 3, 4):
            S.evaluate(f"s2/bg16/{m}/{b}", "s2", {**base16, m: {"bits": b, "group": 128}}, "probe")
        for b in (2, 4, 8):
            S.evaluate(f"s2/bg3/{m}/{b}", "s2", {**base3, m: {"bits": b, "group": 128}}, "probe")
        if i % 50 == 49:  # drift check: the backgrounds again
            S.evaluate(f"s2/bg16/repeat{i}", "s2", base16, "probe")
            S.evaluate(f"s2/bg3/repeat{i}", "s2", base3, "probe")
    # top 20 at 3 bits from BF16, re-run on the full calibration-domain set
    d = singles(S, "bg16", 3)
    top = sorted(d, key=d.get, reverse=True)[:20]
    S.evaluate("s2/bg16@calib_full", "s2", base16, "calib_full", tokens=False)
    for m in top:
        S.evaluate(
            f"s2/bg16/{m}/3@calib_full", "s2", {**base16, m: {"bits": 3, "group": 128}}, "calib_full", tokens=False
        )
    # additivity from BF16 at 2 and 4 bits
    rng = np.random.default_rng(1234)
    pairs = [tuple(rng.choice(len(lin), 2, replace=False)) for _ in range(30)]
    sets10 = [tuple(rng.choice(len(lin), 10, replace=False)) for _ in range(10)]
    (S.out / "s2_additivity_sets.json").write_text(
        json.dumps({"pairs": [[lin[i] for i in p] for p in pairs], "sets10": [[lin[i] for i in s] for s in sets10]})
        + "\n"
    )
    for b in (4, 2):
        for j, grp in enumerate([*pairs, *sets10]):
            kind = "pair" if len(grp) == 2 else "set10"
            plan = {**base16, **{lin[i]: {"bits": b, "group": 128} for i in grp}}
            S.evaluate(f"s2/add/{kind}{j}/{b}", "s2", plan, "probe", extra={"members": [lin[i] for i in grp]})


def singles(S: Session, bg: str, b: int, dom=None) -> dict[str, float]:
    """Mean ΔKL (probe sets, mean over domains unless ``dom``) of each single-matrix probe against its background."""
    base = S.rec.done[f"s2/{bg}"]["domains"]
    out = {}
    for m in S.W.linears:
        r = S.rec.done.get(f"s2/{bg}/{m}/{b}")
        if r is None:
            continue
        doms = [dom] if dom else list(r["domains"])
        out[m] = float(np.mean([r["domains"][d]["mean_kl"] - base[d]["mean_kl"] for d in doms]))
    return out


def load_proxies(path):
    return json.loads(Path(path).read_text())


def decile_units(S: Session, P: dict, kind: str, key="units_b2"):
    """[(plan_prefix, unit scores)] for a unit kind: per matrix for row/col, per layer for hidden/kvgroup."""
    lin = set(S.W.linears)
    if kind in ("row", "col"):
        return [(m, np.asarray(P[m][key][kind])) for m in S.W.linears if kind in P[m][key]]
    from mpq.proxies import layer_units

    lu = layer_units({m: v for m, v in P.items() if m in lin}, kind, key)
    return [(layer, np.asarray(v)) for layer, v in lu.items()]


def unit_plan(kind: str, owner: str, bits: np.ndarray, base_bits: int = 16) -> dict:
    if kind == "hidden":
        return quant.hidden_plan(owner, bits)
    if kind == "kvgroup":
        return quant.kvgroup_plan(owner, bits)
    return {owner: {"bits": int(bits.max()), "group": 128, "maps": {kind: bits}}}


def stage_s3(S: Session):
    if not Path(S.a.proxies).exists():
        log(f"SKIP s3: proxies file {S.a.proxies} not present yet (rerun the stage when it is)")
        return
    P = load_proxies(S.a.proxies)
    base16 = uniform_plan(S.W.linears, 16)
    for kind in ("row", "col", "hidden", "kvgroup"):
        owners = decile_units(S, P, kind)
        for d in range(10):
            plan = dict(base16)
            for owner, sc in owners:
                rank = np.argsort(np.argsort(sc, kind="stable"), kind="stable")  # 0 = least sensitive
                dec = rank * 10 // len(sc)
                bits = np.where(dec == d, 2, 16)
                if (bits == 2).any():
                    plan.update(unit_plan(kind, owner, bits))
            S.evaluate(f"s3/{kind}/decile{d}", "s3", plan, "probe")
        for seed in range(3):
            rng = np.random.default_rng(seed)
            plan = dict(base16)
            for owner, sc in owners:
                bits = np.full(len(sc), 16)
                bits[rng.permutation(len(sc))[: max(1, len(sc) // 10)]] = 2
                plan.update(unit_plan(kind, owner, bits))
            S.evaluate(f"s3/{kind}/random10_{seed}", "s3", plan, "probe")


def cost_table(S: Session, bg: str, tiers) -> np.ndarray:
    """Predicted ΔKL of each matrix at each tier width, relative to all-BF16 (bg16) or to the 3-bit background (bg3).

    Measured widths: bg16 2/3/4, bg3 2/4/8 (3 is the background itself, cost 0 relative to it). Other widths are
    estimated from the nearest measured width w below them by the high-rate rule ΔKL ∝ 4^-(b - w) relative to 16 bits;
    16 bits costs 0 (bg16) or the negative of the 8-bit gain extrapolated (bg3). Written to the session record.
    """
    lin = S.W.linears
    meas = {b: singles(S, bg, b) for b in ((2, 3, 4) if bg == "bg16" else (2, 4, 8))}
    out = np.zeros((len(lin), len(tiers)))
    for i, m in enumerate(lin):
        if bg == "bg16":
            known = {2: meas[2][m], 3: meas[3][m], 4: meas[4][m], 16: 0.0}
        else:
            # relative to all-3-bit: cost(3) = 0; the gain of going to 16 is extrapolated from 8 as 1/(1 - 4^-?) ~ 8
            known = {2: meas[2][m], 3: 0.0, 4: meas[4][m], 8: meas[8][m]}
            known[16] = known[8] - (known[4] - known[8]) / 255.0  # remaining error at 8 bits ~ 1/256 of the 4-bit one
        for j, b in enumerate(tiers):
            if b in known:
                out[i, j] = known[b]
                continue
            w = max(k for k in known if k < b and k != 16)
            ref16 = known[16]
            out[i, j] = ref16 + (known[w] - ref16) * 4.0 ** (-(b - w))
    return out


def alloc_plan(S: Session, a: alloc.Allocation) -> dict:
    p = {m: {"bits": int(b), "group": 128} for m, b in zip(S.W.linears, a.bits, strict=True)}
    p[EMB] = {"bits": 8, "group": 128}
    return p


def budget_bits(S: Session, b: int) -> float:
    return S.n_lin * (b + (16 + b) / 128)


def stage_s4(S: Session):
    lin = S.W.linears
    n = np.array([S.W.n[m] for m in lin], np.float64)
    tol = alloc.bpw_tolerance(int(n.sum()), 0.01)
    S.W.fill([2, 3, 4, 5, 6, 8])
    record = {}
    for B in (3, 4):
        budget = budget_bits(S, B)
        for bg in ("bg3", "bg16"):
            for tiers in ((8, 4, 2), (8, 4, 3), (6, 4, 3)):
                Ssens = cost_table(S, bg, tiers)
                C = alloc.size_table(n, tiers)
                try:
                    a = alloc.allocate(Ssens, C, budget, tiers)
                except alloc.Infeasible as e:
                    record[f"B{B}/{bg}/{tiers}"] = f"infeasible: {e}"
                    continue
                key = f"s4/B{B}/{bg}/t{'-'.join(map(str, tiers))}"
                record[key] = {
                    "bits": a.bits.tolist(),
                    "objective": a.objective,
                    "size_bits": a.size_bits,
                    "budget_bits": budget,
                }
                if len(set(a.bits.tolist())) == 1:
                    log(f"{key}: allocation is uniform ({a.bits[0]} bits); evaluated once in s1")
                    continue
                S.evaluate(key + "/sens", "s4", alloc_plan(S, a), "full", extra={"size_bits": a.size_bits})
                if bg != "bg3":
                    continue
                for cname in ["inverted", *[f"random{sd}" for sd in range(5)]]:
                    try:
                        if cname == "inverted":
                            ca = alloc.inverted_alloc(a, Ssens, C, n, tol)
                        else:
                            ca = alloc.random_alloc(a, C, n, int(cname[6:]), tol, S=Ssens)
                    except alloc.Infeasible as e:  # size could not be matched within 0.01 bpw: recorded, not run
                        record[f"{key}/{cname}"] = f"infeasible: {e}"
                        log(f"{key}/{cname}: {e}")
                        continue
                    record[f"{key}/{cname}"] = {
                        "bits": ca.bits.tolist(),
                        "objective": ca.objective,
                        "size_bits": ca.size_bits,
                    }
                    S.evaluate(f"{key}/{cname}", "s4", alloc_plan(S, ca), "full", extra={"size_bits": ca.size_bits})
        # number of tiers and continuous, bg3 costs
        cand = alloc.CONTINUOUS
        Sfull = cost_table(S, "bg3", cand)
        Cfull = alloc.size_table(n, cand)
        for k in (2, 3, 4):
            try:
                a = alloc.allocate_n_tiers(Sfull, Cfull, budget, cand, k)
            except alloc.Infeasible as e:
                record[f"s4/B{B}/k{k}"] = f"infeasible: {e}"
                continue
            record[f"s4/B{B}/k{k}"] = {"bits": a.bits.tolist(), "objective": a.objective, "tiers": a.tiers}
            S.evaluate(
                f"s4/B{B}/k{k}",
                "s4",
                alloc_plan(S, a),
                "full",
                extra={"size_bits": a.size_bits, "tiers": list(a.tiers)},
            )
        a = alloc.allocate(Sfull, Cfull, budget, cand)
        record[f"s4/B{B}/continuous"] = {"bits": a.bits.tolist(), "objective": a.objective}
        S.evaluate(f"s4/B{B}/continuous", "s4", alloc_plan(S, a), "full", extra={"size_bits": a.size_bits})
        if S.a.proxies and Path(S.a.proxies).exists():
            stage_s4_units(S, B, budget, record)
        else:
            log(f"SKIP unit-level allocations at B{B}: proxies file not present (rerun s4 when it is)")
    (S.out / "s4_allocations.json").write_text(json.dumps(record) + "\n")


def stage_s4_units(S: Session, B: int, budget: float, record: dict):
    """Unit-level allocation: MLP hidden units and attention KV groups, tiers {8,4,2} and {8,4,3}. Unit costs are the
    P1 proxy of the unit scaled per layer group so that its matrix sum equals the measured single-matrix ΔKL (bg16)."""
    P = load_proxies(S.a.proxies)
    lin = S.W.linears
    from mpq.proxies import layer_units

    sub = {m: v for m, v in P.items() if m in set(lin)}
    meas = {b: singles(S, "bg16", b) for b in (2, 3, 4)}
    units, owners = [], []
    for kind in ("hidden", "kvgroup"):
        per_b = {b: layer_units(sub, kind, {2: "units_b2", 3: "units", 4: "units_b4"}[b]) for b in (2, 3, 4)}
        for layer in per_b[3]:
            mats = [m for m in lin if m.startswith(layer + ".") and (("mlp" in m) == (kind == "hidden"))]
            sc = {}
            for b in (2, 3, 4):
                u = np.asarray(per_b[b][layer])
                alpha = sum(meas[b].get(m, 0.0) for m in mats) / max(u.sum(), 1e-30)
                sc[b] = alpha * u
            w_per_unit = sum(S.W.n[m] for m in mats) // len(sc[3])
            for j in range(len(sc[3])):
                units.append((sc[2][j], sc[3][j], sc[4][j], w_per_unit))
                owners.append((kind, layer, j, len(sc[3])))
    U = np.array(units)
    n = U[:, 3]
    for tiers in ((8, 4, 2), (8, 4, 3)):
        cols = []
        for b in tiers:
            if b in (2, 3, 4):
                cols.append(U[:, (2, 3, 4).index(b)])
            else:  # 8 bits: 1/256 of the 4-bit cost (high-rate estimate)
                cols.append(U[:, 2] / 256.0)
        Ssens = np.stack(cols, 1)
        C = alloc.size_table(n, tiers)
        try:
            a = alloc.allocate(Ssens, C, budget, tiers, method="greedy", map_units=len(n))
        except alloc.Infeasible as e:
            record[f"s4/B{B}/units/{tiers}"] = f"infeasible: {e}"
            continue
        key = f"s4/B{B}/units/t{'-'.join(map(str, tiers))}"
        if len(set(a.bits.tolist())) == 1:
            log(f"{key}: uniform, skipped")
            continue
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
                plan.update(unit_plan(kind, layer, bits))
            S.evaluate(
                f"{key}/{name}", "s4", plan, "full", extra={"size_bits": al.size_bits, "map_bits": al.overhead_bits}
            )
        record[key] = {"objective": a.objective, "size_bits": a.size_bits, "overhead_bits": a.overhead_bits}


def stage_s5(S: Session):
    """Top 5% of linear weights by measured sensitivity per weight (bg16, 3 bits) at BF16 / RTN8 / m4."""
    lin = S.W.linears
    d = singles(S, "bg16", 3)
    order = sorted(lin, key=lambda m: d[m] / S.W.n[m], reverse=True)
    top, acc = [], 0
    for m in order:
        if acc >= 0.05 * S.n_lin:
            break
        top.append(m)
        acc += S.W.n[m]
    (S.out / "s5_top.json").write_text(json.dumps({"top": top, "weights": acc, "share": acc / S.n_lin}) + "\n")
    for rest in (3, 4):
        base = uniform_plan(lin, rest)
        for name, spec in (("bf16", {"bits": 16}), ("rtn8", {"bits": 8, "group": 128}), ("m4", {"m4": True})):
            plan = {**base, **{m: dict(spec) for m in top}}
            S.evaluate(f"s5/rest{rest}/top_{name}", "s5", plan, "full", extra={"top_share": acc / S.n_lin})


def _bpw_worker(args):
    path, plan, _n_lin = args
    from safetensors.torch import load_file

    sd = load_file(os.environ["MPQ_MODEL_FILE"])
    pack.write(path, sd, plan)
    r = bpw.measure(path, n_nonemb=None)
    os.remove(path)
    return r


def stage_bpw(
    S: Session,
    record_file: str = "s4_allocations.json",
    prefix: str = "s4/",
    out_name: str = "bpw.json",
    uniform_bits=(2, 3, 4, 8),
):
    """Container sizes of the uniform arms and of the allocations in ``record_file`` (keys starting with ``prefix``)."""
    from huggingface_hub import hf_hub_download

    if Path(S.a.model).is_dir():
        f = str(Path(S.a.model) / "model.safetensors")
    else:
        f = hf_hub_download(S.a.model, "model.safetensors", revision=S.a.revision or KNOWN_REVISIONS.get(S.a.model))
    os.environ["MPQ_MODEL_FILE"] = f
    jobs = {f"uniform{b}": uniform_plan(S.W.linears, b) for b in uniform_bits}
    rec = json.loads((S.out / record_file).read_text()) if (S.out / record_file).exists() else {}
    for k, v in rec.items():
        if isinstance(v, dict) and "bits" in v and k.startswith(prefix) and "/units/" not in k:
            jobs[k] = {m: {"bits": int(b), "group": 128} for m, b in zip(S.W.linears, v["bits"], strict=True)}
            jobs[k][EMB] = {"bits": 8, "group": 128}
    tmp = S.out / "tmp_bpw"
    tmp.mkdir(exist_ok=True)
    args = [(str(tmp / f"{i}.mpq"), p, S.n_lin) for i, p in enumerate(jobs.values())]
    # each worker holds the model file and its packed copy; 4 at once on top of the session's models exceeded the 13 GiB
    # container cap of the RTX 3090 pod (2026-10-19, run.log of session_a), so the default is 1
    with get_context("spawn").Pool(max(1, min(S.a.bpw_workers, len(args)))) as pool:
        res = pool.map(_bpw_worker, args)
    out = {k: r for k, r in zip(jobs, res, strict=True)}
    (S.out / out_name).write_text(json.dumps(out, indent=1, default=str) + "\n")
    log("bpw", {k: (v.get("bpw_nonemb"), v.get("bpw_total")) for k, v in out.items()})


# ------------------------------------------------------------------------------------------------------------- main


def env_info(args) -> dict:
    def sh(c):
        try:
            return subprocess.run(c, check=False, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"error: {e}"

    import transformers

    info = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": sh("git rev-parse HEAD"),
        "git_dirty": sh("git status --porcelain | head -20"),
        "command": " ".join(sys.argv),
        "machine": args.machine,
        "platform": platform.platform(),
        "cpu": sh("lscpu | grep 'Model name' | head -1"),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "model": args.model,
        "revision": args.revision or KNOWN_REVISIONS.get(args.model),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["nvidia_smi"] = sh(
            "nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.sm,clocks.max.sm --format=csv"
        )
    return info


def main():
    ap = build_parser(__doc__)
    ap.add_argument("--stages", default="s0,s1,s2,s5,s4,s3,bpw")
    args = ap.parse_args()
    fns = {
        "s0": stage_s0,
        "s1": stage_s1,
        "s2": stage_s2,
        "s3": stage_s3,
        "s4": stage_s4,
        "s5": stage_s5,
        "bpw": stage_bpw,
    }
    run(args, fns, "SESSION A DONE")


def build_parser(doc: str) -> argparse.ArgumentParser:
    """Arguments shared by the session scripts (``--stages`` is added by each script)."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--revision")
    ap.add_argument("--data-tag", default="qwen3-0.6b-base")
    ap.add_argument("--proxies", help="p1_<calib>.json of mpq.proxies (stages s3 and unit-level s4)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--machine", default="pod")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--cache-gb", type=float, default=2.0, help="host RAM for cached RTN versions")
    ap.add_argument("--bpw-workers", type=int, default=1, help="processes for the bpw stage (host RAM bound)")
    ap.add_argument("--probe-seqs", type=int, default=16)
    ap.add_argument("--eval-seqs", type=int, default=128)
    ap.add_argument("--e3-seqs", type=int, default=64)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument(
        "--ref-cache", action="store_true", help="one model on the device; reference log-probs kept in host RAM"
    )
    ap.add_argument("--pos-chunk", type=int, default=0, help="positions per head chunk (0: whole sequence at once)")
    ap.add_argument("--limit-matrices", type=int, default=0, help="dry runs only: use the first N linears")
    ap.add_argument("--dry-run", action="store_true", help="tiny sizes for a CPU check of every stage")
    return ap


def run(args, fns: dict, done_msg: str) -> None:
    """Fork the worker pool, load the session, run ``args.stages`` in order."""
    if args.dry_run:
        args.probe_seqs, args.eval_seqs, args.e3_seqs, args.seq = 1, 1, 1, 32
        args.limit_matrices = args.limit_matrices or 14
        args.batch = 1
        args.workers = min(args.workers, 2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"env_info_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(env_info(args), indent=1) + "\n")
    global POOL
    if args.workers > 1:
        POOL = get_context("fork").Pool(args.workers)
    S = Session(args)
    for st in args.stages.split(","):
        if st in ("s3",) and not args.proxies:
            log(f"SKIP {st}: no --proxies")
            continue
        log(f"=== stage {st}")
        t = time.time()
        fns[st](S)
        log(f"=== stage {st} done in {time.time() - t:.0f} s")
    log(done_msg)


if __name__ == "__main__":
    main()
