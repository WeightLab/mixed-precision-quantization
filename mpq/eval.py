"""Evaluation harness (round-1 task T2): per-token KL, top-1 flips, delta CE, paired bootstrap.

Conventions (docs/INTERFACES.md, research/review_2026-10-19/round1_plan_review.md §4):
- P is the reference model, Q the model under test. Per scored position t, with p = softmax of the reference logits and
  q = softmax of the test logits, both computed as fp32 log-softmax of the logits cast to fp32:
  ``kl[t] = sum_v p_v (log p_v - log q_v)`` (nats, KL(P || Q)); ``flip[t] = argmax p != argmax q``;
  ``ce_ref[t] = -log p[x_{t+1}]``, ``ce_q[t] = -log q[x_{t+1}]``, ``dce[t] = ce_q[t] - ce_ref[t]``.
- The logits at position t predict token t + 1. A sequence of T tokens has T - 1 scored positions: the predictions of
  tokens 1 .. T-1. The first token is never scored (nothing predicts it); the prediction after the last token has no
  target and is not used.
- Per-sequence values are means over the scored positions of the sequence (float64).
- The reference is a live model or a ``RefStore`` (fp16 log-probs per sequence on disk, for when two models do not fit
  in RAM). With a store, flips and delta CE use the exact fp32 reference argmax and target log-prob saved beside the
  fp16 distribution; only KL uses the fp16 values (re-normalized in fp32 after loading). Its precision floor is
  measured in results/devbox/noise_floor_smollm2/.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

_CHUNK = 64


def _as_ids(ids) -> torch.Tensor:
    t = torch.as_tensor(np.asarray(ids), dtype=torch.long)
    if t.ndim == 1:
        t = t[None]
    if t.ndim != 2 or t.shape[1] < 2:
        raise ValueError(f"ids must be [n_seq, T >= 2], got {tuple(t.shape)}")
    return t


@torch.no_grad()
def log_probs(model, x: torch.Tensor) -> torch.Tensor:
    """fp32 log-softmax of the logits for positions 0 .. T-2 of ``x`` [B, T] -> [B, T-1, V]."""
    out = model(input_ids=x)
    logits = out.logits if hasattr(out, "logits") else out
    lp = logits[:, :-1, :].float()
    return torch.log_softmax(lp, dim=-1)


def token_metrics(
    lp_ref: torch.Tensor,
    lq: torch.Tensor,
    targets: torch.Tensor,
    ref_ce: torch.Tensor | None = None,
    ref_top1: torch.Tensor | None = None,
) -> dict:
    """Per-position metrics from fp32 log-probs [..., V] of the reference (P) and the test model (Q).

    ``targets`` [...] are the next tokens. ``ref_ce`` / ``ref_top1`` override the values derived from ``lp_ref`` (used by
    RefStore, which keeps them exact while ``lp_ref`` went through fp16).
    """
    if lp_ref.dtype != torch.float32 or lq.dtype != torch.float32:
        raise TypeError("log-probs must be fp32")
    V = lp_ref.shape[-1]
    fp, fq = lp_ref.reshape(-1, V), lq.reshape(-1, V)
    kl = torch.empty(fp.shape[0], dtype=torch.float32)
    for i in range(
        0, fp.shape[0], _CHUNK
    ):  # chunks of positions bound the temporaries to _CHUNK x V floats
        lpc = fp[i : i + _CHUNK]
        p = lpc.exp()
        terms = torch.where(p > 0, p * (lpc - fq[i : i + _CHUNK]), 0.0)
        kl[i : i + _CHUNK] = terms.sum(-1)
    kl = kl.reshape(lp_ref.shape[:-1])
    top1_ref = lp_ref.argmax(-1) if ref_top1 is None else ref_top1
    flip = top1_ref != lq.argmax(-1)
    ce_ref = (
        -lp_ref.gather(-1, targets[..., None])[..., 0] if ref_ce is None else ref_ce
    )
    ce_q = -lq.gather(-1, targets[..., None])[..., 0]
    return {
        "kl": kl,
        "flip": flip,
        "ce_ref": ce_ref,
        "ce_q": ce_q,
        "dce": ce_q - ce_ref,
    }


def ids_sha256(ids) -> str:
    a = np.ascontiguousarray(np.asarray(ids, dtype=np.int32))
    return hashlib.sha256(a.tobytes() + str(a.shape).encode()).hexdigest()


class RefStore:
    """Reference log-probs on disk: one ``lp_<i>.npy`` ([T-1, V], fp16 by default) per sequence, plus ``ref.npz`` with
    the exact fp32 target log-prob (as CE) and int32 argmax per position, and ``meta.json`` (sha256 of each sequence's ids, shape, dtype,
    user meta). fp16 log-probs are re-normalized in fp32 when read; ``dtype="float32"`` stores the live values exactly
    and reads them back unchanged (used to measure the fp16 precision floor)."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        z = np.load(self.path / "ref.npz")
        self.ce_ref = z["ce_ref"]
        self.top1 = z["top1"]

    def __len__(self) -> int:
        return self.meta["n_seq"]

    @classmethod
    def build(
        cls,
        path: Path | str,
        model,
        ids,
        *,
        batch: int = 1,
        dtype: str = "float16",
        meta: dict | None = None,
    ) -> RefStore:
        if dtype not in ("float16", "float32"):
            raise ValueError(dtype)
        tdt = getattr(torch, dtype)
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        x_all = _as_ids(ids)
        n, T = x_all.shape
        ce = np.empty((n, T - 1), np.float32)
        top1 = np.empty((n, T - 1), np.int32)
        for s in range(0, n, batch):
            x = x_all[s : s + batch]
            lp = log_probs(model, x)
            ce[s : s + len(x)] = (-lp.gather(-1, x[:, 1:, None])[..., 0]).numpy()
            top1[s : s + len(x)] = lp.argmax(-1).numpy()
            for j in range(len(x)):
                np.save(path / f"lp_{s + j:05d}.npy", lp[j].to(tdt).numpy())
            del lp
        np.savez(path / "ref.npz", ce_ref=ce, top1=top1)
        m = {
            "n_seq": n,
            "seq_len": T,
            "dtype": dtype,
            "seq_sha256": [ids_sha256(x_all[i].numpy()) for i in range(n)],
            "user": meta or {},
        }
        (path / "meta.json").write_text(json.dumps(m, indent=1) + "\n")
        return cls(path)

    def get(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(fp32 log-probs [T-1, V], ce_ref [T-1], top1 [T-1]) of sequence ``i``; fp16 values are re-normalized."""
        lp = torch.from_numpy(np.load(self.path / f"lp_{i:05d}.npy"))
        if lp.dtype == torch.float16:
            lp = lp.float()
            lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)
        return (
            lp,
            torch.from_numpy(self.ce_ref[i]),
            torch.from_numpy(self.top1[i]).long(),
        )


def _check_store(store: RefStore, x_all: torch.Tensor) -> None:
    n = x_all.shape[0]
    if n > len(store) or x_all.shape[1] != store.meta["seq_len"]:
        raise ValueError(
            f"RefStore holds {len(store)} x {store.meta['seq_len']}, ids are {tuple(x_all.shape)}"
        )
    for i in range(n):
        if store.meta["seq_sha256"][i] != ids_sha256(x_all[i].numpy()):
            raise ValueError(f"RefStore sequence {i} was built on different ids")


def _summarize(out: dict, n: int, T: int) -> dict:
    keys = ("kl", "flip", "ce_ref", "ce_q", "dce")
    for k in keys:
        out[f"{k}_seq"] = out[k].astype(np.float64).mean(axis=1)
    kl = out["kl"].astype(np.float64)  # position splits, as scripts/session_a.py kl_eval (RESULTS.md § Session H)
    out["kl_seq_pos0"] = kl[:, 0]
    out["kl_seq_pos1"] = kl[:, 1:].mean(axis=1)
    out["kl_seq_half2"] = kl[:, T // 2 :].mean(axis=1)
    out["summary"] = {
        "mean_kl": float(out["kl"].astype(np.float64).mean()),
        "mean_kl_pos0": float(out["kl_seq_pos0"].mean()),
        "mean_kl_pos1": float(out["kl_seq_pos1"].mean()),
        "mean_kl_half2": float(out["kl_seq_half2"].mean()),
        "p99_kl": float(np.percentile(out["kl"], 99)),
        "flip_rate": float(out["flip"].mean()),
        "mean_dce": float(out["dce"].astype(np.float64).mean()),
        "mean_ce_ref": float(out["ce_ref"].astype(np.float64).mean()),
        "mean_ce_q": float(out["ce_q"].astype(np.float64).mean()),
        "n_seq": int(n),
        "n_tokens_scored": int(n * (T - 1)),
    }
    return out


@torch.no_grad()
def evaluate_many(refs: dict, model_q, ids, *, batch: int = 1) -> dict:
    """Score ``model_q`` against several references at once (one forward of ``model_q`` per batch).

    ``refs`` maps a name to a model or a RefStore (a store may hold more sequences than ``ids``: the first
    ``len(ids)`` must match). Returns ``{name: result}`` with results as in ``evaluate``.
    """
    x_all = _as_ids(ids)
    n, T = x_all.shape
    if any(isinstance(r, RefStore) for r in refs.values()):
        for r in refs.values():
            if isinstance(r, RefStore):
                _check_store(r, x_all)
        batch = 1
    keys = ("kl", "flip", "ce_ref", "ce_q", "dce")
    outs = {
        name: {
            k: np.empty((n, T - 1), bool if k == "flip" else np.float32) for k in keys
        }
        for name in refs
    }
    for s in range(0, n, batch):
        x = x_all[s : s + batch]
        tg = x[:, 1:]
        lq = log_probs(model_q, x)
        for name, ref in refs.items():
            if isinstance(ref, RefStore):
                lp, ce, t1 = ref.get(s)
                m = token_metrics(lp[None], lq, tg, ref_ce=ce[None], ref_top1=t1[None])
            else:
                m = token_metrics(log_probs(ref, x), lq, tg)
            for k in keys:
                outs[name][k][s : s + len(x)] = m[k].numpy()
            del m
        del lq
    return {name: _summarize(o, n, T) for name, o in outs.items()}


def evaluate(model_ref, model_q, ids, *, batch: int = 1) -> dict:
    """Score ``model_q`` against ``model_ref`` (a model or a RefStore) on ``ids`` [n_seq, T].

    Returns per-token arrays [n_seq, T-1] ``kl`` (float32, nats), ``flip`` (bool), ``dce``, ``ce_ref``, ``ce_q``
    (float32); per-sequence means ``kl_seq``, ``flip_seq``, ``dce_seq``, ``ce_ref_seq``, ``ce_q_seq`` (float64); and
    ``summary`` (mean KL, 99th-percentile KL, flip rate, mean delta CE, counts). With a RefStore, ``batch`` is 1.
    """
    return evaluate_many({"ref": model_ref}, model_q, ids, batch=batch)["ref"]


def paired_bootstrap(a_seq, b_seq, n: int = 2000, seed: int = 0) -> dict:
    """Paired percentile bootstrap over sequences.

    The same resampled sequence indices are used for ``a`` and ``b``. Returns ``diff`` = mean(a) - mean(b) and
    ``ratio`` = mean(a) / mean(b), each with its 95% percentile CI (``*_ci`` = [2.5%, 97.5%]).
    """
    a = np.asarray(a_seq, dtype=np.float64)
    b = np.asarray(b_seq, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(
            "a_seq and b_seq must be 1-D of the same length (paired by sequence)"
        )
    m = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n, m))
    ma = a[idx].mean(axis=1)
    mb = b[idx].mean(axis=1)
    d = ma - mb
    with np.errstate(divide="ignore", invalid="ignore"):
        r = ma / mb
    return {
        "n_seq": m,
        "n_boot": n,
        "seed": seed,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": float(a.mean() - b.mean()),
        "diff_ci": [float(x) for x in np.percentile(d, [2.5, 97.5])],
        "ratio": float(a.mean() / b.mean()) if b.mean() != 0 else float("nan"),
        "ratio_ci": [float(x) for x in np.percentile(r, [2.5, 97.5])],
    }
