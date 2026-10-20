"""Low-memory CPU evaluation of a tied-embedding causal LM (one model in RAM, reference log-probs on disk).

Why: the development box has about 2.7 GB free. A Qwen3-0.6B-Base copy in fp32 is 2.4 GB, and the full-vocabulary
logits of one 512-token sequence are 311 MB in fp32, so neither two live models nor ``mpq.eval.RefStore.build`` with
a full forward fit. This module keeps the decoder body in fp32 (the numerics of the session A/B harness), the tied
embedding/head matrix as bf16 (reference) or as 8-bit RTN codes (test arms, dequantized rows on demand), and computes
log-probs in chunks of positions. The reference store it writes has the ``mpq.eval.RefStore`` layout (fp16 ``lp_*.npy``,
``ref.npz`` with exact fp32 CE and argmax, ``meta.json``), and the KL definitions are those of ``mpq.eval.token_metrics``.

Numerics vs the GPU harness: the head is computed as ``h @ W_rows.T`` per chunk of vocabulary rows and positions, so the
fp32 reduction order differs from one full GEMM (the session B b0 check showed 6e-5 relative differences between
processes on the same GPU anyway). The fp16 store floor was measured in ``results/devbox/noise_floor_smollm2/``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mpq import quant
from mpq.eval import ids_sha256

EMB = "model.embed_tokens"


def _body(model: nn.Module) -> nn.Module:
    return getattr(model, "model", model)


class Embedding8:
    """The tied embedding/head matrix as 8-bit RTN g128 codes (``mpq.quant.quantize`` row by row: groups run along the
    columns, so row chunks quantize exactly as the whole matrix). Rows are dequantized on demand, in fp32."""

    def __init__(
        self, w_bf16: torch.Tensor, group: int = 128, rows_per_chunk: int = 8192
    ):
        V, d = w_bf16.shape
        self.shape = (V, d)
        self.group = group
        ng = quant.n_groups(d, group)
        self.codes = np.empty((V, d), np.uint8)
        self.scales = np.empty((V, ng), np.float16)
        self.zeros = np.empty((V, ng), np.uint8)
        for r0 in range(0, V, rows_per_chunk):
            r1 = min(V, r0 + rows_per_chunk)
            q = quant.quantize(w_bf16[r0:r1].float().numpy(), 8, group)
            self.codes[r0:r1] = q.codes
            self.scales[r0:r1] = q.scales
            self.zeros[r0:r1] = q.zeros

    def rows(self, idx) -> torch.Tensor:
        idx = np.asarray(idx)
        w = quant.dequant(
            self.codes[idx], self.scales[idx], self.zeros[idx], self.group
        )
        return torch.from_numpy(w)

    def row_range(self, r0: int, r1: int) -> torch.Tensor:
        w = quant.dequant(
            self.codes[r0:r1], self.scales[r0:r1], self.zeros[r0:r1], self.group
        )
        return torch.from_numpy(w)


class EmbeddingBF16:
    def __init__(self, w_bf16: torch.Tensor):
        self.w = w_bf16
        self.shape = tuple(w_bf16.shape)

    def rows(self, idx) -> torch.Tensor:
        return self.w[torch.as_tensor(np.asarray(idx), dtype=torch.long)].float()

    def row_range(self, r0: int, r1: int) -> torch.Tensor:
        return self.w[r0:r1].float()


class LowMemModel:
    """Decoder body in fp32, tied embedding/head handled by an ``Embedding8`` or ``EmbeddingBF16``.

    ``load(name_or_path, revision)`` loads the checkpoint in bf16 (half the RAM of fp32), moves the embedding matrix out of
    the module, and casts the body to fp32 layer by layer (peak = bf16 model + one fp32 layer).
    """

    def __init__(self, model: nn.Module, emb_w: torch.Tensor):
        self.model = model.eval()
        self.body = _body(model)
        self.emb_bf16 = emb_w
        self.emb: Embedding8 | EmbeddingBF16 = EmbeddingBF16(emb_w)
        self.linears = [
            n.removesuffix(".weight")
            for n, _ in self.body.named_parameters(prefix="model")
            if n.endswith(".weight")
            and n.split(".")[-2]
            in (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            )
        ]

    @classmethod
    def load(
        cls, name_or_path: str, revision: str | None = None, threads: int | None = None
    ) -> LowMemModel:
        from transformers import AutoModelForCausalLM

        if threads:
            torch.set_num_threads(threads)
        # device_map="cpu" loads the safetensors lazily: peak 0.44 GB instead of 2.9 GB (measured 2026-10-20)
        model = AutoModelForCausalLM.from_pretrained(
            name_or_path, revision=revision, dtype=torch.bfloat16, device_map="cpu"
        )
        return cls.from_model(model)

    @classmethod
    def from_model(cls, model: nn.Module) -> LowMemModel:
        """Prepare a loaded bf16 model in place (see ``load``)."""
        model.eval()
        if not getattr(model.config, "tie_word_embeddings", False):
            raise ValueError("LowMemModel expects a tied embedding/head")
        body = _body(model)
        emb_w = body.embed_tokens.weight.detach().clone()
        if emb_w.dtype != torch.bfloat16:
            raise ValueError(
                f"embedding is {emb_w.dtype}, expected bf16 checkpoint values"
            )
        body.embed_tokens = None
        model.lm_head = None
        for layer in body.layers:
            layer.float()
        body.norm.float()
        if hasattr(body, "rotary_emb"):
            body.rotary_emb.float()
        for p in model.parameters():
            p.requires_grad_(False)
        return cls(model, emb_w)

    # ----------------------------------------------------------------------------------------------------- weights
    def weight(self, name: str) -> torch.Tensor:
        return self.model.get_submodule(name).weight

    def original_bf16(self, name: str, sd_bf16: dict) -> torch.Tensor:
        return sd_bf16[name + ".weight"]

    @torch.no_grad()
    def set_weight(self, name: str, w: np.ndarray | torch.Tensor) -> None:
        p = self.weight(name)
        p.copy_(torch.as_tensor(w, dtype=torch.float32))

    def set_embedding(self, bits: int) -> None:
        if bits == 16:
            self.emb = EmbeddingBF16(self.emb_bf16)
        elif bits == 8:
            if not isinstance(self.emb, Embedding8):
                self.emb = Embedding8(self.emb_bf16)
        else:
            raise ValueError("embedding bits must be 8 or 16")

    # ----------------------------------------------------------------------------------------------------- forward
    @torch.no_grad()
    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        """Final hidden states [B, T, d] in fp32 of the token ids [B, T]."""
        x = self.emb.rows(ids.reshape(-1).numpy()).reshape(*ids.shape, -1)
        out = self.body(inputs_embeds=x, use_cache=False)
        return out[0] if isinstance(out, tuple) else out.last_hidden_state

    @torch.no_grad()
    def logit_chunks(self, h: torch.Tensor, rows: int = 16384):
        """Yield (r0, r1, logits[T, r1 - r0]) over vocabulary rows for hidden states h [T, d]."""
        V = self.emb.shape[0]
        for r0 in range(0, V, rows):
            r1 = min(V, r0 + rows)
            yield r0, r1, h @ self.emb.row_range(r0, r1).T

    @torch.no_grad()
    def log_probs_chunked(
        self, h: torch.Tensor, pos_chunk: int = 64, rows: int = 16384
    ):
        """Yield (p0, p1, log_probs[p1 - p0, V] fp32) over positions of h [T, d]; two passes over the head per chunk
        (one for the logsumexp, one for the normalized values) to keep the peak at one [pos_chunk, V] tensor."""
        T = h.shape[0]
        V = self.emb.shape[0]
        for p0 in range(0, T, pos_chunk):
            p1 = min(T, p0 + pos_chunk)
            hp = h[p0:p1]
            lp = torch.empty(p1 - p0, V, dtype=torch.float32)
            for r0, r1, lg in self.logit_chunks(hp, rows):
                lp[:, r0:r1] = lg
            lp -= torch.logsumexp(lp, dim=-1, keepdim=True)
            yield p0, p1, lp


# ------------------------------------------------------------------------------------------------------- reference
def build_store(
    m: LowMemModel,
    path: Path | str,
    ids: np.ndarray,
    *,
    meta: dict | None = None,
    log=print,
) -> None:
    """Write a ``mpq.eval.RefStore`` directory from ``m`` (resumes: sequences with an existing ``lp_*.npy`` are skipped
    only if ``ref.npz`` does not exist yet, i.e. a previous build was interrupted)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    ids = np.ascontiguousarray(np.asarray(ids, np.int32))
    n, T = ids.shape
    part = path / "partial.npz"
    if part.exists():
        z = np.load(part)
        ce, top1, done = z["ce_ref"], z["top1"], set(z["done"].tolist())
    else:
        ce = np.zeros((n, T - 1), np.float32)
        top1 = np.zeros((n, T - 1), np.int32)
        done = set()
    for i in range(n):
        if i in done:
            continue
        t = time.time()
        x = torch.from_numpy(ids[i : i + 1].astype(np.int64))
        h = m.hidden(x)[0, :-1]
        tg = torch.from_numpy(ids[i, 1:].astype(np.int64))
        lp16 = np.empty((T - 1, m.emb.shape[0]), np.float16)
        for p0, p1, lp in m.log_probs_chunked(h):
            ce[i, p0:p1] = (-lp.gather(-1, tg[p0:p1, None])[:, 0]).numpy()
            top1[i, p0:p1] = lp.argmax(-1).numpy()
            lp16[p0:p1] = lp.to(torch.float16).numpy()
        np.save(path / f"lp_{i:05d}.npy", lp16)
        done.add(i)
        np.savez(part, ce_ref=ce, top1=top1, done=np.array(sorted(done)))
        log(f"ref seq {i}/{n}: {time.time() - t:.1f} s")
    np.savez(path / "ref.npz", ce_ref=ce, top1=top1)
    (path / "meta.json").write_text(
        json.dumps(
            {
                "n_seq": n,
                "seq_len": T,
                "dtype": "float16",
                "seq_sha256": [ids_sha256(ids[i]) for i in range(n)],
                "user": meta or {},
            },
            indent=1,
        )
        + "\n"
    )
    part.unlink()


@torch.no_grad()
def evaluate_store(
    m: LowMemModel,
    store_path: Path | str,
    ids: np.ndarray,
    *,
    pos_chunk: int = 64,
    log=None,
) -> dict:
    """KL(P_ref || Q), top-1 flips and delta CE of ``m`` against the store on ``ids`` [n, T] (first position not scored),
    computed per chunk of positions. Returns per-sequence means (float64) and the mean per-token KL."""
    store_path = Path(store_path)
    meta = json.loads((store_path / "meta.json").read_text())
    z = np.load(store_path / "ref.npz")
    ce_ref, top1 = z["ce_ref"], z["top1"]
    ids = np.ascontiguousarray(np.asarray(ids, np.int32))
    n, T = ids.shape
    if n > meta["n_seq"] or T != meta["seq_len"]:
        raise ValueError(
            f"store holds {meta['n_seq']} x {meta['seq_len']}, ids are {ids.shape}"
        )
    kl_seq = np.empty(n)
    flip_seq = np.empty(n)
    dce_seq = np.empty(n)
    for i in range(n):
        if meta["seq_sha256"][i] != ids_sha256(ids[i]):
            raise ValueError(f"store sequence {i} was built on different ids")
        t = time.time()
        x = torch.from_numpy(ids[i : i + 1].astype(np.int64))
        h = m.hidden(x)[0, :-1]
        tg = torch.from_numpy(ids[i, 1:].astype(np.int64))
        lp_all = np.load(store_path / f"lp_{i:05d}.npy", mmap_mode="r")
        kl = np.empty(T - 1)
        flip = np.empty(T - 1, bool)
        dce = np.empty(T - 1)
        for p0, p1, lq in m.log_probs_chunked(h, pos_chunk):
            lp = torch.from_numpy(np.array(lp_all[p0:p1])).float()
            lp -= torch.logsumexp(lp, dim=-1, keepdim=True)
            kl[p0:p1] = (lp.exp() * (lp - lq)).sum(-1).double().numpy()
            flip[p0:p1] = (
                torch.from_numpy(top1[i, p0:p1]).long() != lq.argmax(-1)
            ).numpy()
            ce_q = -lq.gather(-1, tg[p0:p1, None])[:, 0]
            dce[p0:p1] = (ce_q - torch.from_numpy(ce_ref[i, p0:p1])).double().numpy()
            del lp, lq
        kl_seq[i] = kl.mean()
        flip_seq[i] = flip.mean()
        dce_seq[i] = dce.mean()
        if log:
            log(f"  seq {i}/{n}: KL {kl_seq[i]:.6g} ({time.time() - t:.1f} s)")
    return {
        "mean_kl": float(kl_seq.mean()),
        "flip_rate": float(flip_seq.mean()),
        "mean_dce": float(dce_seq.mean()),
        "n_seq": n,
        "kl_seq": kl_seq.tolist(),
        "flip_seq": flip_seq.tolist(),
        "dce_seq": dce_seq.tolist(),
    }
