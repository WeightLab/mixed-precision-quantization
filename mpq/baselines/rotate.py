"""Weight-only, offline Hadamard rotation of a Llama/Qwen3 decoder (QuaRot, Ashkboos et al., arXiv 2404.00456, section 4).

Exact in exact arithmetic; nothing is computed online. Steps (state-dict space, HF names):

1. **Fold RMSNorm weights** into the next linears (QuaRot section 4 / SliceGPT): ``input_layernorm.weight`` into the
   columns of q/k/v_proj, ``post_attention_layernorm.weight`` into gate/up_proj, ``model.norm.weight`` into the
   columns of ``lm_head``; the norm weights become 1. ``RMSNorm(x) * g`` followed by ``W`` equals ``RMSNorm(x)``
   followed by ``W diag(g)``.
2. **Rotate the residual stream** by an orthogonal ``Q = H diag(signs) / sqrt(d)`` (``H`` a Hadamard matrix of order
   ``d``, random signs): embedding ``E Q``; matrices that read the residual (q/k/v/gate/up_proj, lm_head) ``W Q``;
   matrices that write it (o_proj, down_proj) ``Q^T W``. With unit norm weights ``RMSNorm(x Q) = RMSNorm(x) Q``
   because ``||x Q|| = ||x||``, so every residual-stream activation is rotated and the logits are unchanged.
3. **Rotate V/O per head** (optional, ``rotate_vo``): each head's rows of v_proj by ``Hh^T`` and the matching columns
   of o_proj (every query head of the group) by ``Hh``, ``Hh`` a normalised Hadamard of order ``head_dim``. V has no
   RoPE, attention mixes positions linearly, so this is exact (QuaRot's offline W_v/W_out fusion).

Not done (needs online computation, so not weight-only): the down_proj input rotation and the K/Q rotation of QuaRot.

Consequences for the format: with the final norm folded in, ``lm_head`` differs from the embedding, so a tied model
(SmolLM2-135M, Qwen3-0.6B-Base) becomes untied: the output head is an extra ``vocab x d`` matrix to store
(``untie_cost_params``). The rotated state dict must be loaded with ``tie_word_embeddings=False``
(``rotated_config``). Qwen3's ``q_norm``/``k_norm`` act on head dimensions after the projections and are untouched.

Hadamard orders: Sylvester (powers of 2) times a Paley I (``q + 1``, ``q`` prime ``= 3 mod 4``) or Paley II
(``2 (q + 1)``, ``q`` prime ``= 1 mod 4``) core; 576 = 16 x 36 (Paley II, q = 17), 1024 = 2^10.
"""

from __future__ import annotations

import copy

import numpy as np
import torch

# ------------------------------------------------------------------------------------------------------- Hadamard


def _is_prime(q: int) -> bool:
    return q > 1 and all(q % p for p in range(2, int(q**0.5) + 1))


def _jacobsthal(q: int) -> np.ndarray:
    sq = {(i * i) % q for i in range(1, q)}
    chi = np.array([0] + [1 if i in sq else -1 for i in range(1, q)])
    return np.array([[chi[(j - i) % q] for j in range(q)] for i in range(q)])


def _paley1(q: int) -> np.ndarray:
    Qm = _jacobsthal(q)
    n = q + 1
    S = np.zeros((n, n), dtype=np.int64)
    S[0, 1:] = 1
    S[1:, 0] = -1
    S[1:, 1:] = Qm
    return S + np.eye(n, dtype=np.int64)


def _paley2(q: int) -> np.ndarray:
    Qm = _jacobsthal(q)
    n = q + 1
    C = np.zeros((n, n), dtype=np.int64)
    C[0, 1:] = 1
    C[1:, 0] = 1
    C[1:, 1:] = Qm
    A = np.array([[1, -1], [-1, -1]])
    B = np.array([[1, 1], [1, -1]])
    H = np.zeros((2 * n, 2 * n), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            H[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = C[i, j] * B + (A if i == j else 0)
    return H


def _core(m: int) -> np.ndarray | None:
    if m == 1:
        return np.ones((1, 1), dtype=np.int64)
    if m == 2:
        return np.array([[1, 1], [1, -1]], dtype=np.int64)
    if _is_prime(m - 1) and (m - 1) % 4 == 3:
        return _paley1(m - 1)
    if m % 2 == 0 and _is_prime(m // 2 - 1) and (m // 2 - 1) % 4 == 1:
        return _paley2(m // 2 - 1)
    return None


def hadamard(n: int) -> np.ndarray:
    """An integer Hadamard matrix of order ``n`` (``H H^T = n I``); raises if no construction here covers ``n``."""
    k = 1
    while n % (2 * k) == 0:
        k *= 2
    # try every split n = 2^j * m with a known core of order m
    while k >= 1:
        core = _core(n // k)
        if core is not None:
            H = core
            s = np.array([[1, 1], [1, -1]], dtype=np.int64)
            j = k
            while j > 1:
                H = np.kron(s, H)
                j //= 2
            Hf = H.astype(np.float64)
            assert np.array_equal(Hf @ Hf.T, n * np.eye(n))  # exact: integer sums far below 2^53
            return H
        k //= 2
    raise ValueError(f"no Hadamard construction for order {n}")


def random_hadamard(n: int, seed: int = 0) -> torch.Tensor:
    """Orthogonal ``H diag(signs) / sqrt(n)`` in float64, signs from ``torch.Generator().manual_seed(seed)``."""
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (n,), generator=g).to(torch.float64) * 2 - 1
    H = torch.from_numpy(hadamard(n)).to(torch.float64)
    return H * signs / np.sqrt(n)


# ------------------------------------------------------------------------------------------------------ rotation


def _layer_names(cfg):
    return [f"model.layers.{i}" for i in range(cfg.num_hidden_layers)]


def _head_dim(cfg) -> int:
    return getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads


def fold_norms(sd: dict[str, torch.Tensor], cfg, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    """Fold RMSNorm weights into the following linears; returns a new, untied state dict.

    Each product is computed in float64 and stored in ``dtype`` (one tensor at a time, to bound memory).
    """
    out = dict(sd)
    if "lm_head.weight" not in out:
        out["lm_head.weight"] = out["model.embed_tokens.weight"]

    def scaled(k, g):
        return (out[k].to(torch.float64) * g.to(torch.float64)).to(dtype)

    for L in _layer_names(cfg):
        g = out[f"{L}.input_layernorm.weight"]
        for p in ("q_proj", "k_proj", "v_proj"):
            out[f"{L}.self_attn.{p}.weight"] = scaled(f"{L}.self_attn.{p}.weight", g)
        out[f"{L}.input_layernorm.weight"] = torch.ones_like(g, dtype=dtype)
        g = out[f"{L}.post_attention_layernorm.weight"]
        for p in ("gate_proj", "up_proj"):
            out[f"{L}.mlp.{p}.weight"] = scaled(f"{L}.mlp.{p}.weight", g)
        out[f"{L}.post_attention_layernorm.weight"] = torch.ones_like(g, dtype=dtype)
    g = out["model.norm.weight"]
    out["lm_head.weight"] = scaled("lm_head.weight", g)
    out["model.norm.weight"] = torch.ones_like(g, dtype=dtype)
    return {k: v.to(dtype) for k, v in out.items()}


def rotate(
    sd: dict[str, torch.Tensor], cfg, seed: int = 0, rotate_vo: bool = True, dtype: torch.dtype = torch.float32
) -> dict:
    """Fold norms, rotate the residual stream (and V/O per head); returns ``{"state_dict", "Q", "Hh", "norms"}``.

    Products in float64, stored in ``dtype``. ``norms`` holds the original norm weights (for ``rotate_hessian``).
    """
    norms = {k: v.to(torch.float64).clone() for k, v in sd.items() if k.endswith("norm.weight")}
    out = fold_norms(sd, cfg, dtype)
    d = cfg.hidden_size
    Q = random_hadamard(d, seed)
    hd = _head_dim(cfg)
    Hh = torch.from_numpy(hadamard(hd)).to(torch.float64) / np.sqrt(hd) if rotate_vo else None
    nkv = cfg.num_key_value_heads
    nq = cfg.num_attention_heads

    def f64(k):
        return out[k].to(torch.float64)

    for k in ("model.embed_tokens.weight", "lm_head.weight"):
        out[k] = (f64(k) @ Q).to(dtype)
    for L in _layer_names(cfg):
        for p in ("self_attn.q_proj", "self_attn.k_proj", "mlp.gate_proj", "mlp.up_proj"):
            k = f"{L}.{p}.weight"
            out[k] = (f64(k) @ Q).to(dtype)
        k = f"{L}.self_attn.v_proj.weight"
        v = f64(k) @ Q
        if rotate_vo:
            v = torch.einsum("ji,hjd->hid", Hh, v.reshape(nkv, hd, d)).reshape(nkv * hd, d)
        out[k] = v.to(dtype)
        k = f"{L}.self_attn.o_proj.weight"
        o = Q.T @ f64(k)
        if rotate_vo:
            o = torch.einsum("dhj,ji->dhi", o.reshape(d, nq, hd), Hh).reshape(d, nq * hd)
        out[k] = o.to(dtype)
        k = f"{L}.mlp.down_proj.weight"
        out[k] = (Q.T @ f64(k)).to(dtype)
    return {"state_dict": out, "Q": Q, "Hh": Hh, "norms": norms}


def rotated_config(cfg):
    c = copy.deepcopy(cfg)
    c.tie_word_embeddings = False
    if hasattr(c, "text_config"):
        c.text_config.tie_word_embeddings = False
    return c


def untie_cost_params(cfg) -> int:
    """Parameters added by untying (the separate output head) when the original model is tied."""
    return cfg.vocab_size * cfg.hidden_size if getattr(cfg, "tie_word_embeddings", False) else 0


def rotate_hessian(H: torch.Tensor, matrix: str, rot: dict, cfg) -> torch.Tensor:
    """Input Hessian ``X^T X / n`` of ``matrix`` in the rotated model, from the original model's one.

    q/k/v (gate/up): ``x' = (x / g) Q`` with ``g`` the folded norm weight, so ``H' = Q^T D^-1 H D^-1 Q``. o_proj with
    ``rotate_vo``: ``x' = x blockdiag(Hh)``, ``H' = B^T H B``. down_proj: unchanged. Requires ``g`` without zeros.
    """
    H = H.to(torch.float64)
    layer, _, _rest = matrix.partition(".self_attn.") if ".self_attn." in matrix else matrix.partition(".mlp.")
    kind = matrix.rsplit(".", 1)[-1]
    Q = rot["Q"]
    if kind in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
        norm = "input_layernorm" if kind in ("q_proj", "k_proj", "v_proj") else "post_attention_layernorm"
        g = rot["norms"][f"{layer}.{norm}.weight"]
        if (g == 0).any():
            raise ValueError(f"zero norm weight in {layer}.{norm}: recompute H on the rotated model")
        Hs = H / g[:, None] / g[None, :]
        return Q.T @ Hs @ Q
    if kind == "o_proj":
        if rot["Hh"] is None:
            return H
        B = torch.block_diag(*[rot["Hh"]] * cfg.num_attention_heads)
        return B.T @ H @ B
    if kind == "down_proj":
        return H
    raise KeyError(matrix)


def quantize_rotated(
    rot_sd: dict[str, torch.Tensor],
    bits: int,
    group: int = 128,
    method: str = "rtn",
    hessians: dict[str, torch.Tensor] | None = None,
    skip=("model.embed_tokens", "lm_head"),
    sym: bool = False,
) -> dict[str, torch.Tensor]:
    """RTN or GPTQ (``hessians`` in the rotated basis) on every rotated linear; ``skip`` left unchanged.

    The embedding and head are quantized by the caller with the fixed embedding rule of the experiment.
    """
    from mpq.baselines.gptq import gptq, rtn

    out = dict(rot_sd)
    for k, W in rot_sd.items():
        name = k.removesuffix(".weight")
        if W.dim() != 2 or name in skip:
            continue
        if method == "rtn":
            out[k] = rtn(W, bits, group, sym)
        elif method == "gptq":
            out[k] = gptq(W, hessians[name], bits, group=group, sym=sym)
        else:
            raise ValueError(method)
    return out
