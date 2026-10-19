"""Sensitivity proxies for mixed-precision allocation (research/PLAN_ROUND1.md §2 point 5, hypothesis H3).

Definitions (W is a linear weight [out, in], delta_b = RTN_b(W) - W, RTN g128 asymmetric, docs/INTERFACES.md):

- H = X^T X / n_tokens, the input-side second moment of the matrix's input X [n_tokens, in], accumulated in fp32 by
  forward pre-hooks. Matrices that receive the same input tensor (q/k/v; gate/up) share one H; sharing is detected
  from tensor identity in the forward pass, not assumed from names, and the shared H are checked bit-equal on the first
  batch before the duplicates are dropped.
- P1 (activation-weighted error) = sum_i delta_i H delta_i^T = trace(delta H delta^T): the squared output error of the
  matrix on the calibration inputs, per token (the GPTQ/OBQ objective).
- P3 = ||delta||_F^2 (no activations).
- P2 (optional, --fisher) = sum F * delta^2, F = diagonal Fisher of the model's own distribution: per sequence, labels
  are sampled from the model's predictive distribution, g = grad of the summed log-loss, F = mean over sequences of g^2.
- Controls: "params" (score = parameter count, the size-only control) and "typemean" (score = mean P1 of the matrices of
  the same type, the type-only control; logic_audit §3.7).

Unit scores. Each unit score is the proxy when ONLY that unit of the matrix is quantized (the rest exact):
- row i: delta_i H delta_i^T. Rows are output-independent, so row scores sum exactly to the matrix P1.
- col j: H_jj ||delta_:,j||^2 (the isolated column; equivalently the diagonal approximation of the column's share,
  i.e. cross terms between columns are ignored). Column scores do NOT sum to P1.
- col_split j: sum_i delta_ij (delta_i H)_j, the additive share of column j (cross terms split half to each column);
  sums exactly to P1 but is not an isolated-unit score.
- kvgroup g (q/k/v/o): q rows of the query heads served by KV head g, k and v rows of KV head g, o columns of those
  query heads (isolated block: delta_:,G H_GG delta_:,G^T, cross terms inside the block kept).
- hidden j (gate/up/down): gate row j, up row j, down column j (isolated, = col j of down).
A layer-level unit (one hidden unit across gate/up/down, one KV group across q/k/v/o) is the sum of the per-matrix
entries; `layer_units` computes it. For P2 and P3 (diagonal weightings) every kind is the plain sum over its weights.

Output (docs/INTERFACES.md): {matrix: {"b2": s, "b3": s, "b4": s, "params": n, "units": {kind: [s at b3]},
"units_b2": {...}, "units_b4": {...}}}. "units" is at 3 bits as INTERFACES fixes; units_b2/units_b4 are extra keys
(the 2-bit decile probes of H5 need a 2-bit ranking).

RTN: `rtn_dequant` calls mpq.quant.rtn, so delta is exactly the error of what mpq.quant.apply_plan evaluates.
"""

from __future__ import annotations

import copy
import gc
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mpq import quant

MATRIX_TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


# ----------------------------------------------------------------------------------------------------------------- RTN
def rtn_dequant(w: torch.Tensor, bits: int, group: int = 128) -> torch.Tensor:
    """RTN g`group` asymmetric quantize-dequantize of a [out, in] weight, fp32: mpq.quant.rtn (the definition used by
    mpq.quant.apply_plan, docs/INTERFACES.md), wrapped for torch. bits >= 16 returns the weight unchanged."""
    w = w.detach().float()
    if bits >= 16:
        return w.clone()
    return torch.from_numpy(quant.rtn(w.numpy(), bits, group))


# --------------------------------------------------------------------------------------------------- model structure
def find_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    """Return (prefix, layers) for the decoder-layer ModuleList (e.g. 'model.layers')."""
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and name.endswith("layers") and len(mod) > 0:
            return name, mod
    raise ValueError("no decoder layer list found")


def linear_modules(layer: nn.Module) -> dict[str, nn.Linear]:
    return {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}


def matrix_type(name: str) -> str:
    last = name.rsplit(".", 1)[-1]
    return last if last in MATRIX_TYPES else "other"


def attn_geometry(config) -> dict:
    n_heads = config.num_attention_heads
    n_kv = getattr(config, "num_key_value_heads", None) or n_heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // n_heads
    return {"n_heads": n_heads, "n_kv": n_kv, "head_dim": head_dim, "rep": n_heads // n_kv}


# ------------------------------------------------------------------------------------------------ Hessian collection
class _Accumulator:
    """Forward pre-hooks on the linear modules of one layer: accumulate X^T X (fp32) per module input."""

    def __init__(self, mods: dict[str, nn.Linear]):
        self.mods = mods
        self.H: dict[str, torch.Tensor] = {}
        self.active = set(mods)
        self.first_inputs: dict[str, torch.Tensor] | None = {}  # references kept during the first batch only
        self.handles = [m.register_forward_pre_hook(self._hook(n)) for n, m in mods.items()]

    def _hook(self, name):
        def hook(module, args):
            x = args[0]
            if self.first_inputs is not None:
                self.first_inputs[name] = x
            if name not in self.active:
                return
            xf = x.detach().reshape(-1, x.shape[-1]).float()
            h = self.H.get(name)
            if h is None:
                self.H[name] = xf.T @ xf
            else:
                h.addmm_(xf.T, xf)

        return hook

    def resolve_sharing(self) -> dict[str, str]:
        """After the first batch: map each module to the first module that received the same input tensor object."""
        leader_of: dict[str, str] = {}
        leaders: list[str] = []
        for n in self.mods:
            x = self.first_inputs[n]
            lead = next((m for m in leaders if self.first_inputs[m] is x), None)
            if lead is None:
                leaders.append(n)
                lead = n
            leader_of[n] = lead
        for n, lead in leader_of.items():
            if lead != n:
                if not torch.equal(self.H[n], self.H[lead]):
                    raise AssertionError(f"shared input but different H: {n} vs {lead}")
                del self.H[n]
        self.active = set(leader_of.values())
        self.first_inputs = None
        return leader_of

    def remove(self):
        for h in self.handles:
            h.remove()


def _capture_layer_inputs(model, layers, ids: torch.Tensor, batch: int, dtype: torch.dtype):
    """Run the model up to the first decoder layer; return the hidden-state cache [n_seq, seq, d] (dtype) and the
    layer kwargs per batch size (position embeddings recomputed in `dtype`)."""

    class _Stop(Exception):
        pass

    n_seq, seq = ids.shape
    cache = None
    kwargs_by_bs: dict[int, dict] = {}
    caught = {}

    def hook(mod, args, kwargs):
        caught["h"] = args[0] if args else kwargs["hidden_states"]
        caught["kw"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        raise _Stop

    handle = layers[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        with torch.no_grad():
            for s in range(0, n_seq, batch):
                x = ids[s : s + batch]
                try:
                    model(input_ids=x, use_cache=False)
                except _Stop:
                    pass
                h = caught["h"]
                if cache is None:
                    cache = torch.empty(n_seq, seq, h.shape[-1], dtype=dtype)
                cache[s : s + x.shape[0]] = h.to(dtype)
                bs = x.shape[0]
                if bs not in kwargs_by_bs:
                    kw = dict(caught["kw"])
                    rot = getattr(getattr(model, "model", model), "rotary_emb", None)
                    if "position_embeddings" in kw and rot is not None and "position_ids" in kw:
                        rot32 = copy.deepcopy(rot).float() if dtype == torch.float32 else rot
                        kw["position_embeddings"] = rot32(h.to(dtype), kw["position_ids"])
                    for k, v in kw.items():
                        if torch.is_tensor(v) and v.is_floating_point():
                            kw[k] = v.to(dtype)
                    kwargs_by_bs[bs] = kw
    finally:
        handle.remove()
    return cache, kwargs_by_bs


def rss_peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def collect_hessians(
    model: nn.Module,
    ids: torch.Tensor,
    *,
    batch: int = 4,
    dtype: torch.dtype = torch.float32,
    background_bits: int = 16,
    group: int = 128,
    on_layer=None,
    free_layers: bool = False,
    log=print,
):
    """Layer-by-layer pass over the calibration ids. For each decoder layer l: copy it in `dtype`, (optionally
    quantize the copy's linear weights to `background_bits` RTN: the input of every matrix then comes from a model whose
    other matrices are quantized, logic_audit §3.6; a matrix's own input never depends on its own weights), run all
    cached hidden states through the copy with hooks, then call on_layer(l, prefix, layer_orig, H, leader_of, n_tokens)
    and advance the cache. Only one layer's H is in memory at a time.

    Returns {matrix: leader_matrix} (sharing map) and n_tokens.
    """
    prefix, layers = find_layers(model)
    n_seq, seq = ids.shape
    n_tokens = n_seq * seq
    t0 = time.time()
    cache, kwargs_by_bs = _capture_layer_inputs(model, layers, ids, batch, dtype)
    if free_layers:  # the embedding / head are not needed after the capture
        base = getattr(model, "model", model)
        base.embed_tokens = None
        if hasattr(model, "lm_head"):
            model.lm_head = None
        gc.collect()
    log(f"captured layer-0 inputs: {tuple(cache.shape)} {dtype}, {time.time() - t0:.1f} s, peak RSS {rss_peak_mb():.0f} MB")
    full_map: dict[str, str] = {}
    for li in range(len(layers)):
        tl = time.time()
        layer = layers[li]
        lc = copy.deepcopy(layer).to(dtype)
        mods = linear_modules(lc)
        if background_bits < 16:
            with torch.no_grad():
                for m in mods.values():
                    m.weight.copy_(rtn_dequant(m.weight.float(), background_bits, group).to(dtype))
        acc = _Accumulator(mods)
        leader_of = None
        with torch.no_grad():
            for s in range(0, n_seq, batch):
                hb = cache[s : s + batch]
                out = lc(hb, **kwargs_by_bs[hb.shape[0]])
                out = out[0] if isinstance(out, tuple) else out
                if leader_of is None:
                    leader_of = acc.resolve_sharing()
                cache[s : s + batch] = out
        acc.remove()
        H = {n: h / n_tokens for n, h in acc.H.items()}
        def name(n, li=li):
            return f"{prefix}.{li}.{n}"

        lmap = {name(n): name(lead) for n, lead in leader_of.items()}
        full_map.update(lmap)
        Hn = {name(n): h for n, h in H.items()}
        del acc, lc
        if on_layer is not None:
            on_layer(li, f"{prefix}.{li}", layer, Hn, lmap, n_tokens)
        del Hn, H
        if free_layers:
            layers[li] = nn.Identity()
            del layer
        gc.collect()
        log(f"layer {li}: {time.time() - tl:.1f} s, peak RSS {rss_peak_mb():.0f} MB")
    return full_map, n_tokens


# ----------------------------------------------------------------------------------------------------------- proxies
def _kv_blocks(mtype: str, shape, geo: dict) -> list[tuple[str, int, int]] | None:
    """KV-group index ranges: ('row'|'col', start, stop) per group, or None if not an attention matrix."""
    hd, rep, n_kv = geo["head_dim"], geo["rep"], geo["n_kv"]
    if mtype == "q_proj":
        return [("row", g * rep * hd, (g + 1) * rep * hd) for g in range(n_kv)]
    if mtype in ("k_proj", "v_proj"):
        return [("row", g * hd, (g + 1) * hd) for g in range(n_kv)]
    if mtype == "o_proj":
        return [("col", g * rep * hd, (g + 1) * rep * hd) for g in range(n_kv)]
    return None


def p1_units(delta: torch.Tensor, H: torch.Tensor, mtype: str, geo: dict | None) -> tuple[float, dict]:
    """P1 of one matrix and its unit scores (see module docstring). delta [out, in] fp32, H [in, in] fp32."""
    dH = delta @ H
    prod = (dH * delta).double()
    rows = prod.sum(1)
    total = float(rows.sum())
    col_sq = (delta.double() ** 2).sum(0)
    units = {
        "row": rows,
        "col": torch.diagonal(H).double() * col_sq,
        "col_split": prod.sum(0),
    }
    if mtype in ("gate_proj", "up_proj"):
        units["hidden"] = rows
    elif mtype == "down_proj":
        units["hidden"] = units["col"]
    if geo is not None:
        blocks = _kv_blocks(mtype, delta.shape, geo)
        if blocks is not None:
            kv = []
            for kind, a, b in blocks:
                if kind == "row":
                    kv.append(rows[a:b].sum())
                else:
                    d = delta[:, a:b]
                    kv.append(((d @ H[a:b, a:b]) * d).double().sum())
            units["kvgroup"] = torch.stack(kv)
    return total, units


def diag_units(weight_sq: torch.Tensor, mtype: str, geo: dict | None) -> tuple[float, dict]:
    """Unit scores of a diagonal proxy (sum over weights of a per-weight score, e.g. delta^2 or F*delta^2)."""
    e = weight_sq.double()
    rows, cols = e.sum(1), e.sum(0)
    units = {"row": rows, "col": cols, "col_split": cols}
    if mtype in ("gate_proj", "up_proj"):
        units["hidden"] = rows
    elif mtype == "down_proj":
        units["hidden"] = cols
    if geo is not None:
        blocks = _kv_blocks(mtype, e.shape, geo)
        if blocks is not None:
            units["kvgroup"] = torch.stack([(rows if k == "row" else cols)[a:b].sum() for k, a, b in blocks])
    return float(e.sum()), units


def _tolist(units: dict) -> dict:
    """Unit scores as float64 numpy arrays (8 bytes per value in memory; `dump_json` writes them as lists)."""
    return {k: v.numpy() for k, v in units.items()}


def dump_json(path, obj) -> None:
    """Write a proxy dict as JSON, streaming (numpy arrays become lists of full-precision floats)."""

    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o))

    with open(path, "w") as f:
        json.dump(obj, f, default=default)


def matrix_proxies(
    w: torch.Tensor,
    H: torch.Tensor | None,
    name: str,
    geo: dict | None,
    bits=(2, 3, 4),
    group: int = 128,
    fisher: torch.Tensor | None = None,
) -> dict[str, dict]:
    """All proxies of one matrix: {"p1": entry, "p3": entry, ["p2": entry]}, entry in the INTERFACES format."""
    w = w.float()
    mtype = matrix_type(name)
    res: dict[str, dict] = {"p3": {"params": w.numel()}}
    if H is not None:
        res["p1"] = {"params": w.numel()}
    if fisher is not None:
        res["p2"] = {"params": w.numel()}
    for b in bits:
        delta = rtn_dequant(w, b, group) - w
        ukey = "units" if b == 3 else f"units_b{b}"
        sq = delta**2
        tot, u = diag_units(sq, mtype, geo)
        res["p3"][f"b{b}"], res["p3"][ukey] = tot, _tolist(u)
        if H is not None:
            tot, u = p1_units(delta, H.float(), mtype, geo)
            res["p1"][f"b{b}"], res["p1"][ukey] = tot, _tolist(u)
        if fisher is not None:
            tot, u = diag_units(fisher.float() * sq, mtype, geo)
            res["p2"][f"b{b}"], res["p2"][ukey] = tot, _tolist(u)
    return res


def control_proxies(p1: dict, bits=(2, 3, 4)) -> tuple[dict, dict]:
    """Size-only ('params') and type-only ('typemean' of P1) controls. Matrix-level only (no units)."""
    params = {m: {**{f"b{b}": float(e["params"]) for b in bits}, "params": e["params"]} for m, e in p1.items()}
    by_type: dict[str, list[str]] = {}
    for m in p1:
        by_type.setdefault(matrix_type(m), []).append(m)
    typemean = {}
    for ms in by_type.values():
        means = {f"b{b}": float(np.mean([p1[m][f"b{b}"] for m in ms])) for b in bits}
        for m in ms:
            typemean[m] = {**means, "params": p1[m]["params"]}
    return params, typemean


def layer_units(proxy: dict, kind: str, key: str = "units") -> dict[str, list[float]]:
    """Layer-level unit scores: sum of the per-matrix entries of `kind` ('hidden' or 'kvgroup') within each layer.
    Returns {layer_prefix (e.g. 'model.layers.3'): [score per unit]}."""
    out: dict[str, np.ndarray] = {}
    for m, e in proxy.items():
        u = e.get(key, {}).get(kind)
        if u is None:
            continue
        layer = m.rsplit(".", 2)[0]
        out[layer] = out.get(layer, 0) + np.asarray(u, dtype=np.float64)
    return {k: v.tolist() for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------------- Hessians
def save_hessians(hdir: Path, H: dict[str, torch.Tensor], lmap: dict[str, str]) -> None:
    """Write H/<leader>.npy (fp32) and merge {matrix: '<leader>.npy'} into H/map.json."""
    hdir.mkdir(parents=True, exist_ok=True)
    for lead, h in H.items():
        np.save(hdir / f"{lead}.npy", h.float().numpy())
    mp = hdir / "map.json"
    cur = json.loads(mp.read_text()) if mp.exists() else {}
    cur.update({m: f"{lead}.npy" for m, lead in lmap.items()})
    mp.write_text(json.dumps(cur, indent=1, sort_keys=True))


def load_hessian(hdir: Path, matrix: str) -> np.ndarray:
    """Read the input-side H of `matrix` (follows the sharing map)."""
    hdir = Path(hdir)
    mp = json.loads((hdir / "map.json").read_text())
    return np.load(hdir / mp[matrix])


# ------------------------------------------------------------------------------------------------------------ Fisher
def mem_available_bytes() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable not found")


def fisher_estimate_bytes(n_params_total: int, n_params_linear: int, seq: int, vocab: int, hidden: int, n_layers: int):
    """Estimated peak of fisher_diagonal: fp32 weights + grads and accumulators of the decoder linear weights +
    logits (x3: logits, softmax, grad) + stored activations (~16 hidden-size tensors per layer per token, a rough
    allowance). An estimate, not a measurement."""
    return 4 * (n_params_total + 2 * n_params_linear + 3 * seq * vocab + 16 * seq * hidden * n_layers)


def fisher_diagonal(model: nn.Module, ids: torch.Tensor, seed: int = 0, log=print) -> dict[str, torch.Tensor]:
    """Diagonal Fisher of the model's own predictive distribution, for the decoder linear weights.

    Per sequence: labels y_t ~ p(. | x_<=t) sampled (torch.Generator seeded with `seed`, one draw per position),
    g = d/dW sum_t -log p(y_t | x_<=t), F += g^2; returns F / n_seq (fp32). The model must be in fp32.
    """
    prefix, layers = find_layers(model)
    params = {}
    for p in model.parameters():
        p.requires_grad_(False)
    for li, layer in enumerate(layers):
        for n, m in linear_modules(layer).items():
            m.weight.requires_grad_(True)
            params[f"{prefix}.{li}.{n}"] = m.weight
    F = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in params.items()}
    gen = torch.Generator().manual_seed(seed)
    model.eval()
    for s in range(ids.shape[0]):
        x = ids[s : s + 1]
        logits = model(input_ids=x, use_cache=False).logits[0].float()
        with torch.no_grad():
            y = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen)[:, 0]
        loss = torch.nn.functional.cross_entropy(logits, y, reduction="sum")
        grads = torch.autograd.grad(loss, list(params.values()))
        for (n, _), g in zip(params.items(), grads):
            F[n].add_(g.float() ** 2)
        del logits, loss, grads
        if s % 8 == 0:
            log(f"fisher: sequence {s + 1}/{ids.shape[0]}, peak RSS {rss_peak_mb():.0f} MB")
    for n in F:
        F[n] /= ids.shape[0]
    for p in params.values():
        p.requires_grad_(False)
    return F


# --------------------------------------------------------------------------------------------------- RAM estimation
def estimate_peak_bytes(config, n_params_total: int, n_seq: int, seq: int, batch: int, fwd_bytes: int,
                        weight_bytes: int = 2) -> dict:
    """Estimated peak RSS of the Hessian pass (an estimate from shapes; the script also measures the real peak).

    model weights as loaded + hidden cache (n_seq x seq x d in the forward dtype) + one layer copy in the forward dtype
    + the H of one layer (fp32, distinct inputs only) + per-batch layer activations (~8 tensors of batch x seq x
    max(d, intermediate) in the forward dtype, plus attention scores batch x heads x seq x seq) + ~350 MB for the
    Python/torch runtime (measured order on this box, rough).
    """
    d = config.hidden_size
    inter = config.intermediate_size
    geo = attn_geometry(config)
    qdim = geo["n_heads"] * geo["head_dim"]
    kvdim = geo["n_kv"] * geo["head_dim"]
    layer_params = d * (qdim + 2 * kvdim) + qdim * d + 3 * d * inter
    h_floats = d * d + qdim * qdim + d * d + inter * inter
    parts = {
        "weights": n_params_total * weight_bytes,
        "hidden_cache": n_seq * seq * d * fwd_bytes,
        "layer_copy": layer_params * fwd_bytes,
        "layer_H": h_floats * 4,
        "activations": 8 * batch * seq * max(d, inter) * fwd_bytes + batch * geo["n_heads"] * seq * seq * fwd_bytes,
        "runtime": 350 * 2**20,
    }
    parts["total"] = sum(parts.values())
    return parts


def env_threads() -> int:
    return torch.get_num_threads()


def sha256_file(path: str | os.PathLike) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
