"""llama.cpp baselines: HF -> GGUF, imatrix, llama-quantize, and GGUF -> dequantized HF state dict.

llama.cpp is built by ``scripts/build_llamacpp.sh`` at a pinned commit under ``work/llama.cpp`` (CPU only); the commit
is in ``work/llama.cpp/BUILD_INFO.txt`` and ``LLAMACPP_COMMIT`` below. Flags were checked in that commit:

* ``llama-quantize`` (parsed in ``tools/quantize/quantize.cpp``, documented in ``tools/quantize/README.md``):
  ``--imatrix FILE``, ``--pure``, ``--token-embedding-type T``, ``--output-tensor-type T``; positional
  ``in.gguf out.gguf TYPE [nthreads]``.
* ``llama-imatrix`` (``common/arg.cpp``, ``tools/imatrix/imatrix.cpp``): ``-m``, ``-f`` (text), ``-o``, ``-c``,
  ``--chunks``, ``--no-ppl``, ``-t``.

Input form of ``llama-imatrix``: it reads **text only** (``-f``; ``-bf`` also reads bytes that are then tokenized).
``compute_imatrix`` tokenizes the whole text once (``common_tokenize(..., add_special=true, parse_special)``), cuts the
token stream into chunks of ``-c`` tokens, and, if the vocabulary has ``add_bos``, overwrites the first token of each
chunk with BOS. There is no token-id input. ``write_imatrix_text`` therefore writes the HF-tokenizer decoding of the
concatenated token-id set; llama.cpp's re-tokenization of it is not guaranteed to give the same ids or chunk
boundaries. ``retokenize_check`` measures how close it is (with ``llama-tokenize``). Measured 2026-10-19 on
``data/smollm2-135m/C1.npy`` (128 x 512 ids) with the SmolLM2-135M BF16 GGUF: llama.cpp returns 65,524 tokens for the
65,536 written; the first difference is at position 8,052 (whitespace runs at a window boundary merge into other
tokens); an alignment (difflib) matches 65,496 of 65,536 ids (99.94%). The HF tokenizer re-encodes the same text to
exactly the original 65,536 ids, so the difference is in llama.cpp's tokenization of whitespace runs, not in the text.
With ``-c 512`` the imatrix chunks therefore drift by up to 12 tokens from our 512-token windows.

SmolLM2-135M caveat (measured): its 576-wide rows are not a multiple of 256, so llama-quantize falls back from
k-quants to legacy types for every tensor but ffn_down (Q4_K -> Q5_0, Q6_K -> Q8_0; it logs "falling back").
Q4_K_M is then 5.54 non-embedding bpw on SmolLM2, not ~4.9; Qwen3-0.6B (1024 / 3072) has no fallback.

GGUF -> HF: every tensor is dequantized with ``gguf.quants.dequantize`` (installed gguf, version recorded in
``versions()``), names are mapped back with ``gguf.TensorNameMap`` from the HF key list, and the Q/K row permutation
that ``convert_hf_to_gguf.py`` applies for ``LlamaModel`` subclasses with ``undo_permute = True`` (GGUF arch
``llama``; ``conversion/llama.py``, ``LlamaModel.permute``) is undone. Qwen3 (arch ``qwen3``) is converted without
permutation. Both are checked by round-tripping a BF16 GGUF to bit-identical HF weights (tests/test_baselines.py).
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterable, Sequence

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LLAMA_DIR = os.environ.get("MPQ_LLAMACPP_DIR", os.path.join(ROOT, "work", "llama.cpp"))
LLAMACPP_TAG = "b11727"
LLAMACPP_COMMIT = "8f97d82da33b5f4262a87b9c4208298378b8a165"

# GGUF architectures whose converter permutes the rows of attn_q / attn_k (LlamaModel.permute).
PERMUTED_ARCHS = {"llama"}

EMBEDDING_TENSORS = {"token_embd.weight", "output.weight"}


def bin_path(name: str) -> str:
    return os.path.join(LLAMA_DIR, "build", "bin", name)


def available() -> bool:
    return all(os.path.exists(bin_path(b)) for b in ("llama-quantize", "llama-imatrix"))


def _run(cmd: Sequence[str], log: str | None) -> None:
    """Run a command; stdout+stderr go to ``log`` (appended, with the command line) and raise on failure."""
    if log:
        os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
        with open(log, "a") as f:
            f.write("$ " + " ".join(cmd) + "\n")
            f.flush()
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)
    else:
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode:
        tail = "" if log else (r.stdout or "")[-2000:] + (r.stderr or "")[-2000:]
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}\n{tail}")


def versions() -> dict:
    info = {"llamacpp_tag": LLAMACPP_TAG, "llamacpp_commit_pinned": LLAMACPP_COMMIT}
    from importlib.metadata import version

    info["gguf_py_installed"] = version("gguf")
    r = subprocess.run(["git", "-C", LLAMA_DIR, "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    info["llamacpp_commit_built"] = r.stdout.strip() if r.returncode == 0 else None
    return info


# ------------------------------------------------------------------------------------------------------- conversion


def convert_hf(model_dir: str, out_path: str, outtype: str = "bf16", log: str | None = None) -> str:
    """``convert_hf_to_gguf.py <model_dir> --outfile <out_path> --outtype <outtype>`` with the repo venv's Python.

    The converter uses the pinned commit's own ``gguf-py`` (it prepends it to ``sys.path``).
    """
    script = os.path.join(LLAMA_DIR, "convert_hf_to_gguf.py")
    _run([sys.executable, script, model_dir, "--outfile", out_path, "--outtype", outtype], log)
    return out_path


# --------------------------------------------------------------------------------------------------------- imatrix


def write_imatrix_text(ids: np.ndarray, tokenizer, path: str) -> int:
    """Write the HF decoding of the token-id set (``[n_seq, L]``, concatenated in order) as UTF-8 text.

    Returns the number of tokens written. See the module docstring: llama-imatrix re-tokenizes this text.
    """
    flat = np.asarray(ids).reshape(-1).tolist()
    text = tokenizer.decode(flat, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return len(flat)


def retokenize_check(model_gguf: str, text_path: str, ids: np.ndarray, log: str | None = None) -> dict:
    """Tokenize ``text_path`` with ``llama-tokenize`` and compare with the original ids.

    Returns ``{"n_orig", "n_llama", "prefix_match"}`` (length of the common prefix; BOS added by llama.cpp is
    stripped before comparing).
    """
    exe = bin_path("llama-tokenize")
    r = subprocess.run(
        [exe, "-m", model_gguf, "-f", text_path, "--ids", "--log-disable", "--no-bos"],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("[")][-1]
    toks = [int(t) for t in line.strip("[]").split(",") if t.strip()]
    orig = np.asarray(ids).reshape(-1).tolist()
    k = 0
    for a, b in zip(orig, toks):
        if a != b:
            break
        k += 1
    return {"n_orig": len(orig), "n_llama": len(toks), "prefix_match": k}


def imatrix(
    model_gguf: str,
    text_path: str,
    out_path: str,
    ctx: int = 512,
    chunks: int | None = None,
    threads: int = 2,
    log: str | None = None,
) -> str:
    """``llama-imatrix -m <gguf> -f <text> -o <out> -c <ctx> [--chunks N] --no-ppl -t <threads>``."""
    cmd = [
        bin_path("llama-imatrix"),
        "-m",
        model_gguf,
        "-f",
        text_path,
        "-o",
        out_path,
        "-c",
        str(ctx),
        "--no-ppl",
        "-t",
        str(threads),
    ]
    if chunks is not None:
        cmd += ["--chunks", str(chunks)]
    _run(cmd, log)
    return out_path


# -------------------------------------------------------------------------------------------------------- quantize


def quantize(
    in_gguf: str,
    out_gguf: str,
    qtype: str,
    imatrix_path: str | None = None,
    pure: bool = False,
    embedding_type: str | None = "q8_0",
    output_type: str | None = "q8_0",
    threads: int = 2,
    log: str | None = None,
) -> str:
    """``llama-quantize [--imatrix F] [--pure] --token-embedding-type q8_0 --output-tensor-type q8_0 in out TYPE N``."""
    cmd = [bin_path("llama-quantize")]
    if imatrix_path:
        cmd += ["--imatrix", imatrix_path]
    if pure:
        cmd += ["--pure"]
    if embedding_type:
        cmd += ["--token-embedding-type", embedding_type]
    if output_type:
        cmd += ["--output-tensor-type", output_type]
    cmd += [in_gguf, out_gguf, qtype, str(threads)]
    _run(cmd, log)
    return out_gguf


def quantize_many(
    in_gguf: str,
    out_dir: str,
    qtypes: Iterable[str],
    imatrix_path: str | None = None,
    pure: bool = False,
    threads: int = 2,
    log: str | None = None,
) -> dict[str, str]:
    """Run ``quantize`` for each type; file names ``<TYPE>[-imat][-pure].gguf``. Returns ``{type: path}``."""
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for t in qtypes:
        name = t + ("-imat" if imatrix_path else "") + ("-pure" if pure else "") + ".gguf"
        out[t] = quantize(in_gguf, os.path.join(out_dir, name), t, imatrix_path, pure, threads=threads, log=log)
    return out


# ---------------------------------------------------------------------------------------------------- bpw and types


def tensor_types(path: str) -> dict[str, dict]:
    """``{gguf_name: {"type", "n_elements", "n_bytes", "n_bytes_from_type"}}``.

    ``n_bytes`` is what the reader found in the file; ``n_bytes_from_type`` is ``n_elements / block * type_size``
    from ``gguf.GGML_QUANT_SIZES`` (they must agree).
    """
    import gguf

    r = gguf.GGUFReader(path)
    out = {}
    for t in r.tensors:
        bs, ts = gguf.GGML_QUANT_SIZES[t.tensor_type]
        n = int(t.n_elements)
        out[t.name] = {
            "type": t.tensor_type.name,
            "n_elements": n,
            "n_bytes": int(t.n_bytes),
            "n_bytes_from_type": n // bs * ts,
        }
    return out


def bpw(path: str, n_nonemb: int | None = None, n_total: int | None = None) -> dict:
    """Bits per weight from tensor types: ``mpq.bpw.gguf_bpw`` with token_embd and output as the embedding.

    ``bpw_nonemb`` counts every tensor but those two (norms included, in numerator and denominator unless ``n_nonemb``
    is given), ``bpw_total`` is over the file size, ``bpw_tensors`` over tensor data only.
    """
    from mpq.bpw import gguf_bpw

    return gguf_bpw(path, emb_names=tuple(sorted(EMBEDDING_TENSORS)), n_nonemb=n_nonemb, n_total=n_total)


# ------------------------------------------------------------------------------------------- GGUF -> HF state dict


def _unpermute(w: np.ndarray, n_head: int) -> np.ndarray:
    """Inverse of ``LlamaModel.permute`` (reshape(n_head, 2, hd/2, in).swapaxes(1, 2))."""
    return w.reshape(n_head, w.shape[0] // n_head // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def _permute(w: np.ndarray, n_head: int) -> np.ndarray:
    """``LlamaModel.permute`` (HF row order -> GGUF): reshape(n_head, 2, hd/2, in).swapaxes(1, 2)."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def gguf_arch(path: str) -> dict:
    """Architecture of a GGUF: name, gguf.MODEL_ARCH member, block count, heads, KV heads, whether attn_q/attn_k rows
    are permuted (PERMUTED_ARCHS)."""
    import gguf

    r = gguf.GGUFReader(path)
    arch = _field(r, "general.architecture")
    n_head = _field(r, f"{arch}.attention.head_count")
    return {
        "name": arch,
        "enum": next(k for k, v in gguf.MODEL_ARCH_NAMES.items() if v == arch),
        "n_block": _field(r, f"{arch}.block_count"),
        "n_head": n_head,
        "n_head_kv": _field(r, f"{arch}.attention.head_count_kv") or n_head,
        "permuted": arch in PERMUTED_ARCHS,
    }


def _field(reader, key):
    f = reader.fields.get(key)
    if f is None:
        return None
    v = f.parts[f.data[0]]
    if v.dtype == np.uint8:
        return bytes(v).decode()
    return v.tolist()[0]


def hf_keys_from_dir(model_dir: str) -> list[str]:
    from safetensors import safe_open

    keys = []
    for fn in sorted(os.listdir(model_dir)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(model_dir, fn), "pt") as f:
                keys += list(f.keys())
    return keys


def iter_state_dict(path: str, hf_keys: Iterable[str], undo_permute: bool | None = None):
    """Yield (HF name, fp32 tensor) for every tensor of a GGUF, one at a time (load_state_dict without holding the
    model: a 14B in fp32 is 59 GB; on 2026-11-13 the whole-model load was killed on a pod). Raises as load_state_dict;
    a tied lm_head.weight is not yielded."""
    import gguf
    from gguf.quants import dequantize

    r = gguf.GGUFReader(path)
    arch = _field(r, "general.architecture")
    n_block = _field(r, f"{arch}.block_count")
    n_head = _field(r, f"{arch}.attention.head_count")
    n_head_kv = _field(r, f"{arch}.attention.head_count_kv") or n_head
    if undo_permute is None:
        undo_permute = arch in PERMUTED_ARCHS
    arch_enum = next(k for k, v in gguf.MODEL_ARCH_NAMES.items() if v == arch)
    tmap = gguf.get_tensor_name_map(arch_enum, n_block)
    hf_keys = list(hf_keys)
    to_hf = {}
    for k in hf_keys:
        g = tmap.get_name(k, try_suffixes=(".weight", ".bias"))
        if g is not None:
            to_hf[g] = k
    for t in r.tensors:
        if t.name not in to_hf:
            raise KeyError(f"GGUF tensor {t.name} has no HF name among the given keys")
    seen = set()
    for t in r.tensors:
        w = dequantize(t.data, t.tensor_type).astype(np.float32)
        shape = tuple(int(x) for x in reversed(t.shape.tolist()))
        w = w.reshape(shape)
        if undo_permute and t.name.endswith("attn_q.weight"):
            w = _unpermute(w, n_head)
        elif undo_permute and t.name.endswith("attn_k.weight"):
            w = _unpermute(w, n_head_kv)
        seen.add(to_hf[t.name])
        yield to_hf[t.name], torch.from_numpy(np.ascontiguousarray(w))
    tied = "lm_head.weight" in hf_keys and "lm_head.weight" not in seen and "model.embed_tokens.weight" in seen
    missing = [k for k in hf_keys if k not in seen and not (tied and k == "lm_head.weight")]
    if missing:
        raise KeyError(f"HF keys without a GGUF tensor: {missing[:10]}")


def load_state_dict(path: str, hf_keys: Iterable[str], undo_permute: bool | None = None) -> dict[str, torch.Tensor]:
    """Dequantize every tensor of a GGUF to fp32 and return it under the HF names in ``hf_keys``.

    ``undo_permute`` defaults to ``arch in PERMUTED_ARCHS``. If the GGUF has no ``output.weight`` (tied embedding)
    and ``hf_keys`` contains ``lm_head.weight``, the dequantized embedding is returned under both names.
    Raises if a GGUF tensor has no HF name or an HF key is left without a tensor.
    """
    hf_keys = list(hf_keys)
    sd = dict(iter_state_dict(path, hf_keys, undo_permute))
    if "lm_head.weight" in hf_keys and "lm_head.weight" not in sd and "model.embed_tokens.weight" in sd:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    return sd
