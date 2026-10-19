"""Bits per weight from bytes on disk (task T4; conventions in docs/INTERFACES.md, round-1 plan review §4).

``measure(path, n_nonemb, n_total)`` for an MPQ1 container (``mpq.pack``):

* ``bytes``: file size (``os.path.getsize``), the quantity every bpw is computed from;
* ``bpw_total = 8 * bytes / n_total``;
* ``bpw_nonemb = 8 * (bytes - embedding bytes) / n_nonemb``, embedding bytes = payload of the embedding record(s); the
  header, magic and every other tensor (norms included) count as non-embedding;
* ``breakdown``: bytes by section (``header``, ``codes``, ``scales``, ``zeros``, ``maps``, ``raw16``, ``raw``) and per
  tensor. The section sizes are recomputed from the header; if they do not add up to the file size, ``measure`` raises.

When ``n_total`` / ``n_nonemb`` are not given they are the element counts of the stored tensors (all of them / all but
the embedding). For the round-1 models pass the documented counts (e.g. 595,984,384 and 440,401,920 for
Qwen3-0.6B-Base) so that norms are counted in the numerator only.

``gguf_bpw(path)`` does the same for a GGUF file from its tensor types (``gguf.GGUFReader``): bytes per tensor from the
type's block size and type size (``gguf.GGML_QUANT_SIZES``), checked against the reader's own byte count.
``bpw_total`` is over the file size; ``bpw_tensors`` and ``bpw_nonemb`` are over tensor bytes only, because the GGUF
header carries the tokenizer and other metadata that the MPQ1 container does not hold. ``GGUFReader`` parses that
metadata in Python: on a 1.3 GB Llama-3.2-1B file it took about 5 minutes and ~730 MB resident on the development
box, so run it under the shared lock (``flock /tmp/mpq_heavy.lock``).
"""

from __future__ import annotations

import os

import numpy as np

from mpq import pack

EMBEDDING = ("model.embed_tokens.weight",)
SECTIONS = ("codes", "scales", "zeros", "maps", "raw16", "raw")


def measure(path, n_nonemb: int | None = None, n_total: int | None = None, emb_names=EMBEDDING) -> dict:
    size = os.path.getsize(path)
    _header, off = pack.read_header(path)
    br = {"header": off, **{k: 0 for k in SECTIONS}}
    per_tensor = {}
    emb_bytes = 0
    n_all = n_emb = 0
    for rec, data, idx in pack.iter_records(path):
        sec = pack.record_nbytes(rec, idx)
        nb = sum(sec.values())
        if nb != len(data):
            raise ValueError(f"{rec['n']}: record is {len(data)} bytes on disk, {nb} expected")
        for k, v in sec.items():
            br[k] += v
        per_tensor[rec["n"]] = {**sec, "bytes": nb, "n": int(np.prod(rec["s"], dtype=np.int64))}
        n_all += per_tensor[rec["n"]]["n"]
        if rec["n"] in emb_names:
            emb_bytes += nb
            n_emb += per_tensor[rec["n"]]["n"]
    if off + sum(br[k] for k in SECTIONS) != size:
        raise ValueError(f"sections add up to {off + sum(br[k] for k in SECTIONS)} bytes, file has {size}")
    n_total = n_all if n_total is None else int(n_total)
    n_nonemb = n_all - n_emb if n_nonemb is None else int(n_nonemb)
    return {
        "bytes": size,
        "embedding_bytes": emb_bytes,
        "n_total": n_total,
        "n_nonemb": n_nonemb,
        "bpw_total": 8 * size / n_total,
        "bpw_nonemb": 8 * (size - emb_bytes) / n_nonemb if n_nonemb else float("nan"),
        "breakdown": br,
        "tensors": per_tensor,
    }


def gguf_bpw(path, emb_names=("token_embd.weight",), n_nonemb: int | None = None, n_total: int | None = None) -> dict:
    """bpw of a GGUF file: total over the file size, and over the tensor data alone, by tensor type."""
    import gguf

    r = gguf.GGUFReader(path)
    size = os.path.getsize(path)
    by_type: dict[str, dict] = {}
    tensors = {}
    n_all = n_emb = data_bytes = emb_bytes = 0
    for t in r.tensors:
        n = int(t.n_elements)
        block, type_size = gguf.GGML_QUANT_SIZES[t.tensor_type]
        if n % block:
            raise ValueError(f"{t.name}: {n} elements not a multiple of block {block}")
        nb = n // block * type_size
        if nb != int(t.n_bytes):
            raise ValueError(f"{t.name}: {nb} bytes from its type, reader says {int(t.n_bytes)}")
        name = t.tensor_type.name
        d = by_type.setdefault(name, {"tensors": 0, "n": 0, "bytes": 0})
        d["tensors"] += 1
        d["n"] += n
        d["bytes"] += nb
        tensors[t.name] = {"type": name, "n": n, "bytes": nb, "bpw": 8 * nb / n}
        n_all += n
        data_bytes += nb
        if t.name in emb_names:
            n_emb += n
            emb_bytes += nb
    for d in by_type.values():
        d["bpw"] = 8 * d["bytes"] / d["n"]
    n_total = n_all if n_total is None else int(n_total)
    n_nonemb = n_all - n_emb if n_nonemb is None else int(n_nonemb)
    return {
        "bytes": size,
        "tensor_bytes": data_bytes,
        "other_bytes": size - data_bytes,  # header, metadata (tokenizer), alignment padding
        "embedding_bytes": emb_bytes,
        "n_total": n_total,
        "n_nonemb": n_nonemb,
        "bpw_total": 8 * size / n_total,
        "bpw_tensors": 8 * data_bytes / n_total,
        "bpw_nonemb": 8 * (data_bytes - emb_bytes) / n_nonemb if n_nonemb else float("nan"),
        "by_type": by_type,
        "tensors": tensors,
    }
