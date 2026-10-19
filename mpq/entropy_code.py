"""Canonical Huffman coding of integer codes, one code table per tensor, with an idx8-style
block index for random access. Track B of `research/PLAN_ROUND1.md` (points 10-11).

Adapted from gguf-compression (`q8_measure.py`: Huffman lengths limited to 32 bits by
flattening, canonical codes, the idx8 index; `kq_measure.py`: the fixed-width index form),
rewritten here so this repo stands alone, with an O(n log n) Huffman build and a
table-driven vectorised decoder.

What is stored for one tensor, and counted by `size_bits` (every field the decoder reads):
- header: qmin (32 bits), alphabet size A (32 bits), symbol count n (32 bits), block size
  (16 bits), index form flag (8 bits);
- code table: A code lengths of 6 bits each (lengths 0..32; 0 = symbol absent), for the
  symbols qmin .. qmin + A - 1;
- stream: the codes, MSB first, concatenated in weight order, padded to a whole byte;
- index over blocks of B symbols, the smaller of two forms (both decodable here):
  * idx8: 8 bits per block = (block length - shortest block length), 255 = escape; a
    32-bit offset every 32 blocks; 64 bits per escape (block number, length); 32 bits for
    the shortest length;
  * fixed width: w bits per block, w the fewest bits holding every (length - shortest);
    a 32-bit offset every 32 blocks; 32 bits for the shortest length, 8 bits for w.

decode(encode(x)) == x is checked block by block from the index alone (random access).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

MAXLEN = 32
SUPER = 32  # blocks per 32-bit offset
HEADER_BITS = 32 + 32 + 32 + 16 + 8
LEN_BITS = 6  # bits per code length in the table


def entropy_bits(counts) -> float:
    """Empirical (order-0) entropy in bits per symbol."""
    counts = np.asarray(counts, dtype=np.float64)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def huffman_lengths(counts, maxlen: int = MAXLEN) -> np.ndarray:
    """Huffman code lengths for symbols with count > 0 (0 for absent symbols). If a length
    exceeds maxlen, counts are halved (keeping >= 1) and the code is rebuilt."""
    counts = np.asarray(counts, dtype=np.int64)
    out = np.zeros(len(counts), np.int64)
    nz = np.flatnonzero(counts > 0)
    if len(nz) == 0:
        return out
    if len(nz) == 1:
        out[nz[0]] = 1
        return out
    c = counts[nz].copy()
    while True:
        n = len(c)
        parent = np.zeros(2 * n - 1, np.int64)
        heap = [(int(v), i) for i, v in enumerate(c)]
        heapq.heapify(heap)
        nxt = n
        while len(heap) > 1:
            wa, a = heapq.heappop(heap)
            wb, b = heapq.heappop(heap)
            parent[a] = nxt
            parent[b] = nxt
            heapq.heappush(heap, (wa + wb, nxt))
            nxt += 1
        depth = np.zeros(2 * n - 1, np.int64)
        for node in range(2 * n - 3, -1, -1):  # parents have larger ids than children
            depth[node] = depth[parent[node]] + 1
        d = depth[:n]
        if d.max() <= maxlen:
            out[nz] = d
            return out
        c = np.maximum(c // 2, 1)


def canonical_codes(lengths) -> np.ndarray:
    """Canonical codes for the lengths: symbols sorted by (length, symbol), codes counted up
    and shifted left when the length grows. Returned as uint64."""
    lengths = np.asarray(lengths, dtype=np.int64)
    order = sorted((int(ln), s) for s, ln in enumerate(lengths) if ln > 0)
    codes = np.zeros(len(lengths), np.uint64)
    code, prev = 0, order[0][0]
    for ln, s in order:
        code <<= ln - prev
        codes[s] = code
        code += 1
        prev = ln
    return codes


# ---------------------------------------------------------------- index


def index_bits_idx8(block_bits) -> tuple[int, int]:
    """idx8 index size in bits for the given per-block bit lengths, and its escapes."""
    block_bits = np.asarray(block_bits, dtype=np.int64)
    nb = len(block_bits)
    esc = int((block_bits - block_bits.min() >= 255).sum())
    return nb * 8 + math.ceil(nb / SUPER) * 32 + esc * 64 + 32, esc


def index_bits_fixed(block_bits) -> tuple[int, int]:
    """Fixed-width index size in bits, and the width."""
    block_bits = np.asarray(block_bits, dtype=np.int64)
    nb = len(block_bits)
    w = max(1, int(block_bits.max() - block_bits.min()).bit_length())
    return nb * w + math.ceil(nb / SUPER) * 32 + 32 + 8, w


def build_index(block_bits, form: str | None = None) -> dict:
    """The index actually stored: the smaller form (or `form` = "idx8" / "fixed"). Holds
    only what the decoder reads."""
    block_bits = np.asarray(block_bits, dtype=np.int64)
    nb = len(block_bits)
    minlen = int(block_bits.min())
    starts = np.concatenate([[0], np.cumsum(block_bits)[:-1]])
    sup = starts[::SUPER].astype(np.uint64)
    b8, _ = index_bits_idx8(block_bits)
    bf, w = index_bits_fixed(block_bits)
    rel = block_bits - minlen
    if form == "idx8" or (form is None and b8 <= bf):
        entries = np.minimum(rel, 255).astype(np.uint8)
        esc_blocks = np.flatnonzero(rel >= 255)
        return {
            "form": "idx8",
            "minlen": minlen,
            "entries": entries,
            "super": sup,
            "escapes": {int(b): int(block_bits[b]) for b in esc_blocks},
            "nb": nb,
            "bits": b8,
        }
    return {
        "form": "fixed",
        "minlen": minlen,
        "entries": rel.astype(np.int64),
        "width": w,
        "super": sup,
        "nb": nb,
        "bits": bf,
    }


def index_offsets(index: dict) -> np.ndarray:
    """Start bit of every block, reconstructed from the stored index fields alone."""
    nb = index["nb"]
    lens = index["entries"].astype(np.int64) + index["minlen"]
    if index["form"] == "idx8":
        lens = lens.copy()
        for b, ln in index["escapes"].items():
            lens[b] = ln
    starts = np.empty(nb, np.int64)
    for s in range(0, nb, SUPER):
        seg = lens[s : s + SUPER]
        starts[s : s + SUPER] = int(index["super"][s // SUPER]) + np.concatenate(
            [[0], np.cumsum(seg)[:-1]]
        )
    return starts


# ---------------------------------------------------------------- code


@dataclass
class Encoded:
    qmin: int
    lengths: np.ndarray  # code length per symbol qmin .. qmin + A - 1
    stream: np.ndarray  # uint8
    n: int
    block: int
    index: dict | None  # None = no index (sequential decode only)
    stream_bits: int  # bits used before padding

    def size_bits(self) -> dict:
        table = HEADER_BITS + LEN_BITS * len(self.lengths)
        stream = 8 * len(self.stream)
        idx = 0 if self.index is None else self.index["bits"]
        return {
            "table": table,
            "stream": stream,
            "index": idx,
            "total": table + stream + idx,
        }


def table_for(symbols: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """qmin, counts over qmin..qmax, Huffman lengths."""
    symbols = np.asarray(symbols).reshape(-1)
    qmin, qmax = int(symbols.min()), int(symbols.max())
    counts = np.bincount((symbols - qmin).astype(np.int64), minlength=qmax - qmin + 1)
    return qmin, counts, huffman_lengths(counts)


def rate_bits(symbols: np.ndarray, block: int | None = 256, blocks: tuple = ()) -> dict:
    """The exact size `encode(symbols, block).size_bits()` would give, without building the
    stream (used in sweeps; tests check it equals the real encoder's size). Also the
    empirical entropy in bits. `blocks`: extra block sizes (multiples of 64) whose index
    sizes are returned as index_<B>."""
    symbols = np.asarray(symbols).reshape(-1)
    qmin, counts, lengths = table_for(symbols)
    stream_bits = int((counts * lengths).sum())
    out = {
        "table": HEADER_BITS + LEN_BITS * len(lengths),
        "stream": 8 * ((stream_bits + 7) // 8),
        "entropy": entropy_bits(counts) * symbols.size,
        "index": 0,
    }
    sizes = ([block] if block else []) + list(blocks)
    if sizes:
        per = lengths[(symbols - qmin).astype(np.int64)]
        for B in sizes:
            nb = -(-len(per) // B)
            pad = np.zeros(nb * B - len(per), per.dtype)
            bb = np.concatenate([per, pad]).reshape(nb, B).sum(1)
            out[f"index_{B}"] = min(index_bits_idx8(bb)[0], index_bits_fixed(bb)[0])
        if block:
            out["index"] = out[f"index_{block}"]
    out["total"] = out["table"] + out["stream"] + out["index"]
    return out


def encode(
    symbols, block: int | None = 256, chunk: int = 1 << 20, form: str | None = None
) -> Encoded:
    sym = np.asarray(symbols).reshape(-1).astype(np.int64)
    qmin, _counts, lengths = table_for(sym)
    codes = canonical_codes(lengths)
    rel = sym - qmin
    L = lengths[rel]
    C = codes[rel]
    total = int(L.sum())
    bits = np.zeros(total, np.uint8)
    pos0 = 0
    for s in range(0, len(sym), chunk):
        Lc, Cc = L[s : s + chunk], C[s : s + chunk]
        nb_c = int(Lc.sum())
        starts = np.concatenate([[0], np.cumsum(Lc)[:-1]])
        k = np.arange(nb_c, dtype=np.int64) - np.repeat(starts, Lc)
        shift = (np.repeat(Lc, Lc) - 1 - k).astype(np.uint64)
        bits[pos0 : pos0 + nb_c] = ((np.repeat(Cc, Lc) >> shift) & np.uint64(1)).astype(
            np.uint8
        )
        pos0 += nb_c
    stream = np.packbits(bits)
    index = None
    if block:
        nb = -(-len(sym) // block)
        pad = np.zeros(nb * block - len(L), L.dtype)
        bb = np.concatenate([L, pad]).reshape(nb, block).sum(1)
        index = build_index(bb, form)
    return Encoded(qmin, lengths, stream, len(sym), block or 0, index, total)


def _decode_tables(lengths):
    lengths = np.asarray(lengths, dtype=np.int64)
    W = int(lengths.max())
    order = sorted((int(ln), s) for s, ln in enumerate(lengths) if ln > 0)
    syms = np.array([s for _, s in order], np.int64)
    cnt = np.bincount(lengths[lengths > 0], minlength=W + 1)
    first = np.zeros(W + 1, np.int64)
    base = np.zeros(W + 1, np.int64)
    lim = np.zeros(W + 1, np.uint64)
    code, b = 0, 0
    for ln in range(1, W + 1):
        first[ln] = code
        base[ln] = b
        code += int(cnt[ln])
        b += int(cnt[ln])
        lim[ln] = np.uint64(code << (W - ln))
        code <<= 1
    return W, syms, first, base, lim


def _windows(stream_pad: np.ndarray, pos: np.ndarray, W: int) -> np.ndarray:
    """W bits starting at each bit position, as uint64 (MSB first)."""
    byte = pos >> 3
    v = np.zeros(len(pos), np.uint64)
    for k in range(8):
        v = (v << np.uint64(8)) | stream_pad[byte + k].astype(np.uint64)
    v = v << (pos & 7).astype(np.uint64)
    return v >> np.uint64(64 - W)


def decode(enc: Encoded) -> np.ndarray:
    """Decode every block in parallel from its index entry alone (random access). Without
    an index, decodes the whole stream as one block."""
    W, syms, first, base, lim = _decode_tables(enc.lengths)
    if enc.index is not None:
        starts = index_offsets(enc.index)
        block = enc.block
    else:
        starts = np.zeros(1, np.int64)
        block = enc.n
    nb = len(starts)
    stream_pad = np.concatenate(
        [enc.stream, np.zeros(block * W // 8 + 16, np.uint8)]
    )  # tail block reads past the end
    pos = starts.copy()
    out = np.empty((nb, block), np.int64)
    limv = lim[1:]
    for k in range(block):
        win = _windows(stream_pad, pos, W)
        ln = np.searchsorted(limv, win, side="right") + 1
        ln = np.minimum(ln, W)
        val = (win >> (W - ln).astype(np.uint64)).astype(np.int64)
        idx = base[ln] + val - first[ln]
        idx = np.clip(idx, 0, len(syms) - 1)
        out[:, k] = syms[idx]
        pos += ln
    return out.reshape(-1)[: enc.n] + enc.qmin


# ---------------------------------------------------------------- sparse positions


@dataclass
class EncodedPositions:
    n_pos: int
    buckets: (
        Encoded  # Huffman-coded bit length of (gap + 1), with a 256-symbol block index
    )
    raw: np.ndarray  # uint8, the bits of (gap + 1) below its leading 1, concatenated
    raw_bits: int

    def size_bits(self) -> int:
        """32 bits for the count, the bucket code (header, table, stream, index), the raw bits."""
        return 32 + self.buckets.size_bits()["total"] + 8 * len(self.raw)


def encode_positions(pos) -> EncodedPositions:
    """Sorted distinct non-negative positions -> gaps g (first position, then differences
    minus 1); each g + 1 = 1 b_{k-1} .. b_0 is stored as its bit length k (Huffman, one table)
    and its k - 1 low bits raw (an Elias-gamma code with a Huffman-coded length)."""
    pos = np.asarray(pos, dtype=np.int64)
    if len(pos) == 0:
        return EncodedPositions(
            0, encode(np.zeros(1, np.int64), block=None), np.zeros(0, np.uint8), 0
        )
    assert np.all(np.diff(pos) > 0) and pos[0] >= 0
    g = np.diff(pos, prepend=-1) - 1
    v = (g + 1).astype(np.uint64)
    k = np.floor(np.log2(v.astype(np.float64))).astype(np.int64) + 1
    k = np.where(
        (np.uint64(1) << (k - 1).astype(np.uint64)) > v, k - 1, k
    )  # guard float rounding
    k = np.where((np.uint64(1) << k.astype(np.uint64)) <= v, k + 1, k)
    nraw = k - 1
    total = int(nraw.sum())
    starts = np.concatenate([[0], np.cumsum(nraw)[:-1]])
    j = np.arange(total, dtype=np.int64) - np.repeat(starts, nraw)
    sh = (np.repeat(nraw, nraw) - 1 - j).astype(np.uint64)
    bits = ((np.repeat(v, nraw) >> sh) & np.uint64(1)).astype(np.uint8)
    return EncodedPositions(len(pos), encode(k, block=256), np.packbits(bits), total)


def decode_positions(e: EncodedPositions) -> np.ndarray:
    if e.n_pos == 0:
        return np.zeros(0, np.int64)
    k = decode(e.buckets)
    nraw = k - 1
    bits = np.unpackbits(e.raw)[: e.raw_bits].astype(np.uint64)
    starts = np.concatenate([[0], np.cumsum(nraw)[:-1]])
    v = np.uint64(1) << nraw.astype(np.uint64)
    # add the raw bits: bit j of a value sits at starts + j (MSB first)
    for j in range(int(nraw.max()) if len(nraw) else 0):
        sel = nraw > j
        b = bits[starts[sel] + j]
        v[sel] |= b << (nraw[sel] - 1 - j).astype(np.uint64)
    g = v.astype(np.int64) - 1
    return np.cumsum(g + 1) - 1


def log2_binomial(n: int, k: int) -> float:
    """log2 C(n, k): the bits needed for one k-subset of n positions with no structure."""
    return (
        math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    ) / math.log(2)
