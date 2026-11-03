"""Tests of scripts/idx8_gguf.py (no model, no df11pack): the blob layout and the one-tensor unit pattern.

Mutants (tests/MUTANTS.md, M-X1..M-X3):
- M-X1: ``blob`` does not pad the fields to multiples of 8; test_blob_layout fails.
- M-X2: ``blob`` writes ne in numpy order (reversed); test_blob_layout fails.
- M-X3: ``arch_toml`` does not escape the names' dots; test_arch_pattern fails.
"""

from __future__ import annotations

import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import idx8_gguf as ig


def fields(rng) -> dict[str, np.ndarray]:
    f = {
        k: rng.integers(0, 256, n, dtype=np.uint8) for k, n in zip(ig.FIELDS, (1280, 37, 640, 10, 4, 8, 8), strict=True)
    }
    f["idx8_meta"] = np.array([64, 134, 290], "<i8").view(np.uint8)
    return f


def test_blob_layout():
    f = fields(np.random.default_rng(0))
    b = ig.blob([64, 10], f)
    raw = b.view(np.uint8)
    assert bytes(raw[:4]) == b"IDX8" and b.dtype == np.int8
    assert struct.unpack("<4Q", bytes(raw[8:40])) == (64, 10, 1, 1)  # GGUF order, ne[0] fastest
    assert struct.unpack("<IIQI", bytes(raw[40:60])) == (64, 134, 290, 5)
    # the C++ reader takes every field at a multiple of 8 bytes from the blob start
    p = ig.HEADER
    for k in ig.FIELDS:
        assert p % 8 == 0
        assert bytes(raw[p : p + f[k].size]) == f[k].tobytes()
        p = ig.pad8(p + f[k].size)
    assert p == raw.size
    h, g = ig.parse(b)
    assert h["ne"] == [64, 10, 1, 1] and h["block"] == 64 and h["luts_rows"] == 5
    assert all(np.array_equal(g[k], f[k]) for k in ig.FIELDS)


def test_arch_pattern():
    toml = ig.arch_toml(["blk.0.attn_q.weight", "blk.10.ffn_up.weight", "token_embd.weight"])
    pat = re.search(r"pattern = '(.*)'", toml).group(1)
    assert re.fullmatch(pat, "blk.0.attn_q") and re.fullmatch(pat, "token_embd")
    assert not re.fullmatch(pat, "blkX0Xattn_q")
    assert "attrs = []" in toml
