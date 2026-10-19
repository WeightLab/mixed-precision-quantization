"""Tests of the token-id sets (task T1) and of the checks in mpq/data.py.

The data directory is ``data/`` unless ``MPQ_DATA_DIR`` points elsewhere (used to run the data mutants on a copy).

Mutants that make these tests fail (recorded in tests/MUTANTS.md):
- D1 leak: copy one E1 sequence into C1 (on a copy of the data) -> test_sets_disjoint fails.
- D2 flip: change one token of C1.npy (on a copy) -> test_manifest_sha256 fails.
- D3 window_keys keeps only the first window of each sequence -> test_window_keys_detects_planted_leak fails.
- D4 verify_manifest never compares the hash (returns [] unconditionally) -> test_verify_manifest_detects_flip fails.
- D5 wrong tokenizer: decode the smollm2 sets with the Qwen tokenizer -> test_round_trip fails.
- D6 int64 / wrong shape: save C1 as int64 (on a copy) -> test_shapes_dtype fails.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from mpq import data as D

ROOT = Path(os.environ.get("MPQ_DATA_DIR", D.DATA_ROOT))
TAGS = sorted(D.TOKENIZERS)
# Decode-encode is exact except at the window's right edge, where a byte-level BPE pre-tokenizer splits trailing
# whitespace ("\n\n") differently once the following text is cut off (measured 2026-10-19: 7 of 1408 smollm2
# sequences differ, all within the last 3 tokens; 0 for qwen3). The test requires exact prefixes up to EDGE tokens
# from the end, and exact full round trips for at least 97% of the sequences of each set.
EDGE = 4
MIN_EXACT = 0.97


def _tag_dirs():
    missing = [t for t in TAGS if not (ROOT / t / "manifest.json").exists()]
    if missing:
        pytest.fail(
            f"data missing for {missing} under {ROOT} (run scripts/make_data.py)"
        )


@pytest.mark.parametrize("tag", TAGS)
def test_shapes_dtype(tag):
    _tag_dirs()
    man = D.load_manifest(tag, ROOT)
    for name in D.SETS:
        a = np.load(ROOT / tag / f"{name}.npy")
        assert a.dtype == np.int32, (name, a.dtype)
        assert a.shape == (D.N_SEQ[name], D.SEQ_LEN), (name, a.shape)
        assert man["sets"][name]["shape"] == list(a.shape)
        assert a.min() >= 0 and a.max() < man["tokenizer"]["vocab_size"], name


@pytest.mark.parametrize("tag", TAGS)
def test_manifest_sha256(tag):
    _tag_dirs()
    assert D.verify_manifest(tag, ROOT) == []


@pytest.mark.parametrize("tag", TAGS)
def test_sets_disjoint(tag):
    """No 32-token window is shared between any two sets (C vs E is the requirement; all pairs are checked)."""
    _tag_dirs()
    sets = {n: D.load_set(n, tag, ROOT) for n in D.SETS}
    rep = D.overlap_report(sets)
    assert len(rep) == 15
    bad = {k: v for k, v in rep.items() if v}
    assert not bad, bad


def test_window_keys_detects_planted_leak():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 50000, (4, 512), dtype=np.int32)
    b = rng.integers(0, 50000, (4, 512), dtype=np.int32)
    assert D.shared_windows(a, b) == 0
    b2 = b.copy()
    b2[2, 300:332] = a[
        1, 100:132
    ]  # one 32-token window copied into the middle of a sequence
    assert D.shared_windows(a, b2) == 1
    b3 = b.copy()
    b3[2, 300:331] = a[
        1, 100:131
    ]  # 31 tokens: below the window, not a leak by definition
    assert D.shared_windows(a, b3) == 0


def test_verify_manifest_detects_flip(tmp_path):
    _tag_dirs()
    tag = TAGS[0]
    shutil.copytree(ROOT / tag, tmp_path / tag)
    assert D.verify_manifest(tag, tmp_path) == []
    a = np.load(tmp_path / tag / "C1.npy")
    a[5, 7] ^= 1
    np.save(tmp_path / tag / "C1.npy", a)
    probs = D.verify_manifest(tag, tmp_path)
    assert len(probs) == 1 and probs[0].startswith("C1:"), probs


def _tokenizer(tag):
    from transformers import AutoTokenizer

    repo, rev = D.TOKENIZERS[tag]
    try:
        return AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True)
    except OSError:
        try:
            return AutoTokenizer.from_pretrained(repo, revision=rev)
        except OSError as e:  # no network and no cache
            pytest.skip(f"SKIP: tokenizer {repo}@{rev} not available: {e}")


def _round_trip_stats(tok, arr):
    exact, prefix_bad = 0, []
    for i, row in enumerate(arr):
        ids = row.tolist()
        back = tok(tok.decode(ids), add_special_tokens=False)["input_ids"]
        if back == ids:
            exact += 1
        if back[: len(ids) - EDGE] != ids[: len(ids) - EDGE]:
            prefix_bad.append(i)
    return exact / len(arr), prefix_bad


@pytest.mark.parametrize("tag", TAGS)
def test_round_trip(tag):
    _tag_dirs()
    tok = _tokenizer(tag)
    man = D.load_manifest(tag, ROOT)
    assert man["tokenizer"]["revision"] == D.TOKENIZERS[tag][1]
    for name in D.SETS:
        frac, prefix_bad = _round_trip_stats(tok, D.load_set(name, tag, ROOT))
        assert not prefix_bad, (name, prefix_bad[:5])
        assert frac >= MIN_EXACT, (name, frac)


def test_round_trip_detects_shifted_ids():
    """Negative control: ids shifted by one are not a tokenization of any text, the check must reject them."""
    _tag_dirs()
    tag = "smollm2-135m"
    tok = _tokenizer(tag)
    a = D.load_set("E1", tag, ROOT)[:8]
    frac, prefix_bad = _round_trip_stats(tok, (a + 1) % len(tok))
    assert prefix_bad and frac < MIN_EXACT
