"""Token-id evaluation and calibration sets (round-1 task T1).

Layout (docs/INTERFACES.md): ``data/<tokenizer-tag>/<set>.npy``, int32 ``[n_seq, 512]``, and
``data/<tokenizer-tag>/manifest.json`` with sources, revisions, offsets or article ranges, and the sha256 of every file.
The sets are built by ``scripts/make_data.py``; this module holds the shared constants, the loaders and the checks
(disjointness by 32-token window hashing, manifest sha256).
"""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data"

SEQ_LEN = 512
WINDOW = 32
SETS = ("C1", "C1p", "C2", "E1", "E2", "E3")
N_SEQ = {"C1": 128, "C1p": 128, "C2": 128, "E1": 128, "E2": 128, "E3": 64}
CALIB_SETS = ("C1", "C1p", "C2")
EVAL_SETS = ("E1", "E2", "E3")

# Tokenizers, pinned by commit hash of their Hugging Face repos (revision read 2026-10-19).
TOKENIZERS = {
    "qwen3-0.6b-base": (
        "Qwen/Qwen3-0.6B-Base",
        "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
    ),
    "smollm2-135m": (
        "HuggingFaceTB/SmolLM2-135M",
        "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    ),
}
WIKITEXT = {
    "repo": "Salesforce/wikitext",
    "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "config": "wikitext-2-raw-v1",
}
WIKIPEDIA = {
    "repo": "wikimedia/wikipedia",
    "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
    "config": "20231101.ca",
}


def set_dir(tag: str, root: Path | str | None = None) -> Path:
    return Path(root if root is not None else DATA_ROOT) / tag


def load_set(name: str, tag: str, root: Path | str | None = None) -> np.ndarray:
    """Load one token-id set as int32 ``[n_seq, SEQ_LEN]``."""
    return np.load(set_dir(tag, root) / f"{name}.npy")


def load_manifest(tag: str, root: Path | str | None = None) -> dict:
    return json.loads((set_dir(tag, root) / "manifest.json").read_text())


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_manifest(tag: str, root: Path | str | None = None) -> list[str]:
    """Return a list of problems (empty if every file listed in the manifest exists and matches its sha256)."""
    d = set_dir(tag, root)
    man = load_manifest(tag, root)
    problems = []
    for name in SETS:
        entry = man["sets"].get(name)
        if entry is None:
            problems.append(f"{name}: not in manifest")
            continue
        path = d / entry["file"]
        if not path.exists():
            problems.append(f"{name}: missing file {entry['file']}")
            continue
        got = sha256_file(path)
        if got != entry["sha256"]:
            problems.append(f"{name}: sha256 {got} != manifest {entry['sha256']}")
    return problems


def window_keys(arr: np.ndarray, w: int = WINDOW) -> set[bytes]:
    """Every length-``w`` token window inside each sequence (stride 1), as raw int32 bytes.

    Windows do not cross sequence boundaries: only tokens inside a sequence are ever scored or used for calibration.
    Keys are the exact bytes, so set intersection has no hash collisions.
    """
    a = np.ascontiguousarray(arr, dtype=np.int32)
    if a.ndim != 2 or a.shape[1] < w:
        raise ValueError(f"expected [n_seq, >= {w}] array, got {a.shape}")
    win = np.lib.stride_tricks.sliding_window_view(a, w, axis=1)  # [n, L-w+1, w]
    flat = np.ascontiguousarray(win).reshape(-1, w)
    rows = flat.view(np.dtype((np.void, 4 * w))).ravel()
    return {r.tobytes() for r in rows}


def shared_windows(a: np.ndarray, b: np.ndarray, w: int = WINDOW) -> int:
    """Number of distinct ``w``-token windows present in both ``a`` and ``b``."""
    return len(window_keys(a, w) & window_keys(b, w))


def overlap_report(sets: dict[str, np.ndarray], w: int = WINDOW) -> dict[str, int]:
    """Shared-window count for every pair of sets, keyed ``"A|B"``."""
    keys = {k: window_keys(v, w) for k, v in sets.items()}
    return {
        f"{a}|{b}": len(keys[a] & keys[b]) for a, b in combinations(sorted(keys), 2)
    }


def chunk(
    ids: np.ndarray | list[int], n_seq: int, offset: int = 0, seq_len: int = SEQ_LEN
) -> np.ndarray:
    """Cut ``n_seq`` consecutive, non-overlapping windows of ``seq_len`` tokens starting at token ``offset``."""
    ids = np.asarray(ids, dtype=np.int64)
    need = offset + n_seq * seq_len
    if len(ids) < need:
        raise ValueError(f"need {need} tokens, have {len(ids)}")
    out = ids[offset:need].reshape(n_seq, seq_len)
    if out.max() > np.iinfo(np.int32).max or out.min() < 0:
        raise ValueError("token id out of int32 range")
    return out.astype(np.int32)
