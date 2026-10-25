"""Session M token-id sets (research/SESSION_M_PLAN.md), next to the round-1 sets of scripts/make_data.py, which are
left unchanged. Writes data/<tag>/{C3,L1,L2,L3}.npy and data/<tag>/manifest_m.json.

- C3, mixed calibration (128 x 512, as C1): sequence i is English if i % 3 == 0, Catalan if 1, code if 2, so the
  training (0-111) and held-out (112-127) slices of scripts/qat_blockwise.py both hold the three domains.
  Windows are spread out (a stride of several windows) so each domain spans many documents (the review of
  2026-10-24 found the probe sets drawn from very few). English: WikiText-2 train, one window every EN_STRIDE from
  token 65536 (C1 ends there; C1p starts at 2^20). Catalan: Wikipedia 20231101.ca articles 10000-10399 (C2 uses 0-15,
  E2 20000-20038), windows evenly spaced over their joined text. Code: the .py files of the standard library's
  subpackages (Lib/<package>/**/*.py, sorted by path; E3 uses the top-level Lib/*.py files), joined with "\\n\\n",
  windows evenly spaced over the first half of the text.
- L1, L2, L3, long-context evaluation (16 x 2048 each, consecutive windows): English from WikiText-2 test token 69632
  (E1 ends there), Catalan from article index 30000, code from the second half of the subpackage text.
Every candidate window sharing a 32-token window with any earlier set (round 1 or this script's) is dropped and the
next one taken; the drops are recorded.

    .venv/bin/python scripts/make_data_m.py --tag qwen3-0.6b-base
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import sysconfig
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_data as md

from mpq.data import DATA_ROOT, SETS, TOKENIZERS, WINDOW, load_set, window_keys

C3_EN_OFFSET = 65536
L1_OFFSET = 69632
CA_C3_START = 10000
CA_L2_START = 30000
CA_ARTICLES = 400
EN_STRIDE = 40  # one 512-token window every 40: 43 windows within 880,640 tokens, before C1p (2^20)
N_C3 = 128
N_L = 16
L_LEN = 2048


def interleave(en: np.ndarray, ca: np.ndarray, code: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Sequence i from en if i % 3 == 0, ca if 1, code if 2, each in its own order."""
    n = len(en) + len(ca) + len(code)
    src = {0: list(en), 1: list(ca), 2: list(code)}
    names = {0: "en", 1: "ca", 2: "code"}
    out, order = [], []
    for i in range(n):
        out.append(src[i % 3].pop(0))
        order.append(names[i % 3])
    if any(src.values()):
        raise ValueError("domain counts do not match the interleave")
    return np.stack(out).astype(np.int32), order


def clean_windows(ids: np.ndarray, n: int, seq_len: int, forbidden: set[bytes], start: int = 0, stride: int = 1):
    """The first n seq_len windows of ids at tokens start + k * stride * seq_len (k = 0, 1, ...; stride 1:
    consecutive) sharing no WINDOW-token window with ``forbidden``; returns (array, kept k, dropped k, the token
    after the last window tried)."""
    keep, drop, out = [], [], []
    k = 0
    while len(out) < n:
        a = start + k * stride * seq_len
        if a + seq_len > len(ids):
            raise ValueError(f"ran out of tokens after {len(out)} of {n} windows")
        w = ids[a : a + seq_len].astype(np.int32)
        if window_keys(w[None]) & forbidden:
            drop.append(k)
        else:
            out.append(w)
            keep.append(k)
        k += 1
    return np.stack(out), keep, drop, start + (k - 1) * stride * seq_len + seq_len


def subpackage_code(max_chars: int = 1_500_000) -> tuple[str, list[dict]]:
    """The subpackage files in path order until ``max_chars`` characters (enough for C3 and L3 with margin)."""
    lib = Path(sysconfig.get_paths()["stdlib"])
    files = sorted(p for p in lib.glob("*/**/*.py") if p.parent != lib and "site-packages" not in p.parts)
    texts, info = [], []
    for p in files:
        if sum(len(t) for t in texts) >= max_chars:
            break
        b = p.read_bytes()
        try:
            texts.append(b.decode("utf-8"))
        except UnicodeDecodeError:
            continue
        info.append({"file": str(p.relative_to(lib.parent)), "sha256": hashlib.sha256(b).hexdigest()})
    return "\n\n".join(texts), info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", default="qwen3-0.6b-base")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    repo, rev = TOKENIZERS[a.tag]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    out = DATA_ROOT / a.tag
    forbidden: set[bytes] = set()
    for s in SETS:
        forbidden |= window_keys(load_set(s, a.tag))
    man = {"created": datetime.date.today().isoformat(), "command": " ".join(sys.argv), "window": WINDOW, "sets": {}}

    n_en, n_ca, n_code = 43, 43, 42
    en_ids = md.encode(tok, md.wikitext_text("train"))
    en, en_keep, en_drop, en_end = clean_windows(en_ids, n_en, md.SEQ_LEN, forbidden, C3_EN_OFFSET, EN_STRIDE)
    if en_end > 1 << 20:
        raise SystemExit("C3's English reaches C1p")
    c3_arts = md.catalan_articles(CA_C3_START, CA_ARTICLES)
    ca_ids = md.encode(tok, "\n\n".join(x["text"] for x in c3_arts))
    ca_stride = max(1, len(ca_ids) // md.SEQ_LEN // (n_ca + 2))
    ca, ca_keep, ca_drop, _ = clean_windows(ca_ids, n_ca, md.SEQ_LEN, forbidden, 0, ca_stride)
    code_text, code_files = subpackage_code()
    code_ids = md.encode(tok, code_text)
    code_end = len(code_ids) // 2  # C3 from the first half, L3 from the second
    code_stride = max(1, code_end // md.SEQ_LEN // (n_code + 2))
    code, code_keep, code_drop, _ = clean_windows(code_ids, n_code, md.SEQ_LEN, forbidden, 0, code_stride)
    c3, order = interleave(en, ca, code)
    np.save(out / "C3.npy", c3)
    forbidden |= window_keys(c3)
    man["sets"]["C3"] = {
        "shape": list(c3.shape),
        "role": "calibration (mixed)",
        "order": "sequence i: en if i % 3 == 0, ca if 1, code if 2",
        "domains": {"en": order.count("en"), "ca": order.count("ca"), "code": order.count("code")},
        "en": {
            "source": "wikitext-2-raw-v1 train",
            "token_offset": C3_EN_OFFSET,
            "stride_windows": EN_STRIDE,
            "kept": en_keep,
            "dropped": en_drop,
        },
        "ca": {
            "source": "wikipedia 20231101.ca",
            "article_index_range_fetched": [CA_C3_START, CA_C3_START + CA_ARTICLES],
            "stride_windows": ca_stride,
            "kept": ca_keep,
            "dropped": ca_drop,
        },
        "code": {
            "source": "CPython stdlib subpackages, first half of the joined text",
            "files": len(code_files),
            "stride_windows": code_stride,
            "kept": code_keep,
            "dropped": code_drop,
        },
    }

    test_ids = md.encode(tok, md.wikitext_text("test"))
    l1, k1, d1, _ = clean_windows(test_ids, N_L, L_LEN, forbidden, L1_OFFSET)
    l2_arts = md.catalan_articles(CA_L2_START, CA_ARTICLES)
    l2_ids = md.encode(tok, "\n\n".join(x["text"] for x in l2_arts))
    l2, k2, d2, _ = clean_windows(l2_ids, N_L, L_LEN, forbidden, 0)
    l3, k3, d3, _ = clean_windows(code_ids, N_L, L_LEN, forbidden, code_end)
    for name, arr, keep, drop, src in (
        ("L1", l1, k1, d1, {"source": "wikitext-2-raw-v1 test", "token_offset": L1_OFFSET}),
        (
            "L2",
            l2,
            k2,
            d2,
            {
                "source": "wikipedia 20231101.ca",
                "article_index_range_fetched": [CA_L2_START, CA_L2_START + CA_ARTICLES],
            },
        ),
        ("L3", l3, k3, d3, {"source": "CPython stdlib subpackages", "token_offset": code_end}),
    ):
        np.save(out / f"{name}.npy", arr)
        man["sets"][name] = {
            "shape": list(arr.shape),
            "role": "evaluation (long context)",
            "kept": keep,
            "dropped": drop,
        } | src
        forbidden |= window_keys(arr)
    for name in man["sets"]:
        man["sets"][name]["sha256"] = md.sha256_file(out / f"{name}.npy")
    man["code_files_sha256"] = code_files
    (out / "manifest_m.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("shape", "role", "sha256")} for k, v in man["sets"].items()}, indent=1))


if __name__ == "__main__":
    main()
