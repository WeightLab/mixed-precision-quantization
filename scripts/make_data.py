"""Build the round-1 token-id sets (task T1) for one or more tokenizers.

    flock /tmp/mpq_heavy.lock .venv/bin/python scripts/make_data.py --tag smollm2-135m --tag qwen3-0.6b-base

Writes data/<tag>/{C1,C1p,C2,E1,E2,E3}.npy (int32 [n_seq, 512]) and data/<tag>/manifest.json. Raw source texts are
cached under data/raw/ (ignored by git). Procedure, per source (recorded in the manifest):
- WikiText-2 raw (train, test): rows of the parquet joined with "\\n\\n" (the Hugging Face perplexity-guide convention),
  tokenized once as one string; C1 = train tokens [0, 65536), C1p = train tokens [2^20, 2^20 + 65536), E1 = test tokens
  [4096, 4096 + 65536).
- Catalan Wikipedia 20231101.ca: articles read in file order from shard train-00000-of-00004; the "text" field of a
  contiguous article index range joined with "\\n\\n" and tokenized once; C2 uses articles from index 0, E2 from index
  20000, each the smallest range that gives 128 x 512 tokens. Any 512-token E2 candidate sharing a 32-token window with
  a C set is dropped and the next one taken (the count is recorded).
- Code: the top-level Lib/*.py files of the running interpreter's standard library, sorted by name, joined with
  "\\n\\n"; E3 = tokens [0, 32768). File names and per-file sha256 are recorded (distribution builds may patch files).
Tokenization: add_special_tokens=False (no BOS/EOS inserted).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import platform
import sys
import sysconfig
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mpq.data import (
    CALIB_SETS,
    DATA_ROOT,
    N_SEQ,
    SEQ_LEN,
    TOKENIZERS,
    WIKIPEDIA,
    WIKITEXT,
    WINDOW,
    chunk,
    overlap_report,
    sha256_file,
    window_keys,
)

RAW = DATA_ROOT / "raw"
C1P_OFFSET = 1 << 20
E1_OFFSET = 4096
C2_START = 0
E2_START = 20000
WIKI_SHARD = "train-00000-of-00004.parquet"


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def wikitext_text(split: str) -> str:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(
        WIKITEXT["repo"],
        f"{WIKITEXT['config']}/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=WIKITEXT["revision"],
    )
    rows = pq.read_table(p).column("text").to_pylist()
    return "\n\n".join(rows)


def catalan_articles(start: int, count: int) -> list[dict]:
    """Articles [start, start + count) of the shard, in file order; cached in data/raw/."""
    cache = RAW / f"cawiki_{start}_{count}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    path = f"datasets/{WIKIPEDIA['repo']}@{WIKIPEDIA['revision']}/{WIKIPEDIA['config']}/{WIKI_SHARD}"
    out, idx = [], 0
    with fs.open(path, "rb") as f:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            n = pf.metadata.row_group(rg).num_rows
            if idx + n <= start:
                idx += n
                continue
            t = pf.read_row_group(rg, columns=["id", "title", "text"]).to_pylist()
            for r in t:
                if start <= idx < start + count:
                    out.append(
                        {
                            "index": idx,
                            "id": r["id"],
                            "title": r["title"],
                            "text": r["text"],
                        }
                    )
                idx += 1
            if idx >= start + count:
                break
    if len(out) != count:
        raise RuntimeError(f"got {len(out)} articles, wanted {count}")
    RAW.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, ensure_ascii=False))
    return out


def stdlib_code() -> tuple[str, list[dict]]:
    lib = Path(sysconfig.get_paths()["stdlib"])
    files = sorted(lib.glob("*.py"))
    texts, info = [], []
    for p in files:
        b = p.read_bytes()
        texts.append(b.decode("utf-8"))
        info.append(
            {
                "file": f"Lib/{p.name}",
                "sha256": hashlib.sha256(b).hexdigest(),
                "bytes": len(b),
            }
        )
    return texts, info


def encode(tok, text: str) -> np.ndarray:
    return np.asarray(tok(text, add_special_tokens=False)["input_ids"], dtype=np.int64)


def catalan_set(
    tok, start: int, n_seq: int, forbidden: set[bytes] | None, batch: int = 200
):
    """Smallest article range from ``start`` giving ``n_seq`` clean sequences; returns (array, info)."""
    count = batch
    while True:
        arts = catalan_articles(start, count)
        text = "\n\n".join(a["text"] for a in arts)
        ids = encode(tok, text)
        n_avail = len(ids) // SEQ_LEN
        cands = ids[: n_avail * SEQ_LEN].reshape(n_avail, SEQ_LEN).astype(np.int32)
        keep, dropped = [], []
        for i, s in enumerate(cands):
            if forbidden is not None and window_keys(s[None]) & forbidden:
                dropped.append(i)
                continue
            keep.append(i)
            if len(keep) == n_seq:
                break
        if len(keep) == n_seq:
            used_tokens = (keep[-1] + 1) * SEQ_LEN
            # last article needed: first article whose cumulative char end covers the used tokens
            end_char = len(tok.decode(ids[:used_tokens].tolist()))
            pos, last = 0, start
            for a in arts:
                last = a["index"]
                pos += len(a["text"]) + 2
                if pos >= end_char:
                    break
            info = {
                "article_index_range": [start, last + 1],
                "article_ids_first_last": [
                    arts[0]["id"],
                    next(a["id"] for a in arts if a["index"] == last),
                ],
                "text_sha256_of_fetched_range": sha256_text(text),
                "fetched_article_index_range": [start, start + count],
                "sequence_slots_used": [int(k) for k in keep],
                "dropped_for_window_overlap_with_C": [int(k) for k in dropped],
                "note": "candidates = consecutive 512-token windows of the tokenized joined text of the fetched range, "
                "from token 0; kept slots listed; the article range is the articles the kept tokens span "
                "(estimated from decoded character length)",
            }
            return cands[keep], info
        count *= 2


def build(tag: str, out_root: Path) -> dict:
    import transformers
    from transformers import AutoTokenizer

    repo, rev = TOKENIZERS[tag]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    sets, info = {}, {}

    train = wikitext_text("train")
    test = wikitext_text("test")
    ids_train = encode(tok, train)
    ids_test = encode(tok, test)
    wt_src = {
        "source": f"{WIKITEXT['repo']} {WIKITEXT['config']}",
        "revision": WIKITEXT["revision"],
        "join": "\\n\\n between parquet rows",
        "licence": "CC BY-SA (see dataset card)",
    }
    sets["C1"] = chunk(ids_train, N_SEQ["C1"], 0)
    info["C1"] = {
        **wt_src,
        "split": "train",
        "text_sha256": sha256_text(train),
        "split_tokens": len(ids_train),
        "token_offset": 0,
    }
    sets["C1p"] = chunk(ids_train, N_SEQ["C1p"], C1P_OFFSET)
    info["C1p"] = {
        **wt_src,
        "split": "train",
        "text_sha256": sha256_text(train),
        "split_tokens": len(ids_train),
        "token_offset": C1P_OFFSET,
    }
    sets["E1"] = chunk(ids_test, N_SEQ["E1"], E1_OFFSET)
    info["E1"] = {
        **wt_src,
        "split": "test",
        "text_sha256": sha256_text(test),
        "split_tokens": len(ids_test),
        "token_offset": E1_OFFSET,
    }

    ca_src = {
        "source": f"{WIKIPEDIA['repo']} {WIKIPEDIA['config']}",
        "revision": WIKIPEDIA["revision"],
        "shard": WIKI_SHARD,
        "field": "text",
        "join": "\\n\\n between articles",
        "licence": "CC BY-SA / GFDL (see dataset card)",
    }
    sets["C2"], i2 = catalan_set(tok, C2_START, N_SEQ["C2"], None)
    info["C2"] = {**ca_src, **i2}
    forbidden = set()
    for k in CALIB_SETS:
        forbidden |= window_keys(sets[k])
    sets["E2"], i2 = catalan_set(tok, E2_START, N_SEQ["E2"], forbidden)
    info["E2"] = {**ca_src, **i2}

    texts, files = stdlib_code()
    code_ids = []
    used = []
    for t, f in zip(texts, files):
        used.append(f)
        code_ids = encode(tok, "\n\n".join(texts[: len(used)]))
        if len(code_ids) >= N_SEQ["E3"] * SEQ_LEN:
            break
    sets["E3"] = chunk(code_ids, N_SEQ["E3"], 0)
    info["E3"] = {
        "source": f"CPython {platform.python_version()} standard library, top-level Lib/*.py sorted by name "
        f"(interpreter build: {platform.python_implementation()} {platform.python_build()[0]}, "
        f"{sys.platform})",
        "files": used,
        "join": "\\n\\n between files",
        "token_offset": 0,
        "licence": "PSF License",
    }

    d = out_root / tag
    d.mkdir(parents=True, exist_ok=True)
    man_sets = {}
    for name in ("C1", "C1p", "C2", "E1", "E2", "E3"):
        a = sets[name]
        assert a.dtype == np.int32 and a.shape == (N_SEQ[name], SEQ_LEN), (
            name,
            a.shape,
        )
        p = d / f"{name}.npy"
        np.save(p, a)
        man_sets[name] = {
            "file": p.name,
            "shape": list(a.shape),
            "dtype": "int32",
            "sha256": sha256_file(p),
            "role": "calibration" if name in CALIB_SETS else "evaluation",
            **info[name],
        }
    overlaps = overlap_report(sets)
    import datasets
    import huggingface_hub
    import tokenizers

    man = {
        "created": datetime.date.today().isoformat(),
        "command": " ".join(
            [Path(sys.argv[0]).as_posix().split("mixed-precision-quantization/")[-1]]
            + sys.argv[1:]
        ),
        "tokenizer": {
            "tag": tag,
            "repo": repo,
            "revision": rev,
            "class": type(tok).__name__,
            "vocab_size": len(tok),
            "add_special_tokens": False,
        },
        "seq_len": SEQ_LEN,
        "window_for_disjointness": WINDOW,
        "shared_window_counts": overlaps,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "datasets": datasets.__version__,
            "huggingface_hub": huggingface_hub.__version__,
        },
        "sets": man_sets,
    }
    (d / "manifest.json").write_text(
        json.dumps(man, indent=1, ensure_ascii=False) + "\n"
    )
    return man


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", action="append", choices=sorted(TOKENIZERS), required=True)
    ap.add_argument("--out", default=str(DATA_ROOT))
    a = ap.parse_args()
    for tag in a.tag:
        man = build(tag, Path(a.out))
        print(tag, json.dumps(man["shared_window_counts"]))
        for k, v in man["sets"].items():
            print(f"  {k}: {v['shape']} sha256={v['sha256'][:16]}")


if __name__ == "__main__":
    main()
