"""Long-context check (research/SESSION_M_PLAN.md, step 2): llama.cpp KLD of GGUF files against the BF16 GGUF on
the long sets L1 (English), L2 (Catalan), L3 (code) of scripts/make_data_m.py (16 x 2048 tokens each), at
``llama-perplexity -c 2048`` (scored on positions 1024-2047 of each chunk) and at ``-c 512`` on the same text
(positions 256-511 of each 512-token chunk), so each file's ratio to a reference can be compared between the two
context lengths on the same tokens. Files are given as ``key=path``; results in ``<out>/long_ctx.json``, one
llama-perplexity log per run in ``<out>/logs/``.

    python scripts/long_ctx.py --out results/desktop/long_ctx --work work/long_ctx \
        --bf16 work/llamacpp_f/model-bf16.gguf --files llama/Q8_0=work/llamacpp_f/Q8_0.gguf ...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prep_baselines import model_dir
from session_h import _perplexity, parse_kld

from mpq import data

TEXTS = ("L1", "L2", "L3")
CTXS = (2048, 512)


def parse_files(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items:
        key, sep, path = it.partition("=")
        if not sep or not key or not path or key in out:
            raise ValueError(f"bad or repeated --files item {it!r}")
        out[key] = path
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--data-tag", default="qwen3-0.6b-base")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    from mpq.baselines import llamacpp as lc

    out, work = Path(a.out), Path(a.work)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    files = parse_files(a.files)
    tok = AutoTokenizer.from_pretrained(model_dir(a.model, None))
    resf = out / "long_ctx.json"
    res = json.loads(resf.read_text()) if resf.exists() else {"texts": {}, "runs": {}}
    for d in TEXTS:
        ids = data.load_set(d, a.data_tag)
        txt = work / f"{d}.txt"
        n = lc.write_imatrix_text(ids, tok, str(txt))
        res["texts"][d] = {"tokens": n, **lc.retokenize_check(a.bf16, str(txt), ids)}
        for c in CTXS:
            common = ["-c", str(c), "-t", str(a.threads), "-b", str(c)]
            base = work / f"base_{d}_c{c}.kld"
            if not base.exists():
                _perplexity(
                    ["-m", a.bf16, "-f", str(txt), "--kl-divergence-base", str(base), *common],
                    out / "logs" / f"bf16_{d}_c{c}.log",
                )
            for key, path in files.items():
                tag = f"{d}/c{c}"
                if tag in res["runs"].get(key, {}):
                    continue
                t = time.time()
                s = _perplexity(
                    ["-m", path, "--kl-divergence-base", str(base), "--kl-divergence", *common],
                    out / "logs" / f"{key.replace('/', '_')}_{d}_c{c}.log",
                )
                res["runs"].setdefault(key, {})[tag] = parse_kld(s) | {
                    "seconds": time.time() - t,
                    "file": Path(path).name,
                }
                resf.write_text(json.dumps(res, indent=1) + "\n")
                print(key, tag, res["runs"][key][tag]["mean_kld"], flush=True)
    print("LONG CTX DONE", flush=True)


if __name__ == "__main__":
    main()
