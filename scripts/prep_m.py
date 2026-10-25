"""Session M prep (research/SESSION_M_PLAN.md): llama.cpp's files with an imatrix on the mixed calibration set C3
(English, Catalan, code; scripts/make_data_m.py), in ``<out>`` with the directory names session G's tiers use, so the
session K/L/QAT scripts run on them with ``--arms-dir <out>``:

- ``imatrix-C3.gguf``: ``llama-imatrix`` on the HF decoding of C3 (128 x 512, ``-c 512``), as session F made C1's;
- tier files with the C3 imatrix, every linear one type, embedding q8_0 as session G's: ``Q6_K-imat-pure``,
  ``Q5_K_S-imat-pure``, ``Q4_K_S-imat-pure``; ``Q8_0`` and ``model-bf16.gguf`` are links to ``--src`` (Q8_0 takes
  no imatrix);
- llama.cpp's own mixtures with the C3 imatrix and llama.cpp's default tied-embedding type: ``Q6_K-imat-defemb``,
  ``Q5_K_M-imat-defemb``, ``Q4_K_M-imat-defemb``;
each dequantized (gguf-py) into ``<out>/<name>/`` (linears and embedding); ``prep_m.json`` records sizes and types.

    python scripts/prep_m.py --src work/llamacpp_f --out work/llamacpp_m3 --manifest results/desktop/session_m/prep_m.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prep_baselines import EMB, _count_types, linear_names, model_dir, save_arm

from mpq import data

PURE = {"Q6_K-imat-pure": "Q6_K", "Q5_K_S-imat-pure": "Q5_K_S", "Q4_K_S-imat-pure": "Q4_K_S"}
DEFEMB = {"Q6_K-imat-defemb": "Q6_K", "Q5_K_M-imat-defemb": "Q5_K_M", "Q4_K_M-imat-defemb": "Q4_K_M"}


def jobs() -> list[tuple[str, str, bool, bool]]:
    """(name, llama-quantize type, --pure, q8_0 embedding) for every file to build."""
    return [(n, t, True, True) for n, t in PURE.items()] + [(n, t, False, False) for n, t in DEFEMB.items()]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--calib", default="C3")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--data-tag", default="qwen3-0.6b-base")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    from mpq.baselines import llamacpp as lc

    src, out = Path(a.src).resolve(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = str(out / "llamacpp_commands.log")
    for name in ("model-bf16.gguf", "Q8_0.gguf", "Q8_0"):
        if not (out / name).exists():
            os.symlink(src / name, out / name)
    bf16 = str(out / "model-bf16.gguf")
    md = model_dir(a.model, None)
    keys = lc.hf_keys_from_dir(md)
    lin = linear_names(keys)
    tok = AutoTokenizer.from_pretrained(md)
    ids = data.load_set(a.calib, a.data_tag)
    txt = str(out / f"{a.calib}.txt")
    man = {"calib": a.calib, "versions": lc.versions(), "files": {}}
    man["imatrix_text_tokens"] = lc.write_imatrix_text(ids, tok, txt)
    man["retokenize"] = lc.retokenize_check(bf16, txt, ids, log=logf)
    imat = str(out / f"imatrix-{a.calib}.gguf")
    if not Path(imat).exists():
        lc.imatrix(bf16, txt, imat, ctx=ids.shape[1], threads=a.threads, log=logf)
    for name, qt, pure, q8emb in jobs():
        path = out / f"{name}.gguf"
        if not path.exists():
            emb = "q8_0" if q8emb else None
            lc.quantize(
                bf16,
                str(path),
                qt,
                imatrix_path=imat,
                pure=pure,
                embedding_type=emb,
                output_type=emb,
                threads=a.threads,
                log=logf,
            )
        types = lc.tensor_types(str(path))
        if not (out / name / f"{EMB}.npy").exists():
            sd = lc.load_state_dict(str(path), keys)
            save_arm(out / name, sd, [*lin, EMB])
            del sd
        man["files"][name] = {
            "qtype": qt,
            "pure": pure,
            "bytes": path.stat().st_size,
            "embedding_type": types["token_embd.weight"]["type"],
            "tensor_type_counts": _count_types(types),
        }
        print(name, man["files"][name]["bytes"], man["files"][name]["embedding_type"], flush=True)
    Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(a.manifest).write_text(json.dumps(man, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
