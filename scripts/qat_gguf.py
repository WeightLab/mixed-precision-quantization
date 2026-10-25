"""QAT plan step 2 (research/QAT_PLAN.md): the tuned Q4_K tensors as a GGUF file llama.cpp runs. Copies llama.cpp's
Q4_K file (``--gguf``), overwrites each linear's blocks in place with the tuned ones (``<qat-dir>/<name>.q4k.npy``,
packed by scripts/qat_blockwise.py), then checks the result: same size and tensor layout as the source, and every
linear dequantized by gguf-py equal bit for bit to the tuned tensor the harness evaluated (``<name>.npy``). Writes
``<out>/qat_gguf.json`` and a session_h plan (``qat_gguf_plan.json``) to score the file with
``scripts/session_h.py --stages h2``.

    python scripts/qat_gguf.py --gguf work/llamacpp_f/Q4_K_S-imat-pure.gguf --qat-dir work/qat/q4k_v2 \
        --file work/qat_gguf/q_pure_40-qat.gguf --out results/desktop/qat/run2_gguf
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mpq import kquant as kq

KEY = "q/pure/40-qat"


def replace_blocks(path: Path, blocks: dict[str, np.ndarray]) -> int:
    """Overwrite, in place, the data of the GGUF tensors named in ``blocks`` (GGUF name -> [nb, 144] uint8). Each
    tensor must be Q4_K with the same byte count. Returns the number of tensors written."""
    import gguf

    r = gguf.GGUFReader(str(path), "r+")
    n = 0
    for t in r.tensors:
        if t.name not in blocks:
            continue
        if t.tensor_type != gguf.GGMLQuantizationType.Q4_K:
            raise ValueError(f"{t.name}: {t.tensor_type.name}, not Q4_K")
        b = np.ascontiguousarray(blocks[t.name], np.uint8)
        if b.size != t.data.size:
            raise ValueError(f"{t.name}: {b.size} bytes, tensor has {t.data.size}")
        t.data[...] = b.reshape(t.data.shape)
        n += 1
    r.data.flush()
    if n != len(blocks):
        raise ValueError(f"{len(blocks) - n} tensors not found in {path}")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--qat-dir", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    a = ap.parse_args()
    import gguf
    import torch
    from prep_baselines import model_dir
    from session_h import model_order

    from mpq.baselines import llamacpp as lc

    out, qd, f = Path(a.out), Path(a.qat_dir), Path(a.file)
    out.mkdir(parents=True, exist_ok=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    md = model_dir(a.model, None)
    lin = model_order(md)
    tmap = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, 1 + max(int(m.split(".")[2]) for m in lin))
    gguf_of = {m: tmap.get_name(m + ".weight", try_suffixes=(".weight",)) for m in lin}
    shutil.copyfile(a.gguf, f)
    n = replace_blocks(f, {gguf_of[m]: np.load(qd / f"{m}.q4k.npy") for m in lin})
    src, dst = lc.tensor_types(a.gguf), lc.tensor_types(str(f))
    same_layout = {k: (v["type"], v["n_bytes"]) for k, v in src.items()} == {
        k: (v["type"], v["n_bytes"]) for k, v in dst.items()
    }
    sd = lc.load_state_dict(str(f), lc.hf_keys_from_dir(md))
    differ = []
    for m in lin:
        got = sd[m + ".weight"].to(torch.float32).numpy()
        ref = np.load(qd / f"{m}.npy").astype(np.float32)
        if got.shape != ref.shape or not np.array_equal(got.view(np.uint32), ref.view(np.uint32)):
            differ.append(m)
    rec = {
        "source": Path(a.gguf).name,
        "file": f.name,
        "bytes": f.stat().st_size,
        "source_bytes": Path(a.gguf).stat().st_size,
        "tensors_written": n,
        "same_layout": same_layout,
        "linears_equal": len(lin) - len(differ),
        "differ": differ,
        "blocks_per_tensor_check": int(sum(np.load(qd / f"{m}.q4k.npy").shape[0] for m in lin)),
        "q4k_bytes": kq.Q4K_BYTES,
    }
    (out / "qat_gguf.json").write_text(json.dumps(rec, indent=1) + "\n")
    plan = {"source": "qat_gguf.py", "arms": {KEY: {"tiers": [40] * len(lin), "bpw": 4.5}}}
    (out / "qat_gguf_plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "differ"}, indent=1))
    if differ or not same_layout:
        raise SystemExit("check failed")


if __name__ == "__main__":
    main()
