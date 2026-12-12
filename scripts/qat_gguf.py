"""QAT plan step 2 (research/QAT_PLAN.md): the tuned tensors as a GGUF file llama.cpp runs. Copies a llama.cpp file
(``--gguf``: llama.cpp's Q4_K file, or session L's GGUF of an allocated arm), overwrites in place the blocks of every
tuned linear (``<qat-dir>/<name>.kblocks.npy``, Q4_K, Q5_K, Q6_K or Q8_0, or the older ``<name>.q4k.npy``, packed by
scripts/qat_blockwise.py), then checks the result: same size and tensor layout as the source, and every linear
dequantized by gguf-py equal bit for bit to the tensor the harness evaluated (``<qat-dir>/<name>.npy``, tuned or frozen).
Writes ``<out>/qat_gguf.json`` and a session_h plan (``qat_gguf_plan.json``) to score the file with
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


def block_file(qd: Path, m: str) -> Path | None:
    """The tuned blocks of linear m, or None for a linear that was not tuned."""
    for suffix in (".kblocks.npy", ".q4k.npy"):
        if (qd / f"{m}{suffix}").exists():
            return qd / f"{m}{suffix}"
    return None


def replace_blocks(path: Path, blocks: dict[str, np.ndarray]) -> int:
    """Overwrite, in place, the data of the GGUF tensors named in ``blocks`` (GGUF name -> [nb, bytes] uint8). Each
    tensor must be of a type in mpq.kquant.FAKE with the same block size and byte count. Returns the number of tensors written."""
    import gguf

    r = gguf.GGUFReader(str(path), "r+")
    n = 0
    for t in r.tensors:
        if t.name not in blocks:
            continue
        if t.tensor_type.name not in kq.FAKE:
            raise ValueError(f"{t.name}: {t.tensor_type.name}, not one of {sorted(kq.FAKE)}")
        b = np.ascontiguousarray(blocks[t.name], np.uint8)
        if b.ndim != 2 or b.shape[1] != kq.FAKE[t.tensor_type.name].BYTES or b.size != t.data.size:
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
    ap.add_argument("--key", default=KEY, help="arm key of the session_h plan")
    ap.add_argument("--pure-tier", type=int, default=40, help="without --tiers-from: every linear at this tier")
    ap.add_argument("--tiers-from", help="session L plan and arm (path:key) for the session_h plan's tiers and bpw")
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
    tmap = gguf.get_tensor_name_map(lc.gguf_arch(a.gguf)["enum"], 1 + max(int(m.split(".")[2]) for m in lin))
    gguf_of = {m: tmap.get_name(m + ".weight", try_suffixes=(".weight",)) for m in lin}
    shutil.copyfile(a.gguf, f)
    n = replace_blocks(f, {gguf_of[m]: np.load(b) for m in lin if (b := block_file(qd, m))})
    src, dst = lc.tensor_types(a.gguf), lc.tensor_types(str(f))
    same_layout = {k: (v["type"], v["n_bytes"]) for k, v in src.items()} == {
        k: (v["type"], v["n_bytes"]) for k, v in dst.items()
    }
    # one tensor at a time: the whole-model load (load_state_dict) was killed on a 14B pod (2026-11-13)
    differ, checked = [], set()
    for k, w in lc.iter_state_dict(str(f), lc.hf_keys_from_dir(md)):
        m = k.removesuffix(".weight")
        if m not in lin:
            continue
        got = w.to(torch.float32).numpy()
        ref = np.load(qd / f"{m}.npy").astype(np.float32)
        if got.shape != ref.shape or not np.array_equal(got.view(np.uint32), ref.view(np.uint32)):
            differ.append(m)
        checked.add(m)
    differ += [m for m in lin if m not in checked]
    rec = {
        "source": Path(a.gguf).name,
        "file": f.name,
        "bytes": f.stat().st_size,
        "source_bytes": Path(a.gguf).stat().st_size,
        "tensors_written": n,
        "same_layout": same_layout,
        "linears_equal": len(lin) - len(differ),
        "differ": differ,
        "tuned_blocks": int(sum(np.load(b).shape[0] for m in lin if (b := block_file(qd, m)))),
    }
    (out / "qat_gguf.json").write_text(json.dumps(rec, indent=1) + "\n")
    if a.tiers_from:
        path, key = a.tiers_from.split(":", 1)
        v = json.loads(Path(path).read_text())["arms"][key]
        arm = {"tiers": v["tiers"], "bpw": v["bpw"], "exact_bits": 16}
    else:
        arm = {"tiers": [a.pure_tier] * len(lin), "bpw": {40: 4.5, 50: 5.5}[a.pure_tier]}
    plan = {"source": "qat_gguf.py", "arms": {a.key: arm}}
    (out / "qat_gguf_plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "differ"}, indent=1))
    if differ or not same_layout:
        raise SystemExit("check failed")


if __name__ == "__main__":
    main()
