"""QAT plan step 1 (research/QAT_PLAN.md): mpq.kquant against llama.cpp's own Q4_K and Q5_K tensors. For every Q4_K
or Q5_K linear of a GGUF file (session G's Q4_K_S-imat-pure): the raw blocks unpacked and dequantized equal gguf-py's dequantization
(the tier's ``.npy``); and Q4KFake initialised from those blocks and the BF16 weights gives the file's codes (the
nearest codes for the file's scales), so the tuning starts exactly at llama.cpp's tensor.

    python scripts/qat_check.py --gguf work/llamacpp_f/Q4_K_S-imat-pure.gguf --npy-dir work/llamacpp_f/Q4_K_S-imat-pure \
        --out results/desktop/qat/check_q4k.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prep_baselines import model_dir
from session_h import model_order

from mpq import kquant as kq


def check_matrix(w: np.ndarray, blocks: np.ndarray, ref: np.ndarray, cls=kq.Q4KFake) -> dict:
    p = cls.UNPACK(blocks)
    deq = kq.dequant_np(p).reshape(w.shape)
    e = cls(torch.from_numpy(w), blocks).export()
    same_q = e["q"] == p["q"]
    return {
        "blocks": int(blocks.shape[0]),
        "dequant_equal_npy": bool(np.array_equal(deq.view(np.uint32), ref.view(np.uint32))),
        "codes_equal": int(same_q.sum()),
        "codes_total": int(same_q.size),
        "scales_equal": bool(np.array_equal(e["sc"], p["sc"]) and np.array_equal(e["m"], p["m"])),
        "d_equal": bool(
            np.array_equal(e["d"].view(np.uint16), p["d"].view(np.uint16))
            and np.array_equal(e["dmin"].view(np.uint16), p["dmin"].view(np.uint16))
        ),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--npy-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    a = ap.parse_args()
    import gguf
    from safetensors import safe_open

    md = model_dir(a.model, None)
    lin = model_order(md)
    tmap = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, 1 + max(int(m.split(".")[2]) for m in lin))
    gguf_of = {m: tmap.get_name(m + ".weight", try_suffixes=(".weight",)) for m in lin}
    tensors = {t.name: t for t in gguf.GGUFReader(a.gguf).tensors}
    res = {}
    for f in sorted(Path(md).glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            for m in lin:
                if m + ".weight" not in h.keys():  # noqa: SIM118 (safe_open has no iterator)
                    continue
                t = tensors[gguf_of[m]]
                if t.tensor_type.name not in kq.FAKE:
                    res[m] = {"type": t.tensor_type.name}
                    continue
                cls = kq.FAKE[t.tensor_type.name]
                w = h.get_tensor(m + ".weight").to(torch.float32).numpy()
                ref = np.load(Path(a.npy_dir) / f"{m}.npy").astype(np.float32)
                res[m] = check_matrix(w, np.asarray(t.data, np.uint8).reshape(-1, cls.BYTES), ref, cls) | {
                    "type": t.tensor_type.name
                }
    q4 = [v for v in res.values() if "codes_total" in v]
    summary = {
        "matrices": len(res),
        "checked_matrices": len(q4),
        "dequant_equal_npy": sum(v["dequant_equal_npy"] for v in q4),
        "codes_equal": sum(v["codes_equal"] for v in q4),
        "codes_total": sum(v["codes_total"] for v in q4),
        "scales_equal": sum(v["scales_equal"] for v in q4),
        "d_equal": sum(v["d_equal"] for v in q4),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(
        json.dumps({"gguf": Path(a.gguf).name, "summary": summary, "matrices": res}, indent=1) + "\n"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
