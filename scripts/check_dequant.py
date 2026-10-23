"""Compare gguf-py's dequantization (``gguf.quants.dequantize``, what our harness evaluates) with ggml's own
(``scripts/ggml_dequant.c``, what llama.cpp computes with), tensor by tensor, as float32 bit patterns.

    python scripts/check_dequant.py --gguf work/llamacpp_f/Q5_K_S-imat-pure.gguf --ggml work/deq.f32 --list work/deq.txt \
        --out results/desktop/session_h/dequant_check_Q5_K_S.json
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--ggml", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import gguf
    from gguf.quants import dequantize

    ref = np.memmap(a.ggml, dtype=np.float32, mode="r")
    order = [ln.split() for ln in Path(a.list).read_text().splitlines() if ln.strip()]
    r = gguf.GGUFReader(a.gguf)
    T = {t.name: t for t in r.tensors}
    off, by_type, rows = 0, {}, {}
    for _i, name, typ, n in order:
        n = int(n)
        t = T[name]
        got = np.asarray(dequantize(t.data, t.tensor_type), np.float32).reshape(-1)
        want = np.asarray(ref[off : off + n])
        off += n
        if got.size != n:
            raise SystemExit(f"{name}: gguf-py gives {got.size} values, ggml {n}")
        diff = got.view(np.uint32) != want.view(np.uint32)
        nd = int(diff.sum())
        mx = float(np.abs(got.astype(np.float64) - want).max()) if nd else 0.0
        rel = float(((got.astype(np.float64) - want) ** 2).sum() / max((want.astype(np.float64) ** 2).sum(), 1e-300))
        rows[name] = {"type": typ, "n": n, "differ": nd, "max_abs_diff": mx, "rel_sq_diff": rel}
        s = by_type.setdefault(typ, {"tensors": 0, "weights": 0, "differ": 0, "tensors_differing": 0})
        s["tensors"] += 1
        s["weights"] += n
        s["differ"] += nd
        s["tensors_differing"] += bool(nd)
    if off != ref.size:
        raise SystemExit(f"ggml file has {ref.size} values, list covers {off}")
    out = {
        "gguf": Path(a.gguf).name,
        "gguf_py": importlib.metadata.version("gguf"),
        "by_type": by_type,
        "tensors": rows,
    }
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(by_type, indent=1))


if __name__ == "__main__":
    main()
