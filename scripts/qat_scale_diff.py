"""How many integer scales a QAT arm changed (research/QAT_PLAN.md § Run 5b): each tuned tensor's packed blocks
(``<name>.kblocks.npy`` of scripts/qat_blockwise.py) against the same tensor of a reference arm trained with
``--lr-s 0`` (its scales are the file's). Per GGUF type: integer scales (Q5_K 6-bit scales and minimums, Q6_K int8
scales) changed, their largest change, and fp16 scales (d, dmin) and codes changed. Writes ``--json``.

    python scripts/qat_scale_diff.py --ref work/qat/r5_E --arm work/qat/r5b_S3 --json .../scale_diff.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mpq import kquant as kq

TYPES = {kq.Q4K_BYTES: "Q4_K", kq.Q5K_BYTES: "Q5_K", kq.Q6K_BYTES: "Q6_K", kq.Q8_0_BYTES: "Q8_0"}
INT = ("sc", "m")
FP16 = ("d", "dmin")


def diff(ref: np.ndarray, arm: np.ndarray) -> tuple[str, dict]:
    ty = TYPES[ref.shape[1]]
    a, b = kq.FAKE[ty].UNPACK(ref), kq.FAKE[ty].UNPACK(arm)
    out = {"int_total": 0, "int_changed": 0, "int_max_abs": 0, "fp16_changed": 0, "codes_changed": 0}
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if k in INT:
            dx = np.abs(x.astype(np.int64) - y.astype(np.int64))
            out["int_total"] += x.size
            out["int_changed"] += int((dx > 0).sum())
            out["int_max_abs"] = max(out["int_max_abs"], int(dx.max(initial=0)))
        elif k in FP16:
            out["fp16_changed"] += int((x.view(np.uint16) != y.view(np.uint16)).sum())
        else:
            out["codes_changed"] += int((x != y).sum())
    return ty, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--arm", type=Path, required=True)
    ap.add_argument("--json", type=Path, required=True)
    a = ap.parse_args()
    files = sorted(a.ref.glob("*.kblocks.npy"))
    if not files:
        raise SystemExit(f"no .kblocks.npy in {a.ref}")
    per = {}
    for f in files:
        ty, d = diff(np.load(f), np.load(a.arm / f.name))
        t = per.setdefault(ty, {"tensors": 0} | dict.fromkeys(d, 0))
        t["tensors"] += 1
        for k, v in d.items():
            t[k] = max(t[k], v) if k == "int_max_abs" else t[k] + v
    a.json.write_text(json.dumps({"ref": a.ref.name, "arm": a.arm.name, "types": per}, indent=1) + "\n")
    print(json.dumps(per, indent=1))


if __name__ == "__main__":
    main()
