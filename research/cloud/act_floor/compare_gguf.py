"""Compares two GGUFs tensor by tensor and field by field (2026-10-25, ACT_FLOOR.md).

python compare_gguf.py A.gguf B.gguf
"""

import sys

import numpy as np


def main(a, b):
    import gguf

    ra, rb = gguf.GGUFReader(a), gguf.GGUFReader(b)
    ta, tb = {t.name: t for t in ra.tensors}, {t.name: t for t in rb.tensors}
    same = [
        n
        for n in ta
        if n in tb
        and ta[n].tensor_type == tb[n].tensor_type
        and np.array_equal(
            np.asarray(ta[n].data).view(np.uint8), np.asarray(tb[n].data).view(np.uint8)
        )
    ]
    print(f"tensors: {len(ta)} and {len(tb)}; identical bytes and type: {len(same)}")
    for n in sorted(set(ta) ^ set(tb)):
        print(f"  only in one file: {n}")
    for n in sorted(set(ta) & set(tb) - set(same))[:10]:
        print(f"  differs: {n} ({ta[n].tensor_type.name} / {tb[n].tensor_type.name})")
    fa = {k: v for k, v in ra.fields.items() if not k.startswith("GGUF.")}
    fb = {k: v for k, v in rb.fields.items() if not k.startswith("GGUF.")}
    for k in sorted(set(fa) | set(fb)):
        va = fa[k].contents() if k in fa else "<absent>"
        vb = fb[k].contents() if k in fb else "<absent>"
        if va != vb:
            sa, sb = str(va)[:80], str(vb)[:80]
            print(f"  field {k}: {sa} | {sb}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
