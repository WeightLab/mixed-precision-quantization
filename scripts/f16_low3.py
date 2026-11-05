"""An F16 GGUF with the 3 low mantissa bits of every F16 tensor replaced by pseudorandom bits, seed 0, one generator per file in tensor order.
A BF16 model converted to F16 leaves those bits nearly all zero; an F16 from F32 weights does not. For testing exactness and speed of idx8 on such values only.

    python scripts/f16_low3.py IN.gguf OUT.gguf
"""

from __future__ import annotations

import sys

import gguf
import numpy as np


def scramble(v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # exponents of 30 and 31 keep their bits: infinities and NaNs must not change
    low = rng.integers(0, 8, v.shape, dtype=np.uint16)
    return np.where((v & 0x7C00) >= (30 << 10), v, (v & 0xFFF8) | low).astype(np.uint16)


def main():
    r = gguf.GGUFReader(sys.argv[1])
    w = gguf.GGUFWriter(
        sys.argv[2], r.fields[gguf.Keys.General.ARCHITECTURE].contents()
    )
    for field in r.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith(
            "GGUF."
        ):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(field.name, field.contents(), vt, sub_type=st)
    rng = np.random.default_rng(0)
    for t in r.tensors:
        d = np.asarray(t.data)
        if t.tensor_type == gguf.GGMLQuantizationType.F16:
            d = scramble(d.view(np.uint16), rng).view(d.dtype)
        w.add_tensor(t.name, d, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    main()
