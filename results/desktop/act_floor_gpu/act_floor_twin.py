"""Writes an F32 twin of a GGUF (2026-10-25, ACT_FLOOR.md): every tensor that is not F32 is
replaced by its gguf-py dequantization (or exact upcast, for BF16) stored as F32; F32 tensors and
all metadata are copied, except general.file_type, which is set to ALL_F32. The weights the model
computes with are the same values bit for bit; what changes is that llama.cpp's CPU kernels then
multiply in F32 instead of quantizing (or rounding) the activations to the weights' vec-dot type.

    python act_floor_twin.py IN_GGUF OUT_GGUF        (needs gguf-py on PYTHONPATH)
"""

import hashlib
import sys
from pathlib import Path

import numpy as np


def twin(src, dst):
    import gguf

    r = gguf.GGUFReader(src)
    arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
    w = gguf.GGUFWriter(dst, arch)
    for field in r.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith(
            "GGUF."
        ):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        value = field.contents()
        if field.name == gguf.Keys.General.FILE_TYPE:
            value = int(gguf.LlamaFileType.ALL_F32)
        w.add_key_value(field.name, value, val_type, sub_type=sub_type)
    converted = {}
    for t in r.tensors:
        if t.tensor_type == gguf.GGMLQuantizationType.F32:
            data = np.asarray(t.data)
        else:
            data = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
            converted[t.tensor_type.name] = converted.get(t.tensor_type.name, 0) + 1
        w.add_tensor_info(
            t.name, data.shape, data.dtype, data.nbytes, gguf.GGMLQuantizationType.F32
        )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in r.tensors:
        if t.tensor_type == gguf.GGMLQuantizationType.F32:
            data = np.asarray(t.data)
        else:
            data = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
        w.write_tensor_data(data)
    w.close()
    return converted


if __name__ == "__main__":
    c = twin(sys.argv[1], sys.argv[2])
    h = hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
    print(f"{Path(sys.argv[2]).name}: converted to F32 {c}; sha256 {h}")
