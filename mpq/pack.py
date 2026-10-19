"""Byte-exact container for quantization plans (task T4; conventions in docs/INTERFACES.md).

The file holds everything needed to rebuild the dequantized weights, so its size on disk is the size of the format.

Layout (all integers little-endian)::

    b"MPQ1"  uint32 header_len  header (compact UTF-8 JSON, header_len bytes)  payload

The header has ``{"v": 1, "t": [record, ...]}``, one record per state-dict tensor in payload order:

* ``{"n": key, "s": shape, "e": "raw", "d": dtype}``: the tensor's bytes in its own dtype (tensors not in the plan,
  e.g. norms); ``dtype`` is one of ``RAW_DTYPES``.
* ``{"n": key, "s": [out, in], "e": "q", "g": group, "b": bits}``: one dense tier (no map). ``bits == 16`` is stored
  as bf16 and must be exactly representable in bf16 (it is for bf16 checkpoints), else ``write`` raises.
* ``{"n": key, "s": [out, in], "e": "q", "g": group, "k": kind, "x": axis, "u": n_units, "T": [bits, ...],
  "m": map_bits}``: a unit map. ``T`` lists the distinct bit widths of the map in increasing order (the tiers);
  ``map_bits = ceil(log2(len(T)))`` (0 for one tier, 1 for two, 2 for three or four, 3 for five to eight).

Payload of a ``q`` record, each section starting on a byte boundary (padding bits are zero and counted):

1. map (only with a map): ``n_units`` tier indices into ``T``, ``map_bits`` bits each;
2. for each tier in ``T`` order (rows or columns stably sorted by bits, as in ``mpq.quant.tier_layout``):
   bits < 16: codes (``bits`` bits each, row-major over the dense tier matrix), scales (fp16, row-major
   ``[rows, n_groups]``), zeros (``bits`` bits each, same order); bits == 16: the dense tier matrix as bf16.

Bit packing: value i of a section occupies bits ``[i*b, (i+1)*b)`` of the section, least significant bit first.
"""

from __future__ import annotations

import json
import math
import struct

import numpy as np
import torch

from mpq import quant

MAGIC = b"MPQ1"
RAW_DTYPES = {
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
_DTYPE_NAME = {v: k for k, v in RAW_DTYPES.items()}


# ---------------------------------------------------------------- bit packing


def packed_nbytes(n: int, bits: int) -> int:
    return (n * bits + 7) // 8


def pack_bits(values: np.ndarray, bits: int) -> bytes:
    """Pack unsigned integers < 2**bits, LSB first, into ceil(n*bits/8) bytes."""
    v = np.ascontiguousarray(values, dtype=np.uint8).ravel()
    n = v.size
    if bits == 8:
        return v.tobytes()
    if not 1 <= bits <= 8:
        raise ValueError("bits must be in 1..8")
    if n and int(v.max()) >> bits:
        raise ValueError(f"value does not fit in {bits} bits")
    out = []
    chunk = 1 << 20  # multiple of 8 values
    for a in range(0, n, chunk):
        part = v[a : a + chunk]
        pad = (-part.size) % 8
        if pad:
            part = np.concatenate([part, np.zeros(pad, np.uint8)])
        p = part.reshape(-1, 8).astype(np.uint64)
        acc = np.zeros(p.shape[0], np.uint64)
        for i in range(8):
            acc |= p[:, i] << np.uint64(i * bits)
        out.append(acc.astype("<u8").view(np.uint8).reshape(-1, 8)[:, :bits].tobytes())
    data = b"".join(out)
    return data[: packed_nbytes(n, bits)]


def unpack_bits(buf: bytes, bits: int, n: int) -> np.ndarray:
    """Inverse of pack_bits."""
    if bits == 8:
        return np.frombuffer(buf, np.uint8, count=n).copy()
    need = packed_nbytes(n, bits)
    if len(buf) < need:
        raise ValueError("buffer too short")
    nblk = -(-n // 8)
    raw = np.zeros(nblk * bits, np.uint8)
    raw[:need] = np.frombuffer(buf, np.uint8, count=need)
    blk = np.zeros((nblk, 8), np.uint8)
    blk[:, :bits] = raw.reshape(nblk, bits)
    acc = blk.view("<u8").ravel().astype(np.uint64)
    mask = np.uint64((1 << bits) - 1)
    out = np.empty((nblk, 8), np.uint8)
    for i in range(8):
        out[:, i] = ((acc >> np.uint64(i * bits)) & mask).astype(np.uint8)
    return out.ravel()[:n]


def map_bits(n_tiers: int) -> int:
    return 0 if n_tiers <= 1 else math.ceil(math.log2(n_tiers))


# ---------------------------------------------------------------- sizes (shared by writer, reader and bpw)


def tier_nbytes(rows: int, cols: int, bits: int, group: int) -> dict:
    """Bytes of one dense tier, by section."""
    if bits == 16:
        return {"codes": 0, "scales": 0, "zeros": 0, "raw16": 2 * rows * cols}
    ng = rows * quant.n_groups(cols, group)
    return {
        "codes": packed_nbytes(rows * cols, bits),
        "scales": 2 * ng,
        "zeros": packed_nbytes(ng, bits),
        "raw16": 0,
    }


def record_tiers(rec: dict, unit_tier_idx: np.ndarray | None = None):
    """([(bits, rows, cols)] of a quantized record's dense tiers in payload order, perm or None).

    ``perm`` maps tier order to original row/column index (map records; needs the decoded map ``unit_tier_idx``).
    """
    out, inn = rec["s"]
    if "k" not in rec:
        return [(rec["b"], out, inn)], None
    axis = rec["x"]
    per_index = np.repeat(np.asarray(rec["T"], np.int64)[unit_tier_idx], rec["s"][axis] // rec["u"])
    perm, layout = quant.tier_layout(per_index)
    shapes = [(b, z - a, inn) if axis == 0 else (b, out, z - a) for b, a, z in layout]
    return shapes, perm


def record_nbytes(rec: dict, unit_tier_idx: np.ndarray | None = None) -> dict:
    """Bytes of a record's payload, by section (needs the decoded map for map records)."""
    sec = {"codes": 0, "scales": 0, "zeros": 0, "maps": 0, "raw16": 0, "raw": 0}
    if rec["e"] == "raw":
        n = int(np.prod(rec["s"], dtype=np.int64))
        sec["raw"] = n * torch.tensor([], dtype=RAW_DTYPES[rec["d"]]).element_size()
        return sec
    if "k" in rec:
        sec["maps"] = packed_nbytes(rec["u"], rec["m"])
    shapes, _ = record_tiers(rec, unit_tier_idx)
    for b, r, c in shapes:
        for k, v in tier_nbytes(r, c, b, rec["g"]).items():
            sec[k] += v
    return sec


# ---------------------------------------------------------------- writer


def _bf16_bytes(block: np.ndarray, name: str) -> bytes:
    u = np.ascontiguousarray(block, np.float32).view(np.uint32)
    if np.any(u & 0xFFFF):
        raise ValueError(f"{name}: 16-bit part is not exactly representable in bf16")
    return (u >> 16).astype("<u2").tobytes()


def _tier_bytes(name: str, b: int, t) -> bytes:
    if b == 16:
        return _bf16_bytes(t, name)
    return (
        pack_bits(t.codes, b)
        + t.scales.astype("<f2").tobytes()
        + pack_bits(t.zeros, b)
    )


def _to_numpy_f32(t) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        return t.detach().to(torch.float32).cpu().numpy()
    return np.asarray(t, np.float32)


def write(path, state_dict: dict, plan: dict) -> dict:
    """Write the container for ``state_dict`` quantized under ``plan``; returns the header."""
    quant._check_shared_maps(plan)
    keyed = {name + ".weight": (name, spec) for name, spec in plan.items()}
    missing = [k for k in keyed if k not in state_dict]
    if missing:
        raise KeyError(f"plan names tensors not in the state dict: {missing[:3]}")
    records = []
    payload_parts: list[tuple[dict, object]] = []
    for key, t in state_dict.items():
        if key not in keyed:
            if not isinstance(t, torch.Tensor):
                t = torch.as_tensor(t)
            if t.dtype not in _DTYPE_NAME:
                raise ValueError(f"{key}: dtype {t.dtype} not supported")
            records.append({"n": key, "s": list(t.shape), "e": "raw", "d": _DTYPE_NAME[t.dtype]})
            payload_parts.append((records[-1], t))
            continue
        name, spec = keyed[key]
        shape = list(t.shape)
        if len(shape) != 2:
            raise ValueError(f"{key}: only 2-D weights can be quantized")
        rec = {"n": key, "s": shape, "e": "q", "g": int(spec.get("group", 128))}
        m = quant.spec_map(name, spec, shape)
        if m is None:
            rec["b"] = int(spec["bits"])
        else:
            kind, axis, _per = m
            units = np.asarray(spec["maps"][kind], np.int64).ravel()
            tiers = sorted(set(units.tolist()))
            rec.update({"k": kind, "x": axis, "u": int(units.size), "T": tiers, "m": map_bits(len(tiers))})
        records.append(rec)
        payload_parts.append((rec, (name, spec, t)))
    header = json.dumps({"v": 1, "t": records}, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(header)) + header)
        for rec, obj in payload_parts:
            if rec["e"] == "raw":
                f.write(obj.contiguous().view(torch.uint8).numpy().tobytes() if obj.numel() else b"")
                continue
            name, spec, t = obj
            w = _to_numpy_f32(t)
            g = rec["g"]
            if "k" not in rec:
                b = rec["b"]
                f.write(_tier_bytes(name, b, w if b == 16 else quant.quantize(w, b, g)))
                continue
            units = np.asarray(spec["maps"][rec["k"]], np.int64).ravel()
            idx = np.searchsorted(np.asarray(rec["T"]), units)
            f.write(pack_bits(idx.astype(np.uint8), rec["m"]) if rec["m"] else b"")
            per = np.repeat(units, w.shape[rec["x"]] // units.size)
            _perm, tiers = quant.quantize_tiers(w, per, rec["x"], g)
            for b, tq in tiers:
                f.write(_tier_bytes(name, b, tq))
    return {"v": 1, "t": records}


# ---------------------------------------------------------------- reader


def read_header(path) -> tuple[dict, int]:
    """(header, payload offset)."""
    with open(path, "rb") as f:
        head = f.read(8)
        if head[:4] != MAGIC:
            raise ValueError("not an MPQ1 file")
        (n,) = struct.unpack("<I", head[4:8])
        return json.loads(f.read(n)), 8 + n


def iter_records(path):
    """Yield (record, payload bytes, decoded map or None) in file order."""
    header, off = read_header(path)
    with open(path, "rb") as f:
        f.seek(off)
        for rec in header["t"]:
            idx = None
            if rec["e"] == "q" and "k" in rec:
                mb = f.read(packed_nbytes(rec["u"], rec["m"]))
                idx = unpack_bits(mb, rec["m"], rec["u"]).astype(np.int64) if rec["m"] else np.zeros(rec["u"], np.int64)
                body = sum(v for k, v in record_nbytes(rec, idx).items() if k != "maps")
                data = mb + f.read(body)
            else:
                data = f.read(sum(record_nbytes(rec).values()))
            yield rec, data, idx
        if f.read(1):
            raise ValueError("trailing bytes after the last record")


def _decode_tier(buf: memoryview, b: int, rows: int, cols: int, g: int):
    sz = tier_nbytes(rows, cols, b, g)
    if b == 16:
        u = np.frombuffer(buf[: sz["raw16"]], "<u2").astype(np.uint32) << 16
        return u.view(np.float32).reshape(rows, cols), sz["raw16"]
    o = 0
    codes = unpack_bits(bytes(buf[o : o + sz["codes"]]), b, rows * cols).reshape(rows, cols)
    o += sz["codes"]
    ng = quant.n_groups(cols, g)
    scales = np.frombuffer(buf[o : o + sz["scales"]], "<f2").astype(np.float16).reshape(rows, ng)
    o += sz["scales"]
    zeros = unpack_bits(bytes(buf[o : o + sz["zeros"]]), b, rows * ng).reshape(rows, ng)
    o += sz["zeros"]
    return quant.QTensor(b, g, codes, scales, zeros), o


def decode_record(rec: dict, data: bytes, idx):
    """Tensor of one record: raw records in their dtype, quantized records dequantized to float32."""
    if rec["e"] == "raw":
        dt = RAW_DTYPES[rec["d"]]
        if not data:
            return torch.empty(rec["s"], dtype=dt)
        return torch.frombuffer(bytearray(data), dtype=torch.uint8).view(dt).reshape(rec["s"]).clone()
    buf = memoryview(data)
    g = rec["g"]
    shapes, perm = record_tiers(rec, idx)
    if perm is None:
        (b, r, c), = shapes
        t, _ = _decode_tier(buf, b, r, c, g)
        return torch.from_numpy(np.array(t, np.float32) if b == 16 else t.dequant())
    o = packed_nbytes(rec["u"], rec["m"])
    tiers = []
    for b, r, c in shapes:
        t, n = _decode_tier(buf[o:], b, r, c, g)
        tiers.append((b, np.array(t, np.float32) if b == 16 else t))
        o += n
    return torch.from_numpy(quant.assemble_tiers(rec["s"], perm, rec["x"], tiers))


def read(path) -> dict:
    """State dict rebuilt from the file (quantized matrices as dequantized float32)."""
    return {rec["n"]: decode_record(rec, data, idx) for rec, data, idx in iter_records(path)}
