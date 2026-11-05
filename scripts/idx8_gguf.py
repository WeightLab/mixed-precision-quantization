"""A GGUF whose BF16 tensors are stored as idx8 blobs, for our llama.cpp clone's loader (research/IDX8_GGUF_PLAN.md).

  export   every BF16 tensor of --src to one BF16 safetensors file (GGUF names, row-major as in the GGUF) and the
           df11pack architecture definition with one unit per tensor.
  compress df11pack ``compress --index idx8`` on it (--df11pack names the binary).
  pack     the GGUF --out: every key and non-BF16 tensor of --src unchanged, each BF16 tensor replaced by a 1-D I8
           tensor ``<name>.idx8`` holding the blob of ``blob()``. Writes ``pack.json`` (per-tensor sizes) in --work.

    python scripts/idx8_gguf.py --stages export compress pack --src work/idx8_gguf/model-bf16.gguf \
        --work work/idx8_gguf --out work/idx8_gguf/model-idx8.gguf --df11pack ../df11pack/target/release/df11pack

Blob layout (little-endian; must match llamacpp_idx8/idx8.h): a 128-byte header, then the seven fields of
``FIELDS`` in that order, each starting at a multiple of 8 bytes.

  0  magic b"IDX8"      4 u32 version (1)     8 u64 ne[4] (GGUF order, ne[0] fastest)
  40 u32 block          44 u32 minlen         48 u64 total_bits      56 u32 luts rows (tables + the length row)
  60 u32 f16            64 u64 field sizes[7] in bytes               120 u64 0

F16 tensors go through df11pack as BF16 values of ``f16_to_stored``, and are marked f16 = 1 in the header. An F16 tensor with an
exponent of 30 or 31 stays plain: its first byte would collide with the table links, 240 and above.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
from pathlib import Path

import numpy as np

MAGIC = b"IDX8"
VERSION = 1
HEADER = 128
FIELDS = (
    "luts",
    "encoded_exponent",
    "sign_mantissa",
    "idx8_lengths",
    "idx8_superblocks",
    "idx8_escape_blocks",
    "idx8_escape_lengths",
)
SUFFIX = ".idx8"


def pad8(n: int) -> int:
    return (n + 7) & ~7


def f16_to_stored(v: np.ndarray) -> np.ndarray:
    """Sign and exponent stay in place, then the 3 low mantissa bits, then the 7 high ones: the 8 bits df11pack codes are exponent and low bits."""
    return (v & 0xFC00) | ((v & 7) << 7) | ((v >> 3) & 0x7F)


def stored_to_f16(v: np.ndarray) -> np.ndarray:
    return (v & 0xFC00) | ((v & 0x7F) << 3) | ((v >> 7) & 7)


def blob(ne: list[int], f: dict[str, np.ndarray], f16: bool = False) -> np.ndarray:
    """One tensor's blob from its df11pack idx8 fields (each a u8 array) and its GGUF shape."""
    meta = f["idx8_meta"].view("<i8")
    block, minlen, total_bits = (int(x) for x in meta[:3])
    if f["luts"].size % 256:
        raise ValueError("luts is not a whole number of 256-entry rows")
    ne4 = list(ne) + [1] * (4 - len(ne))
    sizes = [int(f[k].size) for k in FIELDS]
    h = MAGIC + struct.pack(
        "<I4QIIQII7QQ",
        VERSION,
        *ne4,
        block,
        minlen,
        total_bits,
        f["luts"].size // 256,
        int(f16),
        *sizes,
        0,
    )
    assert len(h) == HEADER
    out = bytearray(h)
    for k in FIELDS:
        out += f[k].tobytes()
        out += b"\0" * (pad8(len(out)) - len(out))
    return np.frombuffer(bytes(out), np.int8)


def parse(b: np.ndarray) -> tuple[dict, dict[str, np.ndarray]]:
    """Inverse of ``blob``: the header and the fields (u8 views)."""
    raw = b.view(np.uint8)
    if bytes(raw[:4]) != MAGIC:
        raise ValueError("not an idx8 blob")
    v = struct.unpack("<I4QIIQII7QQ", bytes(raw[4:HEADER]))
    h = {
        "version": v[0],
        "ne": list(v[1:5]),
        "block": v[5],
        "minlen": v[6],
        "total_bits": v[7],
        "luts_rows": v[8],
        "f16": v[9],
    }
    sizes, p, f = v[10:17], HEADER, {}
    for k, n in zip(FIELDS, sizes, strict=True):
        f[k] = raw[p : p + n]
        p = pad8(p + n)
    if p != raw.size:
        raise ValueError(f"blob size {raw.size}, fields end at {p}")
    return h, f


def st_header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    return 8 + n, h


def raw_u16(t) -> np.ndarray:
    """A tensor's 16-bit values as integers; GGUFReader gives F16 as float16."""
    return np.asarray(t.data).view(np.uint16)


def coded_tensors(r) -> list:
    """BF16 tensors, and F16 tensors whose exponents are all below 30."""
    import gguf

    out = []
    for t in r.tensors:
        if t.tensor_type == gguf.GGMLQuantizationType.BF16:
            out.append(t)
        elif t.tensor_type == gguf.GGMLQuantizationType.F16:
            if (raw_u16(t).reshape(-1) & 0x7C00).max(initial=0) < (30 << 10):
                out.append(t)
            else:
                print(f"{t.name}: F16 exponent of 30 or more, stays plain")
    return out


def stored_bytes(t) -> bytes:
    import gguf

    if t.tensor_type == gguf.GGMLQuantizationType.F16:
        return f16_to_stored(raw_u16(t)).tobytes()
    return np.asarray(t.data).tobytes()


def arch_toml(names: list[str]) -> str:
    units = sorted({n.removesuffix(".weight") for n in names})
    pat = "|".join(re.escape(u) for u in units)
    return (
        'name = "gguf-bf16-per-tensor"\nlayout = "transformers"\nformat_version = "0.2.0"\n'
        'threads_per_block = [512]\nbytes_per_thread = 8\nsource = "scripts/idx8_gguf.py"\n\n'
        f"[[unit]]\npattern = '{pat}'\n# empty: the matched module is itself one tensor\nattrs = []\n"
    )


def stage_export(a):
    import gguf

    r = gguf.GGUFReader(a.src)
    ts = coded_tensors(r)
    if any(not t.name.endswith(".weight") for t in ts):
        raise SystemExit(
            "a tensor to code not named *.weight: the one-tensor unit pattern assumes it"
        )
    hdr, off = {}, 0
    for t in ts:
        n = int(t.n_bytes)
        hdr[t.name] = {
            "dtype": "BF16",
            "shape": [int(s) for s in reversed(t.shape)],
            "data_offsets": [off, off + n],
        }
        off += n
    h = json.dumps(hdr).encode()
    h += b" " * ((-len(h)) % 8)
    src = a.work / "st"
    src.mkdir(parents=True, exist_ok=True)
    with open(src / "model.safetensors", "wb") as fh:
        fh.write(struct.pack("<Q", len(h)) + h)
        for t in ts:
            fh.write(stored_bytes(t))
    (a.work / "arch.toml").write_text(arch_toml([t.name for t in ts]))
    print(f"exported {len(ts)} tensors, {off} bytes")


def stage_compress(a):
    out = a.work / "df11"
    cmd = [
        a.df11pack,
        "compress",
        "--arch",
        str(a.work / "arch.toml"),
        "--index",
        "idx8",
        "-o",
        str(out),
    ]
    cmd += [str(a.work / "st")]
    with open(a.work / "compress.log", "w") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


def read_fields(d: Path) -> dict[str, dict[str, np.ndarray]]:
    """Every unit's idx8 fields in the df11pack output directory, as u8 arrays."""
    units: dict[str, dict[str, np.ndarray]] = {}
    for p in sorted(d.glob("*.safetensors")):
        base, h = st_header(p)
        with open(p, "rb") as fh:
            for name, v in h.items():
                unit, field = name.rsplit(".", 1)
                if field not in (*FIELDS, "idx8_meta"):
                    continue
                fh.seek(base + v["data_offsets"][0])
                units.setdefault(unit, {})[field] = np.frombuffer(
                    fh.read(v["data_offsets"][1] - v["data_offsets"][0]), np.uint8
                )
    return units


def stage_pack(a):
    import gguf

    r = gguf.GGUFReader(a.src)
    units = read_fields(a.work / "df11")
    arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
    w = gguf.GGUFWriter(str(a.out), arch)
    for field in r.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith(
            "GGUF."
        ):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(field.name, field.contents(), vt, sub_type=st)
    rec = {}
    for t in r.tensors:
        u = t.name.removesuffix(".weight")
        is_f16 = t.tensor_type == gguf.GGMLQuantizationType.F16
        if t.tensor_type == gguf.GGMLQuantizationType.BF16 or (is_f16 and u in units):
            if u not in units:
                raise SystemExit(f"{t.name}: no idx8 unit {u} in the df11pack output")
            b = blob([int(s) for s in t.shape], units[u], is_f16)
            w.add_tensor(t.name + SUFFIX, b, raw_dtype=gguf.GGMLQuantizationType.I8)
            rec[t.name] = {
                "bf16_bytes": int(t.n_bytes),
                "blob_bytes": int(b.size),
                "n": int(t.n_elements),
            }
        else:
            w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    src_b, out_b = Path(a.src).stat().st_size, Path(a.out).stat().st_size
    P = {
        "src": Path(a.src).name,
        "out": Path(a.out).name,
        "src_bytes": src_b,
        "out_bytes": out_b,
        "ratio": out_b / src_b,
        "tensors": rec,
    }
    (a.work / "pack.json").write_text(json.dumps(P, indent=1) + "\n")
    print(f"{len(rec)} tensors as idx8; {out_b} / {src_b} bytes = {out_b / src_b:.6f}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--stages", nargs="+", default=["export", "compress", "pack"])
    ap.add_argument("--src", default="work/idx8_gguf/model-bf16.gguf")
    ap.add_argument("--work", type=Path, default=Path("work/idx8_gguf"))
    ap.add_argument("--out", default="work/idx8_gguf/model-idx8.gguf")
    ap.add_argument("--df11pack", default="../df11pack/target/release/df11pack")
    a = ap.parse_args()
    for s in a.stages:
        {"export": stage_export, "compress": stage_compress, "pack": stage_pack}[s](a)


if __name__ == "__main__":
    main()
