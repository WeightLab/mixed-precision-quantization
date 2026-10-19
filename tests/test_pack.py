"""Tests of mpq/pack.py (byte-exact container) and mpq/bpw.py (bits per weight from bytes on disk).

Mutants that make these tests fail (runs recorded in tests/MUTANTS.md):
- M-K1 MSB-first packing: pack_bits places value i at bit (8 - i*b) order reversed -> test_pack_bits_roundtrip.
- M-K2 omit scales: write() leaves out the fp16 scales of every tier -> test_reference_bpw, test_roundtrip_bit_exact.
- M-K3 omit map: write() leaves out the tier map -> test_map_bytes, test_roundtrip_bit_exact.
- M-K4 scales as fp32: write() stores scales as float32 -> test_reference_bpw.
- M-K5 wrong tier order on read: decode_record reverses the tiers -> test_roundtrip_bit_exact.
- M-W1 Q8_0 without its scale: gguf_bpw counts 32 bytes per 32-weight block -> test_gguf_bpw_tiny.
- M-W2 header not counted: measure() uses the payload size instead of the file size -> test_reference_bpw.
"""

import os

import numpy as np
import pytest
import torch

from mpq import bpw, pack, quant

REPO = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
REFERENCE_G128 = {2: 2.140625, 3: 3.1484375, 4: 4.15625, 8: 8.1875}  # b + (16 + b)/128, docs/INTERFACES.md


def bf16(a):
    return torch.from_numpy(np.asarray(a, np.float32)).to(torch.bfloat16)


def rand(shape, seed=0, sd=0.02):
    return (np.random.default_rng(seed).standard_normal(shape) * sd).astype(np.float32)


@pytest.mark.parametrize("bits", range(1, 9))
def test_pack_bits_roundtrip(bits):
    rng = np.random.default_rng(bits)
    for n in (0, 1, 7, 8, 9, 1001, 4096):
        v = rng.integers(0, 1 << bits, n).astype(np.uint8)
        buf = pack.pack_bits(v, bits)
        assert len(buf) == (n * bits + 7) // 8
        assert np.array_equal(pack.unpack_bits(buf, bits, n), v)
    # hand-computed: values 1, 2, 3 at 2 bits, LSB first -> 0b00_11_10_01 = 0x39; 5, 1 at 3 bits -> 0b001_101 = 0x0d
    assert pack.pack_bits(np.array([1, 2, 3], np.uint8), 2) == bytes([0x39])
    assert pack.pack_bits(np.array([5, 1], np.uint8), 3) == bytes([0x0D])


@pytest.mark.parametrize("bits", sorted(REFERENCE_G128))
def test_reference_bpw(bits, tmp_path):
    out, inn = 64, 1024
    sd = {"m.weight": bf16(rand((out, inn), bits))}
    p = tmp_path / "f.mpq"
    pack.write(p, sd, {"m": {"bits": bits, "group": 128}})
    m = bpw.measure(p)
    n = out * inn
    t = m["tensors"]["m.weight"]
    assert 8 * t["bytes"] / n == REFERENCE_G128[bits]
    assert t["codes"] == n * bits // 8 and t["scales"] == 2 * n // 128 and t["zeros"] == n // 128 * bits // 8
    size = os.path.getsize(p)
    assert m["bytes"] == size
    assert m["bpw_total"] == 8 * size / n
    assert m["bpw_nonemb"] == 8 * size / n  # no embedding in this file
    assert m["breakdown"]["header"] == size - t["bytes"]
    assert m["breakdown"]["header"] > 8


def test_map_bytes(tmp_path):
    rows = cols = 1024
    rng = np.random.default_rng(1)
    bits = rng.choice([2, 4, 8], rows)
    sd = {"m.weight": bf16(rand((rows, cols), 1))}
    p = tmp_path / "f.mpq"
    pack.write(p, sd, {"m": {"bits": 8, "group": 128, "maps": {"row": bits}}})
    m = bpw.measure(p)
    t = m["tensors"]["m.weight"]
    assert t["maps"] == rows * 2 // 8  # 3 tiers -> 2 bits per row
    expect = t["maps"]
    for b in (2, 4, 8):
        r = int((bits == b).sum())
        expect += -(-r * cols * b // 8) + 2 * r * 8 + -(-r * 8 * b // 8)
    assert t["bytes"] == expect
    assert 8 * t["maps"] / (rows * cols) == 2 / 1024  # the 0.00195 bpw of a per-row 2-bit map on 1024-wide rows
    assert m["bytes"] == m["breakdown"]["header"] + expect


def make_state_dict():
    H, I, hd, n_q, n_kv, V = 64, 160, 16, 4, 2, 50
    sd = {
        "model.embed_tokens.weight": bf16(rand((V, H), 1)),
        "model.layers.0.input_layernorm.weight": bf16(1 + rand((H,), 2)),
        "model.layers.0.self_attn.q_proj.weight": bf16(rand((n_q * hd, H), 3)),
        "model.layers.0.self_attn.k_proj.weight": bf16(rand((n_kv * hd, H), 4)),
        "model.layers.0.self_attn.v_proj.weight": bf16(rand((n_kv * hd, H), 5)),
        "model.layers.0.self_attn.o_proj.weight": bf16(rand((H, n_q * hd), 6)),
        "model.layers.0.mlp.gate_proj.weight": bf16(rand((I, H), 7)),
        "model.layers.0.mlp.up_proj.weight": bf16(rand((I, H), 8)),
        "model.layers.0.mlp.down_proj.weight": bf16(rand((H, I), 9)),
        "model.layers.1.mlp.down_proj.weight": bf16(rand((H, I), 10)),
        "model.layers.1.mlp.up_proj.weight": torch.from_numpy(rand((I, H), 11)),  # fp32, not in the plan
        "counter": torch.arange(5),
    }
    rng = np.random.default_rng(0)
    plan = {"model.embed_tokens": {"bits": 8, "group": 128}}
    plan.update(quant.kvgroup_plan("model.layers.0", np.array([16, 3]), group=32))
    plan.update(quant.hidden_plan("model.layers.0", rng.choice([2, 4, 8], I), group=64))
    plan["model.layers.1.mlp.down_proj"] = {"bits": 4, "group": 128, "maps": {"col": rng.choice([2, 3, 4, 5, 6, 8], I)}}
    return sd, plan


def test_roundtrip_bit_exact(tmp_path):
    sd, plan = make_state_dict()
    p = tmp_path / "f.mpq"
    pack.write(p, sd, plan)
    back = pack.read(p)
    ref = quant.apply_plan(sd, plan)
    assert list(back) == list(sd)
    for k in sd:
        assert back[k].dtype == ref[k].dtype, k
        assert torch.equal(back[k], ref[k]), k
    m = bpw.measure(p)
    assert m["bytes"] == os.path.getsize(p)
    emb = m["tensors"]["model.embed_tokens.weight"]["bytes"]
    assert m["embedding_bytes"] == emb
    n_emb = 50 * 64
    assert m["bpw_nonemb"] == 8 * (m["bytes"] - emb) / (m["n_total"] - n_emb)
    # six tiers on layer 1 down_proj -> 3 map bits per column
    assert m["tensors"]["model.layers.1.mlp.down_proj.weight"]["maps"] == -(-160 * 3 // 8)


def test_bf16_required_for_16(tmp_path):
    sd = {"m.weight": torch.from_numpy(rand((8, 128), 3))}  # fp32 values not representable in bf16
    with pytest.raises(ValueError):
        pack.write(tmp_path / "f.mpq", sd, {"m": {"bits": 16, "group": 128}})


def test_roundtrip_smollm2(tmp_path):
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(REPO, "model.safetensors", revision=REVISION)  # fails (not skips) if unavailable
    with safe_open(path, framework="pt") as f:
        sd = {k: f.get_tensor(k) for k in f.keys() if k.startswith("model.layers.0.")}  # noqa: SIM118
    rng = np.random.default_rng(0)
    plan = {}
    plan.update(quant.kvgroup_plan("model.layers.0", rng.choice([3, 4, 8], 3)))  # 9 query heads, 3 KV heads
    plan.update(quant.hidden_plan("model.layers.0", rng.choice([2, 3, 4], 1536)))
    p = tmp_path / "l0.mpq"
    pack.write(p, sd, plan)
    back = pack.read(p)
    ref = quant.apply_plan(sd, plan)
    for k in sd:
        assert torch.equal(back[k], ref[k]), k
    m = bpw.measure(p)
    assert m["bytes"] == os.path.getsize(p)
    assert m["breakdown"]["raw"] == 2 * 2 * 576  # two bf16 norm vectors


def write_tiny_gguf(path):
    import gguf

    w = gguf.GGUFWriter(str(path), "llama")
    a = rand((64, 256), 1, sd=1.0)
    e = rand((100, 64), 2, sd=1.0)
    w.add_tensor("blk.0.ffn_up.weight", gguf.quants.quantize(a, gguf.GGMLQuantizationType.Q8_0),
                 raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor("token_embd.weight", gguf.quants.quantize(e, gguf.GGMLQuantizationType.Q8_0),
                 raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor("blk.0.attn_q.weight", rand((32, 32), 3).astype(np.float16))
    w.add_tensor("blk.0.attn_norm.weight", rand((128,), 4))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_gguf_bpw_tiny(tmp_path):
    p = tmp_path / "tiny.gguf"
    write_tiny_gguf(p)
    r = bpw.gguf_bpw(p)
    assert r["by_type"]["Q8_0"]["bpw"] == 8.5  # 34 bytes per 32 weights
    assert r["by_type"]["F16"]["bpw"] == 16 and r["by_type"]["F32"]["bpw"] == 32
    q8 = (64 * 256 + 100 * 64) // 32 * 34
    assert r["by_type"]["Q8_0"]["bytes"] == q8
    assert r["tensor_bytes"] == q8 + 32 * 32 * 2 + 128 * 4
    assert r["bytes"] == os.path.getsize(p) and r["other_bytes"] > 0
    assert r["embedding_bytes"] == 100 * 64 // 32 * 34
    assert r["bpw_nonemb"] == 8 * (r["tensor_bytes"] - r["embedding_bytes"]) / (64 * 256 + 32 * 32 + 128)


def test_gguf_bpw_real_files():
    """Cross-check on real llama.cpp files, MPQ_GGUF_FILES=path1:path2 (not committed). Run under the heavy lock."""
    files = [f for f in os.environ.get("MPQ_GGUF_FILES", "").split(":") if f]
    if not files:
        pytest.skip("SKIP: set MPQ_GGUF_FILES to run the cross-check on real GGUF files")
    known = {"Q8_0": 8.5, "Q6_K": 6.5625, "Q5_K": 5.5, "Q4_K": 4.5, "IQ4_XS": 4.25, "F32": 32.0, "F16": 16.0}
    for f in files:
        r = bpw.gguf_bpw(f)
        assert r["tensor_bytes"] < r["bytes"]
        for t, d in r["by_type"].items():
            if t in known:
                assert d["bpw"] == known[t], (f, t)
