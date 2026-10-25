"""Tests of mpq/kquant.py against gguf-py (ground truth for the Q4_K layout and dequantization).

Mutants (tests/MUTANTS.md, M-Q1..M-Q5):
- M-Q1: ``unpack_q4k`` swaps the nibbles of the codes; test_unpack_matches_gguf fails.
- M-Q2: ``pack_q4k`` drops the high bits of scales 4..7; test_pack_roundtrip fails.
- M-Q3: ``dequant_torch`` computes dd * (q - dm / dd) instead of dd * q - dm; test_dequant_bit_exact fails.
- M-Q4: ``codes`` floors instead of rounding; test_fake_init_codes fails.
- M-Q5: ``ste_round`` blocks the gradient; test_gradients_flow fails.
- M-Q6: ``qat_check.check_matrix`` counts codes against the exported codes themselves; test_check_matrix fails.
- M-Q7: ``qat_blockwise.param_groups`` gives d and dmin the relative rate as an absolute one; test_qat_blockwise_helpers fails.
- M-Q8: ``qat_blockwise.parse_blocks`` accepts blocks that do not start at 0; test_qat_blockwise_helpers fails.
- M-Q9: ``qat_eval.qat_plan`` leaves the embedding BF16 (unlike k/pure/40); test_qat_eval_plan fails.
- M-Q10: ``qat_blockwise.snapshot`` keeps references instead of copies; test_qat_snapshot_restore fails.
- M-Q11: ``analyze_qat.block_summary`` inverts the ratio; test_analyze_qat_block_summary fails.
- M-Q12: ``qat_gguf.replace_blocks`` writes the blocks in reverse order; test_qat_gguf_replace_blocks fails.
- M-Q14: ``unpack_q5k`` reads the high bits of qh in reverse order; test_q5k_against_gguf fails.
- M-Q15: ``pack_q5k`` takes bit 3 instead of bit 4 as the high bit; test_q5k_against_gguf fails.
- M-Q16: ``Q5KFake.QMAX`` 15; test_q5k_fake_init_and_export fails.
- M-Q17: ``qat_blockwise.sources`` treats exact (BF16) linears as a tier; test_qat_sources_and_arm_plans fails.
- M-Q18: ``qat_eval.arm_plans`` drops the arm's embedding from the tuned plan; test_qat_sources_and_arm_plans fails.
- M-Q19: ``unpack_q6k`` reads the high bits in reverse order; test_q6k_against_gguf fails.
- M-Q20: ``pack_q6k`` swaps the low-nibble halves; test_q6k_against_gguf fails.
- M-Q21: ``Q8_0Fake`` starts from the BF16 weights; test_q8_0_against_gguf fails.
- M-Q22: ``param_groups`` leaves out the integer scales; test_param_groups_all_types fails.
- M-Q13 (survives): ``replace_blocks`` without the final flush; in one process the memory map is read back without it. The run re-reads the written file and compares every linear with the tuned tensor (qat_gguf.json).
"""

from __future__ import annotations

import numpy as np
import torch
from gguf.quants import Q4_K, quantize

from mpq import kquant as kq


def blocks(nb: int = 6, seed: int = 0) -> np.ndarray:
    """Real Q4_K blocks: gguf-py's own Q4_K quantizer when it has one, else random valid blocks."""
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((nb, 256)) * 0.02).astype(np.float32)
    w[0, 5] = 0.3  # an outlier
    try:
        b = quantize(w, Q4_K.qtype if hasattr(Q4_K, "qtype") else 12)
        return np.asarray(b, np.uint8).reshape(nb, kq.Q4K_BYTES)
    except NotImplementedError:
        b = rng.integers(0, 256, (nb, kq.Q4K_BYTES), dtype=np.uint8)
        b[:, 0:2] = np.float16(0.001).reshape(1, 1).view(np.uint8)
        b[:, 2:4] = np.float16(0.0005).reshape(1, 1).view(np.uint8)
        return b


def gguf_dequant(b: np.ndarray) -> np.ndarray:
    return Q4_K.dequantize_blocks(b.copy()).astype(np.float32)


def test_unpack_matches_gguf():
    b = blocks()
    p = kq.unpack_q4k(b)
    sc, m = Q4_K.get_scale_min(b[:, 4:16].copy())
    assert np.array_equal(p["sc"], sc) and np.array_equal(p["m"], m)
    assert p["q"].shape == (6, 8, 32) and p["q"].max() <= 15
    assert np.array_equal(kq.dequant_np(p).view(np.uint32), gguf_dequant(b).view(np.uint32))


def test_pack_roundtrip():
    rng = np.random.default_rng(1)
    b = rng.integers(0, 256, (5, kq.Q4K_BYTES), dtype=np.uint8)
    b[:, 0:4] = np.float16(0.01).reshape(1, 1).view(np.uint8).repeat(2, 1)  # finite d, dmin
    assert np.array_equal(kq.pack_q4k(**kq.unpack_q4k(b)), b)
    p = kq.unpack_q4k(b)
    p["sc"] = p["sc"].copy()
    p["sc"][0, 0] = 64
    try:
        kq.pack_q4k(**p)
        raise AssertionError("out-of-range scale accepted")
    except ValueError:
        pass


def test_dequant_bit_exact():
    rng = np.random.default_rng(2)
    b = rng.integers(0, 256, (64, kq.Q4K_BYTES), dtype=np.uint8)
    b[:, 0:2] = (rng.random((64, 1)) * 0.01).astype(np.float16).view(np.uint8)
    b[:, 2:4] = (rng.random((64, 1)) * 0.01).astype(np.float16).view(np.uint8)
    p = kq.unpack_q4k(b)
    t = {k: torch.from_numpy(v.astype(np.float32)) for k, v in p.items()}
    got = kq.dequant_torch(t["d"], t["dmin"], t["sc"], t["m"], t["q"]).numpy()
    assert np.array_equal(got.view(np.uint32), gguf_dequant(b).view(np.uint32))


def test_fake_init_codes():
    # weights placed exactly between nothing: w = dequantized blocks + a small offset below half a step
    b = blocks(4, 3)
    p = kq.unpack_q4k(b)
    w = kq.dequant_np(p)
    step = (p["d"].astype(np.float32)[:, None] * p["sc"].astype(np.float32)).repeat(32, 1)
    w2 = w + 0.3 * step * np.where(np.arange(256) % 2, 1, -1)
    f = kq.Q4KFake(torch.from_numpy(w2), b)
    e = f.export()
    live = step > 0
    assert np.array_equal(e["q"].reshape(4, 256)[live], p["q"].reshape(4, 256)[live])
    assert np.array_equal(e["sc"], p["sc"]) and np.array_equal(e["m"], p["m"])
    assert np.array_equal(e["d"].view(np.uint16), p["d"].view(np.uint16))
    out = f().detach().numpy().reshape(4, 256)
    assert np.array_equal(out[live].view(np.uint32), w[live].view(np.uint32))
    assert np.array_equal(kq.pack_q4k(**e)[:, :16], b[:, :16])


def test_gradients_flow():
    b = blocks(2, 4)
    w = torch.from_numpy(kq.dequant_np(kq.unpack_q4k(b))) + 1e-4
    w[:, ::7] -= 10.0  # below every sub-block's range: clamped to code 0, the only path to dmin and m
    f = kq.Q4KFake(w, b)
    target = torch.full((2, 256), 0.01)
    ((f().reshape(2, 256) - target) ** 2).sum().backward()
    for name in ("w", "d", "dmin", "sc", "m"):
        g = getattr(f, name).grad
        assert g is not None and torch.count_nonzero(g) > 0, name


def test_check_matrix():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import qat_check

    b = blocks(4, 5)
    p = kq.unpack_q4k(b)
    p["sc"][:, :] = np.maximum(p["sc"], 1)  # every sub-block live, so every code is determined by w
    b = kq.pack_q4k(**p)
    w = kq.dequant_np(p).reshape(4, 256)
    r = qat_check.check_matrix(w, b, w.copy())
    assert r["dequant_equal_npy"] and r["scales_equal"] and r["d_equal"]
    assert r["codes_equal"] == r["codes_total"] == 1024
    w2 = w.copy()
    step = p["d"].astype(np.float32)[0] * p["sc"].astype(np.float32)[0, 0]
    w2[0, 0] += 0.6 * step if p["q"][0, 0, 0] < 15 else -0.6 * step  # moves one code
    r = qat_check.check_matrix(w2, b, w.copy())
    assert r["codes_equal"] == 1023
    r = qat_check.check_matrix(w, b, w + 1e-3)
    assert not r["dequant_equal_npy"]


def test_qat_blockwise_helpers():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import qat_blockwise as qb

    assert qb.parse_blocks("0-3", 28) == [0, 1, 2, 3]
    assert qb.parse_blocks("0", 28) == [0]
    for bad in ("1-3", "0-28", "0,2"):
        try:
            qb.parse_blocks(bad, 28)
            raise AssertionError(bad)
        except ValueError:
            pass
    b = blocks(2, 6)
    w = torch.from_numpy(kq.dequant_np(kq.unpack_q4k(b)).reshape(2, 256))
    f = kq.Q4KFake(w, b)
    with torch.no_grad():
        f.d.mul_(0).add_(torch.tensor([1e-3, 3e-3]))
    g = qb.param_groups({"x": f}, 1e-5, 1e-3, 1e-2)
    assert g[0]["lr"] == 1e-5 and g[3]["lr"] == 1e-2
    assert abs(g[1]["lr"] - 1e-3 * 2e-3) < 1e-12
    assert g[1]["params"][0] is f.d and g[2]["params"][0] is f.dmin and g[3]["params"] == [f.sc, f.m]
    x = torch.randn(3, 256)
    assert torch.equal(qb.FakeLinear(f)(x), torch.nn.functional.linear(x, f()))


def test_qat_eval_plan(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import qat_eval

    p = qat_eval.qat_plan(["a", "b"], tmp_path)
    assert p["a"]["file"] == str(tmp_path / "a.npy") and p["b"]["file"] == str(tmp_path / "b.npy")
    assert p[qat_eval.sa.EMB] == {"bits": 8, "group": 128}  # as session K's k/pure/40


def test_qat_snapshot_restore():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import qat_blockwise as qb

    b = blocks(2, 7)
    w = torch.from_numpy(kq.dequant_np(kq.unpack_q4k(b)).reshape(2, 256))
    fakes = {"x": kq.Q4KFake(w, b)}
    before = fakes["x"]().detach().clone()
    snap = qb.snapshot(fakes)
    with torch.no_grad():
        for p in fakes["x"].parameters():
            p.add_(0.5)
    assert not torch.equal(fakes["x"](), before)
    qb.restore(fakes, snap)
    assert torch.equal(fakes["x"](), before)


def test_analyze_qat_block_summary():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import analyze_qat as aq

    rows = [
        {"val_mse_before": 2.0, "val_mse_after": 1.0, "seconds": 30, "codes_changed": 1, "codes_total": 10},
        {"val_mse_before": 1.0, "val_mse_after": 3.0, "seconds": 30, "codes_changed": 3, "codes_total": 10},
        {"val_mse_before": 4.0, "val_mse_after": 4.0, "seconds": 60, "codes_changed": 0, "codes_total": 20},
    ]
    s = aq.block_summary(rows)
    assert s["ratios"] == [0.5, 3.0, 1.0] and s["below_1"] == 1 and s["at_most_1"] == 2
    assert s["median"] == 1.0 and s["minutes"] == 2.0 and s["codes_changed_share"] == 0.1


def test_qat_gguf_replace_blocks(tmp_path):
    import sys
    from pathlib import Path

    import gguf

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import qat_gguf

    a, b = blocks(2, 8), blocks(3, 9)
    p = tmp_path / "t.gguf"
    w = gguf.GGUFWriter(str(p), "llama")
    w.add_tensor("a", a, raw_dtype=gguf.GGMLQuantizationType.Q4_K)
    w.add_tensor("b", b, raw_dtype=gguf.GGMLQuantizationType.Q4_K)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    new = blocks(2, 10)
    assert qat_gguf.replace_blocks(p, {"a": new}) == 1
    r = {t.name: np.asarray(t.data, np.uint8).reshape(-1, kq.Q4K_BYTES) for t in gguf.GGUFReader(str(p)).tensors}
    assert np.array_equal(r["a"], new) and np.array_equal(r["b"], b)
    for bad in ({"a": blocks(3, 1)}, {"zz": new}):
        try:
            qat_gguf.replace_blocks(p, bad)
            raise AssertionError(bad)
        except ValueError:
            pass


def q5_blocks(nb: int = 16, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, (nb, kq.Q5K_BYTES), dtype=np.uint8)
    b[:, 0:2] = (rng.random((nb, 1)) * 0.01).astype(np.float16).view(np.uint8)
    b[:, 2:4] = (rng.random((nb, 1)) * 0.01).astype(np.float16).view(np.uint8)
    return b


def test_q5k_against_gguf():
    from gguf.quants import Q5_K

    b = q5_blocks()
    p = kq.unpack_q5k(b)
    assert p["q"].max() <= 31 and p["q"].max() >= 16  # high bits present
    ref = Q5_K.dequantize_blocks(b.copy()).astype(np.float32)
    assert np.array_equal(kq.dequant_np(p).view(np.uint32), ref.view(np.uint32))
    t = {k: torch.from_numpy(v.astype(np.float32)) for k, v in p.items()}
    got = kq.dequant_torch(t["d"], t["dmin"], t["sc"], t["m"], t["q"]).numpy()
    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))
    assert np.array_equal(kq.pack_q5k(**p), b)


def test_q5k_fake_init_and_export():
    b = q5_blocks(4, 12)
    p = kq.unpack_q5k(b)
    p["sc"][:, :] = np.maximum(p["sc"], 1)
    b = kq.pack_q5k(**p)
    w = kq.dequant_np(p).reshape(4, 256)
    f = kq.FAKE["Q5_K"](torch.from_numpy(w), b)
    e = f.export()
    assert np.array_equal(e["q"], p["q"]) and np.array_equal(f.PACK(**e), b)
    assert f.BYTES == kq.Q5K_BYTES and f.QMAX == 31.0


def test_qat_sources_and_arm_plans(tmp_path):
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import qat_blockwise as qb
    import qat_eval as qe

    lin = ["model.layers.0.mlp.down_proj", "model.layers.0.mlp.up_proj", "model.layers.1.mlp.up_proj"]
    plan = tmp_path / "p.json"
    plan.write_text(json.dumps({"arms": {"x": {"tiers": [16, 60, 50], "embedding_tier": 50}}}))
    a = SimpleNamespace(plan=str(plan), arm="x", llama_dir=str(tmp_path / "ll"), gguf=None)
    s = qb.sources(lin, a)
    assert s[lin[0]] == (None, None)
    assert s[lin[1]] == (
        str(tmp_path / "ll" / "Q6_K-imat-pure.gguf"),
        str(tmp_path / "ll" / "Q6_K-imat-pure" / f"{lin[1]}.npy"),
    )
    assert s[lin[2]][0] == str(tmp_path / "ll" / "Q5_K_S-imat-pure.gguf")
    assert qb.sources(lin, SimpleNamespace(plan=None, gguf="g.gguf"))[lin[2]] == ("g.gguf", None)
    v = json.loads(plan.read_text())["arms"]["x"]
    base, q = qe.arm_plans(lin, v, tmp_path / "q", tmp_path / "w", tmp_path / "ll")
    emb = qe.sa.EMB
    assert base[emb] == q[emb] and base[emb]["file"] == str(tmp_path / "w" / "emb" / "50" / f"{emb}.npy")
    assert all(q[m]["file"] == str(tmp_path / "q" / f"{m}.npy") for m in lin)
    assert base[lin[0]] == {"bits": 16, "group": 128}


def test_qat_gguf_q5k_and_block_file(tmp_path):
    import sys
    from pathlib import Path

    import gguf

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import qat_gguf

    a = q5_blocks(2, 13)
    p = tmp_path / "t.gguf"
    w = gguf.GGUFWriter(str(p), "llama")
    w.add_tensor("a", a, raw_dtype=gguf.GGMLQuantizationType.Q5_K)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    new = q5_blocks(2, 14)
    assert qat_gguf.replace_blocks(p, {"a": new}) == 1
    got = np.asarray(next(iter(gguf.GGUFReader(str(p)).tensors)).data, np.uint8).reshape(-1, kq.Q5K_BYTES)
    assert np.array_equal(got, new)
    try:
        qat_gguf.replace_blocks(p, {"a": blocks(3, 1)[:, :144].reshape(-1)[: 2 * 176].reshape(2, 176)[:, :144]})
        raise AssertionError("Q4_K-sized blocks accepted for a Q5_K tensor")
    except ValueError:
        pass
    (tmp_path / "m1.kblocks.npy").write_bytes(b"")
    (tmp_path / "m2.q4k.npy").write_bytes(b"")
    assert qat_gguf.block_file(tmp_path, "m1") == tmp_path / "m1.kblocks.npy"
    assert qat_gguf.block_file(tmp_path, "m2") == tmp_path / "m2.q4k.npy"
    assert qat_gguf.block_file(tmp_path, "m3") is None


def q6_blocks(nb: int = 16, seed: int = 21) -> np.ndarray:
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, (nb, kq.Q6K_BYTES), dtype=np.uint8)
    b[:, 208:210] = (rng.random((nb, 1)) * 0.001).astype(np.float16).view(np.uint8)
    return b


def test_q6k_against_gguf():
    from gguf.quants import Q6_K

    b = q6_blocks()
    p = kq.unpack_q6k(b)
    assert p["q"].min() >= -32 and p["q"].max() <= 31 and p["q"].min() < -16 and p["q"].max() > 16
    ref = Q6_K.dequantize_blocks(b.copy()).astype(np.float32)
    assert np.array_equal(kq.dequant_q6k_np(p).view(np.uint32), ref.view(np.uint32))
    assert np.array_equal(kq.pack_q6k(**p), b)
    f = kq.FAKE["Q6_K"](torch.from_numpy(ref), b)
    out = f().detach().numpy().reshape(ref.shape)
    assert np.array_equal(out.view(np.uint32), ref.view(np.uint32))
    e = f.export()
    live = (p["sc"] != 0)[:, :, None].repeat(16, 2)
    assert np.array_equal(e["q"][live], p["q"][live]) and np.array_equal(e["sc"], p["sc"])


def test_q8_0_against_gguf():
    from gguf.quants import Q8_0

    rng = np.random.default_rng(22)
    w = (rng.standard_normal((40, 32)) * 0.02).astype(np.float32)
    b = Q8_0.quantize_blocks(w)  # llama.cpp's reference Q8_0 quantizer, in gguf-py
    p = kq.unpack_q8_0(b)
    ref = Q8_0.dequantize_blocks(b.copy()).astype(np.float32)
    assert np.array_equal(kq.dequant_q8_0_np(p).view(np.uint32), ref.view(np.uint32))
    assert np.array_equal(kq.pack_q8_0(**p), b)
    nearest = np.clip(np.round(w / p["d"].astype(np.float32)[:, None]), -128, 127)
    assert (nearest != p["q"]).sum() == 5  # llama.cpp rounds with d before fp16 rounding (Q8_0Fake docstring)
    f = kq.FAKE["Q8_0"](torch.from_numpy(w), b)  # starts from the file's tensor: its codes exactly
    e = f.export()
    assert np.array_equal(e["q"], p["q"]) and np.array_equal(e["d"].view(np.uint16), p["d"].view(np.uint16))
    assert np.array_equal(f().detach().numpy().reshape(ref.shape).view(np.uint32), ref.view(np.uint32))


def test_param_groups_all_types():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import qat_blockwise as qb

    b6 = q6_blocks(2, 23)
    f6 = kq.FAKE["Q6_K"](torch.from_numpy(kq.dequant_q6k_np(kq.unpack_q6k(b6))), b6)
    w8 = torch.randn(4, 32) * 0.02
    from gguf.quants import Q8_0

    f8 = kq.FAKE["Q8_0"](w8, Q8_0.quantize_blocks(w8.numpy()))
    g = qb.param_groups({"a": f6, "b": f8}, 1e-5, 1e-3, 1e-2)
    assert [len(x["params"]) for x in g] == [1, 1, 1, 1, 1]  # Q6_K: w, d, sc; Q8_0: w, d
    assert g[2]["params"][0] is f6.sc and g[2]["lr"] == 1e-2 and g[4]["params"][0] is f8.d
