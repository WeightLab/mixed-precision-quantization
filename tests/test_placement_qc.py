"""Tests of scripts/placement_qc.py (session QC).

Mutants (each run by hand with PYTHONDONTWRITEBYTECODE=1, each fails a test here):
- M-QC1 weighted_error summing over rows instead of columns (a applied per output row): test_weighted_error and
  test_proxy_on_a_file fail.
- M-QC2 solve without the VRAM constraint: test_solve_against_brute_force fails.
- M-QC3 proxy reading the BF16 weight transposed (reshape to [columns, rows]): test_proxy_on_a_file fails.
- M-QC4 tensor_types without the '+' pattern: test_tensor_types fails.
- M-QC5 unit_types matching layers by attn_q's type alone: test_unit_types_and_kld_of fails.
- M-QC6 unit_types falling back to Q4_K for a layer that fits no type: test_unit_types_and_kld_of fails.
- M-QC7 proxy weighting a tensor absent from the imatrix by 2 instead of 1: test_proxy_on_a_file fails.
- M-QC8 solve without the KV term in the VRAM row: test_solve_against_brute_force[120000000.0] fails.
- M-QC9 kv_layer_bytes counting the query heads, not the KV heads: test_kv_layer_bytes fails.
- M-QC10 scales returning 0 for a group whose Q8_0 proxy is not below Q4_K's: test_scales_bad_tier fails.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import placement_qc as pq


def test_weighted_error():
    rng = np.random.default_rng(0)
    w, q = rng.standard_normal((3, 5)), rng.standard_normal((3, 5))
    a = np.arange(1, 6, dtype=np.float64)
    want = sum(a[j] * sum((q[i, j] - w[i, j]) ** 2 for i in range(3)) for j in range(5))
    assert pq.weighted_error(q, w, a) == pytest.approx(want, rel=1e-5)


def test_tensor_types():
    t = pq.tensor_types("Q4_K+")
    assert (
        t["attn_v"] == t["ffn_down"] == "Q6_K" and t["attn_q"] == t["ffn_up"] == "Q4_K"
    )
    assert set(pq.tensor_types("Q5_K").values()) == {"Q5_K"}


def test_proxy_on_a_file(tmp_path):
    import gguf
    from gguf.quants import dequantize, quantize

    rng = np.random.default_rng(1)
    rows, cols = (
        4,
        64,
    )  # not square: a transposed read changes the shapes and the weighting
    W = (rng.standard_normal((rows, cols)) * np.linspace(0.1, 3, cols)).astype(
        np.float32
    )
    a = np.linspace(0.5, 4.0, cols)

    def write(path, arr, qtype, arch="qwen2"):
        g = gguf.GGUFWriter(str(path), arch)
        for name in ["blk.0.attn_q.weight", "output.weight"]:
            g.add_tensor(name, quantize(arr, qtype), raw_dtype=qtype)
        g.write_header_to_file()
        g.write_kv_data_to_file()
        g.write_tensors_to_file()
        g.close()

    T = gguf.GGMLQuantizationType
    write(tmp_path / "b.gguf", W, T.BF16)
    write(tmp_path / "q.gguf", W, T.Q8_0)
    im = gguf.GGUFWriter(str(tmp_path / "i.gguf"), "imatrix")
    for name in ["blk.0.attn_q.weight", "output.weight"]:
        im.add_tensor(name + ".in_sum2", (a * 10).astype(np.float32))
        im.add_tensor(name + ".counts", np.array([10.0], np.float32))
    im.write_header_to_file()
    im.write_kv_data_to_file()
    im.write_tensors_to_file()
    im.close()

    class A:
        bf16, imatrix, tier, out = (
            str(tmp_path / "b.gguf"),
            str(tmp_path / "i.gguf"),
            [f"Q8_0={tmp_path / 'q.gguf'}"],
            str(tmp_path / "p.json"),
        )

    r = pq.proxy(A)
    wb = dequantize(quantize(W, T.BF16), T.BF16).reshape(rows, cols)
    wq = dequantize(quantize(W, T.Q8_0), T.Q8_0).reshape(rows, cols)
    want = float(((wq - wb) ** 2).sum(axis=0) @ a)
    got = r["tensors"]["blk.0.attn_q.weight"]
    assert got["n"] == rows * cols
    assert got["err"]["Q8_0"] == pytest.approx(want, rel=1e-4)
    assert r["unweighted"] == []

    # an imatrix without output.weight (llama-imatrix's default): the output's error unweighted, and recorded
    im = gguf.GGUFWriter(str(tmp_path / "i2.gguf"), "imatrix")
    im.add_tensor("blk.0.attn_q.weight.in_sum2", (a * 10).astype(np.float32))
    im.add_tensor("blk.0.attn_q.weight.counts", np.array([10.0], np.float32))
    im.write_header_to_file()
    im.write_kv_data_to_file()
    im.write_tensors_to_file()
    im.close()
    A.imatrix = str(tmp_path / "i2.gguf")
    r = pq.proxy(A)
    assert r["unweighted"] == ["output.weight"]
    assert r["tensors"]["output.weight"]["err"]["Q8_0"] == pytest.approx(
        float(((wq - wb) ** 2).sum()), rel=1e-4
    )
    assert r["tensors"]["blk.0.attn_q.weight"]["err"]["Q8_0"] == pytest.approx(
        want, rel=1e-4
    )


def toy(n_layer=3):
    """Proxies, weights and bytes of a toy model: deeper layers cheaper to quantize, the output most sensitive."""
    up, wn, ub = {}, {}, {}
    for i in range(n_layer):
        u = f"blk.{i}"
        wn[u] = dict.fromkeys(pq.LINEARS, 1e8)
        up[u] = {
            t: (3 - i)
            * {
                "Q8_0": 0.0,
                "Q6_K": 1.0,
                "Q5_K+": 1.8,
                "Q5_K": 2.5,
                "Q4_K+": 4.0,
                "Q4_K": 6.0,
            }[t]
            for t in pq.LTYPES
        }
        ub[u] = {
            t: sum(1e8 * pq.BYTES[tt] for tt in pq.tensor_types(t).values())
            for t in pq.LTYPES
        }
    wn["output"] = {"output": 2e8}
    up["output"] = {"Q8_0": 0.0, "Q6_K": 3.0, "Q5_K": 7.0, "Q4_K": 12.0}
    ub["output"] = {t: 2e8 * pq.BYTES[t] for t in pq.OTYPES}
    sc = dict.fromkeys(up, 0.01)
    rates = {(t, "cpu"): 30.0 + 10 * pq.BYTES[t] for t in pq.TIERS} | {
        (t, "gpu"): 10.0 for t in pq.TIERS
    }
    return up, wn, ub, sc, rates


@pytest.mark.parametrize("kv_layer", [0.0, 1.2e8])
def test_solve_against_brute_force(kv_layer):
    """kv_layer: KV bytes per repeating layer on the GPU, charged against the budget (2026-11-14). Mutant: the KV term
    left out of the VRAM row: fails at kv_layer 1.2e8."""
    n_layer = 3
    up, wn, ub, sc, rates = toy(n_layer)
    base, budget, max_time = 1.0, 9e8, 75.0
    for n in range(n_layer + 2):
        s = pq.solve(
            n, n_layer, up, wn, ub, sc, base, rates, 1.0, budget, max_time=max_time, kv_layer=kv_layer
        )
        units = [f"blk.{i}" for i in range(n_layer)] + ["output"]
        g = pq.gpu_units(n, n_layer)
        best = None
        for combo in itertools.product(
            *[pq.OTYPES if u == "output" else pq.LTYPES for u in units]
        ):
            types = dict(zip(units, combo, strict=True))
            if sum(ub[u][types[u]] for u in g) + kv_layer * sum(u != "output" for u in g) > budget:
                continue
            if pq.time_ms(types, g, wn, rates) > max_time + 1e-9:
                continue
            k = pq.predict_kld(types, up, sc, base)
            best = k if best is None or k < best else best
        if best is None:
            assert s is None
        else:
            assert s is not None and s["kld"] == pytest.approx(best, abs=1e-9)
            assert s["vram"] + kv_layer * sum(u != "output" for u in g) <= budget + 1e-6
            assert s["time"] <= max_time + 1e-6


def test_scales_and_prediction():
    up = {
        "blk.0": {"Q4_K": 5.0, "Q8_0": 1.0, "Q6_K": 2.0},
        "blk.1": {"Q4_K": 3.0, "Q8_0": 1.0, "Q6_K": 1.5},
    }
    cal = {"base": 0.5, "groups": {"g0": 0.3}}
    sc = pq.scales(cal, up, {"g0": ["blk.0", "blk.1"]})
    assert sc["blk.0"] == pytest.approx(0.2 / 6.0)
    assert pq.predict_kld(
        {"blk.0": "Q8_0", "blk.1": "Q8_0"}, up, sc, 0.5
    ) == pytest.approx(0.3)
    assert pq.predict_kld(
        {"blk.0": "Q4_K", "blk.1": "Q4_K"}, up, sc, 0.5
    ) == pytest.approx(0.5)
    # a unit in no group: an error, not a missing scale (mutant M-QC1)
    with pytest.raises(SystemExit):
        pq.scales(cal, up, {"g0": ["blk.0"]})


def test_inputs_needs_whole_groups(tmp_path):
    """inputs makes groups of 12 layers; 40 layers would leave 4 without a scale (mutant M-QC2)."""
    import argparse

    a = argparse.Namespace(logs=str(tmp_path), n_layer=40, ref_gguf="x", ref_name="r", ngl=1, ms=1.0, out=str(tmp_path))
    with pytest.raises(SystemExit, match="multiple of 12"):
        pq.inputs(a)


def test_unit_types_and_kld_of(tmp_path):
    import gguf

    T = gguf.GGMLQuantizationType

    def raw(
        tt,
    ):  # two rows of 256 weights as zero bytes (gguf-py cannot quantize K types; only the types matter)
        return np.zeros((2, int(256 * pq.BYTES[tt])), np.uint8)

    g = gguf.GGUFWriter(str(tmp_path / "r.gguf"), "qwen2")
    layout = {0: "Q4_K+", 1: "Q4_K", 2: "Q6_K"}
    for i, t in layout.items():
        for lin, tt in pq.tensor_types(t).items():
            g.add_tensor(f"blk.{i}.{lin}.weight", raw(tt), raw_dtype=T[tt])
    g.add_tensor("output.weight", raw("Q6_K"), raw_dtype=T.Q6_K)
    g.add_tensor("token_embd.weight", raw("Q4_K"), raw_dtype=T.Q4_K)
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()
    got = pq.unit_types(str(tmp_path / "r.gguf"), 3)
    assert got == {"blk.0": "Q4_K+", "blk.1": "Q4_K", "blk.2": "Q6_K", "output": "Q6_K"}
    with pytest.raises(SystemExit):
        pq.unit_types(
            str(tmp_path / "r.gguf"), 4
        )  # blk.3 missing: an error, not a guess
    log = tmp_path / "k.log"
    log.write_text(
        "Mean    PPL(Q): 9.1\nMean    KLD:   0.012345 ±   0.000123\nMaximum KLD: 3.2\n"
    )
    assert pq.kld_of(str(log)) == pytest.approx(0.012345)


def test_type_lines():
    lines = pq.type_lines({"blk.2": "Q4_K+", "output": "Q6_K"})
    assert (
        "^blk\\.2\\.attn_v\\.weight$=q6_k" in lines
        and "^blk\\.2\\.attn_q\\.weight$=q4_k" in lines
    )
    assert len(lines) == 7


def test_kv_layer_bytes(tmp_path):
    import gguf

    g = gguf.GGUFWriter(str(tmp_path / "h.gguf"), "qwen2")
    g.add_head_count(40)
    g.add_head_count_kv(8)
    g.add_embedding_length(5120)
    g.add_tensor("x", np.zeros(4, np.float32))
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()
    # Qwen2.5-14B's shape: 8 KV heads x (128 + 128) x 2 bytes x 4096 tokens = 16 MiB per layer
    assert pq.kv_layer_bytes(str(tmp_path / "h.gguf"), 4096) == 8 * 256 * 2 * 4096
    assert pq.kv_layer_bytes(str(tmp_path / "h.gguf"), 0) == 0.0


def test_scales_bad_tier():
    up = {"blk.0": {"Q4_K": 1.0, "Q8_0": 1.0}}
    with pytest.raises(SystemExit):
        pq.scales({"base": 0.5, "groups": {"g0": 0.3}}, up, {"g0": ["blk.0"]})
