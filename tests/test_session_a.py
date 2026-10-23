"""Tests of scripts/session_a.py helpers.

Mutants (tests/MUTANTS.md, M-S1..M-S6):
- M-S1: kl_eval scores the first position too (``logits[:, :-1]`` -> ``logits[:, :]`` with targets shifted wrong);
  test_kl_eval_matches_mpq_eval fails.
- M-S2: kl_eval swaps P and Q (``lp - lq`` -> ``lq - lp``); test_kl_eval_matches_mpq_eval fails.
- M-S3: m4_round drops 2 bits instead of 3; test_m4_matches_reference fails.
- M-S4: TestModel.load skips the copy when the key is unchanged even for mapped plans; test_testmodel_reloads fails.
- M-S5: Weights keeps a view of the state dict instead of a copy (``.copy()`` removed); on CPU the original weights
  are overwritten by the first quantized load; test_testmodel_reloads fails.
- M-S7: kl_eval's ``kl_seq_pos1`` includes position 0 (``kd[:, 1:]`` -> ``kd``); test_kl_eval_matches_mpq_eval fails.
- M-S8: Recorder writes ``mean_kl_pos1`` from ``kl_seq`` (all positions); test_recorder_writes_position_metrics fails.
- M-S9: mpq.eval ``kl_seq_half2`` starts at position 0; test_kl_eval_matches_mpq_eval fails.
- M-S10: kl_eval's chunked path takes the targets at chunk offset 0 (``x[:, 1 + p : ...]`` -> ``x[:, 1 : ...]``);
  test_kl_eval_chunked_matches_full fails.
- M-S11: ref_log_probs writes every chunk at position 0; test_cached_reference_matches_live fails.
- M-S12: build_ref does not restore the original weights (``tm.load({})`` removed); test_build_ref_uses_original_weights
  fails.
- M-S6: ``{"file": ...}`` plan entries ignored (branch disabled in ``Weights.resolve``); test_file_spec_loads_exact_tensor
  fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import session_a as sa

from mpq import eval as mev


def tiny_pair():
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    ref = LlamaForCausalLM(cfg).eval()
    q = LlamaForCausalLM(cfg).eval()
    q.load_state_dict(ref.state_dict())
    with torch.no_grad():
        q.model.layers[0].mlp.down_proj.weight.mul_(1.3)
    return ref, q


def test_kl_eval_matches_mpq_eval():
    # float64 models: the two paths then get the same logits. In float32 the per-token KL of this pair (about 1e-6)
    # is near float32's resolution on log-probs (about 5e-7); with 4 threads and AVX2 (Ryzen 3 1300X, WSL2,
    # 2026-10-22) the two paths differed by up to 4.2e-7, while the 2-thread dev box gave identical values.
    ref, q = (m.double() for m in tiny_pair())
    ids = np.random.default_rng(0).integers(0, 97, size=(5, 17)).astype(np.int32)
    a = sa.kl_eval(ref, q, ids, batch=2, device=torch.device("cpu"), keep_tokens=True)
    b = mev.evaluate(ref, q, ids)
    assert a["tokens"].shape == b["kl"].shape == (5, 16)
    np.testing.assert_allclose(a["tokens"], b["kl"], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(a["kl_seq"], b["kl_seq"], rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(a["flip_seq"], b["flip_seq"])
    np.testing.assert_allclose(a["dce_seq"], b["dce_seq"], rtol=1e-5, atol=1e-7)
    assert a["kl_seq"].min() > 0
    t = a["tokens"].astype(np.float64)
    np.testing.assert_allclose(a["kl_seq_pos0"], t[:, 0], rtol=1e-6)
    np.testing.assert_allclose(a["kl_seq_pos1"], t[:, 1:].mean(1), rtol=1e-6)
    np.testing.assert_allclose(a["kl_seq_half2"], t[:, 17 // 2 :].mean(1), rtol=1e-6)
    np.testing.assert_allclose((a["kl_seq_pos0"] + 15 * a["kl_seq_pos1"]) / 16, a["kl_seq"], rtol=1e-6)
    for k in ("kl_seq_pos0", "kl_seq_pos1", "kl_seq_half2"):
        np.testing.assert_allclose(a[k], b[k], rtol=1e-5, atol=1e-8)


def test_recorder_writes_position_metrics(tmp_path):
    ref, q = tiny_pair()
    ids = np.random.default_rng(2).integers(0, 97, size=(3, 9)).astype(np.int32)
    r = sa.kl_eval(ref, q, ids, batch=3, device=torch.device("cpu"))
    rec = sa.Recorder(tmp_path).add("k", "s", {"D": "D[:3]x9"}, {"D": r}, {})["domains"]["D"]
    assert rec["mean_kl_pos1"] == pytest.approx(float(r["kl_seq_pos1"].mean()))
    assert rec["mean_kl_pos0"] == pytest.approx(float(r["kl_seq_pos0"].mean()))
    assert rec["mean_kl_half2"] == pytest.approx(float(r["kl_seq_half2"].mean()))
    assert rec["kl_seq_pos1"] == r["kl_seq_pos1"].tolist()


def test_kl_eval_identity_is_zero():
    ref, _ = tiny_pair()
    ids = np.random.default_rng(1).integers(0, 97, size=(3, 9)).astype(np.int32)
    r = sa.kl_eval(ref, ref, ids, batch=3, device=torch.device("cpu"))
    assert np.all(r["kl_seq"] == 0) and np.all(r["flip_seq"] == 0)


CHUNK_KEYS = ("kl_seq", "kl_seq_pos0", "kl_seq_pos1", "kl_seq_half2", "flip_seq", "dce_seq", "tokens")


def test_kl_eval_chunked_matches_full():
    # float64: the head applied to 5 positions at a time gives the same logits as the model's forward
    ref, q = (m.double() for m in tiny_pair())
    ids = np.random.default_rng(3).integers(0, 97, size=(5, 17)).astype(np.int32)
    a = sa.kl_eval(ref, q, ids, batch=2, device=torch.device("cpu"), keep_tokens=True)
    b = sa.kl_eval(ref, q, ids, batch=2, device=torch.device("cpu"), keep_tokens=True, chunk=5)
    for k in CHUNK_KEYS:
        np.testing.assert_allclose(b[k], a[k], rtol=1e-6, atol=1e-9, err_msg=k)
    assert a["kl_seq"].min() > 0


@pytest.mark.parametrize("chunk", [0, 4])
def test_cached_reference_matches_live(chunk):
    ref, q = tiny_pair()
    ids = np.random.default_rng(4).integers(0, 97, size=(5, 13)).astype(np.int32)
    lp = sa.ref_log_probs(ref, ids, batch=2, device=torch.device("cpu"), chunk=chunk)
    assert lp.shape == (5, 12, 97)
    a = sa.kl_eval(ref, q, ids, batch=2, device=torch.device("cpu"), keep_tokens=True, chunk=chunk)
    b = sa.kl_eval(lp, q, ids, batch=2, device=torch.device("cpu"), keep_tokens=True, chunk=chunk)
    for k in CHUNK_KEYS:
        np.testing.assert_array_equal(b[k], a[k], err_msg=k)


def test_build_ref_uses_original_weights():
    ref, _ = tiny_pair()
    import copy

    untouched = copy.deepcopy(ref)
    sd = ref.state_dict()
    lin = [n.removesuffix(".weight") for n in sd if n.split(".")[-2] in sa.LINEAR_SUFFIXES and n.endswith(".weight")]
    W = sa.Weights(sd, lin, workers=1)
    tm = sa.TestModel(ref, W, torch.device("cpu"))
    tm.load(sa.uniform_plan(lin, 2))  # the test copy holds a quantized arm when the reference is built
    ids = np.random.default_rng(5).integers(0, 97, size=(3, 9)).astype(np.int32)
    got = sa.build_ref(tm, {"D": ids}, batch=2, device=torch.device("cpu"), chunk=3)["D"]
    exp = sa.ref_log_probs(untouched, ids, batch=2, device=torch.device("cpu"), chunk=3)
    np.testing.assert_array_equal(got.numpy(), exp.numpy())


def reference_round_mantissa(w, keep):
    drop = 7 - keep
    u = w.view(torch.int16).to(torch.int32) & 0xFFFF
    half = 1 << (drop - 1)
    odd = (u >> drop) & 1
    r = ((u + half - 1 + odd) >> drop) << drop
    return (r.to(torch.int16)).view(torch.bfloat16)


def test_m4_matches_reference():
    torch.manual_seed(0)
    w = (torch.randn(4096) * 0.05).to(torch.bfloat16)
    got = sa.m4_round(w.float())
    exp = reference_round_mantissa(w, 4).float()
    assert torch.equal(got, exp)
    # 4 mantissa bits: the low 3 bits of every result are zero
    assert int((got.to(torch.bfloat16).view(torch.int16) & 0x7).abs().sum()) == 0
    assert not torch.equal(got, w.float())


def test_testmodel_reloads(monkeypatch):
    ref, _ = tiny_pair()
    orig = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    sd = ref.state_dict()  # aliases the parameters, as Session's state dict does on a CPU device
    lin = [n.removesuffix(".weight") for n in sd if n.split(".")[-2] in sa.LINEAR_SUFFIXES and n.endswith(".weight")]
    W = sa.Weights(sd, lin, workers=1)
    tm = sa.TestModel(ref, W, torch.device("cpu"))
    m = "model.layers.0.mlp.down_proj"
    plan_a = {m: {"bits": 4, "group": 128, "maps": {"hidden": np.array([2] * 32 + [4] * 32)}}}
    plan_b = {m: {"bits": 4, "group": 128, "maps": {"hidden": np.array([4] * 32 + [2] * 32)}}}
    plan = dict(plan_a)  # the same dict object (same id) reused with new content, as a loop may do
    tm.load(plan)
    wa = ref.get_submodule(m).weight.detach().clone()
    plan[m] = plan_b[m]
    tm.load(plan)
    wb = ref.get_submodule(m).weight.detach().clone()
    assert not torch.equal(wa, wb)
    np.testing.assert_array_equal(wb.numpy(), sa.quant.quantize_matrix(m, sa._W[m], plan_b[m]))
    tm.load({})
    assert torch.equal(ref.get_submodule(m).weight.detach(), orig[m + ".weight"])


@pytest.mark.parametrize("bg", ["bg16", "bg3"])
def test_cost_table_measured_and_extrapolated(bg):
    class R:
        pass

    S = R()
    S.W = R()
    S.W.linears = ["a", "b"]
    S.rec = R()
    base = {"domains": {"X": {"mean_kl": 1.0}}}
    done = {f"s2/{bg}": base}
    if bg == "bg16":
        vals = {"a": {2: 9.0, 3: 3.0, 4: 2.0}, "b": {2: 5.0, 3: 2.0, 4: 1.5}}
    else:  # background is 3 bits: 4 and 8 bits lower the KL below the background's 1.0
        vals = {"a": {2: 9.0, 4: 0.7, 8: 0.6}, "b": {2: 5.0, 4: 0.8, 8: 0.75}}
    for m, d in vals.items():
        for b, v in d.items():
            done[f"s2/{bg}/{m}/{b}"] = {"domains": {"X": {"mean_kl": v}}}
    S.rec.done = done
    tiers = (2, 3, 4, 5, 6, 8, 16)
    C = sa.cost_table(S, bg, tiers)
    assert C[0, 0] == pytest.approx(8.0)  # measured, relative to the background
    assert np.all(np.diff(C, axis=1) <= 1e-12), C  # cost does not increase with bits
    if bg == "bg16":
        assert C[0, tiers.index(16)] == 0.0
        assert C[0, tiers.index(5)] == pytest.approx(1.0 / 4)
    else:
        assert C[0, tiers.index(3)] == 0.0
        assert C[0, tiers.index(8)] == pytest.approx(-0.4)


def test_cache_bounded_and_exact():
    ref, _ = tiny_pair()
    sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    lin = [n.removesuffix(".weight") for n in sd if n.split(".")[-2] in sa.LINEAR_SUFFIXES and n.endswith(".weight")]
    one = sa._W  # noqa: F841  (module global is replaced below)
    W = sa.Weights(sd, lin, workers=1, cache_gb=3 * 64 * 32 * 4 / 2**30)  # room for about 3 small matrices
    got = W.ensure([(n, b) for b in (2, 4) for n in lin])
    assert W.cache_bytes <= W.cache_max
    for (n, b), t in got.items():
        np.testing.assert_array_equal(t.numpy(), sa.quant.rtn(sa._W[n], b, 128))
    again = W.ensure([(lin[0], 2)])[(lin[0], 2)]  # evicted earlier: recomputed, same values
    np.testing.assert_array_equal(again.numpy(), got[(lin[0], 2)].numpy())


def test_file_spec_loads_exact_tensor(tmp_path):
    ref, _ = tiny_pair()
    orig = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    lin = [n.removesuffix(".weight") for n in sd if n.split(".")[-2] in sa.LINEAR_SUFFIXES and n.endswith(".weight")]
    W = sa.Weights(sd, lin, workers=1)
    tm = sa.TestModel(ref, W, torch.device("cpu"))
    m = "model.layers.1.self_attn.o_proj"
    w = np.random.default_rng(3).standard_normal(sa._W[m].shape).astype(np.float32)
    p = tmp_path / "w.npy"
    np.save(p, w)
    plan = {m: {"file": str(p), "label": "gptq3"}}
    tm.load(plan)
    np.testing.assert_array_equal(ref.get_submodule(m).weight.detach().numpy(), w)
    assert sa.plan_summary(plan, W)["weights_per_bits"]["gptq3"] == w.size
    tm.load({})
    assert torch.equal(ref.get_submodule(m).weight.detach(), orig[m + ".weight"])
    np.save(p, w[:, :-1])
    with pytest.raises(ValueError):
        sa.TestModel(ref, W, torch.device("cpu")).load(plan)
