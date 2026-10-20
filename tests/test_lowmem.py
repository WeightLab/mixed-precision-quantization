"""Tests of mpq/lowmem.py on a tiny random tied-embedding Llama (bf16 checkpoint values, CPU).

Mutants that make these tests fail (recorded in tests/MUTANTS.md):
- L1 ``log_probs_chunked`` without the logsumexp subtraction -> test_chunked_log_probs_match_full fails.
- L2 ``logit_chunks`` writes every chunk at columns 0..rows (r0 dropped) -> test_chunked_log_probs_match_full fails.
- L3 ``evaluate_store`` computes KL(Q || P) (lp and lq swapped) -> test_store_evaluation_matches_mpq_eval fails.
- L4 ``evaluate_store`` skips the sha256 check -> test_store_rejects_other_ids fails.
- L5 ``Embedding8`` quantizes with 4 bits -> test_embedding8_matches_rtn8 fails.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from mpq import lowmem, quant
from mpq.eval import evaluate

T = 40
N = 5


def tiny_tied_model(seed: int = 0):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=300,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    torch.manual_seed(seed)
    m = LlamaForCausalLM(cfg).eval()
    m.to(torch.bfloat16)  # checkpoint values are bf16, as the real model's
    assert m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()
    return m


def ids(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 300, size=(N, T), dtype=np.int32)


@pytest.fixture(scope="module")
def ref_fp32():
    return tiny_tied_model().float().eval()


@pytest.fixture(scope="module")
def low():
    return lowmem.LowMemModel.from_model(tiny_tied_model())


def full_log_probs(model, x: np.ndarray) -> torch.Tensor:
    with torch.no_grad():
        lg = (
            model(input_ids=torch.from_numpy(x.astype(np.int64))).logits[:, :-1].float()
        )
    return torch.log_softmax(lg, -1)


def test_chunked_log_probs_match_full(ref_fp32, low):
    x = ids()[:2]
    want = full_log_probs(ref_fp32, x)
    for i in range(2):
        h = low.hidden(torch.from_numpy(x[i : i + 1].astype(np.int64)))[0, :-1]
        got = torch.cat(
            [lp for _, _, lp in low.log_probs_chunked(h, pos_chunk=7, rows=64)]
        )
        assert got.shape == want[i].shape
        assert torch.allclose(got, want[i], atol=2e-4, rtol=0), float(
            (got - want[i]).abs().max()
        )


def perturbed(model, scale: float = 3.0, seed: int = 3):
    """Noise on the layer weights. At scale 1 the tiny model's KL(P||Q) and KL(Q||P) agree to 5 digits (the
    second-order regime), which the L3 mutant exploits; at scale 3 they differ by 3% (0.0248 vs 0.0240)."""
    m = copy.deepcopy(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "layers" in n and p.ndim == 2:
                p.add_(scale * p.abs().mean() * torch.randn(p.shape, generator=g))
    return m


def test_store_evaluation_matches_mpq_eval(tmp_path, ref_fp32, low):
    x = ids()
    lowmem.build_store(low, tmp_path / "store", x, log=lambda *a: None)
    q_full = perturbed(ref_fp32)
    want = evaluate(ref_fp32, q_full, x)
    q_low = lowmem.LowMemModel.from_model(perturbed(tiny_tied_model()))
    got = lowmem.evaluate_store(q_low, tmp_path / "store", x, pos_chunk=9)
    want_kl = want["summary"]["mean_kl"]
    swapped_kl = evaluate(q_full, ref_fp32, x)["summary"]["mean_kl"]
    assert want_kl > 1e-3  # the perturbation is visible
    assert (
        abs(want_kl - swapped_kl) > 0.02 * want_kl
    )  # and asymmetric enough to tell KL(P||Q) from KL(Q||P)
    assert abs(got["mean_kl"] - want_kl) < 5e-3 * want_kl + 1e-5
    assert np.array_equal(np.array(got["flip_seq"]), want["flip_seq"])
    assert np.allclose(got["dce_seq"], want["dce_seq"], atol=1e-3)
    assert np.allclose(got["kl_seq"], want["kl_seq"], atol=2e-4, rtol=2e-3)


def test_store_rejects_other_ids(tmp_path, low):
    x = ids()
    lowmem.build_store(low, tmp_path / "store", x, log=lambda *a: None)
    other = x.copy()
    other[2, 5] = (other[2, 5] + 1) % 300
    with pytest.raises(ValueError, match="different ids"):
        lowmem.evaluate_store(low, tmp_path / "store", other)


def test_embedding8_matches_rtn8():
    torch.manual_seed(5)
    w = (torch.randn(1000, 256) * 0.02).to(torch.bfloat16)
    e = lowmem.Embedding8(w, rows_per_chunk=300)
    want = quant.rtn(w.float().numpy(), 8, 128)
    assert np.array_equal(e.row_range(0, 1000).numpy(), want)
    idx = np.array([999, 0, 301, 301])
    assert np.array_equal(e.rows(idx).numpy(), want[idx])
    assert not np.array_equal(want, w.float().numpy())  # 8-bit RTN changes the values


def test_set_weight_changes_hidden(low):
    x = torch.from_numpy(ids()[:1].astype(np.int64))
    before = low.hidden(x).clone()
    name = low.linears[0]
    w0 = low.weight(name).clone()
    low.set_weight(name, w0 * 1.5)
    after = low.hidden(x)
    low.set_weight(name, w0)
    assert not torch.allclose(before, after)
    assert torch.allclose(before, low.hidden(x))
