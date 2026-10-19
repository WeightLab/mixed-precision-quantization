"""Tests of mpq/eval.py (task T2) on a tiny random Llama model (CPU, a few MB) and on synthetic data.

Mutants that make these tests fail (recorded in tests/MUTANTS.md):
- E1 argument swap: token_metrics computes KL(Q || P) -> test_kl_matches_rel_entr_asymmetric fails.
- E2 reference ignored: evaluate scores model_q against itself -> test_perturbed_weight_kl_grows fails.
- E3 first-order KL (sum p |lp - lq|) -> test_perturbed_weight_kl_grows (ratio) and the rel_entr test fail.
- E4 flip inverted (argmax equal counted as flip) -> test_top1_known_agreement fails.
- E5 target off by one (scores x_t instead of x_{t+1}) -> test_ce_matches_hf_loss fails.
- E6 unpaired bootstrap (a and b resampled with independent indices) -> test_bootstrap_paired_width_and_power fails.
- E7 bootstrap CI at [5%, 95%] -> test_bootstrap_coverage fails.
- E8 RefStore.get returns the next sequence -> test_refstore_matches_live fails.
- E9 RefStore.get without re-normalization -> test_refstore_matches_live fails (KL tolerance).
- E10 RefStore.get re-normalizes fp32 stores too -> test_refstore_fp32_is_exact fails.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from scipy.special import rel_entr

from mpq.eval import RefStore, evaluate, evaluate_many, paired_bootstrap, token_metrics

T = 48
N = 6


def tiny_model(seed: int = 0):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        initializer_range=0.2,
    )
    torch.manual_seed(seed)
    m = LlamaForCausalLM(cfg).eval()
    return m


@pytest.fixture(scope="module")
def model():
    return tiny_model()


@pytest.fixture(scope="module")
def ids():
    return np.random.default_rng(1).integers(0, 256, (N, T)).astype(np.int32)


def test_kl_self_zero(model, ids):
    r = evaluate(model, model, ids)
    assert r["kl"].shape == (N, T - 1)
    assert np.all(r["kl"] == 0.0)
    assert not r["flip"].any()
    assert np.all(r["dce"] == 0.0)
    r2 = evaluate(model, copy.deepcopy(model), ids)
    assert np.all(r2["kl"] == 0.0)


def _scaled(model, factor, name="model.layers.0.mlp.down_proj.weight"):
    m = copy.deepcopy(model)
    with torch.no_grad():
        dict(m.named_parameters())[name].mul_(factor)
    return m


def test_perturbed_weight_kl_grows(model, ids):
    """One weight matrix x 1.01 gives KL > 0; x 1.10 gives more, about 100x (KL is second order in the change)."""
    k1 = evaluate(model, _scaled(model, 1.01), ids)["summary"]["mean_kl"]
    k10 = evaluate(model, _scaled(model, 1.10), ids)["summary"]["mean_kl"]
    assert k1 > 0
    assert k10 > k1
    assert 40 < k10 / k1 < 250, k10 / k1


def test_kl_nonnegative(model, ids):
    r = evaluate(model, _scaled(model, 1.01), ids)
    assert r["kl"].min() >= -1e-6
    g = torch.Generator().manual_seed(3)
    a = torch.randn(200, 1000, generator=g) * 4
    b = a + 1e-3 * torch.randn(200, 1000, generator=g)
    m = token_metrics(
        torch.log_softmax(a, -1),
        torch.log_softmax(b, -1),
        torch.zeros(200, dtype=torch.long),
    )
    assert m["kl"].min() >= -1e-6


def test_kl_matches_rel_entr_asymmetric():
    g = torch.Generator().manual_seed(4)
    a = torch.randn(64, 500, generator=g) * 5  # peaked
    b = torch.randn(64, 500, generator=g) * 1  # flat
    lp, lq = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    p, q = lp.double().exp().numpy(), lq.double().exp().numpy()
    want = rel_entr(p, q).sum(-1)
    rev = rel_entr(q, p).sum(-1)
    assert np.all(
        np.abs(want - rev) > 0.1 * want
    )  # the pair is asymmetric, so a swap is visible
    got = token_metrics(lp, lq, torch.zeros(64, dtype=torch.long))["kl"].numpy()
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6)


def test_top1_known_agreement():
    n, V = 100, 50
    rng = np.random.default_rng(5)
    a = rng.normal(size=(n, V)).astype(np.float32)
    b = rng.normal(size=(n, V)).astype(np.float32)
    top = rng.integers(0, V, n)
    agree = np.zeros(n, bool)
    agree[rng.permutation(n)[:70]] = True
    for i in range(n):
        a[i, top[i]] = 10.0
        b[i, top[i] if agree[i] else (top[i] + 1) % V] = 10.0
    m = token_metrics(
        torch.log_softmax(torch.from_numpy(a), -1),
        torch.log_softmax(torch.from_numpy(b), -1),
        torch.zeros(n, dtype=torch.long),
    )
    assert m["flip"].numpy().tolist() == (~agree).tolist()
    assert int(m["flip"].sum()) == 30


def test_ce_matches_hf_loss(model, ids):
    """Ground truth: the model's own shifted cross-entropy (labels=input_ids), first token not scored."""
    r = evaluate(model, _scaled(model, 1.05), ids)
    x = torch.as_tensor(ids, dtype=torch.long)
    with torch.no_grad():
        hf = model(input_ids=x, labels=x).loss.item()
    assert r["ce_ref"].shape == (N, T - 1)
    assert float(r["ce_ref"].astype(np.float64).mean()) == pytest.approx(hf, rel=1e-5)
    np.testing.assert_array_equal(r["dce"], r["ce_q"] - r["ce_ref"])
    np.testing.assert_allclose(r["kl_seq"], r["kl"].astype(np.float64).mean(1))


def test_byte_identical_rerun(model, ids):
    q = _scaled(model, 1.05)
    r1, r2 = evaluate(model, q, ids), evaluate(model, q, ids)
    for k in ("kl", "flip", "dce", "ce_ref", "ce_q"):
        assert r1[k].tobytes() == r2[k].tobytes(), k


def test_refstore_matches_live(model, ids, tmp_path):
    q = _scaled(model, 1.10)
    live = evaluate(model, q, ids)
    store = RefStore.build(tmp_path / "ref", model, ids)
    st = evaluate(RefStore(tmp_path / "ref"), q, ids)
    np.testing.assert_array_equal(st["flip"], live["flip"])
    np.testing.assert_array_equal(st["ce_ref"], live["ce_ref"])
    np.testing.assert_array_equal(st["dce"], live["dce"])
    rel = (
        abs(st["summary"]["mean_kl"] - live["summary"]["mean_kl"])
        / live["summary"]["mean_kl"]
    )
    assert rel < 1e-3, rel
    np.testing.assert_allclose(st["kl_seq"], live["kl_seq"], rtol=5e-3)
    with pytest.raises(ValueError):
        evaluate(store, q, ids[::-1].copy())
    pre = evaluate_many(
        {"store": store, "live": model}, q, ids[:3]
    )  # a store prefix is accepted
    assert pre["store"]["kl"].tobytes() == st["kl"][:3].tobytes()
    assert pre["live"]["kl"].tobytes() == live["kl"][:3].tobytes()


def test_refstore_fp32_is_exact(model, ids, tmp_path):
    q = _scaled(model, 1.10)
    live = evaluate(model, q, ids)
    st = evaluate(
        RefStore.build(tmp_path / "ref32", model, ids, dtype="float32"), q, ids
    )
    for k in ("kl", "flip", "dce"):
        assert st[k].tobytes() == live[k].tobytes(), k


# ---- bootstrap ----------------------------------------------------------------------------------------------------


def _pairs(rng, m, effect=0.0, noise=0.05):
    """Correlated, skewed per-sequence values, like per-sequence KL of two near configurations: a shared lognormal
    base (SD 0.60) plus independent noise (SD 0.05) on each side; correlation about 0.99."""
    base = np.exp(0.5 * rng.normal(size=m))  # lognormal, mean exp(0.125)
    a = base * (1 + effect) + noise * rng.normal(size=m)
    b = base + noise * rng.normal(size=m)
    return a, b


TRUE_MEAN = np.exp(0.125)


def test_bootstrap_coverage():
    rng = np.random.default_rng(11)
    hit_d = hit_r = 0
    reps, m, eff = 100, 128, 0.05
    for k in range(reps):
        a, b = _pairs(rng, m, effect=eff)
        r = paired_bootstrap(a, b, n=2000, seed=k)
        true_d, true_r = eff * TRUE_MEAN, 1 + eff
        hit_d += r["diff_ci"][0] <= true_d <= r["diff_ci"][1]
        hit_r += r["ratio_ci"][0] <= true_r <= r["ratio_ci"][1]
    assert hit_d >= 93, hit_d
    assert hit_r >= 93, hit_r


def test_bootstrap_paired_width_and_power():
    """On correlated pairs, the paired CI width follows SD(a - b), not SD(a) and SD(b): narrow, and it detects a 2%
    effect that is invisible to an unpaired resampling."""
    rng = np.random.default_rng(12)
    widths, theory, excl = [], [], 0
    for k in range(50):
        a, b = _pairs(rng, 128, effect=0.02)
        r = paired_bootstrap(a, b, n=2000, seed=k)
        widths.append(r["diff_ci"][1] - r["diff_ci"][0])
        theory.append(2 * 1.96 * np.std(a - b, ddof=1) / np.sqrt(128))
        excl += r["diff_ci"][0] > 0
    ratio = np.median(np.array(widths) / np.array(theory))
    assert 0.85 < ratio < 1.15, ratio
    assert excl >= 45, excl


def test_bootstrap_shape_checks():
    with pytest.raises(ValueError):
        paired_bootstrap(np.ones(5), np.ones(6))
    r = paired_bootstrap(np.full(10, 2.0), np.full(10, 1.0))
    assert r["diff"] == 1.0 and r["diff_ci"] == [1.0, 1.0] and r["ratio"] == 2.0
