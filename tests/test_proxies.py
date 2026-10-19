"""Tests of mpq/proxies.py (sensitivity proxies and input-side Hessians).

Mutants that make these tests fail (runs recorded in tests/MUTANTS.md):
- M-P1 output hook: the accumulator uses the module output instead of its input -> test_hook_hessian_equals_explicit.
- M-P2 identity H: p1_units uses H = I -> test_planted_outlier_channel (P1's ranking becomes P3's).
- M-P3 row axis: per-row scores summed over the wrong axis -> test_row_scores_isolated.
- M-P4 dropped delta factor: rows = (delta H).sum(1) -> test_row_sum_equals_matrix_p1.
- M-P5 k mapped to o: the sharing map sends k_proj to o_proj's input -> test_shared_input_mapping.
- M-P6 empirical Fisher: labels are the data tokens instead of samples from the model -> test_fisher_finite_difference.
- M-P7 wrong bit width: rtn_dequant quantizes at bits + 1 -> test_delta_is_mpq_quant_error.
"""

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from mpq import proxies as P

torch.manual_seed(0)


def toy_model(dtype=torch.float32):
    cfg = LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=True)
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg).to(dtype).eval()
    return m, cfg


def explicit_inputs(model, ids):
    """Inputs of every decoder linear in one ordinary full-model forward (independent of the layer-by-layer path)."""
    xs, hs = {}, []
    prefix, layers = P.find_layers(model)
    for li, layer in enumerate(layers):
        for n, m in P.linear_modules(layer).items():
            name = f"{prefix}.{li}.{n}"

            def hook(mod, args, name=name):
                xs.setdefault(name, []).append(args[0].detach().reshape(-1, args[0].shape[-1]).double())

            hs.append(m.register_forward_pre_hook(hook))
    with torch.no_grad():
        for s in range(ids.shape[0]):  # one sequence at a time: a different batching from the tested path
            model(input_ids=ids[s : s + 1], use_cache=False)
    for h in hs:
        h.remove()
    return {k: torch.cat(v) for k, v in xs.items()}


def run_collect(model, ids, **kw):
    got = {}

    def on_layer(li, lprefix, layer, H, lmap, n_tokens):
        for m, lead in lmap.items():
            got[m] = H[lead].double().clone()

    lmap, n = P.collect_hessians(model, ids, on_layer=on_layer, log=lambda *_: None, **kw)
    return got, lmap, n


IDS = torch.randint(0, 97, (5, 12), generator=torch.Generator().manual_seed(1))


def test_hook_hessian_equals_explicit():
    model, _ = toy_model()
    got, _, n = run_collect(model, IDS, batch=2)
    X = explicit_inputs(model, IDS)
    assert n == IDS.numel()
    assert set(got) == set(X) and len(X) == 14
    for m, x in X.items():
        ref = x.T @ x / x.shape[0]
        assert got[m].shape == ref.shape, m
        torch.testing.assert_close(got[m], ref, rtol=1e-5, atol=1e-7, msg=m)


def test_shared_input_mapping():
    model, _ = toy_model()
    got, lmap, _ = run_collect(model, IDS, batch=3)
    X = explicit_inputs(model, IDS)
    for li in range(2):
        p = f"model.layers.{li}."
        a, mlp = p + "self_attn.", p + "mlp."
        assert lmap[a + "q_proj"] == lmap[a + "k_proj"] == lmap[a + "v_proj"] == a + "q_proj"
        assert lmap[mlp + "gate_proj"] == lmap[mlp + "up_proj"] == mlp + "gate_proj"
        assert lmap[a + "o_proj"] == a + "o_proj" and lmap[mlp + "down_proj"] == mlp + "down_proj"
    # every matrix's mapped H is the H of its own input (ground truth from the explicit forward)
    for m, x in X.items():
        torch.testing.assert_close(got[m], x.T @ x / x.shape[0], rtol=1e-5, atol=1e-7, msg=m)


def test_background_quantizes_upstream_only():
    """With a 2-bit background, layer 0's q/k/v input (the embedding, before any linear) is unchanged and o's changes."""
    model, _ = toy_model()
    ref, _, _ = run_collect(model, IDS)
    bgH, _, _ = run_collect(model, IDS, background_bits=2)
    torch.testing.assert_close(bgH["model.layers.0.self_attn.q_proj"], ref["model.layers.0.self_attn.q_proj"])
    assert not torch.allclose(bgH["model.layers.0.self_attn.o_proj"], ref["model.layers.0.self_attn.o_proj"])
    assert not torch.allclose(bgH["model.layers.1.self_attn.q_proj"], ref["model.layers.1.self_attn.q_proj"])


def test_bf16_forward_close_to_fp32():
    model, _ = toy_model(torch.bfloat16)
    h32, _, _ = run_collect(model, IDS, dtype=torch.float32)
    h16, _, _ = run_collect(model, IDS, dtype=torch.bfloat16)
    for m in h32:
        rel = (h16[m] - h32[m]).norm() / h32[m].norm()
        assert 0 < rel < 0.05, (m, float(rel))


def _hessian(n_tok, d, outlier=None, scale=50.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n_tok, d, generator=g)
    if outlier is not None:
        x[:, outlier] *= scale
    return x.T @ x / n_tok


def test_planted_outlier_channel():
    g = torch.Generator().manual_seed(2)
    w = torch.randn(64, 256, generator=g) * 0.02
    w[:, 5] *= 4  # a large-weight column: P3 should not see channel 17 as special
    H = _hessian(2000, 256, outlier=17)
    r = P.matrix_proxies(w, H, "model.layers.0.mlp.up_proj", None, bits=(3,))
    p1c = np.array(r["p1"]["units"]["col"])
    p3c = np.array(r["p3"]["units"]["col"])
    assert int(np.argmax(p1c)) == 17
    assert int(np.argmax(p3c)) != 17
    assert int(np.argsort(-p3c).tolist().index(17)) > 5  # not near the top under P3 either
    # matrix level: A (outlier input, small weights) vs B (no outlier, larger weights)
    wb = torch.randn(64, 256, generator=g) * 0.04
    Hb = _hessian(2000, 256, seed=3)
    ra = P.matrix_proxies(w, H, "a.up_proj", None, bits=(3,))
    rb = P.matrix_proxies(wb, Hb, "b.up_proj", None, bits=(3,))
    assert ra["p1"]["b3"] > rb["p1"]["b3"] and ra["p3"]["b3"] < rb["p3"]["b3"]


def test_row_sum_equals_matrix_p1():
    g = torch.Generator().manual_seed(4)
    w = torch.randn(48, 200, generator=g)
    H = _hessian(500, 200, outlier=3, scale=5.0)
    for b in (2, 3, 4):
        delta = P.rtn_dequant(w, b) - w
        total, units = P.p1_units(delta, H, "down_proj", None)
        ref = float(torch.sum(H.double() * (delta.double().T @ delta.double())))  # trace(delta H delta^T) via Gram
        assert abs(float(units["row"].sum()) - ref) <= 1e-6 * abs(ref)
        assert abs(total - ref) <= 1e-6 * abs(ref)
        assert abs(float(units["col_split"].sum()) - ref) <= 1e-6 * abs(ref)


def _p1_of(delta, H):
    return float(torch.sum((delta.double() @ H.double()) * delta.double()))


def test_row_scores_isolated():
    """Each unit score equals P1 with only that unit's error kept (definition in the module docstring)."""
    g = torch.Generator().manual_seed(5)
    geo = {"n_heads": 4, "n_kv": 2, "head_dim": 8, "rep": 2}
    w = torch.randn(32, 32, generator=g)
    H = _hessian(300, 32, outlier=7, scale=4.0)
    delta = P.rtn_dequant(w, 3, 16) - w
    for mtype in ("q_proj", "o_proj", "down_proj", "gate_proj"):
        _, u = P.p1_units(delta, H, mtype, geo)
        for i in (0, 9, 31):
            d = torch.zeros_like(delta)
            d[i] = delta[i]
            assert abs(float(u["row"][i]) - _p1_of(d, H)) <= 1e-6 * _p1_of(d, H)
            d = torch.zeros_like(delta)
            d[:, i] = delta[:, i]
            assert abs(float(u["col"][i]) - _p1_of(d, H)) <= 1e-6 * _p1_of(d, H)
        for gi in range(2):
            d = torch.zeros_like(delta)
            if mtype == "q_proj":
                d[gi * 16 : (gi + 1) * 16] = delta[gi * 16 : (gi + 1) * 16]
            elif mtype == "o_proj":
                d[:, gi * 16 : (gi + 1) * 16] = delta[:, gi * 16 : (gi + 1) * 16]
            if mtype in ("q_proj", "o_proj"):
                assert abs(float(u["kvgroup"][gi]) - _p1_of(d, H)) <= 1e-6 * _p1_of(d, H)
        if mtype == "down_proj":
            assert torch.equal(u["hidden"], u["col"])
        if mtype == "gate_proj":
            assert torch.equal(u["hidden"], u["row"])


def test_kvgroup_k_rows():
    geo = {"n_heads": 4, "n_kv": 2, "head_dim": 8, "rep": 2}
    w = torch.randn(16, 32, generator=torch.Generator().manual_seed(6))
    H = _hessian(300, 32)
    delta = P.rtn_dequant(w, 2, 16) - w
    _, u = P.p1_units(delta, H, "k_proj", geo)
    for gi in range(2):
        d = torch.zeros_like(delta)
        d[gi * 8 : (gi + 1) * 8] = delta[gi * 8 : (gi + 1) * 8]
        assert abs(float(u["kvgroup"][gi]) - _p1_of(d, H)) <= 1e-6 * _p1_of(d, H)


def test_delta_is_mpq_quant_error():
    """delta used by the proxies is exactly mpq.quant.rtn(W) - W (the weights the harness evaluates), per bit width."""
    from mpq import quant

    w = torch.randn(16, 300, generator=torch.Generator().manual_seed(7))  # 300 = 2 full groups + a partial one
    for b in (2, 3, 4):
        r = P.matrix_proxies(w, None, "x.up_proj", None, bits=(b,))
        d = torch.from_numpy(quant.rtn(w.numpy(), b, 128)).double() - w.double()
        ukey = "units" if b == 3 else f"units_b{b}"
        np.testing.assert_allclose(r["p3"][ukey]["row"], (d**2).sum(1).numpy(), rtol=1e-6)
    assert torch.equal(P.rtn_dequant(w, 16), w)


def test_controls_and_layer_units():
    p1 = {
        "model.layers.0.mlp.gate_proj": {"b2": 4.0, "b3": 2.0, "b4": 1.0, "params": 10, "units": {"hidden": [1, 1]}},
        "model.layers.0.mlp.up_proj": {"b2": 2.0, "b3": 1.0, "b4": 0.5, "params": 10, "units": {"hidden": [0.5, 0.5]}},
        "model.layers.0.mlp.down_proj": {"b2": 1.0, "b3": 1.0, "b4": 1.0, "params": 20, "units": {"hidden": [2, 0]}},
        "model.layers.1.mlp.gate_proj": {"b2": 8.0, "b3": 4.0, "b4": 2.0, "params": 10, "units": {"hidden": [3, 1]}},
    }
    params, tm = P.control_proxies(p1)
    assert params["model.layers.0.mlp.down_proj"]["b3"] == 20.0
    assert tm["model.layers.0.mlp.gate_proj"]["b3"] == tm["model.layers.1.mlp.gate_proj"]["b3"] == 3.0
    assert tm["model.layers.0.mlp.up_proj"]["b2"] == 2.0
    lu = P.layer_units(p1, "hidden")
    assert lu["model.layers.0"] == [3.5, 1.5] and lu["model.layers.1"] == [3.0, 1.0]


def test_hessian_files_roundtrip(tmp_path):
    model, _ = toy_model()
    saved = {}

    def on_layer(li, lprefix, layer, H, lmap, n_tokens):
        P.save_hessians(tmp_path, H, lmap)
        saved.update({m: H[lead].clone() for m, lead in lmap.items()})

    P.collect_hessians(model, IDS, on_layer=on_layer, log=lambda *_: None)
    assert len(list(tmp_path.glob("*.npy"))) == 2 * 4  # 4 distinct inputs per layer: qkv, o, gate/up, down
    for m, h in saved.items():
        np.testing.assert_array_equal(P.load_hessian(tmp_path, m), h.numpy())


def test_fisher_finite_difference():
    """F_ij = mean over sequences of g_ij^2, g = grad of the sampled-label loss; g checked by central differences."""
    model, _ = toy_model()
    ids = IDS[:2]
    F = P.fisher_diagonal(model, ids, seed=11, log=lambda *_: None)
    # re-create the same sampled labels (same generator, same order of draws)
    gen = torch.Generator().manual_seed(11)
    labels = []
    with torch.no_grad():
        for s in range(ids.shape[0]):
            lg = model(input_ids=ids[s : s + 1], use_cache=False).logits[0].float()
            labels.append(torch.multinomial(torch.softmax(lg, -1), 1, generator=gen)[:, 0])
    import copy

    m64 = copy.deepcopy(model).double()
    W = m64.model.layers[1].mlp.down_proj.weight
    name = "model.layers.1.mlp.down_proj"
    eps = 1e-3
    for i, j in [(0, 0), (5, 17), (31, 47)]:
        g2 = []
        for s in range(ids.shape[0]):
            vals = []
            for sign in (1, -1):
                with torch.no_grad():
                    W[i, j] += sign * eps
                    lg = m64(input_ids=ids[s : s + 1], use_cache=False).logits[0]
                    vals.append(float(torch.nn.functional.cross_entropy(lg, labels[s], reduction="sum")))
                    W[i, j] -= sign * eps
            g2.append(((vals[0] - vals[1]) / (2 * eps)) ** 2)
        ref = float(np.mean(g2))
        assert abs(float(F[name][i, j]) - ref) <= 2e-2 * ref + 1e-8, (i, j, float(F[name][i, j]), ref)


def test_fisher_refused_when_estimate_too_large():
    need = P.fisher_estimate_bytes(10**12, 10**12, 512, 50000, 1024, 28)
    assert need > P.mem_available_bytes()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
