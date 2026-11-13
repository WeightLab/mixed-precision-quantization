"""Tests of mpq.baselines (llama.cpp, GPTQ, HQQ, AWQ-style scaling, Hadamard rotation) on SmolLM2-135M.

Run under the shared lock (the fp32 model is ~540 MB):
    flock /tmp/mpq_heavy.lock .venv/bin/python -m pytest tests/test_baselines.py

Mutants that make these tests fail (runs recorded in tests/MUTANTS.md):
- gptq: Cholesky of H^-1 taken lower instead of upper -> test_gptq_matches_naive_obs, test_gptq_beats_rtn
- gptq: no error feedback (both updates removed) -> test_gptq_matches_naive_obs, test_gptq_beats_rtn
- gptq: lazy batch update between blocks removed -> test_gptq_matches_naive_obs, test_gptq_beats_rtn
- gptq: group parameters taken at block starts instead of group starts -> test_gptq_identity_hessian_is_rtn,
  test_gptq_matches_naive_obs
  (test_gptq_identity_hessian_is_rtn does not catch the two mutants above it: with H = I the Cholesky factor is
  diagonal, so orientation and feedback do not matter; the naive-OBS test is the one that does)
- llamacpp: Q/K un-permutation removed -> test_gguf_roundtrip_bf16_smollm2
- llamacpp: bytes per tensor from n_elements * type_size (block size ignored) in tensor_types ->
  test_gguf_quantize_bpw_and_load
- hqq_wrap: fp16 rounding of scale/zero dropped -> test_hqq_decode_matches_counted_tensors
- hqq_wrap: nbits ignored (always 4) -> test_hqq_error_decreases_with_bits, test_hqq_decode_matches_counted_tensors
- llamacpp: un-permutation forced on for every arch -> test_gguf_roundtrip_bf16_tiny_qwen3
- awq_scale: 1/s not folded back -> test_awq_best_not_worse_than_rtn, test_awq_fold_into_norm_same_function
- awq_scale: exponent alpha + 0.5 instead of alpha (alpha = 0 no longer gives s = 1) -> test_awq_alpha0_is_rtn,
  test_awq_best_not_worse_than_rtn
- rotate: down_proj not rotated on its output side -> test_rotation_preserves_logits
- rotate: norm weights not folded -> test_rotation_preserves_logits
- rotate: v/o head rotation applied to v only -> test_rotation_preserves_logits
- rotate: rotate_hessian skips the 1/g scaling -> test_rotate_hessian_matches_recomputed
"""

from __future__ import annotations

import gc
import inspect
import itertools
import os
import shutil

import numpy as np
import pytest
import torch

from mpq.baselines import awq_scale, gptq, hqq_wrap, llamacpp, rotate

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
MODEL_REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
QWEN_REV = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"  # Qwen/Qwen3-0.6B-Base, tokenizer only
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "work", "test_baselines")
LAYERS = (0, 14, 29)
KINDS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
TESTED = [f"model.layers.{i}.{k}" for i in LAYERS for k in KINDS]

torch.set_num_threads(2)


# ------------------------------------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def model_dir():
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL_ID, revision=MODEL_REV, allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*"]
    )


@pytest.fixture(scope="module")
def tokenizer(model_dir):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir)


@pytest.fixture(scope="module")
def calib_ids(tokenizer):
    """8 x 256 token ids from repository text (deterministic for a given checkout; enough for these tests)."""
    text = ""
    for fn in (
        "research/literature_dense.md",
        "research/literature_moe.md",
        "research/methodology_review.md",
        "NORMS.md",
    ):
        with open(os.path.join(ROOT, fn), encoding="utf-8") as f:
            text += f.read() + "\n"
    ids = tokenizer(text)["input_ids"]
    n = 8 * 256
    assert len(ids) >= n, f"only {len(ids)} tokens of calibration text"
    return torch.tensor(ids[:n], dtype=torch.int64).reshape(8, 256)


@pytest.fixture(scope="module")
def model(model_dir):
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    m.eval()
    yield m
    del m
    gc.collect()


@pytest.fixture(scope="module")
def stats(model, calib_ids):
    return gptq.collect_input_stats(model, calib_ids, TESTED, batch=2)


def _weight(model, name):
    return model.get_submodule(name).weight.detach().clone()


# ------------------------------------------------------------------------------------------------------------ GPTQ


def test_gptq_identity_hessian_is_rtn():
    torch.manual_seed(0)
    W = torch.randn(48, 576) * 0.05  # 576 = 4 x 128 + 64: short last group
    for bits in (2, 3, 4, 8):
        for group in (64, 128):
            for sym in (False, True):
                Q = gptq.gptq(W, torch.eye(576), bits, group=group, sym=sym)
                assert torch.equal(Q, gptq.rtn(W, bits, group, sym)), (bits, group, sym)


def _naive_obs(W, H, bits, group, damp=0.01):
    """Sequential OBS quantization in column order with the explicit inverse (paper eqs. 2-3), ground truth."""
    W = W.to(torch.float64).clone()
    H = H.to(torch.float64).clone()
    H += damp * torch.mean(torch.diag(H)) * torch.eye(H.shape[0], dtype=H.dtype)
    Hi = torch.linalg.inv(H)
    Q = torch.zeros_like(W)
    for c in range(W.shape[1]):
        if c % group == 0:
            s, z = gptq.rtn_params(W[:, c : c + group], bits)
        q = gptq.quantize_with(W[:, c : c + 1], s, z, bits)[:, 0]
        Q[:, c] = q
        e = (W[:, c] - q) / Hi[c, c]
        W[:, c:] -= e[:, None] * Hi[c, c:][None]
        Hi = Hi - Hi[:, c : c + 1] @ Hi[c : c + 1, :] / Hi[c, c]
    return Q


def test_gptq_matches_naive_obs(model, stats):
    """GPTQ (Cholesky, lazy blocks) == explicit sequential OBS on a real H, block 128 and block 32."""
    name = "model.layers.14.self_attn.o_proj"
    W = _weight(model, name)[:32].to(torch.float64)  # 32 rows keep the naive loop fast
    H = stats[name]["H"]
    ref = _naive_obs(W, H, 3, 128)
    for block in (128, 32):
        Q = gptq.gptq(W, H, 3, group=128, block=block)
        mism = (Q != ref).double().mean().item()
        assert mism == 0.0, f"block {block}: {mism:.4%} of codes differ from the naive OBS"


def test_gptq_beats_rtn(model, stats):
    """tr(D H D^T) of GPTQ < RTN for every tested matrix at 2, 3, 4 bits."""
    worse = []
    for name in TESTED:
        W = _weight(model, name)
        H = stats[name]["H"]
        for bits in (2, 3, 4):
            eg = gptq.proxy_error(W, gptq.gptq(W, H, bits), H)
            er = gptq.proxy_error(W, gptq.rtn(W, bits), H)
            if not eg < er:
                worse.append((name, bits, eg, er))
    assert not worse, worse


def test_gptq_quantize_all_and_assemble(model, stats, tmp_path):
    names = TESTED[:2]
    sd = {n + ".weight": _weight(model, n) for n in names}
    hs = {n: stats[n]["H"] for n in names}
    man = gptq.quantize_all(sd, None, str(tmp_path), bits_list=(3, 4), hessians=hs)
    assert set(man["matrices"]) == set(names)
    plan = {names[0]: {"bits": 3, "group": 128}, names[1]: {"bits": 16, "group": 128}}
    out = gptq.assemble(sd, plan, str(tmp_path))
    assert torch.equal(out[names[0] + ".weight"], gptq.gptq(sd[names[0] + ".weight"], hs[names[0]], 3))
    assert torch.equal(out[names[1] + ".weight"], sd[names[1] + ".weight"])
    rows = np.full(sd[names[0] + ".weight"].shape[0], 4)
    rows[::3] = 3
    out = gptq.assemble(sd, {names[0]: {"bits": 4, "group": 128, "maps": {"row": rows}}}, str(tmp_path))
    W3 = gptq.gptq(sd[names[0] + ".weight"], hs[names[0]], 3)
    W4 = gptq.gptq(sd[names[0] + ".weight"], hs[names[0]], 4)
    exp = torch.where(torch.from_numpy(rows == 3)[:, None], W3, W4)
    assert torch.equal(out[names[0] + ".weight"], exp)


def test_gptq_vs_gptqmodel():
    try:
        import gptqmodel  # noqa: F401
    except ImportError:
        pytest.skip(
            "SKIP: GPTQModel not installed. gptqmodel 7.6.0 (PyPI sdist, checked 2026-10-19) pins numpy==2.2.6 "
            "and pulls torchao/maturin/datasets; installing it would downgrade numpy 2.5.4 in the shared venv. "
            "Ground truth used instead: test_gptq_matches_naive_obs (explicit OBS equations)"
        )
    pytest.fail("GPTQModel cross-check not written: install found, add the one-matrix comparison")


# ------------------------------------------------------------------------------------------------------------- HQQ


def test_hqq_error_decreases_with_bits(model):
    """On the first 128 rows of 6 matrices (HQQ is row-group independent; ~17 s per full 1536 x 576 matrix on CPU)."""
    for name in TESTED[::4]:
        W = _weight(model, name)[:128]
        errs = [float((hqq_wrap.quantize(W, b)["W"] - W).pow(2).mean()) for b in (2, 3, 4, 8)]
        assert all(a > b for a, b in itertools.pairwise(errs)), (name, errs)


def test_hqq_decode_matches_counted_tensors(model):
    from hqq.core.quantize import Quantizer

    W = _weight(model, TESTED[3])[:128]
    for b in (2, 3, 4, 8):
        r = hqq_wrap.quantize(W, b)
        n_groups = W.numel() // 128
        q = Quantizer.unpack[r["packing"]](r["W_q"], dtype=torch.float32)[:n_groups]
        dec = ((q - r["zero"].float()) * r["scale"].float()).reshape(W.shape)
        assert torch.equal(dec, r["W"]), b
        bits = r["W_q"].numel() * r["W_q"].element_size() * 8 + 16 * (r["scale"].numel() + r["zero"].numel())
        assert r["bits"] == bits and r["bpw"] == bits / W.numel()
        assert r["bpw"] >= b + 32 / 128


# ------------------------------------------------------------------------------------------------------------- AWQ


def test_awq_alpha0_is_rtn(model, stats):
    for name in TESTED[:7]:
        W = _weight(model, name)
        r = awq_scale.search(W, stats[name]["H"], stats[name]["mean_abs"], 3, grid=(0.0,))
        assert torch.equal(r["W"], gptq.rtn(W, 3)), name


def test_awq_best_not_worse_than_rtn(model, stats):
    """Best alpha's error <= RTN's; the reported error is that of the returned (folded-back) weights; the scaling
    helps (alpha > 0, error < RTN) on at least half of the tested matrices, and at alpha = 0.5 the error stays within
    3x RTN's on every one (without the fold-back it is orders of magnitude larger)."""
    helped = 0
    names = TESTED[::3]
    for name in names:
        W = _weight(model, name)
        H = stats[name]["H"]
        r = awq_scale.search(W, H, stats[name]["mean_abs"], 3)
        e = gptq.proxy_error(W, r["W"], H)
        assert e == pytest.approx(r["error"], rel=1e-9)
        assert e <= r["rtn_error"] * (1 + 1e-12), (name, e, r["rtn_error"])
        helped += r["alpha"] > 0 and e < r["rtn_error"]
        assert r["errors"][0.5] < 3 * r["rtn_error"], (name, r["errors"][0.5], r["rtn_error"])
    assert helped >= len(names) / 2, f"scaling helped on {helped} of {len(names)}"


def test_awq_fold_into_norm_same_function(model, stats):
    """Shared s for q/k/v folded into input_layernorm: same outputs as the folded-back W_hat."""
    L = "model.layers.14"
    names = [f"{L}.self_attn.{p}" for p in ("q_proj", "k_proj", "v_proj")]
    Ws = [_weight(model, n) for n in names]
    r = awq_scale.search(Ws, stats[names[0]]["H"], stats[names[0]]["mean_abs"], 3)
    assert r["alpha"] > 0, "test needs a non-trivial scale"
    norm = model.get_submodule(f"{L}.input_layernorm")
    g, Wq = awq_scale.fold_into_norm(norm.weight.detach(), Ws, r["s"], 3)
    torch.manual_seed(0)
    x = torch.randn(64, Ws[0].shape[1])
    xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
    for Wh, Wd in zip(r["W"], Wq):
        y_hat = (xn * norm.weight.detach()) @ Wh.T
        y_fold = (xn * g) @ Wd.T
        torch.testing.assert_close(y_fold, y_hat, rtol=1e-4, atol=1e-4)


# -------------------------------------------------------------------------------------------------------- rotation


def test_hadamard_orders():
    for n in (12, 36, 64, 576, 1024):
        H = rotate.hadamard(n).astype(np.float64)
        assert np.array_equal(H @ H.T, n * np.eye(n))
        assert set(np.unique(H)) == {-1.0, 1.0}


@pytest.fixture(scope="module")
def ref_logits(model, calib_ids):
    with torch.no_grad():
        return model(input_ids=calib_ids[:2, :64]).logits


def _rotated_model(model, **kw):
    from transformers import AutoModelForCausalLM

    sd = {k: v for k, v in model.state_dict().items()}
    rot = rotate.rotate(sd, model.config, **kw)
    cfg = rotate.rotated_config(model.config)
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    m.load_state_dict(rot["state_dict"], assign=True, strict=True)
    ref_buffers = dict(model.named_buffers())
    for name, buf in list(m.named_buffers()):  # non-persistent buffers (RoPE inv_freq) are not in the state dict
        if buf.is_meta:
            mod, _, attr = name.rpartition(".")
            m.get_submodule(mod).register_buffer(attr, ref_buffers[name].clone(), persistent=False)
    m.eval()
    return m, rot


def test_rotation_preserves_logits(model, calib_ids, ref_logits):
    m, _ = _rotated_model(model, seed=1)
    assert m.lm_head.weight.data_ptr() != m.model.embed_tokens.weight.data_ptr()
    with torch.no_grad():
        out = m(input_ids=calib_ids[:2, :64]).logits
    err = (out - ref_logits).abs().max().item()
    scale = ref_logits.abs().max().item()
    assert err < 1e-4 * scale, f"max |dlogit| {err:.3e} (max |logit| {scale:.1f})"
    del m
    gc.collect()


def test_rotate_hessian_matches_recomputed(model, calib_ids, stats):
    names = [f"model.layers.14.{k}" for k in KINDS]
    m, rot = _rotated_model(model, seed=1)
    st = gptq.collect_input_stats(m, calib_ids[:4], names, batch=2)
    orig = gptq.collect_input_stats(model, calib_ids[:4], names, batch=2)
    for n in names:
        Hr = rotate.rotate_hessian(orig[n]["H"], n, rot, model.config)
        torch.testing.assert_close(Hr, st[n]["H"], rtol=1e-4, atol=1e-5 * st[n]["H"].abs().max().item())
    del m
    gc.collect()


def test_quantize_rotated_rtn_runs(model):
    sd = {k: v for k, v in model.state_dict().items()}
    rot = rotate.rotate(sd, model.config, seed=1)
    q = rotate.quantize_rotated(rot["state_dict"], 4)
    k = "model.layers.0.mlp.down_proj.weight"
    assert torch.equal(q[k], gptq.rtn(rot["state_dict"][k], 4))
    assert torch.equal(q["lm_head.weight"], rot["state_dict"]["lm_head.weight"])


# ------------------------------------------------------------------------------------------------------- llama.cpp

needs_llamacpp = pytest.mark.skipif(
    not llamacpp.available(), reason="SKIP: llama.cpp not built (run scripts/build_llamacpp.sh)"
)


@pytest.fixture(scope="module")
def bf16_gguf(model_dir):
    os.makedirs(WORK, exist_ok=True)
    path = os.path.join(WORK, "smollm2-135m-bf16.gguf")
    if not os.path.exists(path):
        llamacpp.convert_hf(model_dir, path, "bf16", log=os.path.join(WORK, "convert.log"))
    return path


@needs_llamacpp
def test_gguf_roundtrip_bf16_smollm2(model_dir, bf16_gguf):
    from safetensors.torch import load_file

    keys = llamacpp.hf_keys_from_dir(model_dir)
    sd = llamacpp.load_state_dict(bf16_gguf, keys)
    ref = load_file(os.path.join(model_dir, "model.safetensors"))
    assert set(sd) == set(ref)
    bad = [k for k in ref if not torch.equal(sd[k], ref[k].to(torch.float32))]
    assert not bad, bad[:5]


@needs_llamacpp
def test_gguf_roundtrip_bf16_tiny_qwen3(tmp_path):
    """A random 2-layer Qwen3 (same converter path as Qwen3-0.6B-Base): BF16 GGUF -> bit-identical HF weights."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    tok_dir = snapshot_download(
        "Qwen/Qwen3-0.6B-Base", revision=QWEN_REV, allow_patterns=["tokenizer*", "vocab.json", "merges.txt"]
    )
    tok = AutoTokenizer.from_pretrained(tok_dir)
    cfg = Qwen3Config(
        vocab_size=len(tok),
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
        max_position_embeddings=512,
    )
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n:
                p.copy_(1 + 0.1 * torch.randn_like(p))
    d = tmp_path / "tiny-qwen3"
    m.save_pretrained(d)
    tok.save_pretrained(d)
    out = str(tmp_path / "tiny.gguf")
    llamacpp.convert_hf(str(d), out, "bf16", log=str(tmp_path / "convert.log"))
    ref = load_file(str(d / "model.safetensors"))
    sd = llamacpp.load_state_dict(out, list(ref))
    bad = [k for k in ref if not torch.equal(sd[k], ref[k].to(torch.float32))]
    assert not bad, bad[:5]
    # iter_state_dict: lazy (a generator, one tensor at a time) and the same tensors; a tied lm_head is not yielded
    it = llamacpp.iter_state_dict(out, list(ref))
    assert inspect.isgenerator(it)
    got = dict(it)
    assert set(got) == set(ref) - {"lm_head.weight"} and all(torch.equal(got[k], sd[k]) for k in got)
    with pytest.raises(KeyError):
        dict(llamacpp.iter_state_dict(out, [*ref, "model.layers.9.mlp.up_proj.weight"]))


@needs_llamacpp
def test_gguf_quantize_bpw_and_load(model_dir, bf16_gguf, tokenizer, calib_ids, model, ref_logits):
    from gguf import GGML_QUANT_SIZES, GGMLQuantizationType

    text = os.path.join(WORK, "calib.txt")
    llamacpp.write_imatrix_text(calib_ids.numpy(), tokenizer, text)
    imat = os.path.join(WORK, "imatrix.gguf")
    log = os.path.join(WORK, "llamacpp.log")
    llamacpp.imatrix(bf16_gguf, text, imat, ctx=256, chunks=8, log=log)
    files = llamacpp.quantize_many(bf16_gguf, WORK, ["Q8_0", "Q4_K_M"], log=log)
    files_im = llamacpp.quantize_many(bf16_gguf, WORK, ["Q4_K_M"], imatrix_path=imat, log=log)
    files_pure = llamacpp.quantize_many(bf16_gguf, WORK, ["Q4_K_M"], pure=True, log=log)
    keys = llamacpp.hf_keys_from_dir(model_dir)
    import gguf

    state_shapes = {t.name: int(t.shape[0]) for t in gguf.GGUFReader(bf16_gguf).tensors}  # ne0 = row length
    kl = {}
    deq = {}
    for tag, path in (
        ("Q8_0", files["Q8_0"]),
        ("Q4_K_M", files["Q4_K_M"]),
        ("Q4_K_M-imat", files_im["Q4_K_M"]),
        ("Q4_K_M-pure", files_pure["Q4_K_M"]),
    ):
        tt = llamacpp.tensor_types(path)
        for name, v in tt.items():
            assert v["n_bytes"] == v["n_bytes_from_type"], (tag, name)
        assert tt["token_embd.weight"]["type"] == "Q8_0"
        b = llamacpp.bpw(path)
        assert b["tensor_bytes"] < b["bytes"]
        # independent count: elements per type x bits per element of that type (gguf.GGML_QUANT_SIZES)
        bits = 0
        for t, d in b["by_type"].items():
            bs, ts = GGML_QUANT_SIZES[GGMLQuantizationType[t]]
            bits += d["n"] * 8 * ts / bs
        assert bits / 8 == b["tensor_bytes"]
        emb_bits = sum(8 * v["n_bytes_from_type"] for k, v in tt.items() if k in llamacpp.EMBEDDING_TENSORS)
        assert b["bpw_nonemb"] == pytest.approx((bits - emb_bits) / b["n_nonemb"], rel=1e-12)
        if tag == "Q8_0":
            two_d = [v["type"] for k, v in tt.items() if k.endswith(".weight") and "norm" not in k]
            assert set(two_d) == {"Q8_0"}
            assert 8.5 < b["bpw_nonemb"] < 8.6  # Q8_0 is 8.5 bits/weight; the F32 norms add a little
        if tag == "Q4_K_M-pure":
            # --pure: Q4_K everywhere it fits; rows of 576 (not a multiple of 256) fall back to Q5_0 (llama-quantize
            # warns "not divisible by 256 ... falling back to q5_0"), which on SmolLM2 is every tensor but ffn_down.
            for k, v in tt.items():
                if "norm" in k or k in llamacpp.EMBEDDING_TENSORS:
                    continue
                ncols = state_shapes[k]
                assert v["type"] == ("Q4_K" if ncols % 256 == 0 else "Q5_0"), (k, v["type"], ncols)
        sd = llamacpp.load_state_dict(path, keys)
        deq[tag] = sd["model.layers.0.mlp.down_proj.weight"]
        state = model.state_dict()
        backup = {k: v.clone() for k, v in state.items()}
        model.load_state_dict(sd, strict=False)
        with torch.no_grad():
            lq = model(input_ids=calib_ids[:2, :64]).logits
        model.load_state_dict(backup)
        p = torch.log_softmax(ref_logits.double(), -1)
        q = torch.log_softmax(lq.double(), -1)
        kl[tag] = float((p.exp() * (p - q)).sum(-1)[:, 1:].mean())
    assert 0 < kl["Q8_0"] < kl["Q4_K_M"], kl
    # the imatrix changes the quantized values (same types): ffn_down of layer 0 is Q4_K/Q6_K in both files
    assert not torch.equal(deq["Q4_K_M"], deq["Q4_K_M-imat"])
    with open(os.path.join(WORK, "kl_smoke.txt"), "w") as f:
        f.write(repr(kl) + "\n")


def teardown_module(_m):
    if os.environ.get("MPQ_KEEP_WORK") != "1" and os.path.isdir(WORK):
        shutil.rmtree(WORK, ignore_errors=True)
