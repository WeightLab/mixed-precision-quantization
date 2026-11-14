"""scripts/qat_blockwise.py on other architectures (session AX): tiny random Llama (attn_q/attn_k rows permuted in the
GGUF) and Qwen2 (q/k/v biases) models, their linears written as Q8_0 GGUF tensors the way convert_hf_to_gguf.py orders
them; one tuning run of every block on the CPU.

Checks: the student at initialisation reproduces the BF16 block closely (block MSE far below what a wrong row order
or a dropped bias gives); the saved tensors are in HF row order and equal the GGUF tensors read back by the harness's
loader (which undoes the permutation); a model stored in bf16 gives the same numbers as the same values in fp32.

Mutants (tests/MUTANTS.md, M-AX1..M-AX3):
- M-AX1: ``FakeLinear.hf_weight`` does not undo the permutation; test_student_matches_teacher[llama] fails.
- M-AX2: ``FakeLinear.forward`` drops the bias; test_student_matches_teacher[qwen2] fails.
- M-AX3: blocks run in the checkpoint dtype (no fp32 cast); test_bf16_equals_fp32 fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qat_blockwise as qb

from mpq.baselines import llamacpp as lc

ARCHS = {
    "llama": {"cls": "LlamaForCausalLM", "cfg": "LlamaConfig", "extra": {}},
    "qwen2": {"cls": "Qwen2ForCausalLM", "cfg": "Qwen2Config", "extra": {}},
}


def tiny(arch: str, d: Path, dtype) -> Path:
    torch.manual_seed(0)
    cfg = getattr(transformers, ARCHS[arch]["cfg"])(
        vocab_size=49152,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        max_position_embeddings=1024,
    )
    m = getattr(transformers, ARCHS[arch]["cls"])(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("bias"):
                p.normal_(0, 0.5)  # biases large enough that dropping one shows
            elif "norm" in n:
                p.uniform_(0.5, 1.5)
            else:
                p.normal_(0, 0.05)
    m = m.to(torch.bfloat16).to(dtype)  # the same bf16 values in either dtype
    m.save_pretrained(d)
    return d


def write_gguf(arch: str, md: Path, out: Path) -> None:
    """Every linear as a Q8_0 tensor, q/k rows permuted for llama (convert_hf_to_gguf.py's LlamaModel.permute)."""
    import gguf
    from gguf.quants import quantize

    m = transformers.AutoModelForCausalLM.from_pretrained(md, dtype=torch.float32)
    c = m.config
    enum = next(k for k, v in gguf.MODEL_ARCH_NAMES.items() if v == arch)
    tmap = gguf.get_tensor_name_map(enum, c.num_hidden_layers)
    w = gguf.GGUFWriter(str(out), arch)
    w.add_block_count(c.num_hidden_layers)
    w.add_head_count(c.num_attention_heads)
    w.add_head_count_kv(c.num_key_value_heads)
    for k, v in m.state_dict().items():
        if not (k.endswith(".weight") and k.split(".")[-2] in qb.LINEAR_SUFFIXES):
            continue
        x = v.numpy()
        if arch in lc.PERMUTED_ARCHS and k.split(".")[-2] in ("q_proj", "k_proj"):
            x = lc._permute(
                x, c.num_attention_heads if "q_proj" in k else c.num_key_value_heads
            )
        name = tmap.get_name(k, try_suffixes=(".weight",))
        w.add_tensor(
            name,
            quantize(x, gguf.GGMLQuantizationType.Q8_0),
            raw_dtype=gguf.GGMLQuantizationType.Q8_0,
        )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def run(md: Path, g: Path, out: Path, epochs: int = 1, extra: tuple = ()) -> list[dict]:
    argv = sys.argv
    sys.argv = [
        "qat_blockwise.py",
        "--gguf", str(g),
        "--save-dir", str(out / "save"),
        "--out", str(out / "rec"),
        "--blocks", "0-1",
        "--epochs", str(epochs),
        "--train-seqs", "4",
        "--val-seqs", "2",
        "--tune-types", "Q8_0",
        "--calib", "C1",
        "--data-tag", "smollm2-135m",
        "--model", str(md),
        "--device", "cpu",
        *extra,
    ]  # fmt: skip
    try:
        qb.main()
    finally:
        sys.argv = argv
    return [
        json.loads(x) for x in (out / "rec" / "blocks.jsonl").read_text().splitlines()
    ]


@pytest.fixture(scope="module", params=list(ARCHS))
def tuned(request, tmp_path_factory):
    arch = request.param
    d = tmp_path_factory.mktemp(arch)
    md = tiny(arch, d / "model", torch.bfloat16)
    write_gguf(arch, md, d / "m.gguf")
    return arch, md, d, run(md, d / "m.gguf", d / "run")


def test_permute_inverse():
    w = np.arange(8 * 3, dtype=np.float32).reshape(8, 3)
    for h in (1, 2):
        assert np.array_equal(lc._unpermute(lc._permute(w, h), h), w)
        t = torch.from_numpy(w)
        assert torch.equal(qb.permute_rows(t, h), torch.from_numpy(lc._permute(w, h)))
        assert torch.equal(qb.unpermute_rows(qb.permute_rows(t, h), h), t)
    assert not np.array_equal(lc._permute(w, 2), w)


def test_student_matches_teacher(tuned):
    _arch, _md, _d, recs = tuned
    # Q8_0 of N(0, 0.05) weights: the block output differs from BF16 by rounding only. Measured 2026-11-10: 4.3e-5 and
    # 2.0e-4 (llama blocks 0, 1); without the unpermutation (M-AX1) 0.30 and 0.12; without the bias (M-AX2, qwen2) 1.35
    # and 0.59.
    for r in recs:
        assert r["tuned"] == 7 and r["val_mse_before"] < 1e-3, r


def test_saved_tensors_hf_order(tuned):
    _arch, md, d, _recs = tuned
    import gguf

    sd = lc.load_state_dict(
        str(d / "m.gguf"),
        [
            k
            for k in lc.hf_keys_from_dir(str(md))
            if "layers" in k and "proj.weight" in k
        ],
    )
    ref = transformers.AutoModelForCausalLM.from_pretrained(
        md, dtype=torch.float32
    ).state_dict()
    for k in sd:
        m = k.removesuffix(".weight")
        saved = np.load(d / "run" / "save" / f"{m}.npy")
        assert saved.shape == tuple(ref[k].shape)
        # tuned for one epoch at lr 1e-5: still within Q8_0 rounding of the HF weight, in HF order
        assert np.abs(saved - ref[k].numpy()).max() < 0.05 * 2 / 127 + 1e-3, k
        blocks = np.load(d / "run" / "save" / f"{m}.kblocks.npy")
        assert blocks.dtype == np.uint8
    del gguf


def test_bf16_equals_fp32(tuned, tmp_path):
    arch, _md, d, recs = tuned
    if arch != "llama":
        pytest.skip("one architecture is enough")
    m32 = tiny(arch, tmp_path / "m32", torch.float32)
    r32 = run(m32, d / "m.gguf", tmp_path / "run32", epochs=0)
    # block 0 only: block 1's input is the tuned block 0's output in the 1-epoch run
    assert r32[0]["val_mse_before"] == recs[0]["val_mse_before"]


def test_checkpoint_same_result(tuned, tmp_path):
    """--checkpoint on recomputes the quantizer in backward: the same tuning, value for value (CPU)."""
    arch, md, d, _recs = tuned
    if arch != "llama":
        pytest.skip("one architecture is enough")
    r_on = run(md, d / "m.gguf", tmp_path / "on", extra=("--checkpoint", "on"))
    r_off = run(md, d / "m.gguf", tmp_path / "off", extra=("--checkpoint", "off"))
    assert [r["checkpoint"] for r in r_on] == [True, True] and not any(
        r["checkpoint"] for r in r_off
    )
    keys = (
        "val_mse_before",
        "val_mse_after",
        "train_loss_last_epoch_mean",
        "codes_changed",
    )
    assert [[r[k] for k in keys] for r in r_on] == [[r[k] for k in keys] for r in r_off]
    for m in (tmp_path / "on" / "save").glob("*.kblocks.npy"):
        assert np.array_equal(
            np.load(m), np.load(tmp_path / "off" / "save" / m.name)
        ), m.name


def saved_bytes(lin, x) -> int:
    """Bytes autograd keeps for the backward pass of one forward of lin."""
    tot = 0

    def pack(t):
        nonlocal tot
        tot += t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        lin(x).sum()
    return tot


def test_checkpoint_saves_memory():
    """With checkpoint the quantizer's intermediates are not kept (M-AX4: hf_weight ignores the flag)."""
    from mpq import kquant as kq

    torch.manual_seed(0)
    w = torch.randn(64, 256) * 0.05
    import gguf
    from gguf.quants import quantize

    blocks = quantize(w.numpy(), gguf.GGMLQuantizationType.Q8_0).reshape(
        -1, kq.Q8_0Fake.BYTES
    )
    x = torch.randn(4, 256)
    on = saved_bytes(qb.FakeLinear(kq.Q8_0Fake(w, blocks), checkpoint=True), x)
    off = saved_bytes(qb.FakeLinear(kq.Q8_0Fake(w, blocks), checkpoint=False), x)
    assert on < off / 2, (on, off)


def test_last_epoch_mean():
    """ceil(n_tr / batch) steps per epoch. Mutant (2026-11-14): n_tr // batch (the old window): fails at 5 / 2."""
    losses = [9.0, 9.0, 9.0, 1.0, 2.0, 3.0]  # two epochs of 3 steps (5 sequences, batch 2)
    assert qb.last_epoch_mean(losses, 5, 2) == 2.0
    assert qb.last_epoch_mean(losses[:4], 4, 2) == 5.0 and qb.last_epoch_mean([], 4, 2) is None
