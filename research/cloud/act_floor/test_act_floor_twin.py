"""Tests for act_floor_twin.py (NORMS 5.1, 5.3). Ground truth is ggml itself: ggml_roundtrip.c
quantizes values with ggml's quantizer and dequantizes them with ggml's to_float; gguf-py's
dequantization, and the twin written from those bytes, must match it bit for bit.

Needs LLAMA_DIR (a llama.cpp b11727 build) and gguf-py on PYTHONPATH; without LLAMA_DIR the tests
fail (a missing input is a failure, NORMS 5.2).
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from act_floor_twin import twin

HERE = Path(__file__).resolve().parent
TYPES = ("Q8_0", "Q6_K", "Q5_K", "Q4_K")


def ggml_roundtrip(kind, x, d):
    """(quantized bytes, ggml's dequantization) of x (rows, 256) with ggml_roundtrip.c."""
    llama = os.environ["LLAMA_DIR"]
    exe = Path(d, "rt")
    if not exe.exists():
        subprocess.run(
            [
                "gcc",
                "-O2",
                f"-I{llama}/ggml/include",
                str(HERE / "ggml_roundtrip.c"),
                f"-L{llama}/build/bin",
                "-lggml-cpu",
                "-lggml-base",
                "-lggml",
                f"-Wl,-rpath,{llama}/build/bin",
                "-o",
                str(exe),
            ],
            check=True,
        )
    src, q, y = Path(d, "x.f32"), Path(d, "q.bin"), Path(d, "y.f32")
    x.astype(np.float32).tofile(src)
    subprocess.run(
        [
            str(exe),
            kind.lower(),
            str(src),
            str(x.shape[0]),
            str(x.shape[1]),
            str(q),
            str(y),
        ],
        check=True,
    )
    return np.fromfile(q, np.uint8), np.fromfile(y, np.float32).reshape(x.shape)


def sample(rows=8, cols=256, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, cols)) * np.exp2(rng.integers(-6, 4, (rows, 1)))
    x[0, :8] = [0, 1e-8, -3, 3, 100, -100, 1e-3, 7]  # zeros, tiny and large values
    return x.astype(np.float32)


class TestDequantizeMatchesGgml(unittest.TestCase):
    def test_each_type(self):
        import gguf

        with tempfile.TemporaryDirectory() as d:
            for kind in TYPES:
                x = sample()
                q, y = ggml_roundtrip(kind, x, d)
                qt = gguf.GGMLQuantizationType[kind]
                got = gguf.quants.dequantize(q.reshape(x.shape[0], -1), qt)
                self.assertEqual(got.shape, x.shape, kind)
                np.testing.assert_array_equal(got.astype(np.float32), y, err_msg=kind)
                # the quantization changes the values (the test would not see a no-op)
                self.assertGreater(float(np.abs(y - x).max()), 0, kind)


class TestTwin(unittest.TestCase):
    def test_twin_file(self):
        import gguf

        with tempfile.TemporaryDirectory() as d:
            x = sample(rows=4, cols=512, seed=1)
            q, y = ggml_roundtrip("Q6_K", x, d)
            b = sample(rows=2, cols=256, seed=2)
            b16 = gguf.quants.quantize(b, gguf.GGMLQuantizationType.BF16)
            f = sample(rows=1, cols=64, seed=3)
            src, dst = Path(d, "a.gguf"), Path(d, "b.gguf")
            w = gguf.GGUFWriter(str(src), "qwen3")
            w.add_file_type(int(gguf.LlamaFileType.MOSTLY_Q6_K))
            w.add_uint32("qwen3.block_count", 7)
            w.add_tensor(
                "blk.0.ffn_up.weight",
                q.reshape(4, -1),
                raw_dtype=gguf.GGMLQuantizationType.Q6_K,
            )
            w.add_tensor(
                "blk.0.attn_q.weight", b16, raw_dtype=gguf.GGMLQuantizationType.BF16
            )
            w.add_tensor("blk.0.attn_norm.weight", f)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            twin(str(src), str(dst))
            r = gguf.GGUFReader(str(dst))
            t = {x.name: x for x in r.tensors}
            self.assertEqual(len(t), 3)
            for x_ in t.values():
                self.assertEqual(x_.tensor_type, gguf.GGMLQuantizationType.F32, x_.name)
            np.testing.assert_array_equal(t["blk.0.ffn_up.weight"].data, y)
            # BF16 -> F32 is exact: the twin holds the BF16 values themselves
            want = (b16.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            np.testing.assert_array_equal(t["blk.0.attn_q.weight"].data, want)
            np.testing.assert_array_equal(t["blk.0.attn_norm.weight"].data, f)
            self.assertEqual(r.fields["qwen3.block_count"].contents(), 7)
            self.assertEqual(
                r.fields["general.file_type"].contents(),
                int(gguf.LlamaFileType.ALL_F32),
            )


if __name__ == "__main__":
    unittest.main()
