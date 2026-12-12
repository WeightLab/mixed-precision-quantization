# Attribution

Outside work this repository uses, as code, data, format or idea. Our code is MIT (`LICENSE`). Licences read on
2026-12-12.

- **llama.cpp / ggml** (MIT, https://github.com/ggml-org/llama.cpp, b11727 = commit 8f97d82): the GGUF format and
  the k-quant types; `llama-quantize`, `llama-imatrix`, `llama-perplexity` and `llama-bench` run every file; gguf-py
  reads and dequantizes tensors; `scripts/ggml_dequant.c` links ggml's own dequantizers. `mpq/kquant.py` re-implements the
  k-quant block layouts in NumPy and PyTorch; `mpq/ecsq.py` (used by `scripts/ecsq_study.py`) is a NumPy port of
  `quantize_row_q{3,4,5,6}_K_ref` and their helpers from `ggml/src/ggml-quants.c` at commit 098ce526 (MIT, the ggml
  authors). `llamacpp_idx8/idx8.patch` is a patch to llama.cpp. `results/desktop/act_floor_gpu/sum_test/vecdotq.patch` patches its CUDA `vecdotq.cuh`. llama.cpp's MIT notice for
  these derived files: `LICENSE.llama.cpp`. llama.cpp itself is not redistributed.
- **GPTQ** (Frantar et al., arXiv 2210.17323, Algorithm 1): `mpq/baselines/gptq.py` follows the paper and the
  reference code (IST-DASLab/gptq, `gptq.py`, Apache-2.0), rewritten, not copied.
- **Methods re-implemented from their papers** (no code copied): AWQ-style scale search (Lin et al., arXiv 2306.00978; `mpq/baselines/awq_scale.py`);
  QuaRot's Hadamard rotation (Ashkboos et al., arXiv 2404.00456, section 4; `mpq/baselines/rotate.py`); EfficientQAT's
  block-wise training, Block-AP (Chen et al., arXiv 2407.11062, section 3.2; `scripts/qat_blockwise.py`).
- **HQQ** (Badri and Shaji; the `hqq` package, Apache-2.0): a baseline, called through the package
  (`mpq/baselines/hqq_wrap.py`).
- **WeightLab/df11pack** (MIT, same author): version 0.1.2 with `--index idx8` writes the idx8 blobs of § idx8 tensors
  in a GGUF.
- **WeightLab/gguf-compression** and **WeightLab/idx8-kernels** (MIT, same author): `mpq/entropy_code.py` is adapted
  from gguf-compression's `q8_measure.py`; the idx8 format and its decoder logic (`llamacpp_idx8/`) come from
  idx8-kernels. The desktop's llama.cpp GPU build of 2026-11-09 on was gguf-compression's patched tree (`METHODOLOGY.md`).
- **Texts** (tokenized ids in `data/`, under the texts' licences, not MIT; sources, revisions and sha256 in each
  `manifest*.json`): WikiText-2 (Salesforce/wikitext, wikitext-2-raw-v1, revision b08601e0; CC BY-SA 3.0, per its dataset
  card); Catalan Wikipedia (wikimedia/wikipedia 20231101.ca, revision b04c8d1c; CC BY-SA and GFDL); the CPython 3.12.3
  standard library (PSF License).
- **Models measured**, not redistributed (each section names the revision): Qwen3-0.6B-Base, Qwen3-1.7B, Qwen3-4B,
  Qwen2.5-Coder-14B-Instruct and 32B-Instruct (Qwen, Apache-2.0); SmolLM2-135M, 360M and 1.7B (Hugging Face,
  Apache-2.0). The imatrix logs under `results/` and `research/cloud/` come from these models and the texts above.
- **bartowski's Qwen2.5-Coder-14B-Instruct Q4_K_M GGUF** (Hugging Face, revision 5b379ec4): measured as a reference
  (sessions QC, QA), not redistributed.
- **Literature**: the reviews in `research/` cite each paper they rest on, with section.
