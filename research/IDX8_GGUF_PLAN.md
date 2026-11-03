# Plan: idx8 matrices in a GGUF, decoded at load in llama.cpp (CPU proof of concept)

Written 2026-11-03. Part 2a of `research/LLAMACPP_PORT_DESIGN.md` (storage only, decode at load), chosen by the
author on 2026-11-03 from the options list (item D). Work in a git worktree of our llama.cpp clone (b11727, commit
8f97d82) on the dev box (Intel i5-3470T, 4 cores, 8 GB); nothing goes to the upstream repository or any fork. The
llama.cpp change is kept in this repo as a patch (`llamacpp_idx8/`).

## What is built

- **File** (`scripts/idx8_gguf.py`): from the BF16 GGUF of sessions F-N (`work/llamacpp_f/model-bf16.gguf`, sha256
  `b220c213...`), every BF16 tensor (196 linears and `token_embd.weight`, which the output layer shares) is exported
  to a BF16 safetensors file, compressed by df11pack (`--index idx8`, block 64, one tensor per unit), and written back
  as one 1-D `GGML_TYPE_I8` tensor named `<name>.idx8`. The blob is self-describing: a fixed header (magic, version,
  the tensor's shape, the idx8 block size, minimum length, total bits, table count) and the seven idx8 fields of
  `idx8-kernels/cuda/units.py` (`luts`, `encoded_exponent`, `sign_mantissa`, `idx8_lengths`, `idx8_superblocks`,
  `idx8_escape_blocks`, `idx8_escape_lengths`). Every key and every other tensor is copied unchanged.
- **Decoder** (`llamacpp_idx8/idx8.{h,cpp}`): the reference decoder of `units.py` (`decode_block`: per-block start
  from the superblock offset and the block lengths, then the LUT walk) in C++, blocks split across threads.
- **Loader** (`src/llama-model-loader.cpp`): for each `<name>.idx8` tensor, a BF16 meta tensor `<name>` with the
  header's shape replaces it in the weights map; `load_all_data` reads the blob and decodes it into the tensor's
  buffer. mmap is turned off when the file has idx8 tensors (a decoded tensor cannot point into the mapping).
- **Check tool** (`llama-idx8-check`): decodes every `.idx8` tensor of a file and compares it byte for byte with the
  same tensor of the source BF16 GGUF (ground truth: the source file, not another decode).

## Tests (each with a mutant, `tests/MUTANTS.md`)

1. `llama-idx8-check`: 197 of 197 tensors equal to the source. Mutants in the decoder: the LUT jump to table
   `255 - v` instead of `256 - v`; the block start without the preceding blocks' lengths; the sign bit dropped.
2. `llama-perplexity --kl-divergence-base` on C1p written from the BF16 file and from the idx8 file, same binary
   and thread count: the two logit files compared with `cmp`; then `--kl-divergence` of the idx8 file against the
   BF16 base.
3. Python: the blob header round trip and the export (`tests/test_idx8_gguf.py`).

## Measured

File size (idx8 file / BF16 file); load time with `--no-mmap` for both files and the decode time alone (logged by
the loader); peak RSS (`/usr/bin/time -v`) of the same `llama-perplexity` run for both files.

## Not in scope

GPU back ends (the loader decodes on the host; a CUDA upload of the decoded tensor would follow the existing path,
not tested here); mmap of idx8 files; mixing idx8 with k-quant tensors in one file (the same loader path; one test
file would do, left for later); speed beyond load time (the decoded model is BF16).

*Note 2026-11-03, after the run:* the decoder lives in the patch as `src/llama-idx8.{h,cpp}` (not separate files in
`llamacpp_idx8/`), and b11727's option for loading without mmap is `--load-mode none` (`--no-mmap` is gone).
Results: `RESULTS.md` § idx8 tensors in a GGUF.
