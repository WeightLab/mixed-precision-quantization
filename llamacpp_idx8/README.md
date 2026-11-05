# idx8 tensors in llama.cpp (patch)

`idx8.patch` applies to llama.cpp b11727 (commit 8f97d82) and adds:

- `src/llama-idx8.{h,cpp}`: the idx8 blob reader and the CPU decoder (the LUT walk of `decode_block` in
  `idx8-kernels/cuda/units.py`, superblocks split across threads; the stream is checked against the block index while
  decoding);
- `src/llama-model-loader.{h,cpp}`: a tensor `<name>.idx8` of type I8 is registered as the BF16 tensor `<name>` and
  decoded into its buffer by `load_all_data`; mmap is turned off when a file holds such tensors;
- `tools/idx8-check`: `llama-idx8-check IDX8.gguf SOURCE.gguf [threads]` decodes every blob and compares it byte for
  byte with the source BF16 GGUF.

Files are written by `scripts/idx8_gguf.py` (blob layout in its docstring). Plan and results:
`research/IDX8_GGUF_PLAN.md`, `RESULTS.md` § idx8 in a GGUF.

    git -C work/llama.cpp worktree add ../llama.cpp-idx8 -b idx8-load 8f97d82
    git -C work/llama.cpp-idx8 apply ../../llamacpp_idx8/idx8.patch
    cmake -S work/llama.cpp-idx8 -B work/llama.cpp-idx8/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=ON
    cmake --build work/llama.cpp-idx8/build -j4 --target llama-perplexity llama-idx8-check

`scripts/idx8_gguf.py` also writes F16 tensors since 2026-11-05: sign, exponent and mantissa bits moved so the BF16 coder applies, a header word marks them. This patch's CPU loader does not read that word; `gguf-compression/llamacpp_gqz/gqz_stream.patch` does (`RESULTS.md` section 35 there).
