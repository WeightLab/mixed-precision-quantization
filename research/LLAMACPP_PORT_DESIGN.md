# Design: idx8 and a 7-bit type in our own llama.cpp clone

Written 2026-10-24. Design only: no code until the author agrees. The work would live in a private clone of
llama.cpp (b11727, the build sessions H and K used); nothing goes to the upstream repository or any public fork.

## What each part would buy, from what is measured

| part | gain | source |
|---|---|---|
| idx8 exact matrices inside a k-quant file | the runnable session K arms hold 3 BF16 matrices at the Q8_0 size and none at the Q6_K and Q5_K_M sizes; idx8 would save 4.77 MB of the 467.9 MB of linears at 8.5 bpw (idx8 size from `measured_bits_per_weight`, 10.80 bpw for those 3). With the saving reinvested (arm k-exact, 14 exact matrices), probe KL 0.725 of llama.cpp Q8_0 instead of 0.810 | `results/desktop/session_k/k_plan.json`, `results/devbox/idx8_sizes/`; `RESULTS.md` § Session K phase 2 |
| lossless BF16 model in llama.cpp | all 196 linears of Qwen3-0.6B-Base at 10.83 bpw (per-matrix idx8 sizes, `idx8_sizes`), 67.7% of BF16; the embedding at its own idx8 size | `results/devbox/idx8_sizes/qwen3-0.6b-base.json` |
| a 7-bit type at the harness's RTN 7 g128 quality | predicted 0.976 of the Q6_K-size allocation's KL, 1.00 at the Q8_0 size; measured 0.971 (probe) and 0.95-1.00 (held-out) at the Q6_K size, 0.97-0.99 for the Q8_0-size k-bf16 arm | `k_r7_plan.json`, `analysis_phase6.json`; `RESULTS.md` § At the Q4_K_M size, and the 7-bit tier measured |
| a 7-bit type with half or a quarter of RTN 7's cost per matrix | estimated 0.84 / 0.73 at the Q6_K size (7.18 bpw), 0.95 / 0.87 at 7.5625 bpw; 1.00 / 0.994 at the Q8_0 size | `r7_sensitivity.json` (hypothesis: no such quantizer exists yet) |

For scale: llama.cpp's Q6_K-imat has 0.39 of RTN 6 g128's KL at 0.39 more bits per weight (`RESULTS.md`, same
section), so a 7-bit type built like Q6_K (imatrix-weighted scale search) could plausibly reach the 0.25-0.5 range of
the estimate. That is a hypothesis to measure before writing C.

## Constraints in llama.cpp (read in b11727, commit 8f97d82, on 2026-10-24)

- `ggml/include/ggml.h` `enum ggml_type`: ids 0-42 are used or reserved, `GGML_TYPE_COUNT = 43`.
- `ggml/src/ggml.c` `type_traits`: every type has a fixed `blck_size` and `type_size` (Q6_K: 256 weights,
  `sizeof(block_q6_K)` = 210 bytes, `ggml-common.h`). `ggml/src/gguf.cpp` (lines 736-758 and 1430-1437) computes
  every tensor's strides as `type_size * ne[0] / blck_size` and rejects rows not divisible by the block size.
  **A variable-length entropy-coded format such as idx8 cannot be a ggml type**: rows would have no fixed stride, and
  the matmul and `get_rows` code index rows by stride.
- `ggml/src/ggml-cpu/ggml-cpu.c`: a CPU type needs `from_float`, `vec_dot` and a `vec_dot_type` (Q6_K: Q8_K).
- `gguf-py/gguf/constants.py`: `GGMLQuantizationType` and the size table `GGML_QUANT_SIZES` (Q6_K
  `(256, 2 + QK_K // 2 + QK_K // 4 + QK_K // 16)`); our `scripts/session_h.py` reads files through gguf-py.
- `src/llama-quant.cpp`: `--tensor-type` patterns (regex to type) already let a file mix types per tensor, which is
  how session H/K built their files; a new type needs a name there and, for a preset, an `LLAMA_FTYPE`.
- Breadth: `GGML_TYPE_Q6_K` appears in 67 files under `ggml/` and `src/` (20 in the CUDA back end, 11 in the CPU
  one; also SYCL, Vulkan, Metal, OpenVINO, Hexagon, WebGPU, OpenCL). A new type can be added to the CPU and CUDA back ends only; the others then refuse the
  tensor (to verify: whether they fall back to the CPU or fail at load).

## Part 1: a 7-bit type ("Q7_K"), fixed size

A fixed-size block fits ggml as any k-quant does. Candidate layout, as Q6_K with one more bit per code: 256 weights,
7-bit codes (224 bytes), 16 int8 sub-block scales, one fp16 super-scale: 242 bytes, 7.5625 bpw (the `Q7K_BITS` of
session K). A layout with 32-weight blocks and an fp16 scale (30 bytes, 7.5 bpw) is the simpler alternative.

Step 0, the gate (Python only, in the harness): implement the chosen layout's quantizer with llama.cpp's
imatrix-weighted scale search (`quantize_row_q6_K_impl` in `ggml/src/ggml-quants.c` calls `make_qx_quants` per 16-weight sub-block with the
imatrix weights) and measure the 196
single-matrix costs at 7 bits (the same stage as `r7-measure`, about 57 minutes on the desktop GPU). Re-plan with
those costs. Go on only if the predicted KL at the Q6_K size is below 0.95 of the arm without the 7-bit tier, and
that arm is then measured (probe and held-out) before any C.

Then, in the clone: the block in `ggml-common.h`, `quantize_row_q7_K_ref` / `dequantize_row_q7_K` and the
imatrix-weighted `quantize_q7_K` in `ggml-quants.c`, the CPU `vec_dot_q7_K_q8_K` (scalar first), the type in
`gguf-py`, the name in `llama-quant.cpp`; CUDA: dequantize (`convert.cu`), `mmvq.cu` and `vecdotq.cuh` for batch 1,
`mmq` later. Tests: the C quantizer equals the Python one bit for bit on every linear; dequantized tensors read
back through gguf-py equal the harness tensors (as h1); `llama-perplexity --kl-divergence` against the BF16 logits
(as h2); a mutant (one code bit dropped) caught by each test.

## Part 2: idx8 for lossless matrices

Since idx8 cannot be a ggml type, three designs, in order of cost:

- **2a. Storage only, decode at load.** The GGUF holds each compressed matrix as a 1-D `GGML_TYPE_I8` blob plus
  metadata keys (shape, the idx8 parameters: LUTs, block length table, bases, escapes); the loader
  (`src/llama-model-loader.cpp`) decodes it to a BF16 tensor before use, on the CPU, with the reference decoder
  ported from `idx8-kernels/cuda/units.py`. Gain: file and download size only (67.7% of BF16, estimated); RAM and VRAM
  as BF16. Tests: decoded tensor equals the source bit for bit for every matrix.
- **2b. Decode before each matmul.** Compressed blobs stay in VRAM; a new op decodes one matrix into a scratch BF16
  buffer just before its `MUL_MAT` (the CUDA v4 kernel of `idx8-kernels/cuda/kernels.py`). Measured outside
  llama.cpp on Qwen3-8B, A40, batch 1, CUDA graph: 88.40 ms per token against BF16's 34.28 (2.58x), in 13.4 GB
  against 16.7 GB (`idx8-kernels/cuda/README.md` Result 8).
- **2c. Fused decode + matvec at batch 1.** The same op computing `W x` directly from the blob (kernel 2 /
  variant 4), the prompt path falling back to 2b. Measured outside llama.cpp: 38.47 ms per token against 34.28 for
  BF16 on the A40 (1.12x), 20.88 against 23.64 on an L40S (0.88x, DeepSeek-R1-Distill-Llama-8B)
  (`idx8-kernels/cuda/README.md` Results 8 and 10). Needs input widths that are multiples of 64 and no bias.

For 2b/2c, the graph builder (`src/llama-model.cpp`, the per-architecture `build_*` code calling the matmul helper)
would route the compressed weights to the new op. ggml has custom ops (`GGML_OP_CUSTOM`, `ggml_custom_4d`,
`ggml_map_custom1..3` in `ggml.h`); whether they run on the CUDA back end, or a new `GGML_OP_*` is needed, is to
read before designing further. The kernels were tested on compute capability 8.0 and newer; the
desktop GTX 1050 Ti is 6.1 (not tested; Pascal lacks some instructions the kernels may use, to check).

## Recommendation

1. Part 1 step 0 (the Python gate), because it is cheap, runs on the desktop, and decides whether any C is worth
   writing for the 5-7 bpw goal.
2. Part 2a only if a lossless BF16 file in llama.cpp is wanted for its own sake: for the mixed-precision allocation
   the measured gain is 4.77 MB at the Q8_0 size; the runnable arms at the smaller sizes hold no exact matrix (the
   Q6_K-size k-exact arm holds one, 2.0 MB saved).
3. Parts 2b/2c belong to the idx8-kernels work (speed), not to this repo, and need a GPU of compute capability 8.0
   or newer for the tested kernels.
