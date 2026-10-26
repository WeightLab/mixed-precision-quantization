# How much of llama.cpp's KLD comes from quantizing the activations? (2026-10-25)

Qwen/Qwen3-0.6B-Base (revision da87bfb), llama.cpp b11727 (8f97d82) on one CPU (Intel Xeon @
2.10 GHz, 4 cores, AMX), wikitext-2-raw-v1 test (b08601e), `-c 512`, 40 chunks (KLD on the second half
of each chunk: 255 predicted positions per chunk, n_ctx - 1 - n_ctx/2, 10,200 in all), `-ctk f32 -ctv f32 -fa off`, 4 threads. Predictions:
`PREDICTIONS.md` (committed first, 832b4cc), outcomes below them. Every number is *measured*
unless labelled otherwise.

This work was asked for in WeightLab/mixed-precision-quantization; this session was not granted
access to add that repository, so it is here, the brief's fallback.
*2026-10-26: moved into WeightLab/mixed-precision-quantization, `research/cloud/act_floor/` (see `README.md`).*

## Method

For a weight type, llama.cpp's CPU matmul converts the activations to the type's vec-dot type
before the dot product (`ggml/src/ggml-cpu/ggml-cpu.c`): q8_0 (blocks of 32) for Q8_0, q8_K (blocks
of 256) for Q6_K, Q5_K and Q4_K, BF16 for BF16, none for F32. On this CPU the quantized weights
load into the AMX buffer (`logs/buffers_*.txt`), whose kernels use the same activation types
(`ggml/src/ggml-cpu/amx/mmq.cpp` lines 103-139).

- Base: the F32 twin of the BF16 file (every tensor upcast, exact), so neither weights nor
  activations are rounded (PPL 12.0835 ± 0.33788, `logs/base_f32.txt`).
- Quantized files: `llama-quantize --pure` from the BF16 file, no imatrix: every one of the 197
  weight matrices in the type, the 113 norm and bias vectors F32 (`logs/quantize_*.txt`).
- Dequantized twins (`act_floor_twin.py`): every quantized tensor replaced by its gguf-py
  dequantization stored as F32; same weight values, so the twin's KLD is the weights' error with
  activations kept in F32, and quantized - twin is what the activation step adds.
  `test_act_floor_twin.py` checks gguf-py's dequantization against ggml's own (`ggml_roundtrip.c`,
  bit for bit, the four types) and the twin file (values, metadata, types); 6 of 6 mutants caught
  (`mutants_act_floor_twin.txt`). Each twin was written, run and deleted; sha256 of every GGUF in
  `gguf_sha256.txt`.

## Result

Mean KLD (`summary.txt`; logs `logs/kld_<type>.txt` and `logs/kld_<type>_twin.txt`):

| type | quantized | twin (activations F32) | quantized - twin | quantized / twin | share of the quantized KLD |
|---|---|---|---|---|---|
| Q8_0 | 0.002165 ± 0.000031 | 0.000868 ± 0.000012 | 0.001297 | 2.494 | 59.9% |
| Q6_K | 0.016450 ± 0.000212 | 0.009285 ± 0.000123 | 0.007165 | 1.772 | 43.6% |
| Q5_K_S | 0.045853 ± 0.000582 | 0.038035 ± 0.000489 | 0.007818 | 1.206 | 17.1% |
| Q4_K_S | 0.171652 ± 0.002058 | 0.165809 ± 0.002029 | 0.005843 | 1.035 | 3.4% |

BF16 file (weights exact, activations rounded to BF16): 0.000037 ± 0.000001 (`logs/kld_BF16.txt`).

- **The gap is a floor, not a fraction of the weight error**: for the three k-quants it is
  0.0058 to 0.0078 while the twin's KLD goes from 0.0093 to 0.166 (18 times). At Q8_0 (q8_0
  activations, blocks of 32) it is 0.0013, 5.4 times smaller than the k-quants' mean gap. KLDs do
  not add exactly, so "difference" describes the runs; it is not a decomposition.
- **It is not the AMX kernels**: with `-nr` (weights left in the CPU buffer, generic vec_dot
  kernels; not in the brief) the quantized KLDs are within 1% of the AMX ones (Q8_0 0.002149,
  Q6_K 0.016513, Q5_K_S 0.045718, Q4_K_S 0.172578; `summary.txt`, `logs/kld_*_norepack.txt`).
- **It does not depend on the imatrix** (128 x 512 tokens of wikitext-2 train, `logs/imatrix.txt`):
  Q8_0's tensors are identical with and without it (`logs/compare_imatrix.txt`; only 4 metadata
  fields differ), so are its KLDs; Q4_K_S with imatrix 0.088301 against twin 0.081577, gap
  0.006724 (0.005843 without).

## What it means for the fp32-harness comparison (estimates)

The twin is what an fp32 harness with dequantized weights measures. Here Q8_0's twin gives
0.000868, near the 0.0010 of that harness (*not the same harness or settings; a comparison of
magnitude only*), and the quantized file 0.002165. If tuning the Q6_K weights multiplies the
twin's KLD by 0.55 to 0.64 and leaves the gap where it is, llama.cpp's KLD would change by
(0.55 x 0.009285 + 0.007165) / 0.016450 = 0.746 to 0.797 (*estimated*, assuming the gap stays
constant, which A7 supports only across types, not across tunings); 0.79-0.82 was reported. A
gain in the weights can therefore not exceed about 56% of llama.cpp's Q6_K KLD on this CPU
(the twin's share, 1 - 0.436), and about 40% at Q8_0 (*estimated* from the table).

## Scope

One model (0.6 B, base), one text, one CPU (x86 with AMX; generic kernels checked with -nr on the
same CPU), one llama.cpp version, 40 chunks of 512 tokens, pure quantization (every matrix in one
type; token embedding and output share one tensor in this model). GPU back-ends were not run.

## Files

`PREDICTIONS.md`, `run_act_floor.sh` (all steps), `act_floor_twin.py`, `test_act_floor_twin.py`,
`ggml_roundtrip.c`, `mutations_act_floor_twin.json`, `mutate_act_floor_twin.py`,
`mutants_act_floor_twin.txt`, `parse_act_floor.py`, `summary.{txt,json}`, `compare_gguf.py`,
`gguf_sha256.txt`, `logs/`. Not committed: the GGUFs (sha256 in `gguf_sha256.txt`; reproducible
with `run_act_floor.sh`), the base logits (sha256 in `logs/base_f32.txt`), the imatrix.

Made with Claude Code under the author's direction.
