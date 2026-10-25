# Predictions: how much of llama.cpp's KLD comes from quantizing the activations? (2026-10-25)

Written 2026-10-25, before any GGUF of this study was made or run; committed on their own
(NORMS 3.1). Outcomes go in a dated section below; nothing above it is edited.

Where: this folder of WeightLab/mantissa-compression, branch cloud/act-floor. The brief asked
for WeightLab/mixed-precision-quantization (research/cloud/act_floor/, branch cloud/act-floor);
this session was not granted access to add that repository, so the brief's fallback is used.

## Setup

Qwen/Qwen3-0.6B-Base, revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd (model.safetensors sha256
cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba). llama.cpp b11727 (8f97d82), CPU
build (`-DGGML_NATIVE=ON`), 4 threads. Text: wikitext-2-raw-v1 test (Salesforce/wikitext
b08601e), rows joined with "", `-c 512` (KLD scored on positions 256-511 of each chunk), at
least 40 chunks. Caches `-ctk f32 -ctv f32 -fa off` everywhere.

GGUFs: BF16 (convert_hf_to_gguf --outtype bf16); its F32 twin (every tensor upcast, exact), whose
logits are the base; llama-quantize --pure Q8_0, Q6_K, Q5_K_S, Q4_K_S, no imatrix; for each, a
dequantized twin (every quantized tensor replaced by its gguf-py dequantization stored as F32).

What the CPU kernels do with the activations (checked in `ggml/src/ggml-cpu/ggml-cpu.c`, the
`vec_dot_type` of each weight type): Q8_0 weights -> activations quantized to q8_0 (blocks of
32, one scale each); Q6_K, Q5_K, Q4_K -> q8_K (blocks of 256); BF16 -> rounded to BF16;
F32 -> kept in F32. The twin removes that step and nothing else.

## Predictions (mean KLD against the F32-twin base)

A1. The dequantized twin of each type has a lower mean KLD than the quantized file.
A2. KLD of the BF16 file: between 3e-5 and 3e-4.
A3. Q8_0: quantized between 0.0015 and 0.005; twin between 0.0003 and 0.0015; ratio
    quantized / twin at least 2.
A4. Q6_K: quantized between 0.003 and 0.015; ratio quantized / twin between 1.2 and 2.5.
A5. Q5_K_S: quantized between 0.01 and 0.04; ratio between 1.05 and 1.6.
A6. Q4_K_S: quantized between 0.03 and 0.12; ratio between 1.0 and 1.3.
A7. The gap (quantized - twin) is a floor: for the three k-quants it varies by less than a factor
    3 between the smallest and the largest, and the Q8_0 gap is smaller than each k-quant gap
    (q8_0's blocks of 32 follow the activations' scale more closely than q8_K's blocks of 256).
A8. The gap at Q8_0 is larger than the BF16 file's KLD.
A9. (If run) with an imatrix from 128 x 512 tokens of wikitext-2 train: the Q8_0 file is
    byte-identical to the one without (Q8_0 does not use an imatrix in llama-quantize); for
    Q4_K_S the gap is within 30% of the gap without imatrix.

Reasoning: the activation quantization adds an error that does not depend on the weights, so it
weighs most where the weight error is smallest (Q8_0) and least at 4 bits.
