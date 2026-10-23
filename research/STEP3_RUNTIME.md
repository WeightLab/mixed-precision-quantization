# Step 3: running the mixed format (plan, 2026-10-23)

Sessions C-G measured allocations as size accountings: every matrix dequantized into the PyTorch harness, exact
matrices counted at their idx8 size. Nothing ran in an inference engine and no file was built. Step 3 builds the
files and runs them.

## Stages

**H. Mixed GGUF in stock llama.cpp (session H).** Session G's five allocations use only llama.cpp tensor types plus
the exact tier. llama-quantize b11727 sets a type per tensor (`--tensor-type-file`, regex per tensor name;
`src/llama-quant.cpp`, `llama_tensor_get_type`: a manual type wins, `--pure` keeps the rest at the base type), and
GGUF holds BF16 tensors, so each allocation is one llama-quantize call: exact matrices as BF16, the others at their
tier, with the session C1 imatrix. Checks and measurements:

1. Ground truth: every linear of each file, dequantized, equals the tensor session G evaluated (the tier's `.npy`
   from the pure llama.cpp arms, or the BF16 weight), bit for bit.
2. KL inside llama.cpp: `llama-perplexity --kl-divergence` against BF16 logits (`--kl-divergence-base`) on the
   probe texts C1p and C2 (16 chunks of 512 tokens; llama-perplexity scores the second half of each chunk). Same
   measure for llama.cpp's own Q8_0, Q6_K, Q5_K_M with and without the imatrix. This is llama.cpp's arithmetic
   (activations quantized to Q8_K for k-quant dot products), not our harness's.
3. File size, and linear bits per weight with the exact matrices at BF16 (16 bits); the idx8 size remains an
   accounting until stage J (called stage I in the session H predictions).
4. Speed: `llama-bench` prompt processing and generation, desktop CPU, 4 threads.

**I. Smaller files at llama.cpp's accuracy (session I, added 2026-10-23).** The smallest allocation over the same
tiers whose predicted KL is not above llama.cpp's file (Q8_0, Q6_K-imat, Q5_K_M-imat), with exact matrices priced and
stored as BF16 so the file runs at its true size today; measured in the harness and, through session H's script, in
llama.cpp (KL, size, speed). The question: does the accuracy margin buy a smaller, faster file.

**J. idx8 container for the exact matrices** (was stage I until 2026-10-23). Store the BF16 tensors of an H file compressed with df11pack's idx8
and restore the GGUF bit-exactly before loading. The file size then equals the accounting; memory and speed are
those of the H file.

**K (open; was J). Decoding inside llama.cpp.** A ggml type that keeps exact matrices compressed in memory and decodes
per matmul. Not planned until H, I and J are measured.

All of this is local: llama.cpp is patched or driven from our scripts, nothing is sent upstream.
