# Sessions AX and AQ4 plan: the session AQ pipeline on another architecture and on a model larger than the card (2026-11-10)

Asked by the author on 2026-11-10 (points 2 and 3 of the list after session AQ). Same pipeline as session AQ
(`research/AUTOQUANT_PLAN.md`): imatrix C3, llama.cpp's mixes Q4_K_M, Q5_K_M, Q6_K with and without it, block-wise
tuning of each C3 mix (session M's settings), KLD on the first 16 sequences of C1p, C2, E1, E2, E3. Runner
`scripts/autoquant.sh` with `AQ_KEY` (`scripts/autoquant.py` MODELS), jobs from `autoquant.py jobs - <dir>` (no C1
imatrix, no placement step-2 files). Predictions `PREDICTIONS.md` § Sessions AX and AQ4, committed before the runs.

## Code changes for other architectures (session AX)

`scripts/qat_blockwise.py` read the architecture as Qwen3 and the model in fp32. Now:
- the GGUF tensor names come from the file's own architecture (`mpq.baselines.llamacpp.gguf_arch`);
- for architectures whose converter permutes the rows of attn_q / attn_k (`llama`), the fake-quantized tensor is
  held in GGUF row order (it is initialised from the GGUF blocks) and put back in HF order for the forward pass; the
  saved tensors are in HF order, the packed blocks in GGUF order;
- the HF bias of a linear, if any, is kept (Qwen2's q/k/v);
- the model is loaded in its checkpoint dtype (bf16) and each block cast to fp32 when it runs (exact, so the results
  equal an fp32 load; half the memory, needed for Qwen3-4B on the desktop's 23 GB WSL);
- each block record has the peak CUDA memory.
`scripts/qat_gguf.py` takes the architecture from the GGUF. Tests `tests/test_qat_arch.py`: tiny random Llama and
Qwen2 models written as Q8_0 GGUFs; at initialisation the student block reproduces the BF16 block (block MSE 4.3e-5
and 2.0e-4; 0.12-1.35 without the unpermutation or without the bias); bf16 and fp32 storage give the same numbers.
The session AQ check of `qat_gguf.py` (every linear of the written file, read back by the harness's loader, equal bit
for bit to the tuned tensor) is the end-to-end test of the row order on a real model.

Not covered: architectures whose decoder blocks need more than `position_embeddings` (Gemma 3's local and global
rotary embeddings), fused linears (Phi-3's qkv_proj), mixture-of-experts.

## Session AX: SmolLM2-1.7B (Llama architecture)

HuggingFaceTB/SmolLM2-1.7B, revision effd688a12921b4cc83e3312b6feb579f70f9c71: 24 layers, hidden 2048, 32 heads (32
KV heads), MLP 8192, tied embedding, vocabulary 49152. Token sets `data/smollm2-135m` (round 1; C3 built
2026-11-10 by `scripts/make_data_m.py --tag smollm2-135m`); `tokcheck` against the SmolLM2-135M tokenizer. Every
layer on the GPU for the KLD. No part B (the question is whether the pipeline works and gains on this architecture).

## Session AQ4: Qwen3-4B (larger than the card)

Qwen/Qwen3-4B, revision 1cfa9a7208912126459214e8b04321603b3df60c: 36 layers, hidden 2560, 32 heads (8 KV), MLP 9728,
tied embedding. BF16 8.0 GB, Q8_0 about 4.3 GB: the BF16 model does not fit the 4 GB card, nor do Q8_0 and Q6_K
with their buffers. Token sets `data/qwen3-0.6b-base` (Qwen3 tokenizer; `tokcheck` repeats the check).
- KLD runs: `-ngl 21` for every file (`AQ_KLD_NGL`; the output and 20 of 36 layers on the GPU, which Q8_0 fits), so
  all files are scored with the same CPU/GPU split. BF16 base logits and the imatrix on the CPU, as session AQ.
- Tuning: blocks 0-35 (`AQ_BLOCKS`).
- Part B: budgets 1.0 and 2.0 GB of GPU weights; each mix at its largest `-ngl`, 5 interleaved rounds, time over
  Q5_K_M-C3's.

## Cost and machine

Desktop only, after session PT. *Estimates* (from session AQ's times scaled by weights per block): AX 3-4 h (tuning
3 x 30-40 min); AQ4 9-13 h (base logits 1 h, imatrix 1.5-2 h, tuning 3 x 60-90 min, KLD runs at `-ngl 21` about
1 min each). Disk about 45 GB for AQ4.

## Run log

- 2026-11-10 13:30 UTC: session AX started from the queue (commit fe01a93) after session PT.
- 2026-11-10 14:38 UTC: Windows Update restarted WSL (Windows events: WindowsUpdateClient 19, Hyper-V switch restart;
  Windows itself not rebooted) during `imatrix C3`; both held queues and the run died. Done before it and kept:
  fetch, convert, texts, tokcheck, base logits of the five texts. Resumed with `jobs_a_resume1.txt` (from
  `imatrix C3`) by the same queue with `SKIP_PT=1` (session PT was finished).
- 2026-11-10 16:3x UTC, before session AQ4's tuning: AX's first tuning (SmolLM2 Q4_K_M, 67 M weights per block) peaked
  at 2.81 GB of CUDA memory; scaled to Qwen3-4B's 101 M weights per block, about 4.2 GB (*estimate*), more than the
  card. `qat_blockwise.py --checkpoint` (default `auto`: on above 80 M weights per block, so off for SmolLM2 and
  Qwen3-1.7B, on for Qwen3-4B) recomputes each fake-quantized weight in the backward pass instead of keeping its
  intermediates; the same tuning value for value (`tests/test_qat_arch.py::test_checkpoint_same_result`, CPU), less
  memory kept (`test_checkpoint_saves_memory`, mutant M-AX4). On the dev box (Ivy Bridge CPU) importing
  `torch.utils.checkpoint` at module level made the next rotary-embedding call die with an illegal instruction
  (reproduced twice); imported where used, it runs.
- 2026-11-10 17:23 UTC to 2026-11-11 01:22 UTC: session AQ4 part A (commit fe01a93 code with the checkpoint
  change), every job exit 0; three tunings 74-80 min each, peak 3.03-3.04 GB. Part B stopped at `ngl`: Qwen3-4B's GGUF
  has no output.weight (tied embedding) and `unit_bytes` required it.
- 2026-11-11 01:43-01:56 UTC: after session PB, part B alone (`plan_qwen3-4b/jobs_a_resume_b.txt`: `ngl`, then the 30
  bench jobs) with the fix of de6aa18; all exit 0.
- 2026-11-11 after the results were committed: the desktop work directories of sessions AQ/PT/PB (Qwen3-1.7B), AX and
  AQ4 (GGUF files, base logits; 148 GB) deleted. Their imatrix files are kept in the repo (`inputs/imatrix-*.gguf` under
  `results/desktop/autoquant/`, `autoquant_models/ax/`, `autoquant_models/aq4/`; sha256 checked against the
  desktop's); the rest is regenerated by the job lists.
