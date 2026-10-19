# Noise floor, CPU, SmolLM2-135M (task T9, CPU parts), 2026-10-19

Every number here is **measured** in this run. Scope: HuggingFaceTB/SmolLM2-135M at revision
93efa2f097d58c2a74874c7e644dbc9b0cee75a2 (bf16 checkpoint); set E1 of `data/smollm2-135m/` (WikiText-2 raw test);
512-token sequences, 511 scored positions each; development box (Intel Core i3-2365M, 4 logical CPUs, torch 2.14.1+cpu),
shared with other jobs. Script: `scripts/noise_floor.py` with its defaults. Conditions in `env_info.json` (git 912db558,
code files uncommitted at run time, their sha256 recorded). Log: `run.log`. Per-token arrays: `tokens_*.npz`. KL is
KL(P_ref ‖ P_test) in nats per token, computed by `mpq.eval` with fp32 log-softmax.

## Determinism and threads (`determinism.json`, `threads.json`; E1 sequences 0–1)
- fp32 log-probs computed twice with 4 threads: byte-identical (25,116,672 values per sequence, 0 differ).
- fp32 log-probs with 1 thread vs 4 threads: byte-identical; KL 0.0, 0 flips.

## fp32 vs bf16 compute, same weights (`bf16.json`; E1 sequences 0–7, 4,088 tokens)
- Mean KL 1.153e-3 nat/token; 99th percentile 3.99e-3; max 0.340; flip rate 3.13%; mean ΔCE 6.3e-4. Per-sequence mean KL
  ranges from 9.67e-4 to 1.58e-3 (SD 2.0e-4).
- On this CPU path the whole forward, output logits included, is bf16; logits are cast to fp32 only before the log-softmax.
- The plan review predicted 2.5e-5 for this measurement (missed: 46× higher). The 1e-4 in `PREDICTIONS.md` is about
  Qwen3-0.6B-Base on a GPU and is not tested here.
- Arithmetic of the KL itself (sequence 0): fp32 gives 1.05337e-3 and fp64 1.05236e-3, a difference of 1.0e-6 per token
  (max 1.3e-5 on one token).

## fp16 reference store vs exact fp32 reference (`store_floor.json`; E1 sequences 0–7)
| test config | mean KL, fp32 store | mean KL, fp16 store | abs. diff | rel. diff |
|---|---|---|---|---|
| bf16 compute | 1.1527e-3 | 1.1368e-3 | 1.59e-5 | 1.4% |
| RTN4 g128 | 0.310176 | 0.310156 | 1.96e-5 | 6.3e-5 |
| RTN4 g64 | 0.256278 | 0.256260 | 1.86e-5 | 7.3e-5 |

Flips and ΔCE are identical in all three. The fp16 store reads about 1.6–2.0e-5 lower in every configuration.

## RTN 4-bit g128 vs g64, 128 sequences (`rtn4_g128.json`, `rtn4_g64.json`, `paired_g64_vs_g128.json`)
Quantizer `mpq.quant.rtn` on q/k/v/o/gate/up/down of every layer; embedding (tied head) and norms unchanged. Scored
against the fp16 store.

| | RTN4 g128 | RTN4 g64 |
|---|---|---|
| mean KL | 0.3115 | 0.2538 |
| 99th percentile KL | 1.713 | 1.464 |
| flip rate | 29.19% | 26.43% |
| mean ΔCE | 0.3198 | 0.2648 |
| SD of per-sequence mean KL | 0.03355 (10.8% of mean) | 0.02535 (10.0%) |
| design effect (511 tokens/seq) | 3.17 (icc 0.0043) | 2.22 (icc 0.0024) |

Paired, a = g64, b = g128: per-sequence correlation 0.797; SD of the per-sequence difference 0.0203; design effect of
the token-level difference 3.29. Paired bootstrap (2,000 resamples, seed 0) on the first n sequences:

| n | diff [95% CI] | CI half-width / mean(b) | ratio [95% CI] |
|---|---|---|---|
| 16 | −0.0532 [−0.0596, −0.0466] | 2.08% | 0.830 [0.811, 0.851] |
| 32 | −0.0555 [−0.0605, −0.0500] | 1.70% | 0.820 [0.806, 0.836] |
| 64 | −0.0553 [−0.0593, −0.0513] | 1.32% | 0.817 [0.806, 0.829] |
| 128 | −0.0577 [−0.0614, −0.0542] | 1.15% | 0.815 [0.805, 0.824] |

## Throughput (`throughput.json`; wall clock, forward + metrics, shared machine, load average 1.9 at start, 6.0 at end)
fp32, 4 threads: 44.7 tokens/s (198,656 tokens). fp32, 1 thread: 28.1 tokens/s (1,024 tokens). bf16, 4 threads:
11.6 tokens/s (4,096 tokens).

## What it means for the round-1 protocol (coordinator's reading, 2026-10-19)
- All arms are scored with fp32 compute on dequantized weights against an fp32-compute reference, so the bf16-compute
  KL above is not a term in any comparison; it matters only if a reference or a test arm were run in bf16.
- The fp16 store's bias (~2e-5 nat/token, same sign in all configurations) is ~1e-4 of the 4-bit effect; it is
  negligible for whole-model comparisons, not for single-matrix probes whose effect is near 1e-4 (use the fp32 store
  there, `RefStore(dtype="float32")`).
- Sequence-level noise: at n = 128 the paired CI half-width is 1.15% of the mean; the per-sequence SD (10–11% of the
  mean) is below the up-to-33% the plan review's power calculation (§4) allowed, so its 10% thresholds are resolvable here. Not yet measured on Qwen3-0.6B-Base.

## Not covered here
GPU vs CPU and GPU determinism with a TF32 mutant (no GPU); Qwen3-0.6B-Base; sets E2 and E3.
