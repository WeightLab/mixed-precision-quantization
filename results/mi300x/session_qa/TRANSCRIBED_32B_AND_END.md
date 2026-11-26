# Transcribed: the 32B part and the end of run.log (weaker evidence than the data files here)

The local watchdog's final fetch (2026-11-26 12:21 UTC) did not include `/root/qa/out` (its fetch list was written
for the session-4 folders; `/root/ft` was added, `/root/qa/out` was not), and SSH refused part of its connections, so the
files written after this folder's copy (about 11:31 UTC) were lost with the droplet: `run.log` after 11:30:23, the 32B KLD logs,
`q32_qat/blocks.jsonl`, `q32_qat/qat_gguf.json`, `gpu_monitor.txt` after the copy. The lines below are copies of run.log
lines (and one blocks.jsonl line) that a monitoring loop printed during the run, by SSH `grep` of the droplet's files;
each line is an exact copy of a line of those files, but the loop printed new lines sorted, so the order below is not
the file's (in run.log each `exit` line comes before its KLD line, and `q32_qat: exit` before `q32 qat: 64 blocks`):
each KLD line is matched to its file by the shared timestamp. The loop printed only lines matching its filter, so
these run.log lines are also missing: the 32B texts, tokcheck, base_*, quant_Q4_K_M-C3, quant_Q8_0 and the qatgguf size
line before 12:06:34. The files themselves are not kept. Not recovered: the 32B BF16 GGUF size and
sha256, the 32B per-block records (seconds, peak memory, kept epoch) except block 0, and the 32B `qat_gguf.json` check.

```
[2026-11-26T11:30:23Z] q32_convert: exit 0, 201 s
[2026-11-26T11:33:48Z] q32_imatrix_C3: exit 0, 122 s
[2026-11-26T11:38:04Z] kld_q32_Q4_K_M-C3_C1p: exit 0, 6 s
[2026-11-26T11:38:04Z]   chunk PPL ln(PPL(Q)/PPL(base)) KL Divergence Δp RMS Same top p Mean KLD: 0.009854 ± 0.000630 Same top p: 94.485 ± 0.357 %
[2026-11-26T11:38:11Z] kld_q32_Q4_K_M-C3_E1: exit 0, 7 s
[2026-11-26T11:38:11Z]   chunk PPL ln(PPL(Q)/PPL(base)) KL Divergence Δp RMS Same top p Mean KLD: 0.009667 ± 0.000322 Same top p: 95.368 ± 0.329 %
[2026-11-26T11:38:17Z] kld_q32_Q4_K_M-C3_E3: exit 0, 6 s
[2026-11-26T11:38:17Z]   chunk PPL ln(PPL(Q)/PPL(base)) KL Divergence Δp RMS Same top p Mean KLD: 0.012763 ± 0.001021 Same top p: 98.113 ± 0.213 %
q32_qat/blocks.jsonl line 1 (cut at 200 characters): {"block": 0, "seconds": 33.4, "val_mse_before": 0.00027231040294282136, "val_mse_after": 0.00013864605134585872, "val_mse_epochs": [0.00016025445802370086, 0.00013864605134585872], "kept_epoch": 2, "t
[2026-11-26T12:01:16Z] q32 qat: 64 blocks
[2026-11-26T12:01:16Z] q32_qat: exit 0, 1379 s
[2026-11-26T12:06:19Z] q32_qatgguf: exit 0, 303 s
[2026-11-26T12:06:34Z] q32 tuned file 19851336832 bytes, sha256 f925cf72d4f7eb6a
[2026-11-26T12:06:41Z]   chunk PPL ln(PPL(Q)/PPL(base)) KL Divergence Δp RMS Same top p Mean KLD: 0.008350 ± 0.000590 Same top p: 95.025 ± 0.340 %
[2026-11-26T12:06:41Z] kld_q32_Q4_K_M-C3-tuned_C1p: exit 0, 7 s
[2026-11-26T12:06:48Z]   chunk PPL ln(PPL(Q)/PPL(base)) KL Divergence Δp RMS Same top p Mean KLD: 0.008596 ± 0.000434 Same top p: 95.613 ± 0.321 %
[2026-11-26T12:06:48Z] kld_q32_Q4_K_M-C3-tuned_E1: exit 0, 7 s
[2026-11-26T12:06:55Z]   chunk PPL ln(PPL(Q)/PPL(base)) KL Divergence Δp RMS Same top p Mean KLD: 0.010886 ± 0.000976 Same top p: 98.358 ± 0.199 %
[2026-11-26T12:06:55Z] kld_q32_Q4_K_M-C3-tuned_E3: exit 0, 7 s
[2026-11-26T12:08:13Z]   chunk PPL ln(PPL(Q)/PPL(base)) KL Divergence Δp RMS Same top p Mean KLD: 0.000800 ± 0.000025 Same top p: 98.064 ± 0.216 %
[2026-11-26T12:08:13Z] kld_q32_Q8_0_C1p: exit 0, 7 s
[2026-11-26T12:08:21Z]   chunk PPL ln(PPL(Q)/PPL(base)) KL Divergence Δp RMS Same top p Mean KLD: 0.000721 ± 0.000019 Same top p: 98.088 ± 0.214 %
[2026-11-26T12:08:21Z] kld_q32_Q8_0_E1: exit 0, 8 s
[2026-11-26T12:08:28Z]   chunk PPL ln(PPL(Q)/PPL(base)) KL Divergence Δp RMS Same top p Mean KLD: 0.000437 ± 0.000027 Same top p: 99.534 ± 0.107 %
[2026-11-26T12:08:28Z] kld_q32_Q8_0_E3: exit 0, 7 s
[2026-11-26T12:08:28Z] q32 sizes: q32_Q4_K_M-C3-tuned.gguf 19851336832 q32_Q4_K_M-C3.gguf 19851336832 q32_Q8_0.gguf 34820885408
[2026-11-26T12:08:36Z] part 2 (32B): exit 0
[2026-11-26T12:08:36Z] QA_DONE
```

The kept `run.log` ends at `q32_convert` (11:30:23); the next line (the `q32-bf16.gguf` size and sha256) was not printed
by the loop and is lost.
