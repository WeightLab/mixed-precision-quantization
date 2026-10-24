# Raw-data archive

Built 2026-10-24 (to-do 5, `INVENTORY.md`). One archive of the bulky raw data that git does not track, from the two
machines that hold it. Packing copied the files; no original was moved or deleted.

- File: `mpq_raw_2026-10-24.tar.xz`, on the desktop's F: drive under `wsl/archive/` (not in git, not uploaded anywhere).
- Format: tar, compressed with `xz -9e -T4` (LZMA2, preset 9 extreme, 4 threads; the threaded mode splits the input
  into blocks, which costs a little ratio against one thread).
- Size, checksum, build time and the result of the checks: `results/archive/archive_conditions.txt`.
- Checks: `xz -t`, then `tar -d` (content comparison) of every archived file against its source; the dev box files were
  first copied to the desktop and checked there against their sha256 (`results/archive/verify_devbox.txt`: `sha256sum -c` exit 0, 1,700 of 1,700 equal).

## Contents

Per-file sizes and sha256 checksums, path as inside the archive:
`results/archive/devbox_index.tsv` (1,700 files, 8.964 GB) and `results/archive/desktop_index.tsv` (53 files,
29.794 GB); 38.758 GB before compression. The two index files are also inside the archive.

| path in the archive | bytes | what | source |
|---|---|---|---|
| `devbox/results/devbox/adapter/ref_C1p`, `ref_C2` | 4.97 GB | fp16 reference log-probs of the adapter study's low-memory evaluation | `mpq/lowmem.py`, 2026-10-20/21 |
| `devbox/results/devbox/adapter/fits/` | 0.36 GB | the fitted adapters A, B per matrix (6 configurations × 196) | `mpq.adapter` |
| `devbox/results/devbox/adapter/dry_run/` | 0.31 GB | the adapter study's dry run | — |
| `devbox/results/devbox/proxies/qwen3-0.6b-base/H` | 1.76 GB | input Hessians XᵀX/n per linear on C1 (used by GPTQ, track B, the adapters) | `mpq.proxies`, 2026-10-19 |
| `devbox/results/devbox/proxies/smollm2-135m/H`, `devbox/results/intel-host/proxies/smollm2-135m-check/H_bg3` | 0.81 GB | the same for SmolLM2-135M (check run) | 2026-10-19 |
| `devbox/work/test_baselines/` | 0.73 GB | GGUF files of the baseline tests | `tests/test_baselines.py` |
| `devbox/work/`, `devbox/data/raw/` (rest) | small | dry runs, logs, raw Wikipedia JSON used to build the data sets | — |
| `desktop/work/llamacpp_f/*.gguf`, `imatrix-C1.gguf`, `C1.txt` | 7.16 GB | llama.cpp b11727 files: BF16 GGUF, the imatrix, every quantized file of sessions F, G, K | `scripts/prep_baselines.py llamacpp` |
| `desktop/work/session_h/` | 5.23 GB | session H's five GGUF files, BF16 logit bases (`.kld`), texts | `scripts/session_h.py` |
| `desktop/work/session_k_gguf/` | 12.54 GB | session K's GGUF files (Q8_0, Q6_K, Q5_K_M, Q4_K_M sizes), logit bases for C1p, C2, E1-E3 | `scripts/session_h.py` |
| `desktop/work/f32/` | 4.87 GB | session H's F32 base and logit bases (activation-quantization check) | — |

## Not archived, and how to regenerate

- `desktop/work/llamacpp_f/<type>/` (12 directories × 2.38 GB, `results/archive/desktop_excluded.tsv`): every linear
  dequantized to `.npy`, derived from the GGUF file of the same name in the archive by `scripts/prep_baselines.py
  llamacpp` (gguf-py `dequantize`); session H showed the path bit-exact against ggml's own `to_float`.
- `work/llama.cpp/` on both machines: the llama.cpp source at b11727 and its build (`scripts/build_llamacpp.sh`).
- Code copies under `runs/*_code/` on the desktop: tarballs of git commits named in each run's conditions file.
- Python environments and caches.
