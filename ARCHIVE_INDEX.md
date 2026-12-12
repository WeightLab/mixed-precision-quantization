# Raw-data archive

Built 2026-10-24 (to-do 5, `INVENTORY.md`). One archive of the bulky raw data that git does not track, from the two
machines that hold it. Packing copied the files; no original was moved or deleted.

- File: `mpq_raw_2026-10-24.tar.xz`, on the desktop's F: drive under `wsl/archive/` (not in git, not uploaded anywhere).
- Format: tar, compressed with `xz -9e -T4` (LZMA2, preset 9 extreme, 4 threads; the threaded mode splits the input
  into blocks, which costs a little ratio against one thread).
- Size: 20,825,322,436 bytes (20.83 GB), 0.537 of the 38.758 GB packed; sha256
  `4abb434c575f1ce418a7175922bffd744ca6340d645a6aa3fbd22f3f5684221f`; packing took 11,794 s (3.3 h) on the desktop's
  4 cores (`results/archive/archive_conditions.txt`; build script `results/archive/arch_make.sh`, paths replaced).
- **Paths inside the archive**: every member carries a `desktop/work/` prefix, the dev box files too
  (`desktop/work/devbox/...`) and the two index files (`desktop/work/devbox_index.tsv`, `desktop/work/desktop_index.tsv`):
  the build applied `tar --transform 's,^,desktop/work/,S'` to all members, not only to the desktop's. The table below
  gives the intended paths; prefix them with `desktop/work/` when extracting. The archive was not rebuilt.
- Checks: the dev box files were first copied to the desktop and checked there against their sha256
  (`results/archive/verify_devbox.txt`: `sha256sum -c` exit 0, 1,700 of 1,700 equal). `xz -t` passed. The planned
  `tar -d` comparisons checked nothing (2026-10-24, kept as `compare_devbox_failed.txt` and
  `compare_desktop_failed_head.txt`): the prefix above made the dev box pattern match no member, and the desktop
  comparison went through symlinks on the Windows drive, where every stat failed ("Invalid cross-device link").
  Replacement check, `results/archive/verify_archive.py`: every member read from the xz stream, its size and sha256
  compared with the two index files. First run: the 53 desktop files equal, the 1,700 dev box files unmatched because
  the desktop copy of the dev box index has no `devbox/` prefix (`verify_archive_run1_mapping_error.txt`). Second run,
  mapping fixed (`verify_archive.txt`, 2026-10-24 19:52-20:49 UTC): **1,753 of 1,753 files equal** in size and sha256,
  none missing; the only members not in an index are the two index files.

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

## Not yet archived: raw data made after 2026-10-24 (noted 2026-10-28, review)

On the desktop under `work/`, not in the archive above and without recorded sha256: the GGUF files of session L run 2,
sessions M and N and QAT runs 2-4; the tuned tensors (`work/qat/...`); the C3 tier files and C3 imatrix; the
long-context logit bases. Their sizes and bit-exactness checks are recorded (`h0_files.json`, `qat_gguf.json`); only
the act-floor GGUFs have sha256 (`research/cloud/act_floor/gguf_sha256.txt`). To do: write the sha256 of the kept files
into each result directory and add them to an archive. The tuned tensors are not shown to be regenerable bit for bit
(seeded; GPU determinism ~~not checked~~ checked once on 2026-11-03, see the last paragraph). 2026-10-28: not done, the desktop's SSH host key no longer matched the recorded
one, so the session stopped before connecting.

*Update 2026-11-03 (review 2026-10-28 cheap check 5):* the sha256 are now recorded, the files are still not in
an archive. `results/desktop/review_checks/a5/work_sha256_after_2026-10-24.tsv` lists path (under the desktop's
`work/`), size and sha256 of every file modified after 2026-10-24 21:00 UTC (6,818 files, 170.645 GB; the llama.cpp
build excluded; script `review_checks/run_a5.sh`). The file list was taken at 2026-11-03 16:54 UTC and hashed by
17:53 UTC while the A2/A3 runs went on, so files written after 16:54 (the A3 GGUFs, QAT run 5) are not in it. Per
directory: `llamacpp_f` 990 files, 13.724 GB (session N tier files and GGUFs); `llamacpp_m3` 1,194, 18.107 GB (C3
imatrix, its GGUFs and tier files); `long_ctx` 9, 29.801 GB; `m_gguf` 22, 22.364 GB; `n_gguf` 24, 12.299 GB; `qat`
4,501, 23.649 GB (tuned tensors); `qat_gguf` 23, 11.209 GB; `r4_gguf` 21, 22.107 GB; `session_l` 4, 2.342 GB;
`session_l_gguf` 30, 15.042 GB. Determinism of the tuned tensors: session M's pure Q4_K tuning, run again with
seed 0 on 2026-11-03, gave the same 196 files byte for byte (`review_checks/a2/codes_compare.json`), so that run is
regenerable on this GPU and software; the others were not repeated.

*2026-12-12:* nothing from 2026-11-09 on is archived. The desktop keeps the GGUFs and tuned tensors of sessions AQ, PT, AX,
AQ4, PB, TA and the stock control in its work folder (about 30 GB, `research/AUTOQUANT_PLAN.md`). Session QC's and
QA's files went with the pod and the droplet: only the logs, the per-block records and the checks in `results/` remain
(QC's tuned file sha256 is in `RESULTS.md` § Session QC).
