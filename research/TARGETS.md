# Targets (author, 2026-10-24)

> **Note 2026-11-26**: sessions QC and QA (Qwen2.5-Coder-14B and 32B; KLD against BF16) and QD (14B; against Q8_0)
> measured other models and had no Q6_K or Q8_0-at-target comparison, so they do not move T2 or T3 as defined here (Qwen3-0.6B-Base). They
> show, on one 14B model and one GPU, that the gains carry over: a file with QD's types (rebuilt with QA's imatrix), tuned,
> has 0.59-0.65 of our untuned Q4_K_M's KLD (`RESULTS.md` § Session QA).

> **Update 2026-11-03**: on the desktop GPU (llama.cpp CUDA, GTX 1050 Ti) T2 is 2.06-2.77 (CPU 3.53-4.47) and T3
> 2.63-3.44 (CPU 1.69-2.11): the back end moves both, in opposite directions (`RESULTS.md` § Review 2026-10-28
> cheap checks 1-5). Both remain not met on either back end; the CPU figures below are unchanged as CPU figures.

> **Status 2026-10-28** (the text below is as written 2026-10-24/26, with superseded lines marked): T1 met (session L
> run 2: 0.699-0.732 of Q8_0's KLD at 9 bits per linear weight, measured). T2 not met: the Q6_K-size file with Q6_K
> and Q8_0 tuned is 3.53-4.47 times Q8_0's KLD (QAT run 4; 4.52-5.90 untuned). T3 not met: the default Q4_K_M-size
> allocation with its tiers tuned is 1.69-2.11 times llama.cpp's Q6_K with the same C3 imatrix (session M; 1.68-2.97
> against the C1-imatrix Q6_K in QAT run 3). Below 5 bits per weight see session N (`RESULTS.md` § Session N run 2).
> QAT ran (pilot and runs 2-4) and the embedding is allocated with the linears since session L; sizes since session
> N count linears plus embedding. All figures: llama.cpp KLD on CPU, positions 256-510, one model.

Set by the author on 2026-10-24 in answer to the review's first decision (`research/REVIEW_2026-10-24.md`, Direction).
In the author's words, translated: the largest acceptable error is close to llama.cpp's Q8_0; staying at about 9
bits per weight with less error than Q8_0 is fine; the Q6_K size should come as close to Q8_0's error as possible; at
the Q4_K_M size, coming close to llama.cpp's Q6_K would be very good.

Our reading, for the author to confirm: error is llama.cpp's mean KLD against BF16 (`llama-perplexity`, positions
256-510, sets C1p, C2, E1-E3, the session K protocol); sizes are bits per linear weight, the embedding at Q8_0 in every
file (*superseded 2026-10-24/25*: session L allocates the embedding and measures llama.cpp's default files; session N
counts linears plus embedding); "Q6_K" in T3 is the imatrix file (stricter), the plain file reported too.

| target | size | error |
|---|---|---|
| T1 | up to about 9 bits per linear weight | at most llama.cpp Q8_0's, on every set |
| T2 | the Q6_K size (6.5625) | as close to llama.cpp Q8_0's as possible (ratio reported, no pass mark) |
| T3 | the Q4_K_M size (our file: 4.7749) | near llama.cpp Q6_K's |

## Where session K stands

`scripts/target_gap.py` → `results/desktop/session_k/target_gap.{json,log}`. Measured: llama.cpp KLD of our GGUF
files over llama.cpp's, positions 256-510, range over the five sets (per set in the JSON).

| target | our file | / reference | ratio, measured |
|---|---|---|---|
| T1 | k/Q8_0/k-bf16 (8.4958 bpw) | Q8_0 | 0.873-0.940: met |
| T2 | k/Q6_K/k-only (6.5622 bpw) | Q8_0 | 3.53-4.77 |
| T2 | k/Q6_K/k-bf16 (6.5622 bpw) | Q8_0 | 3.54-4.83 |
| T3 | k/Q4_K_M/k-exact (4.7749 bpw) | Q6_K-imat | 3.50-4.77 |
| T3 | k/Q4_K_M/k-exact | Q6_K | 2.81-4.25 |

Estimated (additive model over harness KL, positions 1-510; not measured, and harness ratios differ from llama.cpp's
by up to 0.15, review finding 3): the linear budget at which allocation over llama.cpp's tiers plus BF16 (runs in
llama.cpp) reaches the harness KL of llama.cpp's Q8_0 file is 8.27 bits per weight, and of its Q6_K-imat file 6.30.
With RTN 7 or idx8 as extra tiers (neither a ggml type): 8.18-8.22 and 6.28-6.29. At 9 bits per weight the
prediction is 0.64 of Q8_0's KL with BF16 as the exact tier, 0.48 with idx8.

## Where session L stands (2026-10-25)

Measured, llama.cpp KLD (positions 256-510, five sets), `RESULTS.md` § Session L run 2 (`analysis_phase3.md`). The
tied embedding is now allocated with the linears, and llama.cpp's default files (embedding Q6_K below Q8_0, which
session K's references did not use) are measured too.

| target | our file | / reference | ratio |
|---|---|---|---|
| T1 | 9 bits per linear weight, 666,972,160 B | Q8_0 (639,446,816 B) | 0.699-0.732: met |
| T2 | default Q6_K size, 495,098,880 B | Q8_0 | 4.52-5.90 |
| T3 | 434,376,704 B (q8_0-embedding Q4_K_M size) | default Q6_K-imat (495,107,136 B) | 1.57-1.80 |
| T3 | default Q4_K_M size, 396,701,696 B | default Q6_K-imat | 2.49-3.10 |

Against llama.cpp's own default files at their sizes: 0.57-0.75 (Q4_K_M), 0.76-0.88 (Q6_K). With QAT (2026-10-25, `RESULTS.md` § QAT run 3): the
allocation at the default Q4_K_M size with its Q5_K and Q4_K linears tuned, 396,701,696 bytes, has 0.42-0.61 of
llama.cpp's default Q4_K_M KLD and 1.68-2.97 times its default Q6_K's (T3; English 1.68-1.70, Catalan 2.15-2.29, code
2.97); the tuning used English data only. The consequences below
(written for session K) still hold for T2: allocation does not close it.

*2026-10-26 status note on T2* (`research/cloud/act_floor/ACT_FLOOR.md`, measured on one x86 CPU with llama.cpp
b11727): converting the activations to q8_K adds 0.0058-0.0078 to the KLD of pure Q6_K, Q5_K_S and Q4_K_S files,
while the whole KLD of a pure Q8_0 file is 0.002165. *Estimate*, assuming that gap stays as the weight error falls
(measured only across types, not across tunings): on llama.cpp's CPU back-end, a file made mostly of k-quant tensors
cannot reach Q8_0's KLD however exact its weights, so T2 is bounded by the engine; measured on a dequantized (F32)
twin, the weights alone can still be compared. GPU back-ends were not measured.
*2026-10-26:* measured on one GPU (GTX 1050 Ti, `RESULTS.md` § Act floor on GPU): the Q6_K gap is 0.0012 there, below
Q8_0's whole KLD (0.0022), so on that back-end T2 is not bounded by the engine.

## Consequences

- T1 holds now at 8.50 bits per weight; spending up to 9 bits lowers the error further (estimate above; ~~no file
  above 8.50 bpw was built or measured~~ *2026-10-28: the 9-bpw file was built and measured in session L run 2,
  0.699-0.732, table above*).
- T2 and T3 are out of reach for allocation over the existing tiers: each is about 1.5-1.7 bits per weight short
  (estimated: 8.27 - 6.56 for T2, 6.30 - 4.77 for T3). The gap has to come from tiers with less error at the same size,
  not from where the bits go. Candidates in this repo and what is known of each:
  - ECSQ (track B): 0.47-0.51 bits per weight smaller than RTN 3-5 at equal weighted error, 0.28 than Q4_K (measured on
    weighted error, not KL; `RESULTS.md` § Track B); against the k-quants (0.28) about a sixth of the gap if it
    carried over to KL (hypothesis); variable-length codes, not a ggml type.
  - QAT (`research/QAT_PLAN.md`): ~~not run; needs the author's go-ahead~~ *approved 2026-10-24, run as the pilot
    and runs 2-4 (`RESULTS.md`); T2 3.53-4.47, T3 1.69-2.11 after tuning, neither met.*
  - GPTQ in the 5-7 bpw region (not run).
  - The embedding (26% of the weights, ~~fixed at Q8_0~~ *allocated since session L, 2026-10-24/25*): demoting it at the Q4_K_M size frees about 9% of the file
    for the linears (review estimate); its own cost is 18.8% of Q8_0's harness KL.
  These are listed, not ranked; ~~none has been measured against T2 or T3~~ (2026-12-12: QAT and the embedding were measured
  against both, see the status note at the top).
