# Inventory of the mixed-precision work, 2026-10-19 to 2026-11-26

*Updated 2026-10-28 after the review of that day (`research/REVIEW_2026-10-28.md`): rows for 2026-10-24 to 2026-10-26
added, statuses brought up to date; the rest as written 2026-10-24. Updated 2026-12-12: rows for 2026-11-09 to 2026-11-26,
§ 4 and § 6 brought up to date; sections not mentioned are as of 2026-10-28.*

Written 2026-10-24 (to-do 5 of the author's list of that day). Every session, study, plan, result directory and
conclusion of this repository, in date order, with its status. Dates are commit dates from `git log` (UTC). Numbers are
not repeated here except as one-line headlines; each row points to the `RESULTS.md` section and the data that hold
them (NORMS 4.3). Nothing was deleted to write this; superseded data stay in place and are labelled below.

## 1. Metrics: which results use which

| metric | what it averages | used by | status |
|---|---|---|---|
| harness KL, all positions (`mean_kl`) | KL(BF16 ‖ quantized) per token over the 511 logit positions of each 512-token sequence | sessions A, B, the adapter study, sessions C-G, session I's plan, `docs/size_vs_kl.png` | **superseded for comparisons** on 2026-10-23 (60d1486): position 0 carries 39-72% of it for llama.cpp's files and 71% for uniform RTN 8 (`RESULTS.md` top correction, § Session H). The records stay valid measurements of that metric |
| harness KL, positions 1-510 (`mean_kl_pos1`) | the same without position 0 | step 1 onward (a908db5): steps 2-3, GPU validation, sessions S and K | current primary metric |
| harness KL, positions 256-510 | second half of each sequence | position split of session H; recorded by the harness since step 1 | used to match llama.cpp's measure |
| position-0 KL | the logits after one token | position-0 sensitivity, step 0 | diagnostic |
| `llama-perplexity --kl-divergence` mean KLD | positions 256-510 of each chunk, llama.cpp's own forward pass | sessions H, K, L onward (GGUF files) | current for files run in llama.cpp |
| activation-weighted error tr(D H Dᵀ), MSE | per matrix, no model run | track B (ECSQ), proxies, `kquant_errors.json` | proxy only; session G showed it does not predict KL across tier types |

Sessions A and B (2-6 bits) and the adapter study were not re-measured over positions 1-510.

## 2. Timeline

| date | work | machine | predictions (commit) | data | status | headline, where |
|---|---|---|---|---|---|---|
| 2026-10-19 | literature reviews, four independent reviews, round-1 plan (H1-H9) | dev box | round 1 ab1bef8 | `research/` | plan superseded by the sessions below; kept as written | `research/ANALYSIS.md`, `PLAN_ROUND1.md` |
| 2026-10-19 | data sets (sha256 manifest), KL harness, noise floor on SmolLM2-135M | dev box CPU | ab1bef8 (noise floor) | `results/devbox/noise_floor_smollm2/`, `make_data/` | done; noise-floor prediction missed (1.153e-3 > 1e-4) | `PREDICTIONS.md` note 2026-10-19 |
| 2026-10-19 | track B: ECSQ vs fixed rate, MSE and activation-weighted error (H9) | dev box | ab1bef8 | `results/devbox/ecsq/` | done, storage only, no KL; **not in `RESULTS.md` before this inventory** (added 2026-10-24) | H9 held: ECSQ g128 0.47-0.51 bpw below RTN g128 at equal weighted error (median), 0.28 below Q4_K; `ecsq/qwen3-0.6b-base-weighted/summary.md` |
| 2026-10-19 | proxies P1/P3 and Hessians on C1 | dev box, Intel host | — | `results/devbox/proxies/`, `results/intel-host/proxies/` | done; Hessians untracked (in the archive, § 7) | used by session A's H2/H6 and by GPTQ |
| 2026-10-19 | baselines (llama.cpp b11727, GPTQ, HQQ, AWQ-style, rotation), tests and mutants | dev box | — | `results/devbox/baselines/`, `mutants_*` | done | used in session B |
| 2026-10-19 | **session A**: matrix and unit allocations, RTN g128, 2-4 bits | RTX 3090 pod, 3.0 h, about 0.9 $ | ab1bef8 | `results/rtx3090/session_a/` | all-position metric; reviewed (668c981) | best 0.79-0.88 of uniform at B₄, H1 (≤ 0.75) not reached; `RESULTS.md` § Session A |
| 2026-10-19/20 | **session B**: GPTQ and llama.cpp baselines, measured 5/6-bit costs, allocations | RTX 3090 pod | 8990e6a | `results/rtx3090/session_b/` | all-position metric | RTN allocation 1.16/1.07/1.01 of Q4_K_M-imat; imatrix and GPTQ gains domain-dependent; § Session B |
| 2026-10-20 | entropy of RTN codes and Shannon lower bound | dev box | — | `results/devbox/q8_entropy/` | done; **not in `RESULTS.md` before this inventory** (added 2026-10-24) | RTN 8 g128 codes 7.63 bits of entropy for 8 stored; `q8_entropy/summary.md` |
| 2026-10-20/21 | **adapter study**: low-rank fp16 adapters on RTN 3/4 bits | dev box CPU | bdc2fd5 | `results/devbox/adapter/` | all-position metric; closed: not the route for 5-7 bpw | 0.38-0.60 of RTN at rank 8, loses to the uniform curve from r32; § Adapter study |
| 2026-10-22 | **session C**: 5-7 bpw allocations with an exact tier | desktop CPU | c0da95d | `results/desktop/session_c/` | **headline superseded** (all positions): 0.67-0.76 became 0.78-0.81 at 5-6 bpw and 1.36 at 7 over positions 1-510 | § Session C, § Session H second table |
| 2026-10-22 | **session D**: 7-8.2 bpw frontier | desktop CPU | ba7bea0 | `results/desktop/session_d/` | **headline superseded**: 0.34 of uniform 8 became 1.17 over positions 1-510 | § Session D, § Session H |
| 2026-10-22 | **session E**: 7-bit costs in a uniform-7 background (48 matrices) | desktop CPU | 0b52637 | `results/desktop/session_e/` | all-position costs; the 7-bit costs of all 196 matrices over positions 1-510 were measured 2026-10-24 (session K r7) | § Session E |
| 2026-10-22/23 | **session F**: against llama.cpp without imatrix | desktop CPU | 7f70bb3 | `results/desktop/session_f/` | **headline superseded**: 0.32-0.77 became 1.04-1.21 over positions 1-510 | § Session F, § Session H |
| 2026-10-23 | **session G**: llama.cpp with imatrix, k-quant tiers | desktop CPU | 767a1d6 | `results/desktop/session_g/` | **headline superseded**: 0.26-0.73 became 0.77-1.01 over positions 1-510 (the gain at the Q6_K size remains) | § Session G, § Session H |
| 2026-10-23 | `docs/size_vs_kl.png` | dev box | — | `docs/size_vs_kl.*` | all-position metric (stated in the correction) | — |
| 2026-10-23 | **session H**: session G's arms as GGUF files; position split; the correction | desktop CPU | 6d2ef13 | `results/desktop/session_h/` | current; found the position-0 artifact | 196/196 linears bit-exact; llama.cpp KLD 0.78-0.80 of Q6_K-imat, 0.89 at the Q8_0 size, 0.99 at Q5_K_M; § Session H |
| 2026-10-23 | session I: smallest file at llama.cpp's accuracy | — | ac2b4dc | `results/desktop/session_i/i_plan.json` | **not run**: its targets are all-position KL; replaced by session K's iso-error stage (2026-10-24) | `PREDICTIONS.md` § Session I status |
| 2026-10-23 | position-0 sensitivity | desktop CPU | d8507b4 | `session_h/pos0_sensitivity.*` | current | two last-layer MLP matrices hold 97-99% of the position-0 cost (99.7% with a third); § Session H |
| 2026-10-23 | review and plan of steps 0-5 | dev box | — | `research/REVIEW_2026-10-23.md` | steps 0-3 done, step 5 partly (session S, K) | — |
| 2026-10-23 | step 0: position-0 costs at nine tiers | desktop CPU | 7d1b4c6 | `results/desktop/step0/` | current | § Step 0 |
| 2026-10-23 | step 1: harness records positions 0, 1-510, 256-510 | — | — | `results/desktop/step1/suite.txt` | code change (a908db5) | — |
| 2026-10-23 | step 2: costs corrected to positions 1-510 | desktop CPU | 41c9ed8 (not predictions-only, noted) | `results/desktop/step2/` | current | correction exact to 0.12%; § Step 2 |
| 2026-10-23 | step 3: allocation for positions 1-510 with estimated k-quant costs | desktop CPU | 9fd5e99 | `results/desktop/step3/` | Q6_K/Q5_K_M arms **superseded** by session K (estimated costs 9.4× off on one matrix); Q8_0 rows stand | § Step 3 |
| 2026-10-23 | GPU validation: GTX 1050 Ti against the CPU | desktop GPU | 56b0bb2 | `results/desktop/gpu_check/` | current; later harness runs on the GPU (llama.cpp KLDs stayed on the CPU until 2026-11-03) | 5.3e-5 relative; § GPU validation |
| 2026-10-23 | **session S**: SmolLM2-360M, positions 1-510 | desktop GPU | 22f1ac0, 6bca96d | `results/desktop/session_s/` | current; against uniform RTN only | 0.53-0.85 of uniform RTN; § Session S |
| 2026-10-24 | **session K** phases 1-2: measured k-quant costs, allocations at Q8_0/Q6_K/Q5_K_M sizes | desktop GPU | 24e8146, 03d402e | `results/desktop/session_k/` | current | 0.725-0.878 of llama.cpp-imatrix on the probe sets; § Session K |
| 2026-10-24 | session K held-out sets and GGUF files | desktop GPU, CPU | b4f990d | `session_k/`, `session_k_gguf/` | current | held-out 0.71-0.96; llama.cpp KLD 0.67-0.98; § Session K held-out |
| 2026-10-24 | session K iso-error | desktop GPU | ccbb0b3 | `session_k/k_iso_plan.json`, `analysis_phase4.*` | current | 0.5-2.4% smaller at llama.cpp's error (E1, E2); § Session K smallest size |
| 2026-10-24 | session K ladder and BF16 promotions | desktop GPU | 21da701 | `session_k/k_ladder_plan.json`, `analysis_phase5.*` | current | no matrix free to demote; § Session K demoting |
| 2026-10-24 | QAT plan | — | — | `research/QAT_PLAN.md` | approved by the author 2026-10-24; run below | — |
| 2026-10-24 | session K Q4_K_M reference, RTN 7 costs, plans, 7-bit sensitivity | desktop GPU | 39b43b6 | `session_k/` (`run_q4ref_r7.log`, `k_q4_plan.json`, `k_r7_plan.json`, `r7_sensitivity.json`) | current; first attempt failed (`run_q4ref_failed.log`) | § Session K Q4_K_M reference |
| 2026-10-24 | session K Q4_K_M-size and 7-bit evaluation, Q4 GGUF | desktop GPU, CPU | 2bcf53a | `session_k/`, `session_k_gguf_q4/` | current | 0.74-0.84 of Q4_K_M-imat in the harness, 0.76-0.87 in llama.cpp; RTN 7 tier 0-5%; § Session K at the Q4_K_M size |
| 2026-10-24 | llama.cpp port design (idx8, Q7) | — | — | `research/LLAMACPP_PORT_DESIGN.md` | design only, waits for the author | — |
| 2026-10-24 | targets T1-T3 set by the author | — | — | `research/TARGETS.md` | current (status note 2026-10-28) | T1 met; T2, T3 not met |
| 2026-10-24 | **session L run 1**: embedding costs, layer 2's down_proj, one-tensor recipes | desktop GPU | 65bb32d | `results/desktop/session_l/` | current; first launch failed (`failed1_*.log`, fixed d2906a5) | embedding Q6_K / Q8_0 cost 10.9; down_proj anomaly not a few weights; § Session L run 1 |
| 2026-10-24/25 | **session L run 2**: embedding allocated, llama.cpp default files, targets | desktop GPU, CPU | e630b77 | `session_l/`, `session_l_gguf/` | current | 0.57-0.75 of default Q4_K_M, 0.76-0.88 of default Q6_K (llama.cpp KLD); T1 met at 9 bpw; § Session L run 2 |
| 2026-10-24/25 | **QAT pilot, diagnostic, run 2**: Q4_K tensors tuned against BF16 block outputs | desktop GPU, CPU | e630b77, c24dfac, eea494b, b1cdab3 | `results/desktop/qat/` | current | tuned Q4_K file 0.50-0.87 of llama.cpp's KLD at the same size; § QAT pilot |
| 2026-10-25 | **QAT run 3**: Q5_K tuned, tuned tiers in the allocation | desktop GPU, CPU | cc2e8dd | `qat/` | current | 0.42-0.61 of default Q4_K_M; T3 1.68-2.97; § QAT run 3 |
| 2026-10-25 | **session M**: mixed calibration C3 for both sides, long context L1-L3 | desktop GPU, CPU | eb324bc | `results/desktop/session_m/` | current | C3 imatrix moves llama.cpp by ≤ 15%; gains hold at 2048 tokens; T3 1.69-2.11; § Session M |
| 2026-10-25 | **QAT run 4**: Q6_K and Q8_0 tuned (T2) | desktop GPU, CPU | e68afdf | `qat/` | current | T2 4.48-5.45 → 3.53-4.47 times Q8_0's KLD; § QAT run 4 |
| 2026-10-25 | act floor (cloud CPU), moved from mantissa-compression 2026-10-26 | cloud x86 CPU | aad14ed | `research/cloud/act_floor/` | current | file minus F32 twin 59.9% (Q8_0), 43.6% (Q6_K) of the KLD; `ACT_FLOOR.md` |
| 2026-10-25 | **session N run 1**: IQ4_XS and Q3_K tiers, plan near 4 bpw | desktop GPU | b32b405 | `results/desktop/session_n/` | current | § Session N run 1 |
| 2026-10-25/26 | **session N run 2**: files near 4 bpw in the harness and llama.cpp | desktop GPU, CPU | 7f1a191 | `session_n/run2/` | current; calibration asymmetry stated (2026-10-28) | 4.00-bpw file 0.39-0.49 of Q3_K_S's KLD; § Session N run 2 |
| 2026-10-26 | **act floor on GPU** and min-term test | desktop GTX 1050 Ti, CPU | 822464c, c7f1088 | `results/desktop/act_floor_gpu/` | current; one GPU | Q6_K floor 0.0012; CUDA DP4A min term causes the Q4_K/Q5_K gap; § Act floor on GPU |
| 2026-11-03 | **review 2026-10-28 cheap checks 1-5**: GPU re-score, QAT seed repeat, C3 costs, C3 references, sha256 | desktop GPU, CPU | ed1973b, e11b19b (code ea5ad0e) | `results/desktop/review_checks/` | current | T2 GPU 2.06-2.77, T3 GPU 2.63-3.44; tuning deterministic; § Review 2026-10-28 cheap checks 1-5 |
| 2026-11-03 | **idx8 tensors in a GGUF** decoded at load in llama.cpp | dev box CPU | 0ec8f1f | `results/devbox/idx8_gguf/` | current; CPU only | 197 of 197 lossless, file 0.677 of BF16, load +1.5 s; § idx8 tensors in a GGUF |
| 2026-11-05 | **idx8 of F16 tensors** (`scripts/idx8_gguf.py`, `scripts/f16_low3.py`) | desktop GTX 1050 Ti | gguf-compression 90cbf3c | gguf-compression `results/generation/round11/` | current | 197 of 197 lossless on two files, 0.677 and 0.863 of F16; gguf-compression `RESULTS.md` section 35 |
| 2026-11-09 | **placement step 1**: time per byte by type on CPU and GPU, cost of a CPU/GPU split (Qwen3-1.7B) | desktop GTX 1050 Ti, CPU | § Placement step 1 | `results/desktop/placement/` | current; times are the patched build's (correction 2026-11-11, stock control below) | § Placement step 1 |
| 2026-11-09 | **placement step 2**: layer types and `-ngl` chosen together under a VRAM budget | desktop | § Placement step 2 | `results/desktop/placement/placement2*` | superseded as a comparison by session AQ (beats `--pure` files, not llama.cpp's imatrix mixes) | § Placement step 2 |
| 2026-11-09/10 | **session AQ**: automatic pipeline (imatrix, llama.cpp's mixes, block-wise tuning, written file) | desktop | 6f93abb | `results/desktop/autoquant/run/` | current | tuned / untuned 0.51-0.77 at the same size; § Session AQ |
| 2026-11-10 | **session PT**: placement over imatrix and tuned tiers, against llama.cpp's mixes | desktop | 9b31c33 | `results/desktop/placement_tiers/` | current | with the imatrix, layer 2 no longer dominates; § Session PT |
| 2026-11-10 | **session AX**: the AQ pipeline on SmolLM2-1.7B (Llama architecture) | desktop | 64f38fa | `results/desktop/autoquant_models/ax/` | current | tuning works there, gains less on English than Catalan; § Session AX |
| 2026-11-10/11 | **session AQ4**: the AQ pipeline on Qwen3-4B, larger than the card | desktop | § Session AQ4 | `results/desktop/autoquant_models/aq4/` | current | tuning fits the 4 GB card with checkpointing; § Session AQ4 |
| 2026-11-11 | **session PB**: BF16 as a layer and output type in session PT's search | desktop | 54ba3c9 | `results/desktop/placement_tiers/` | current | no arm takes BF16; § Session PB |
| 2026-11-11 | **session TA**: types and placement first, then the chosen file tuned as a whole | desktop | 641799d | `results/desktop/tune_after/` | current | 5 of 6 tuned arms below the tuned mix; § Session TA |
| 2026-11-11 | **stock-build control**: the patched desktop build against stock llama.cpp | desktop | § Stock-build control | `results/desktop/stock_control/` | current | same quantized bytes; placement ratios hold on stock; § Stock-build control |
| 2026-11-13 | **session QC**: the AQ pipeline on Qwen2.5-Coder-14B-Instruct | RunPod A40 | § Session QC | `results/pods/session_qc/` | current; two failed attempts kept | tuned 0.77-0.85 of bartowski's Q4_K_M; § Session QC |
| 2026-11-13 | **session QD**: layer types and `-ngl` together, Qwen2.5-Coder-14B on the GTX 1050 Ti | desktop | c54e05f | `results/desktop/session_qd/` | current; KLD against Q8_0 | eqtime 0.72-0.81 of Q4_K_M's KLD at the same speed; § Session QD |
| 2026-11-26 | **session QA**: block-wise tuning on an AMD MI300X; 14B uniform and mixed-precision (QD's eqtime) files, 32B | MI300X (AMD Developer Cloud) | c109aa8, 6199b06 | `results/mi300x/session_qa/` | current; 32B part transcribed (files lost at the fetch) | mixed tuned 0.59-0.65 of untuned Q4_K_M's KLD; tuning 5.1x the A40's speed; § Session QA |

*Gap, noted 2026-11-26, closed 2026-12-12:* the rows for the sessions of 2026-11-09/13 were added on 2026-12-12; each points to its `RESULTS.md` section, which holds the numbers.

## 3. Superseded, wrong or failed: where each is labelled

| item | what was wrong | labelled in |
|---|---|---|
| all-position KL headlines of sessions C-G | position 0 dominates; gains shrink or reverse over positions 1-510 | `RESULTS.md` top correction and a status line under each of sessions C-G; § Session H second table |
| sessions A, B, adapter study | the same metric; not re-measured | `RESULTS.md` top correction; status lines added 2026-10-24 by this inventory |
| step 3 Q6_K/Q5_K_M arms | estimated k-quant costs (one matrix's Q4_K cost 9.4× the estimate) | `RESULTS.md` § Step 3, dated note |
| session G's first cost estimate | KL not proportional to weighted error across tier types | § Session G failures, `g_validation.json` |
| session D budget 7.6797 in the prediction text | the code ran 7.6836 | § Session D failures |
| commit 60d1486 `position_split.json` | the metrics table overwrote the raw file | § Session H failures; raw file restored |
| commit 41c9ed8 | not a predictions-only commit | § Step 3 failures |
| session H first launch | 128 sequences instead of 16 | § Session H failures |
| step 3 first launch | stage named "s3" skipped | § Step 3 failures |
| session K q4-ref first launch (a8e84dc) | stages missing from the dispatch table | `session_k/run_q4ref_failed.log`, `tests/MUTANTS.md` M-K19 |
| session K Q4_K_M log line | the log prints the all-position KL (0.0701 / 0.0842); read once as positions 1-510 and corrected before use | `PREDICTIONS.md` SKQ-1 check |
| file modes 755 on three result files | chmod error | 3d40e66 |
| prediction misses | every miss is kept under its check in `PREDICTIONS.md` | — |

## 4. Parked or not done, and why

| path | state | blocked by |
|---|---|---|
| ECSQ / entropy-coded tiers (track B) | 0.28 bpw below Q4_K at equal weighted error, storage only | never measured in KL or in an allocation; forgotten after round 1 (no decision recorded) |
| entropy coding of the k-quant codes | RTN 8 codes have 7.63 bits of entropy; `gguf-compression` (sibling repo) estimated an idx8-style coded Q8_0 file at 94.90% of its size | not combined with the allocation; no runtime |
| ~~QAT / tuning the k-quant tensors~~ | ~~plan written~~ | *run 2026-10-24/25 (pilot, runs 2-4); see § 2* |
| idx8 and Q7 in llama.cpp | idx8 done 2026-11-03 (§ idx8 tensors in a GGUF); Q7 not built | Q7 gated by a Python measurement |
| session I | plan only | superseded (metric) |
| GPTQ inside the 5-7 bpw allocations | session B only, at 3-4 bits | not run in sessions C-K (no decision recorded) |
| downstream task evaluation | none | not planned; KL only |
| speed of any mixed file | measured with interleaved rounds from 2026-11-09 (placement steps, PT, QD) | done for those sessions |
| H200 rental, laptop Fisher run | on hold (the author's to-do list) | funds |
| MoE models (round-1 scope) | not started | after the dense model |
| second model against llama.cpp | done from 2026-11-09: sessions AQ, AX, AQ4, QC, QA | - |

## 5. Documents

| file | written | status |
|---|---|---|
| `README.md` | 2026-10-19 | status line was stale (round 1, "no experiment has run"); updated 2026-10-24 to point here; rewritten for publication 2026-12-12 |
| `RESULTS.md` | 2026-10-19 onward | current; correction at the top (2026-10-23) |
| `PREDICTIONS.md` | 2026-10-19 onward | current; predictions unchanged, dated checks below each |
| `research/ANALYSIS.md`, `PLAN_ROUND1.md`, `literature_*.md`, `methodology_review.md`, `review_2026-10-19/` | 2026-10-19 | round 1, historical |
| `research/SESSION_A_PROTOCOL.md`, `SESSION_B_PROTOCOL.md` | 2026-10-19 | protocols as run |
| `research/ADAPTER_PROTOCOL.md` | 2026-10-20/21 | protocol with deviations |
| `research/SESSION_C_PROTOCOL.md` | 2026-10-22 | protocol with run notes |
| `research/STEP3_RUNTIME.md`, `LITERATURE_POSITION0.md`, `REVIEW_2026-10-23.md`, `SESSION_S_PLAN.md`, `SESSION_K_PLAN.md` | 2026-10-23 | plans as written |
| `research/QAT_PLAN.md` | 2026-10-24 | approved and run (status note 2026-10-28) |
| `research/LLAMACPP_PORT_DESIGN.md` | 2026-10-24 | design awaiting the author |
| `research/TARGETS.md` | 2026-10-24 | targets and their status (note 2026-10-28) |
| `research/SESSION_N_PLAN.md`, `research/cloud/act_floor/` | 2026-10-25 | plan as written; cloud study with its own README |
| `research/REVIEW_2026-10-24.md`, `REVIEW_2026-10-28.md` | 2026-10-24, 2026-10-28 | fresh-eyes reviews; corrections dated in the files they touch |
| `METHODOLOGY.md` | 2026-10-28 | the protocol common to all sessions |
| `docs/INTERFACES.md` | 2026-10-19 | conventions of the round-1 tools |
| `docs/size_vs_kl.png` | 2026-10-23 | all-position metric |
| `tests/MUTANTS.md` | 2026-10-19 onward | every mutant and whether it was caught |

~~Missing against NORMS § 4: a `METHODOLOGY.md`~~ (written 2026-10-28); no `CHANGELOG.md` (corrections are dated inside
`RESULTS.md`).

## 6. Code and tests

~~46 scripts~~ 73 Python scripts in `scripts/` on 2026-12-12 (one driver and one analysis script per session, plus tools), the `mpq/` package, ~~17~~ 38 files in
`tests/`; the last full suite on file: 286 passed, 5 skipped (`results/desktop/review_checks/suite_code.txt`, 2026-11-03); before it 284 passed, 2 skipped with reasons (`results/desktop/session_n/run2/suite_code.txt`,
2026-10-25); commit b6dabab's message says 288 passed, 2 skipped, with no suite file (weaker evidence). Mutants are listed with their tests in `tests/MUTANTS.md`.

## 6b. Known gaps in the run records (review 2026-10-28)

- `git_commit` and `git_dirty` are empty in every `env_info_*.json` of sessions H to N and the act floor: the runs used
  code copies on the desktop. The commit is in each run's `conditions*.txt`, except `qat/run1` (pilot),
  `session_l_gguf/` and `act_floor_gpu/`, which record llama.cpp's commit only. Not recoverable after the fact.
- `act_floor_gpu/logs/kld_*_gpu.txt` show no device lines; GPU use rests on `-ngl 99` and on values that differ from
  the CPU's.
- Mutants M-L1 to M-G3 in `tests/MUTANTS.md` are recorded as text, without run logs (the cloud study keeps one).
- The tuned tensors are not shown to be regenerable bit for bit (seeded, determinism on the GPU not checked).

## 7. Raw data outside git, and the archive

Data that git does not track (`.gitignore`): the Hessians (`results/**/proxies/**/H*/`), the adapter study's reference
log-probs and fits (`results/**/adapter/**/ref_*/`, `fits/**/*.npz`), `data/raw/`, `work/`; and on the desktop the
llama.cpp files, dequantized tiers and logit bases under `work/`. Their list, sizes, checksums and the archive that holds
them: `ARCHIVE_INDEX.md` (covers data up to 2026-10-24; later files have sha256 since 2026-11-03 but are not archived). The originals were left in place.
