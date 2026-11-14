
## Track B: tests/test_ecsq.py (mpq/entropy_code.py, mpq/ecsq.py), run 2026-10-19

Each mutant applied to the source alone, the named test run with `pytest -x`, the source restored
(runner `results/devbox/ecsq/mutants_run.py`, output `mutants_run.log`; every mutant pattern matched exactly once). Found 2026-10-19: after M-B10 (same file size, same-second mtime) Python reused the mutant's `.pyc` and the restored source failed its test; the runner now deletes the module's `.pyc` after restoring, and the suite passes again (28 tests). All 10 made their test fail; the unmutated file passes (28 tests).

| mutant | change | test | observed failure |
|---|---|---|---|
| M-B1 | `canonical_codes`: `code += 1` -> `code += 2` (corrupted code table) | test_roundtrip_blocks | decoded codes differ from the input (`array_equal` False) |
| M-B2 | `decode`: block offsets from the index multiplied by 0 (index ignored) | test_roundtrip_blocks | decoded codes differ from the input |
| M-B3 | `rate_bits`: code table left out of the total | test_rate_counted_equals_encoded | counted 210192 bits vs encoded 210714 |
| M-B4 | `huffman_lengths`: every symbol gets the longest length | test_rate_vs_entropy | stream 22.0 bit/symbol vs entropy 2.18 (bound p_max + 0.086) |
| M-B5 | `ecsq_quantize`: dead-zone offset dropped (truncation) | test_ecsq_fine_step | error exceeds step/2 |
| M-B6 | `rtn_size_bits`: fp16 scales left out | test_rtn_bpw_formula | 2.015625 bpw (66048/32768) vs formula 2.140625 |
| M-B7 | `ecsq_steps`: step ignores c (fixed at 0.25 x rms) | test_ecsq_monotone | MSE constant (3.54e-06 at every c) |
| M-B8 | Q4_K/Q5_K port: dmin not subtracted in the reconstruction | test_kquant_matches_gguf | our reconstruction differs from gguf-py's dequantization of our packed blocks |
| M-B9 | `encode_positions`: gaps stored without the -1 | test_positions_roundtrip | decoded positions shifted (3 vs 2, ...) |
| M-B10 | `scripts/ecsq_study.py` dist(): weighted error of W against itself | test_study_weighted_path | wd 0.0 vs MSE 3.38e-04 with H = I |

Plus the in-test check `test_corrupted_table_detected`: two code lengths swapped in an encoded tensor's
table make the decode differ from the input (the round-trip comparison can fail).

## T3/T4/T6: tests/test_quant.py, tests/test_pack.py, tests/test_alloc.py (mpq/quant.py, pack.py, bpw.py, alloc.py), run 2026-10-19

Each mutant is one exact string replacement (the pattern matched exactly once) applied to a scratch copy of `mpq/` and
`tests/`; the whole test file was run on the copy (the repository files were not edited). The runner was a scratch
script, not committed; the replacements below are enough to repeat it. Unmutated: 75 passed, 1 skipped
(`test_gguf_bpw_real_files`, SKIP unless `MPQ_GGUF_FILES` is set). All 23 mutants made at least one test fail.

| mutant | change | failing tests (of the file) | observed failure |
|---|---|---|---|
| M-Q1 | `quantize`: `np.rint(w / s + z)` -> `np.floor(...)` | 35 of 41, incl. test_error_bound, test_error_bound_smollm2 | `bits=2: max err/s = 1.0000` |
| M-Q2 | `quantize`: `L = (1 << bits) - 1` -> `L = (1 << bits)` | 19, incl. test_codes_in_range | `bits=8: max err/s = 255.57`; codes out of range |
| M-Q3 | `rtn`: bits == 16 quantizes at 8 bits | 3: test_b16_exact, test_row_map_equals_per_row, test_col_map_equals_masked_tiers | 16-bit output not bit-equal to the input |
| M-Q4 | fallback scale rounded up (`s16[~above] = nextafter(+inf)`) instead of down | 15: test_idempotent[2..8], test_codes_in_range, test_error_bound_smollm2 | second quantization differs from the first; code L not attained |
| M-Q5 | `_expand`: every element takes the group of the previous column | 33, incl. test_group_off_by_one | `bits=2: max err/s = 0.6123` |
| M-Q6 | `assemble_tiers`: scatter with `argsort(perm)` (wrong inverse) | 11, incl. test_row_map_equals_per_row, test_col_map_equals_masked_tiers | tiered result differs from the per-row / masked reference |
| M-Q7 | `spec_map`: `np.tile` instead of `np.repeat` (interleaved units) | 1: test_kvgroup_blocks_and_rope_pairs | q_proj rows of KV group 0 get bits `[2, 8, 2, 8, ...]` |
| M-Q8 | `map_axis`: kind `col` returns axis 0 | 8, incl. test_planted_outlier_column, test_col_map_equals_masked_tiers | `576 col units do not divide axis 0 of size 64`; on the square outlier matrix the outlier group MSE ratio is 1.00 (needs < 0.1) |
| M-Q9 | `map_axis`: kind `hidden` returns axis 0 on down_proj | 1: test_hidden_plan | `96 hidden units do not divide axis 0 of size 64` |
| M-K1 | `pack_bits`: values packed in reversed order within each block of 8 | 10: test_pack_bits_roundtrip[1..8], test_roundtrip_bit_exact, test_roundtrip_smollm2 | hand-computed byte 0x39 not produced; round trip differs |
| M-K2 | `write`: fp16 scales omitted | 7: test_reference_bpw[2,3,4,8], test_map_bytes, both round trips | `measure` raises: `record is 16512 bytes on disk, 17536 expected` |
| M-K3 | `write`: tier map omitted | 3: test_map_bytes, test_roundtrip_bit_exact, test_roundtrip_smollm2 | `IndexError: index 3 is out of bounds` on read; byte count short |
| M-K4 | `write`: scales stored as fp32 | 7: test_reference_bpw[2,3,4,8], test_map_bytes, both round trips | record longer than its header implies |
| M-K5 | `decode_record`: tiers read in reversed order | 2: test_roundtrip_bit_exact, test_roundtrip_smollm2 | decoded q_proj / down_proj differ from `apply_plan` |
| M-W1 | `gguf_bpw`: Q8_0 counted as 32 bytes per 32-weight block (scale left out) | 1: test_gguf_bpw_tiny | `16384 bytes from its type, reader says 17408` |
| M-W2 | `measure`: bpw_total from the payload, header left out | 4: test_reference_bpw[2,3,4,8] | `assert 2.140625 == 8 * 17610 / 65536` (file bytes include the header) |
| M-A1 | MILP size constraint upper bound `budget_bits` -> `np.inf` | 13, incl. test_budget_respected_and_tight, test_hand_computed_three_units | 3-unit optimum `[8, 8, 8]` instead of `[8, 2, 4]` |
| M-A2 | MILP objective negated (maximise) | 12, incl. test_hand_computed_three_units, test_monotone_in_budget[milp] | `[2, 2, 2]` instead of `[8, 2, 4]` |
| M-A3 | `random_alloc`: uniform random tier per unit, no placement or repair (budget ignored) | 2: test_controls_matched, test_controls_repair_heterogeneous_sizes | size off by 2,460,288 bits, tolerance 52,152 (0.01 bpw) |
| M-A4 | `_repair` returns its input (no size repair) | 2: test_controls_matched, test_controls_repair_heterogeneous_sizes | size off by 74,304 bits, tolerance 52,152 |
| M-A5 | greedy steps taken in unit order, not by loss reduction per bit | 5: test_greedy_vs_milp (4 cases), test_hand_computed_three_units | 3-unit case `[8, 4, 2]` instead of `[4, 4, 4]`; greedy 4.0-7.4x the MILP objective at 15% of the budget range |
| M-A6 | `allocate`: map overhead not subtracted from the budget | 2: test_map_overhead_counted, test_n_tiers_and_continuous | total 6,686,476 bits > budget 6,686,176 |
| M-A7 | `inverted_alloc`: units ordered by decreasing sensitivity (not inverted) | 1: test_controls_matched | inverted objective 37,766 < random mean 769,443 |

## Track A T1/T2/T9: tests/test_data.py, tests/test_eval.py, tests/test_noise.py (mpq/data.py, mpq/eval.py, mpq/noise.py), run 2026-10-19

Each mutant applied to a scratch copy of `mpq/`, `tests/` and `data/` (the repo is not edited), the named test file run
with pytest (runner `results/devbox/mutants_data_eval_noise/mutants_run.py`, output `mutants_run.log`; every code
pattern matched exactly once). All 19 made at least one test fail; the unmutated files pass (11 + 12 + 3 tests).
Data mutants (D1, D2, D5, D6) edit the copied `data/smollm2-135m/` and point the tests to it with `MPQ_DATA_DIR`.

| mutant | change | test | observed failure |
|---|---|---|---|
| D1 | data: E1 sequence 40 copied over C1 sequence 17 | test_sets_disjoint[smollm2-135m] | shared 32-token windows C1\|E1 > 0 |
| D2 | data: one token of C1.npy changed (+1) | test_manifest_sha256[smollm2-135m] | `C1: sha256 ... != manifest ...` |
| D3 | `window_keys`: only the first window of each sequence kept | test_window_keys_detects_planted_leak | planted 32-token leak not found (`0 == 1`) |
| D4 | `verify_manifest`: hash comparison replaced by `if False` | test_verify_manifest_detects_flip | flipped token not reported (`[]`) |
| D5 | data: smollm2 E1 ids shifted by +1 | test_round_trip[smollm2-135m] | decode-encode prefix mismatch |
| D6 | data: C1.npy saved as int64 | test_shapes_dtype[smollm2-135m] | dtype int64 != int32 |
| E1 | `token_metrics`: P and Q swapped (KL(Q\|\|P)) | test_kl_matches_rel_entr_asymmetric | differs from `scipy.special.rel_entr(p, q)` |
| E2 | `evaluate_many`: reference replaced by `model_q` | test_perturbed_weight_kl_grows (+3 others) | KL of the 1.01x model `0.0 > 0` false |
| E3 | KL terms `p * |log p - log q|` (first order) | test_perturbed_weight_kl_grows, rel_entr test | 1.10x / 1.01x ratio about 9 (expected 40-250) |
| E4 | flip = argmax equal | test_top1_known_agreement, test_kl_self_zero | flips on identical models; flip pattern inverted |
| E5 | targets `x[:, :-1]` (off by one) | test_ce_matches_hf_loss (+2 store tests) | mean CE 6.27 vs HF shifted loss |
| E6 | bootstrap: b resampled with independent indices | test_bootstrap_paired_width_and_power | median CI width / paired normal-theory width outside (0.85, 1.15) |
| E7 | bootstrap CI at [5, 95] percentiles | test_bootstrap_coverage (+ width test) | fewer than 93 of 100 CIs contain the true value |
| E8 | `RefStore.get(i)` loads sequence i + 1 | test_refstore_matches_live, fp32 exact test | flips differ (344 mismatches); KL bytes differ |
| E9 | `RefStore.get`: fp16 log-probs not re-normalized | test_refstore_matches_live | mean-KL relative difference > 1e-3 |
| E10 | `RefStore.get`: fp32 stores re-normalized too | test_refstore_fp32_is_exact | KL bytes differ from live |
| N1 | `design_effect` without 1/m | test_design_effect_known_icc | deff off by the factor m = 511 |
| N2 | `ci_vs_n` uses all sequences for every n | test_ci_vs_n_scaling | n_seq = [128, 128, 128, 128] |
| N3 | `compare`: byte identity from value equality | test_compare | float32 vs float64 copy reported identical |

Plus in-suite negative controls: `test_verify_manifest_detects_flip` (flips a token in a copy), `test_round_trip_detects_shifted_ids`,
`test_window_keys_detects_planted_leak` (31-token copy is not a leak, 32 is).

## Track A point 5: tests/test_proxies.py (mpq/proxies.py), run 2026-10-19

Each mutant applied to `mpq/proxies.py` alone, the named test run with `pytest -x`, the source restored (runner
`results/devbox/proxies/mutants_run.py`, output `mutants_run.log`; every mutant pattern matched exactly once). Found 2026-10-19: after M-B10 (same file size, same-second mtime) Python reused the mutant's `.pyc` and the restored source failed its test; the runner now deletes the module's `.pyc` after restoring, and the suite passes again (28 tests). All 8 made
their test fail; the unmutated file passes (13 tests).

| mutant | change | test | observed failure |
|---|---|---|---|
| M-P1 | accumulator hooked on the module output instead of its input | test_hook_hessian_equals_explicit | H of `model.layers.0.self_attn.q_proj` differs from explicit X^T X / n |
| M-P2 | `p1_units` uses H = identity | test_planted_outlier_channel | P1 ranks column 11 first instead of the planted outlier channel 17 (P3's ranking) |
| M-P3 | per-row P1 summed over axis 0 (columns) | test_row_scores_isolated | row score 0.889 vs 1.409 for the row-only error |
| M-P4 | per-row score drops the second delta factor ((delta H).sum(1)) | test_row_sum_equals_matrix_p1 | row sum 198.5 vs trace(delta H delta^T) 2575.7 |
| M-P5 | sharing detection maps k_proj to o_proj | test_shared_input_mapping | in-code check raises "shared input but different H: k_proj vs o_proj" |
| M-P5b | k_proj mapped to o_proj after that check (bypasses it) | test_shared_input_mapping | map gives o_proj, expected q_proj |
| M-P6 | Fisher labels = data next tokens (empirical Fisher) instead of samples from the model | test_fisher_finite_difference | F[0,0] 1.96e-4 vs finite-difference g^2 1.03e-4 (tolerance 2%) |
| M-P7 | `rtn_dequant` quantizes at bits + 1 | test_delta_is_mpq_quant_error | P3 row scores differ from mpq.quant.rtn(W) - W |

## Session A helpers (scripts/session_a.py, tests/test_session_a.py), 2026-10-19
Runner and log: `results/devbox/mutants_session_a/` (each mutant applied to a scratch copy of the repo).

| mutant | change | test that fails |
|---|---|---|
| M-S1 | test log-probs taken from positions 1..T-1 instead of 0..T-2 | test_kl_eval_matches_mpq_eval, test_kl_eval_identity_is_zero |
| M-S2 | KL(Q‖P) instead of KL(P‖Q) | test_kl_eval_matches_mpq_eval |
| M-S3 | m4 drops 2 mantissa bits instead of 3 | test_m4_matches_reference |
| M-S4 | mapped plans skip the copy when the plan object is reused | test_testmodel_reloads |
| M-S5 | original weights kept as a view of the state dict (no copy) | test_testmodel_reloads |
| M-S6 | `{"file": ...}` plan entries ignored (branch disabled in `Weights.resolve`) | test_file_spec_loads_exact_tensor (KeyError) |
| M-S7 | `kl_eval`: `kl_seq_pos1` includes position 0 (2026-10-23) | test_kl_eval_matches_mpq_eval |
| M-S8 | `Recorder.add` writes `mean_kl_pos1` from `kl_seq` | test_recorder_writes_position_metrics |
| M-S9 | `mpq.eval._summarize`: `kl_seq_half2` over all positions | test_kl_eval_matches_mpq_eval |
| M-S10 | `kl_eval` chunked path: targets taken at chunk offset 0 (2026-10-23) | test_kl_eval_chunked_matches_full (dce_seq differs) |
| M-S11 | `ref_log_probs`: every chunk written at position 0 | test_cached_reference_matches_live[4] (kl_seq differs) |
| M-S12 | `build_ref`: original weights not restored before the reference pass | test_build_ref_uses_original_weights (arrays differ) |
| M-C1 | session C: `size_table` ignores `exact_bits` (exact tier stays at 16 bits per weight) | test_exact_tier_size_override |
| M-C2 | session C: 5/6-bit costs taken against session A's base instead of b5/bg16 | test_singles_bases, test_plan_arms_predictions |
| M-C3 | `idx8_sizes.calibrate` scales by estimated / measured | test_calibrate_sums_to_measured |
| M-C4 | `idx8_sizes.estimate_bits` drops the index term | test_estimate_bits_by_hand |
| M-D1 | session D: `d2_alloc` ranks by the 6-bit cost alone, not per extra bit | test_d2_greedy_order |
| M-D2 | session D: `d2_predicted` takes the cost share of the non-exact matrices | test_d2_prediction |
| M-E1 | session E: `ranking` orders by the 6-bit cost alone | test_e_ranking_and_plan |
| M-E2 | session E analysis: `cost_ci` resamples the two arms with independent indices | test_e_cost_ci_paired (CI [-0.00036, ...] instead of 0.001) |
| M-E3 | session E analysis: `spearman` correlates the values, not their ranks | test_e_spearman_ranks (0.725 instead of 1) |
| M-F1 | session F: `linear_bpw` keeps the F32 norms | test_f_linear_bpw |
| M-F2 | session F: `exact7_alloc` ranks by the measured cost alone | test_f_exact7_order |
| M-F3 | session F: `fill_alloc` ranks by the 6-bit cost alone | test_f_fill_order (passed with a budget that fitted only the right matrix; the budget now fits either one: [16, 7, 16, 7] instead of [16, 16, 7, 7]) |
| M-G1 | session G: `est_costs_linear` always scales from the 6-bit cost | test_g_est_costs_linear |
| M-G2 | session G: `est_costs_linear` scales by plain instead of imatrix-weighted errors | test_g_est_costs_linear |
| M-G3 | `kquant_errors.errors` weights rows instead of input columns | test_g_weighted_error |
| M-G4 | session G: `_plan_dict` maps every non-exact tier to the Q8_0 file | test_g_plan_dict |
| M-G5 | session G: `est_costs` interpolates the cost linearly, not in log scale | test_g_est_costs_curve |
| M-G6 | session G: `rtn_cost_curve` takes the 8-bit cost with the 7-bit ratio | test_g_est_costs_curve |
| M-H1 | session H: `GGML_TYPE` swaps q6_k and q5_k | test_h_type_lines (['bf16', 'q5_k'] instead of ['bf16', 'q6_k']). The first M-H1, `type_lines` without the `^...$` anchors, passed: with `re.escape` the name `blk.2.ffn_up.weight` does not match `blk.27.ffn_up.weight` and none of the 196 linear names occurs inside another of the 310 Qwen3 tensor names (checked 2026-10-23 with gguf-py's name map); equivalent here, the anchors kept |
| M-H2 | session H: `parse_kld` reads the median line as the mean | test_h_parse_kld |
| M-H3 | session H: `planned_bpw` counts exact matrices at 16 bits | test_h_planned_bpw (8.921875 instead of 7.421875) |
| M-H4 | session H analysis: `ref_of` compares the Q8_0-size arm with a "Q8_0-imat" file | test_h_ref_of |
| M-H5 | session H: `backend(True)` returns the CPU binary (`build/`) | test_h_backend (run 2026-11-03: 1 failed) |
| M-H6 | session H: `backend(True)` drops `-ngl 99` | test_h_backend (run 2026-11-03: 1 failed) |
| M-H7 | session H: `backend(True)` uses the CPU base-logits prefix `base_` | test_h_backend (run 2026-11-03: 1 failed) |
| M-C3a | c3_costs: `scale` divides old by new | test_c3_scale (run 2026-11-03: 1 failed) |
| M-C3b | c3_costs: `plan_scaled` does not scale the cost rows | test_c3_plan_scaled (run 2026-11-03: 1 failed) |
| M-C3c | c3_costs: `plan_scaled` scales the embedding row too | test_c3_plan_scaled (run 2026-11-03: 1 failed) |
| M-I1 | session I: `min_size` passes size and cost unswapped (minimises cost under a size budget) | test_i_min_size (MILP infeasible) |
| M-I2 | session I: `mark_duplicates` does not mark the all-Q8_0 arm | test_i_mark_duplicates (KeyError 'same_as') |
| M-P1 | position-0 sensitivity: `concentration` ranks lowest cost first | test_pos0_concentration (['a', 'c', 'b']) |
| M-P2 | position-0 sensitivity: `concentration` top-k share sums k + 1 matrices | test_pos0_concentration ({1: 0.9, 2: 1.0}) |
| M-P3 | position split analysis: `summary_path` returns `<out>.json` (the behaviour that overwrote the raw file) | test_position_split_summary_path |
| M-P4 | step 2: `corrected` divides by 511 instead of 510 | test_step2_corrected_cost |
| M-P5 | step 3: `pos1_records` takes the 6-bit corrected costs for every width | test_step3_reproduces_session_g_without_correction (g1/Q8_0/k-exact tiers differ) |

M-S5 is a bug found in the first CPU dry run (2026-10-19): on a CPU device the state dict aliases the parameters, so
the first quantized load overwrote the "original" weights and the bf16-compute check measured RTN4 weights. Fixed
before any real run; on a GPU the state dict is a copy and the bug could not occur.

## Baselines: tests/test_baselines.py (mpq/baselines/), run 2026-10-19

Each mutant is an exact string replacement in one source file (pattern matched once), the listed tests run in one
pytest call, the file restored. Runner and logs are in the git-ignored `work/baselines_run/` (`run_mutants.py`,
`mutants.log` M1-M8 and M11-M14, `mutants2.log` M10, M13, M15, `mutants3.log` M9); the M13 run in `mutants.log` was
an invalid mutant (it left an empty `if`, IndentationError) and was redone in `mutants2.log`. The unmutated suite
passes: 16 passed, 1 skipped (GPTQModel, see the skip message) in `full_suite.log`; the AWQ test strengthened after
the first M9 run passes unmutated (`awq_clean.log`, 3 passed). SmolLM2-135M at 93efa2f, llama.cpp b11727 (8f97d82).

| mutant | change | test | observed |
|---|---|---|---|
| M1 | `gptq`: `cholesky(Hinv, upper=True)` -> lower | test_gptq_matches_naive_obs | FAIL: 61.9% of codes differ from the explicit OBS |
| | | test_gptq_beats_rtn | FAIL: GPTQ error equal to RTN's (e.g. layer 0 q_proj 2-bit 23.108 vs 23.108) |
| | | test_gptq_identity_hessian_is_rtn | PASS (expected: with H = I the factor is diagonal) |
| M2 | `gptq`: both error-feedback updates removed | test_gptq_matches_naive_obs | FAIL: 61.9% of codes differ |
| | | test_gptq_beats_rtn | FAIL: GPTQ error equal to RTN's |
| | | test_gptq_identity_hessian_is_rtn | PASS (expected, as M1) |
| M3 | `gptq`: lazy batch update `W[:, i2:] -= Err1 @ Hinv[...]` removed | test_gptq_matches_naive_obs | FAIL: 60.0% of codes differ |
| | | test_gptq_beats_rtn | FAIL: layer 0 o_proj 3-bit 0.1180 vs RTN 0.0735, 4-bit 0.01413 vs 0.01335 |
| M4 | `gptq`: group parameters at block starts (`i == 0`) instead of group starts | test_gptq_identity_hessian_is_rtn | FAIL at (2 bits, g64, asym) |
| | | test_gptq_matches_naive_obs | FAIL: block 32, 74.6% of codes differ |
| M5 | `llamacpp`: Q/K un-permutation off | test_gguf_roundtrip_bf16_smollm2 | FAIL: every q_proj/k_proj differs |
| | | test_gguf_roundtrip_bf16_tiny_qwen3 | PASS (expected: Qwen3 is not permuted) |
| M15 | `llamacpp`: un-permutation forced on for every arch | test_gguf_roundtrip_bf16_tiny_qwen3 | FAIL: q_proj/k_proj of both layers differ |
| | | test_gguf_roundtrip_bf16_smollm2 | PASS (expected) |
| M6 | `llamacpp.tensor_types`: bytes = n_elements x type_size | test_gguf_quantize_bpw_and_load | FAIL: reader bytes != type bytes (Q8_0, token_embd) |
| M7 | `hqq_wrap`: fp16 rounding of scale/zero dropped | test_hqq_decode_matches_counted_tensors | FAIL at 2 bits: decode of counted fp16 tensors != returned W |
| | | test_hqq_error_decreases_with_bits | PASS (expected: not what it tests) |
| M8 | `hqq_wrap`: nbits ignored (always 4) | test_hqq_error_decreases_with_bits | FAIL: same MSE 8.226e-4 at 2/3/4/8 bits |
| | | test_hqq_decode_matches_counted_tensors | FAIL: 4.25 bpw < 8 + 32/128 |
| M9 | `awq_scale.scaled_rtn`: `/ s` (fold-back) removed | test_awq_best_not_worse_than_rtn | FAIL: error at alpha 0.5 4376.8 vs RTN 4.508 (layer 0 q_proj) |
| | | test_awq_fold_into_norm_same_function | FAIL: search falls back to alpha = 0 |
| | | test_awq_alpha0_is_rtn | PASS (expected: s = 1) |
| M10 | `awq_scale.scales`: exponent `alpha + 0.5` | test_awq_alpha0_is_rtn | FAIL: alpha = 0 result != RTN (layer 0 q_proj) |
| | | test_awq_best_not_worse_than_rtn | FAIL: best 5.745 > RTN 4.508 |
| M11 | `rotate`: down_proj output side not rotated | test_rotation_preserves_logits | FAIL: max abs logit change 50.1 (max abs logit 40.3) |
| M12 | `rotate.fold_norms`: weights not multiplied by the norm weight | test_rotation_preserves_logits | FAIL: 48.7 |
| M13 | `rotate`: per-head Hadamard applied to v_proj only (o_proj line replaced by `pass`) | test_rotation_preserves_logits | FAIL: 41.4 |
| M14 | `rotate_hessian`: 1/g scaling skipped | test_rotate_hessian_matches_recomputed | FAIL: H not close to the H recomputed on the rotated model |

A first version of test_awq_best_not_worse_than_rtn passed under M9 (the search then picks alpha = 0 and matches RTN);
it now also requires the error at alpha = 0.5 within 3x RTN's and alpha > 0 with a gain on at least half of the
tested matrices. The first M10 (`s + 1`) was equivalent at alpha = 0 (power-of-two scaling is exact) and was replaced.

## Adapter study: tests/test_lowmem.py, tests/test_adapter.py (mpq/lowmem.py, mpq/adapter.py), run 2026-10-20

Runner `results/devbox/adapter/mutants_run.py`, output `mutants_run.log`; each mutant applied alone, the named test run
with `pytest -x`, the source restored. First pass: 9 of 10 failed their test; L3 (KL(Q‖P) instead of KL(P‖Q) in
`evaluate_store`) **passed**, because at the test's perturbation (noise scale 1) the tiny model's KL is in the
second-order regime and the two directions agree to 5 digits (0.00755 both). The test now perturbs at scale 3, checks
that the two directions differ by more than 2% (0.0248 vs 0.0240) and requires agreement with `mpq.eval.evaluate`
within 0.5%; L3 then fails (|0.02398 − 0.02475| = 7.6e-4 > 1.3e-4). The restored modules pass (10 tests).

| mutant | change | test | observed failure |
|---|---|---|---|
| L1 | `log_probs_chunked`: logsumexp subtraction dropped | test_chunked_log_probs_match_full | log-probs ≈ +0.2 instead of ≈ −5.5 |
| L2 | `logit_chunks` result written at columns 0..rows (chunk offset dropped) | test_chunked_log_probs_match_full | values −3.7e19 in the overwritten columns |
| L3 | `evaluate_store`: KL(Q‖P) | test_store_evaluation_matches_mpq_eval | passed at scale 1 (see above); fails after the change: 7.6e-4 > tolerance |
| L4 | `evaluate_store`: sha256 check removed | test_store_rejects_other_ids | DID NOT RAISE ValueError |
| L5 | `Embedding8`: 4-bit codes | test_embedding8_matches_rtn8 | rows differ from `quant.rtn(w, 8, 128)` |
| A1 | `fit`: B not multiplied by L⁻¹ | test_weighted_fit_is_optimal | residual ≠ Σ dropped S² |
| A2 | `fit`: solve with L instead of Lᵀ | test_weighted_fit_is_optimal | residual ≠ Σ dropped S² |
| A3 | `damped_cholesky`: damping 1e-12 instead of 1% of mean diag | test_weighted_fit_is_optimal | residual ≠ Σ dropped S² (compared under H + damp I) |
| A4 | `captured_fraction` uses S instead of S² | test_captured_fraction_matches_residual | fraction 0.164 vs residual-based value |
| A5 | `adapter_bits`: 8 bits per value | test_adapter_bits | 524288 ≠ 16·16·4096 |

## Session S (scripts/session_s.py, tests/test_session_s.py), 2026-10-23

Each mutant applied alone, the named test run, the source restored.

| mutant | change | test | observed failure |
|---|---|---|---|
| M-SS1 | `singles` reads the all-position KL (`METRIC = "mean_kl"`) | test_singles_use_positions_1_510 | costs differ |
| M-SS2 | `shapes`: whole groups only (`c // 128`) | test_budget_is_uniform_size | 7 groups per 960-column row instead of 8 |
| M-SS3 | `_plan`: exact tier passed as RTN 16 | test_plan_leaves_exact_out | exact matrices present in the plan |
| M-SS4 | `make_plan`: allocation against 97% of the budget | test_plan_is_brute_force_optimum | objective above the brute-force optimum |
| M-SS5 | `size_tables` ignores `exact_bits` (idx8 accounting) | test_idx8_accounting_uses_given_exact_size | exact tier sized at 16 bits per weight |

A first version of the plan test asserted that the costliest matrix goes exact at the uniform-8 size; it failed on the
correct code, because in the test's shapes making it exact costs more bits than the other three matrices can free.
It was replaced by the brute-force comparison above.

## Session K (scripts/session_k.py, tests/test_session_k.py), 2026-10-23

| mutant | change | test | observed failure |
|---|---|---|---|
| M-K1 | `costs` does not subtract the bg16 base | test_costs_and_prediction | costs off by the base |
| M-K2 | `size_bits`: idx8 exact tier at 16 bits | test_size_bits | exact column 16 × n |
| M-K3 | `make_plan`: k-bf16 exact tier at its idx8 size | test_plan_is_brute_force_optimum | k-bf16 makes `c` exact |
| M-K4 | `predict`: exact tier given the Q8_0 cost | test_costs_and_prediction | prediction off by c's Q8_0 cost |
| M-K5 | `stage_heldout` keeps the previous block's reference (M-K5 to M-K8 2026-10-24) | test_stage_heldout_blocks | stale reference |
| M-K6 | `stage_heldout` steps by one block too many | test_stage_heldout_blocks | sequences skipped |
| M-K7 | `merge_heldout` averages block means | test_merge_heldout | 2 values instead of 5 |
| M-K8 | `heldout_plans` keeps arms marked same_as | test_heldout_plans | extra arm |
| M-K9 | `gguf_plan` does not set exact_bits on k-bf16 arms (2026-10-24) | test_gguf_plan | KeyError exact_bits |
| M-K10 | `gguf_plan` accepts idx8-counted exact matrices (2026-10-24) | test_gguf_plan | no ValueError |
| M-K11 | `iso_budget` keeps the upper end without bisecting (2026-10-24) | test_iso_budget_is_minimal | budget above the minimum |
| M-K12 | `iso_budget` moves the wrong end when the target is met | test_iso_budget_is_minimal | budget off the minimum |
| M-K13 | `iso_budget` tests the objective without the base | test_iso_budget_is_minimal | target missed |
| M-K14 | `ladder_plan` moves the costliest matrices first (2026-10-24) | test_ladder_plan | wrong matrices moved |
| M-K15 | `ladder_plan` lets a Q8_0 matrix be promoted | test_ladder_plan | control is the Q8_0 matrix |
| M-K16 | `ladder_plan` sizes BF16 at Q8_0's bits | test_ladder_plan | bpw too low |
| M-K17 | `q4_gguf_keys` keeps a k-exact arm with exact matrices (2026-10-24) | test_q4_gguf_keys | extra arm |
| M-K18 | `q4_gguf_keys` keeps arms marked same_as | test_q4_gguf_keys | extra arm |
| M-K19 | a model stage missing from `STAGES` | test_every_model_stage_dispatched | sets differ |
| M-K20 | `r7_plan_dict` leaves RTN 7 matrices at Q8_0 | test_r7_plan_dict | file entry instead of bits 7 |
| M-K21 | `r7_plan`: q7k arm's 7-bit tier at R7_BITS | test_r7_plan | prediction off the optimum |
| M-K22 | `r7_sensitivity.sensitivity` ignores the cost scale | test_r7_sensitivity | prediction off the optimum |
| M-K23 | `r7_sensitivity.sensitivity` counts the 7-bit tier at R7_BITS whatever `r7_bits` | test_r7_sensitivity | prediction off the optimum |
| M-K24 | `target_gap.measured` divides the reference by our arm | test_target_gap | ratio 1/0.9 instead of 0.9 |
| M-K25 | `target_gap.estimated` sizes the exact tier at 16 bits for every set | test_target_gap | k-exact prediction off the optimum |

M-K3 first survived: with the first synthetic costs both accountings gave the same allocations. The test data now
make one matrix costly at Q8_0, so it goes exact at its idx8 size but cannot at 16 bits, and the test asserts that.

`scripts/session_h.py --texts/--text-seqs` (2026-10-24) has no unit test: stage h2 needs the llama.cpp binaries. The
run checks the effect: `h2_kld.json` field `texts` records, per set scored, its token count and the retokenization
check against the harness's token ids.

`scripts/session_h.py --stock` (2026-10-24) has no unit test, as `--texts`: `h2_kld.json` lists the files scored.

M-K19 is the bug of commit a8e84dc, found when the run failed (2026-10-24): the q4 stages were defined but an edit
meant to add them to the stage table did not apply (the table had been reformatted), and nothing tested the table, so
`--stages q4-ref` stopped with `KeyError: 'q4-ref'` after the model loaded. The table is now module-level (`STAGES`)
and the test checks it against the stages the docstring lists.

## Session L (scripts/session_l.py, tests/test_session_l.py), 2026-10-24

Each mutant applied alone; the suite of `tests/test_session_l.py` run on it; every one observed failing. M-L1 and M-L4
survived the first version of the tests (the test data ranked |q| like |w|; no budget made a BF16 linear fit); the
tests were changed until both failed.

| mutant | change | test | observed failure |
|---|---|---|---|
| M-L1 | `session_l.restore` ranks by \|q\| instead of \|w\| | test_restore | other weights restored |
| M-L2 | `session_l.emb_costs` does not subtract the everything-BF16 arm | test_emb_costs_and_predict | costs off by the base |
| M-L3 | `session_l.make_plan` leaves the embedding's Q8_0 bits out of the budget | test_make_plan_is_brute_force_optimum | budget and prediction off |
| M-L4 | `session_l.unit_matrices` lets a linear take a tier outside its set | test_unit_matrices | BF16 cost for a k-only linear |
| M-L5 | `session_l.gguf_plan` moves the first linear instead of layer 2's down_proj | test_gguf_plan | recipe tiers wrong |
| M-L6 | `session_l.recipe_plan` gives the stock file the RTN 8 embedding | test_recipe_plan | embedding entry wrong |
| M-L7 | `session_h.embedding_type` ignores `embedding_tier` | test_session_h_embedding_type | q8_0 for every arm |
| M-L8 | `session_l.make_plan` budgets the "-def" sizes with a Q8_0 embedding | test_make_plan_is_brute_force_optimum | budget off |
| M-L9 | `session_l.find_same` ignores the embedding tier | test_find_same | arms with other embeddings marked equal |
| M-L10 | `session_l.find_same` matches a size by prefix | test_find_same | "Q6_K" matched "Q6_K-def" (survived the first test; a case was added) |
| M-L11 | `analyze_session_l.run_minutes` divides seconds by 3600 | test_run_minutes | hours reported as minutes |
| M-L12 | `analyze_session_l.ratios_over` divides the reference by the arm | test_ratios_over_and_chain_minutes | 2.0 instead of 0.5 |
| M-L13 | `session_l.make_plan` keeps an allocation using a forbidden tier | test_make_plan_raises_when_nothing_fits | no exception |

## Q4_K format and fake-quantizer (mpq/kquant.py, tests/test_kquant.py), 2026-10-24

Each mutant applied alone; `tests/test_kquant.py` run on it. A first M-Q3 (d * (sc * q) instead of (d * sc) * q)
survived and is an equivalent mutant: d (fp16, 11 significant bits) times sc (6 bits) times q (4 bits) is exact in
float32 in either order, so only the final subtraction rounds; it was replaced by the mutant below.

| mutant | change | test | observed failure |
|---|---|---|---|
| M-Q1 | `unpack_q4k` swaps the nibbles of the codes | test_unpack_matches_gguf | dequantization differs from gguf-py |
| M-Q2 | `pack_q4k` drops the high bits of scales 4..7 | test_pack_roundtrip | bytes differ |
| M-Q3 | `dequant_torch` computes dd * (q - dm / dd) | test_dequant_bit_exact | bit patterns differ |
| M-Q4 | `codes` floors instead of rounding | test_fake_init_codes | codes differ from the blocks' |
| M-Q5 | `ste_round` blocks the gradient | test_gradients_flow | no gradient |
| M-Q6 | `qat_check.check_matrix` compares the exported codes with themselves | test_check_matrix | moved code not counted |
| M-Q7 | `qat_blockwise.param_groups` uses the relative rate of d, dmin as an absolute one | test_qat_blockwise_helpers | wrong learning rate |
| M-Q8 | `qat_blockwise.parse_blocks` accepts blocks not starting at 0 | test_qat_blockwise_helpers | "1-3" accepted |
| M-Q9 | `qat_eval.qat_plan` leaves the embedding BF16 | test_qat_eval_plan | embedding entry missing |
| M-Q10 | `qat_blockwise.snapshot` keeps references instead of copies | test_qat_snapshot_restore | restore leaves the changed values |
| M-Q11 | `analyze_qat.block_summary` inverts the ratio | test_analyze_qat_block_summary | ratios inverted |
| M-Q12 | `qat_gguf.replace_blocks` writes the blocks in reverse order | test_qat_gguf_replace_blocks | blocks differ |
| M-Q13 | `qat_gguf.replace_blocks` without the final flush | test_qat_gguf_replace_blocks | **survives**: the same process reads the memory map back; covered at run time by re-reading the file in a new reader and comparing all linears |
| M-Q14 | `unpack_q5k` reads the high bits of qh in reverse order | test_q5k_against_gguf | dequantization differs from gguf-py |
| M-Q15 | `pack_q5k` packs bit 3 as the high bit | test_q5k_against_gguf | bytes differ |
| M-Q16 | `Q5KFake.QMAX` 15 | test_q5k_fake_init_and_export | codes clamped |
| M-Q17 | `qat_blockwise.sources` treats exact (BF16) linears as a tier | test_qat_sources_and_arm_plans | KeyError on tier 16 |
| M-Q18 | `qat_eval.arm_plans` drops the arm's embedding from the tuned plan | test_qat_sources_and_arm_plans | embeddings differ |

## Session M data (scripts/make_data_m.py, tests/test_make_data_m.py), 2026-10-25

| mutant | change | test | observed failure |
|---|---|---|---|
| M-D1 | `interleave` takes the domains in the order code, ca, en | test_interleave | wrong sequence order |
| M-D2 | `clean_windows` keeps a window sharing a 32-token window with the forbidden set | test_clean_windows | forbidden window kept |
| M-D3 | `clean_windows` steps by half a window | test_clean_windows | overlapping windows |
| M-D4 | `clean_windows` ignores the stride | test_clean_windows_stride | consecutive windows taken |

## Session M (scripts/prep_m.py, scripts/session_m.py, scripts/long_ctx.py; tests/test_session_m.py), 2026-10-25

| mutant | change | test | observed failure |
|---|---|---|---|
| M-M1 | `prep_m.jobs` gives the default-embedding files a q8_0 embedding | test_prep_jobs | job tuple wrong |
| M-M2 | `session_m.gguf_plan` drops the arm's embedding file | test_gguf_plan | KeyError |
| M-M3 | `session_m.ref_plans` gives the stock files the RTN 8 embedding | test_ref_plans | embedding entry wrong |
| M-M4 | `long_ctx.parse_files` accepts a repeated key | test_parse_files | repeat accepted |
| M-M5 | `analyze_session_m.long_ratios` divides the reference by our file | test_long_ratios | ratio 2, not 0.5 |
| M-M6 | `analyze_session_m.check` M-6 drops the "below 1" condition | test_check_m6 | file above 1 counted as a hit |
| M-M7 | `analyze_session_m.SAME_SIZE` keeps l/T1 | test_check_m6 | T1 ratio counted |
| M-M8 | `session_m.gguf_plan` keeps only the first of `--arms` | test_gguf_plan | second arm missing |
| M-Q19 | `unpack_q6k` reads the high bits in reverse order | test_q6k_against_gguf | dequantization differs from gguf-py |
| M-Q20 | `pack_q6k` swaps the low-nibble halves | test_q6k_against_gguf | bytes differ |
| M-Q21 | `Q8_0Fake` starts from the BF16 weights | test_q8_0_against_gguf | 5 codes differ from the file |
| M-Q22 | `param_groups` leaves out the integer scales | test_param_groups_all_types | group count |

## Session N (scripts/session_n.py, tests/test_session_n.py), 2026-10-25

The first version of `make_plan` kept, when no allowed allocation fitted the budget, the solver's choice of a
forbidden tier (cost BIG); test_make_plan_is_brute_force_optimum found it (an emb60 control at 4.0 bits overall).
Session L's plans were checked: none of its arms uses a forbidden tier.

| mutant | change | test | observed failure |
|---|---|---|---|
| M-N1 | `plan_dict` takes session G's tier table | test_plan_dict | KeyError on tier 42 |
| M-N2 | `linear_and_embedding_bits` counts the F32 norms | test_linear_and_embedding_bits | bits off |
| M-N3 | `unit_matrices` sizes Q3_K at 4.5 bits | test_make_plan_is_brute_force_optimum | prediction off the optimum |
| M-N4 | `make_plan` gives the 4.00 size an emb60 control | test_make_plan_is_brute_force_optimum | arm set differs |
| M-N5 | `make_plan` keeps an allocation using a forbidden tier | test_make_plan_marks_infeasible | infeasible arm kept |

## QAT run 4 analysis (scripts/analyze_qat_run4.py, tests/test_analyze_qat_run4.py), 2026-10-25

| mutant | change | test | observed failure |
|---|---|---|---|
| M-R1 | `tuned_over_llama_Q8_0` divides by the same-size file | test_ratios | Q6 ratio 0.5, not 3.2 |
| M-R2 | `tuned_over_untuned` divides by the same-size llama.cpp file | test_ratios | ratio 0.5, not 0.667 |

## Session N run 1 analysis (scripts/analyze_session_n.py, tests/test_analyze_session_n.py), 2026-10-25

| mutant | change | test | observed failure |
|---|---|---|---|
| M-N6 | `same_base` compares only the first domain | test_same_base | differing base accepted |
| M-N7 | `tier_summary` counts Q3_K costs at or above Q4_K's | test_tier_summary | tie counted |
| M-N8 | `ref_of` matches a file by its first four characters | test_ref_of | Q3_K_M arm paired with Q3_K_S |

## Act-floor GPU analysis (scripts/analyze_act_floor_gpu.py, tests/test_analyze_act_floor_gpu.py), 2026-10-26

| mutant | change | test | observed failure |
|---|---|---|---|
| M-G1 | the gap is twin - file | test_gaps | gap -0.001, not 0.001 |
| M-G2 | `mean_kld` ignores the exit line | test_failed_run_is_missing | a failed run's KLD 0.5 is kept |
| M-G3 | the sum-test gap subtracts the CPU twin | test_sum_test | gap 0.0007, not 0.0012 |

## Review 2026-10-28 cheap checks analysis (scripts/analyze_review_checks.py, tests/test_analyze_review_checks.py), 2026-11-03

| mutant | change | test | observed failure |
|---|---|---|---|
| M-RC1 | `ratio` divides the reference by our file | test_ratio_direction, test_a2_incomplete_seed | 2 failed (ratio 4.0, not 0.25) |
| M-RC2 | `a2` keeps a seed whose tuned arm lacks a set | test_a2_incomplete_seed | 1 failed (KeyError on the missing set) |

## idx8 in a GGUF (scripts/idx8_gguf.py, tests/test_idx8_gguf.py; llamacpp_idx8/idx8.patch, llama-idx8-check), 2026-11-03

Python mutants, `pytest tests/test_idx8_gguf.py`:

| mutant | change | test | observed failure |
|---|---|---|---|
| M-X1 | `blob` does not pad the fields to multiples of 8 | test_blob_layout | 1 failed |
| M-X2 | `blob` writes ne in numpy order | test_blob_layout | 1 failed |
| M-X3 | `arch_toml` does not escape the dots | test_arch_pattern | 1 failed |

Decoder mutants in `src/llama-idx8.cpp`, caught by `llama-idx8-check` on the 197 BF16 tensors of Qwen3-0.6B-Base
(`results/devbox/idx8_gguf/mutant_*.txt`). The decoder checks the stream against the block index as it goes, so
X-M1 and X-M2 were first caught by that check ("stream does not match its index"); rerun with the check removed
(`-nocheck`), the byte comparison alone catches them, and the unmutated decoder without the check still passes
(X-M0-nocheck, 197 equal).

| mutant | change | observed failure |
|---|---|---|
| X-M1 | LUT jump to table `255 - v` | 197 differ (index check); without it 197 differ, token_embd 102,148,728 values, first at 98 |
| X-M2 | every block starts at its superblock's offset | 197 differ (index check); without it 197 differ, token_embd 119,739,310 values, first at 64 |
| X-M3 | sign bit dropped | 197 differ, token_embd 78,041,949 values, first at 0 |

## QAT run 5 analysis (scripts/analyze_qat_run5.py, tests/test_analyze_qat_run5.py), 2026-11-03

| mutant | change | test | observed failure |
|---|---|---|---|
| M-R5a | `kept_tuned` counts epoch 0 | test_kept_tuned, test_analyse | 2 failed (3, not 2) |
| M-R5b | the run-4 ratio inverted | test_analyse | 1 failed (1.25, not 0.8) |
| M-R5c | R5-E from `--e-dir` read as run 4's T2 instead of R5-E's (run 5b path; added 2026-11-03, M-R5a/b rerun after the change: both still fail) | test_analyse | 1 failed |

## QAT scale diff (scripts/qat_scale_diff.py, tests/test_qat_scale_diff.py), 2026-11-03

| mutant | change | test | observed failure |
|---|---|---|---|
| M-SDa | Q5_K minimums `m` not counted as integer scales | test_q5k_scales_and_mins | 1 failed, 1 passed |
| M-SDb | a change of 1 not counted (`dx > 1`) | test_q6k_counts | 1 failed, 1 passed |
| M-SDc | difference taken in uint8 (wraps) | test_q5k_scales_and_mins | 1 failed, 1 passed |

## Placement step 1 analysis (scripts/analyze_placement_step1.py, tests/test_analyze_placement_step1.py), 2026-11-09

The first version of the script fitted t = fixed + CPU bytes + GPU bytes; the test of the fit failed because CPU + GPU bytes are the same at
every -ngl point (a rank-2 design). Runs 1 and 2's printed fits from that version are void; the script now fits t = a + b x CPU bytes (PL3).

| mutant | change | test | observed failure |
|---|---|---|---|
| M-PL1 | `split` puts n layers on the GPU, not n - 1 with the output | test_split | 1 failed, 2 passed |
| M-PL2 | `bench` takes the mean of the jsonl repetitions | test_bench_median | 1 failed, 2 passed |
| M-PL3 | the read bytes count the embedding too | test_analyze_recovers_rates | 1 failed, 2 passed |
| M-PL4 | the sweep fit without the intercept | test_analyze_recovers_rates | 1 failed, 2 passed |
| M-PL5 | time per 1e9 weights without the bytes per weight | test_analyze_recovers_rates | 1 failed, 2 passed |

## Placement step 2 (scripts/placement_step2.py, tests/test_placement_step2.py), 2026-11-09

| mutant | change | test | observed failure |
|---|---|---|---|
| M-PS1 | `ngl_gpu_units` puts n layers on the GPU, not n - 1 with the output | test_ngl_units, test_baseline_numbers | 2 failed, 4 passed |
| M-PS2 | `solve` without the VRAM row | test_solve_matches_brute_force, test_plan_on_synthetic | 2 failed, 4 passed |
| M-PS3 | `ot_regex` leaves the output out | test_ot_regex | 1 failed, 5 passed |
| M-PS4 | `time_ms` prices every unit at the CPU rate | test_baseline_numbers, test_plan_on_synthetic | 2 failed, 4 passed |
| M-PS5 | `solve_ngl` keeps the first feasible n, not the best | test_solve_ngl_matches_brute_force | 1 failed, 6 passed |
| M-PS6 | `solve_ngl` never tries all layers on the GPU (n up to N_LAYER only) | test_solve_ngl_matches_brute_force | survived at first (7 passed): the test had no case where all-GPU is the only feasible placement; a case with a large budget and the all-GPU time added, then 1 failed, 6 passed |
| M-PS7 | `timing` divides base by arm the wrong way (time base / time arm) | test_timing | 1 failed, 7 passed |

## Session AQ (scripts/autoquant.py, tests/test_autoquant.py), 2026-11-09

| mutant | change | test | observed failure |
|---|---|---|---|
| M-AQ1 | `max_ngl` puts n layers with the output on the GPU, not n - 1 | test_max_ngl, test_max_ngl_matches_step2 | 2 failed, 4 passed |
| M-AQ2 | `unit_bytes` counts every tensor of a layer (norms too) | test_unit_bytes | 1 failed, 5 passed |
| M-AQ3 | `timing` divides every round by round 0's reference | test_timing_rounds | 1 failed, 5 passed |
| M-AQ4 | `jobs` puts the KLD jobs before the tuning | test_jobs_order | 1 failed, 5 passed |
| M-AQ5 (2026-11-11) | `unit_bytes` gives a tied file (no output.weight) no output bytes | test_unit_bytes_tied | 1 failed, 6 passed |
| M-AQ6 (2026-11-11) | `unit_bytes` adds token_embd.weight to the output also when output.weight exists | test_unit_bytes | 1 failed, 6 passed |

## Session PT (scripts/placement_tiers.py, tests/test_placement_tiers.py), 2026-11-10

| mutant | change | test | observed failure |
|---|---|---|---|
| M-PT1 | `tensor_types` puts attn_q, not attn_v, at Q6_K in a "+" layer | test_mix_types | 2 failed, 3 passed, 2 errors (the plan fixture cannot read the mixes either) |
| M-PT2 | `splice` ignores the unit and writes every layer | test_splice | 1 failed, 6 passed |
| M-PT3 | `Costs.time` uses the CPU rate on both sides | test_plan_arms_beat_refs | 1 failed, 6 passed |
| M-PT4 | `read_costs` takes the tuned increase from the untuned log | test_read_costs | 1 failed, 6 passed |
| M-PT5 | `jobs` never tunes (splices with no tuned files made) | test_jobs_order | 1 failed, 6 passed |

## Session AX (scripts/qat_blockwise.py on other architectures, tests/test_qat_arch.py), 2026-11-10

| mutant | change | test | observed failure |
|---|---|---|---|
| M-AX1 | `FakeLinear.hf_weight` does not undo the GGUF row permutation | test_student_matches_teacher[llama] | failed: block MSE 0.30 and 0.12 (correct: 4.3e-5, 2.0e-4) |
| M-AX2 | `FakeLinear.forward` drops the bias | test_student_matches_teacher[qwen2] | failed: block MSE 1.35 and 0.59 |
| M-AX3 | the block runs in the checkpoint dtype (no cast to fp32) | every test using the tuning run | 1 passed, 6 errors (dtype mismatch between the fp32 input and the bf16 block) |
| M-PT6 | (session PB) BF16's KLD decrease clipped to 0 like a quantized type's noise | test_plan_bf16 | 1 failed, 1 passed (no arm takes BF16) |
| M-PT7 | (session PB) `bf16_rates` takes the GPU rate from the split time alone, its CPU layers not removed | test_bf16_rates | 1 failed, 1 passed |
| M-AX4 | `FakeLinear.hf_weight` ignores the checkpoint flag | test_checkpoint_saves_memory | 1 failed (bytes kept for backward not below half) |

## Session TA (scripts/tune_after.py, tests/test_tune_after.py), 2026-11-11

| mutant | change | test | observed failure |
|---|---|---|---|
| M-TA1 | `analyze` divides the tuned arm by the untuned mix, not the tuned mix | test_analyze | 1 failed, 2 passed |
| M-TA2 | the held-out mean takes all five texts | test_analyze | 1 failed, 2 passed |
| M-TA3 | `jobs` scores the controls after their tuning | test_jobs_order | 1 failed, 2 passed |

## Stock-build control (scripts/stock_control.py, tests/test_stock_control.py), 2026-11-11

| mutant | change | test | observed failure |
|---|---|---|---|
| M-SC1 | `analyze` divides patched by stock for the KLD | test_analyze | 1 failed, 1 passed |
| M-SC2 | the arm / ref time uses the 1.0 GB ref's -ngl for every arm | test_analyze | 1 failed, 1 passed |
| M-SC3 | the arm / ref time is the ratio of the medians, not the median of the per-round ratios | test_analyze | 1 failed, 1 passed |

## iter_state_dict (2026-11-13)

`mpq.baselines.llamacpp.iter_state_dict` yields the GGUF's tensors one at a time; `load_state_dict` and
`scripts/qat_gguf.py`'s final check use it (the whole-model load was killed on a 14B pod).

| mutant | change | test | observed failure |
|---|---|---|---|
| M-IS1 | no KeyError for HF keys without a GGUF tensor | test_gguf_roundtrip_bf16_tiny_qwen3 | 1 failed |

## placement_qc groups (scripts/placement_qc.py, tests/test_placement_qc.py), 2026-11-13

| mutant | change | test | observed failure |
|---|---|---|---|
| M-QC1 | `scales` without the check for units in no group | test_scales_and_prediction | 1 failed, 7 passed |
| M-QC2 | `inputs` without the check that `--n-layer` is a multiple of 12 | test_inputs_needs_whole_groups | 1 failed, 7 passed |

## qat_blockwise: teacher run once per block, last-epoch mean (2026-11-14)

The next block's teacher input is the Y already computed (the teacher ran a second time on the same input until
2026-11-14). Checked: old and new scripts give equal records and 28 equal saved files on the tiny Qwen2 model (2 blocks,
2 epochs, CPU).

| mutant | change | test | observed failure |
|---|---|---|---|
| M-QB1 | `X_t` not advanced to the block's output | test_student_matches_teacher | 2 failed |
| M-QB2 | `last_epoch_mean` with `n_tr // batch` | test_last_epoch_mean | 1 failed |

*Note 2026-11-14 on M-Q13:* a test that rereads the file from another process would not catch it either: on Linux a
shared memory map's pages are the file's page cache, which every process reads, flushed or not. The flush matters only
if the machine stops before the kernel writes the pages back. It stays a surviving mutant, by design of the check.
