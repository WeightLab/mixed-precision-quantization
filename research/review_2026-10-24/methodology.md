# Methodology and statistics review: mixed-precision-quantization (2026-10-24)

Reviewer: independent agent, read-only. Scope: session K and the metric/statistics it rests on; earlier sessions only
where session K depends on them. Recomputations come from committed JSON/JSONL and logs. The scripts are in this
scratchpad (`art.py`, `art2.py`, `art3.py`, `crossfit.py`, `cluster.py`, `pos.py`, `e3.py`, `kld.py`, `neg.py`). I
modified no file in the repository.

Labels: **[V]** I verified it by recomputation or by reading the code. **[J]** my judgement.

## Findings

### 1. The probe sets are 2-4 documents per domain, not 16 independent samples (major)
- Where: `RESULTS.md` § Session K (header: "95% paired-bootstrap intervals over the 16 sequences of each domain"),
  and every probe-set interval from session C to session K. `data/qwen3-0.6b-base/manifest.json`.
- [V] C2[:16] (Catalan probe): 13 of the 16 windows come from one article ("Àbac", 21,197 chars). The other 3 span
  articles 2-3 of `data/raw/cawiki_0_200.json`. C1p[:16] is 8,192 contiguous tokens of WikiText-2 train at offset
  1,048,576 and contains one article header ("First Ostend Raid", window 12), so it spans about 2 articles. The
  single-matrix costs, and so every allocation, come from about 4-5 documents in total.
- Consequence [J]: the bootstrap over windows treats correlated windows of one article as independent. The probe
  intervals (e.g. Q6_K k-only C2 [0.712, 0.759]) measure variation inside these few documents, not across texts.
  The held-out sets are the only evidence that generalises, and they are more diverse: E1 has about 11 articles in
  128 windows, E2 has 33 articles, and E3 has 11 Python files in 64 windows.
- Mitigation found [V]: a cluster bootstrap over documents on the held-out sets (4,000 resamples) widens the
  intervals only slightly, and none of them crosses 1 where the window bootstrap did not:

  | arm | set | ratio | window CI | document CI |
  |---|---|---|---|---|
  | Q6_K k-only | E1 | 0.783 | [0.770, 0.796] | [0.766, 0.794] |
  | Q6_K k-only | E2 | 0.715 | [0.693, 0.733] | [0.690, 0.745] |
  | Q6_K k-only | E3 | 0.956 | [0.918, 1.003] | [0.909, 1.007] |
  | Q5_K_M | E2 | 0.812 | [0.769, 0.841] | [0.772, 0.850] |

  (E3 clusters are blocks of 6 windows, a proxy for files.) Every one of the 128 E1 and E2 windows has a lower KL
  than llama.cpp for the Q8_0 k-bf16 and Q6_K k-only arms.
- Fix: state in the session K header and the inventory that the probe sets are about 2 + 3 documents. Report the
  held-out intervals as the main ones, using a document-level (cluster) bootstrap. For future cost tables, draw the
  probe windows from many documents, e.g. one window per article.

### 2. The domains of the held-out sets are not held out, and the calibration is asymmetric (major)
- Where: `RESULTS.md` § Session K held-out ("none was used for the costs or for the imatrix (C1)"; "the gain holds
  out of sample on the domains of the probe sets").
- [V] E1 is WikiText-2 test, the same corpus as C1 (WikiText-2 train, which gave the imatrix) and C1p (train, which
  gave the costs). E2 is Catalan Wikipedia, the same dump as C2. So the held-out sets are new sequences from the same
  sources. E3 (11 CPython stdlib files, `__future__.py` onward) is the only domain that neither side saw.
- Asymmetry [V/J]: our allocation was chosen with Catalan data (C2). llama.cpp's imatrix, and so the reference file,
  saw English only (C1, `q4_prep/llamacpp.json` `imatrix.calib = C1`). The largest gains are on Catalan (E2
  0.67-0.72 at the Q6_K size). On the one domain neither side saw, the gain shrinks to 0.94-0.96 at the Q6_K and
  Q5_K_M sizes in the harness. Session B states this asymmetry (`RESULTS.md` line 193); session K does not.
- Fix: say in § Session K that E2 favours the allocation by design. Make E3 (or a new unseen domain) the
  out-of-domain test. Fairer test: rebuild llama.cpp's reference files with an imatrix on C1 + C2 (the same
  languages our costs saw), or measure costs on C1p only, then re-score E2. Add one or two more unseen domains
  (e.g. another language, chat-formatted text) with many documents.

### 3. The harness and llama.cpp disagree by up to 0.15 in ratio on the same sequences and positions (major)
- Where: `RESULTS.md` § Session K held-out, "In llama.cpp itself the files reproduce it". PREDICTIONS SKG-2 checks
  only C1p and C2.
- [V] On the first 32 held-out sequences, harness ratio over positions 256-510 (`kl_seq_half2`) against
  llama-perplexity KLD ratio (same window):

  | arm | E1 harness / llama.cpp | E2 harness / llama.cpp | E3 harness / llama.cpp |
  |---|---|---|---|
  | Q6_K k-only | 0.813 / 0.755 | 0.717 / 0.672 | 0.983 / 0.830 |
  | Q8_0 k-bf16 | 0.821 / 0.877 | 0.809 / 0.873 | 0.902 / 0.937 |
  | Q5_K_M | 0.929 / 0.923 | 0.799 / 0.817 | 0.965 / 0.980 |

  The tokens of E1 and E2 match between the two tools (`h2_kld.json`), so the 0.06 gap on E1 for Q6_K is not a
  tokenization effect. On E3 the gap is 0.15. The text attributes this to tokenization, but that is untested.
  Possible causes, none tested here: llama.cpp's quantized activations (q8_K dot products), the q8_0 embedding in
  the GGUF against RTN 8 g128 in the harness, and the E3 tokenization. The direction is not consistent: llama.cpp
  shows a larger gain at Q6_K and a smaller one at Q8_0.
- Consequence [J]: for code, which of the two tools to believe changes the conclusion (0.98 against 0.83). The
  phrase "reproduce it" hides a tool-dependent spread of about ±0.06 even on identical tokens.
- Fix: add a "harness half2 vs llama.cpp" table for every set and arm. Test causes one at a time: (a) the GGUF arms
  with the harness's RTN 8 embedding (or the harness with the q8_0 embedding); (b) F32-requantized files, as in
  session H. Re-tokenize E3 with llama.cpp's tokenizer and score the same token ids. Paired intervals for llama.cpp
  are available, see 7.

### 4. Positions 1-510 still favour the allocation against llama.cpp's window; nothing covers long context (major)
- Where: `INVENTORY.md` § 1 (positions 1-510, "current primary metric"); `RESULTS.md` § Session K.
- [V] Splitting `mean_kl_pos1` into positions 1-255 and 256-510 (from `kl_seq_half2`) shows the ratio is worse on
  the later half for every session K arm and set. Q6_K k-only goes from 0.715 (1-510) to 0.748 (256-510) on E2 and
  from 0.956 to 0.981 on E3. Q8_0 k-exact goes from 0.793 to 0.837 on E3. Q5_K_M goes from 0.812 to 0.838 on E2. The
  gap is 0.00-0.08. The gain falls as context grows.
- [J] Excluding position 0 was right: the windows start mid-text, so position 0 has no context, and two last-layer
  matrices that affect only position 0 dominated it. But positions 1-510 is not neutral either. The trend suggests
  the gain may be smaller at the 2k-32k contexts used in practice (hypothesis). Also, every window starts on an
  arbitrary token. In use the first token is usually a fixed special token (chat template), which acts as the
  attention sink. Early matrices such as `layers.2.mlp.down_proj`, the top position-0 matrix at RTN 4-5, act on that
  sink and so on all later positions.
- Fix: report positions 256-510 next to 1-510 in every headline. Run llama-perplexity with `-c 2048` (and 4096) on
  the 4 + 1 GGUF files; this is cheap on the desktop CPU. Store KL binned by position (e.g. 16 bins) in the harness
  records. Run one evaluation with a fixed leading special token (e.g. `<|endoftext|>` or `<|im_start|>`) to see
  whether costs and ratios move.

### 5. In-sample selection within the probe distribution is negligible (minor; the prediction text overstated it)
- Where: `PREDICTIONS.md` SKH-1 ("in-sample selection makes held-out ratios higher ... by at most 0.10"),
  `RESULTS.md` § Session K phase 2, Scope.
- [V, estimate] Cross-fit using the additive model, which predicted the chosen arms to 0.97-1.04. I split the 16 + 16
  probe windows into halves (20 random splits), allocated on one half and scored on the other. The allocation from
  the other half is 1.004 times the optimum for the scoring half, at both the Q6_K and the Q5_K_M sizes. Probe
  ratios, additive: Q6_K 0.771 on the half it was fitted on, 0.764 on the other half; Q5_K_M 0.868 and 0.874.
- [V] The single-matrix costs are well resolved. Median cost / paired SE is 10.8 at Q8_0 and 22-28 at Q6_K, Q5_K and
  Q4_K. Only one of 784 costs is within 2 SE of 0. None is negative. One tier ordering is not monotone (Q6_K > Q5_K
  for one matrix).
- [J] So the risk is not overfitting to sequences but to the 4-5 documents and 2 domains (findings 1, 2). The E1/E2
  results agree.
- Fix: none needed for the claim. Optionally add the cross-fit as a cheap check of the selection bias, labelled as an
  estimate.

### 6. The additive model is validated where the optimizer chose; its optimality is not (minor)
- Where: `RESULTS.md` § Session K phase 1 and 2 ("measured / predicted"); `research/REVIEW_2026-10-23.md` § 2 rule 3.
- [V] Measured / predicted: 0.970-1.024 on 11 arms that were not chosen on these costs. On the optimizer's own arms
  it is 0.969-1.008 (6 arms), 0.972-1.019 (iso), 0.992-1.028 (ladder), 0.965-1.042 (Q4/r7). This covers the claim
  that the optimizer's predictions hold. All headline claims rest on measured KL anyway (rule 3).
- Not covered [J]: (a) additivity was measured only on the probe sets; on E1-E3 only whole arms were measured, and
  E3 is where the iso arms fell short (SKI-3 missed: "Q6_K ones whose cost on code the probe sets underestimate").
  (b) Nothing shows the MILP allocation is near the best achievable for the measured KL. Interactions exist: the
  27.up/gate pair has single costs 2.27 against 1.57 together, and measured/predicted is 0.62-0.82 in sessions F/G.
  A local search on measured KL (EvoPress-style) on a few arms would bound how much remains.
- Fix: state that "measured/predicted ≈ 1" holds on the probe sets only. For the main arm, measure single costs of
  the 10-20 most costly matrices on E3 to see whether the cost ranking transfers to code.

### 7. llama.cpp ratios are reported without intervals, though paired ones can be computed from the logs (minor)
- Where: `RESULTS.md` § Session K held-out ("Ratios of two independent means, without intervals (llama-perplexity
  prints means and standard errors only)"), § Q4_K_M size.
- [V] Each `kld_logs/*.log` prints the running mean KLD after every chunk, to 5 decimals. Per-chunk KLD is
  k·m_k − (k−1)·m_{k−1}. A paired bootstrap over chunks reproduces the reported ratios to ±0.001, with these
  intervals: Q6_K k-only C1p 0.720 [0.695, 0.746], E1 0.755 [0.728, 0.783], E2 0.672 [0.648, 0.698], E3 0.830
  [0.804, 0.855]; Q8_0 k-bf16 E3 0.937 [0.897, 0.982]; Q5_K_M E3 0.980 [0.944, 1.015] (crosses 1).
- Fix: add these intervals (or write per-chunk KLD with `--kl-divergence` output parsing) and state that Q5_K_M on E3
  in llama.cpp is not distinguishable from 1.

### 8. The headline at the Q8_0 size mixes a non-runnable, estimated-size arm with runnable ones (minor)
- Where: `RESULTS.md` § Session K phase 2 ("0.73-0.81 at the Q8_0 size"); `INVENTORY.md` row "0.725-0.878".
- [V] 0.725 is the k-exact arm. Its 14 exact matrices are counted at an idx8 size that is per-matrix estimated:
  `results/devbox/idx8_sizes/qwen3-0.6b-base.json` scales a whole-model size measured in a sibling repo (10.835
  bits/weight). It is not a file llama.cpp can run. The runnable arm (k-bf16) gives 0.81 in the harness and
  0.87-0.94 in llama.cpp. "Beats llama.cpp's imatrix files at all three sizes" includes Q8_0, which takes no
  imatrix.
- [V] The size accounting of the runnable arms is like for like. The budget is llama.cpp's linear bpw (non-embedding
  bytes minus 262,144 bytes of F32 norms, exactly 8.5 / 6.5625 / 5.6417). In the harness both sides use RTN 8 g128
  for the tied embedding and BF16 norms. In the GGUF both sides have q8_0 embeddings and F32 norms, and the file
  bytes are no larger (532,770,816 against 532,787,200; 434,376,704 against 434,384,896).
- Fix: give the runnable figure first ("0.81, 0.87-0.94 in llama.cpp") and label k-exact as "idx8 size estimated, no
  runtime". Write "llama.cpp's Q8_0 and imatrix k-quant files".

### 9. INVENTORY numbers and commit description (minor)
- [V] `INVENTORY.md` § 2, session K held-out row: "held-out 0.72-0.96". The lowest held-out ratio in `RESULTS.md` is
  0.710 (Q6_K k-exact, E2), so the range should be 0.71-0.96.
- [V] `PREDICTIONS.md` § Session K phase 2 says "committed on their own with k_plan.json". Commit 03d402e also holds
  the 792 phase-1 records (`evals.jsonl`), `run.log` and `conditions.txt`. This is acceptable (phase-1 data are the
  input), but the header is inaccurate. Note it the way 41c9ed8 is noted.
- [V] The Q4_K_M reference recomputed the imatrix (`q4_prep/prep.log` 12:39:40, 40 s; session G 1061 s). Nothing
  records that it equals session G's imatrix, which built the Q4_K/Q5_K/Q6_K tiers. Record the sha256 of both
  imatrix files.

### 10. Prediction discipline: the timing holds; the bands carry little information (minor)
- [V] Each session K prediction commit precedes the first evaluation of its stage. `evals.jsonl` times are local
  (UTC+2; `conditions_heldout.txt` 04:35:12 UTC equals the first `heldout` record at 06:37:25 local):

  | commit | time (UTC) | stage it covers | first evaluation (UTC) |
  |---|---|---|---|
  | 24e8146 | 22:12 | measure | 22:15 |
  | 03d402e | 02:03 | eval | 02:06 |
  | b4f990d | 04:32 | heldout | 04:37 |
  | ccbb0b3 | 07:26 | iso | 07:31 |
  | 21da701 | 08:48 | ladder | 08:53 |
  | 39b43b6 | 10:50 | q4-ref | 10:55 |
  | 2bcf53a | 12:15 | q4-eval | 12:21 |

  Except 03d402e (finding 9), each prediction commit touches only `PREDICTIONS.md` and the plan files. Misses are
  kept (SKH-1 E2, SKH-3, SKI-3, SKR-1/2, SKQ-6).
- [J] Most quantitative bands are the plan's own additive prediction ± 5-15%, written after the costs were known
  (e.g. SK-7 is 0.70-0.84 around 0.754). A "held" then confirms additivity, not the hypothesis that the allocation
  beats llama.cpp. The tests with real risk were the decision rule (SESSION_K_PLAN) and SKH-1/SKG-3; they held,
  except E2 (better than predicted). The design was adaptive: each stage was chosen after the previous results.
  With about 100 intervals reported in session K, borderline cells (E3 1.002, 0.989, 1.008; iso f = 0.95) should not
  be read either way.
- Fix: for future campaigns, write one predicted pass/fail claim per stage that the additive model does not imply.
  Mark the headline comparisons chosen before the session, so that the others read as exploratory.

### 11. External validity: one model against llama.cpp (major, stated but central)
- [V] The comparison with llama.cpp covers only Qwen3-0.6B-Base. SmolLM2-360M (session S) is compared only with
  uniform RTN, which `RESULTS.md` § Session S calls a weaker baseline. At the Q6_K size the llama.cpp reference is a
  uniform type, so a mixture beating it is the expected direction. At llama.cpp's own mixtures (Q5_K_M, Q4_K_M) the
  ratios are 0.82-0.98 and 0.76-0.87 in llama.cpp. KL is the only metric; there is no downstream task.
- [J] Qwen3-0.6B is atypical: position 0 is extreme (KL 1.4-12), two last-layer matrices dominate, and the embedding
  is tied (155.6 M of 596 M weights). These features shaped the allocations. No conclusion about "llama.cpp's
  imatrix k-quants" in general is supported.
- Fix: before any claim leaves the repository (REVIEW_2026-10-23 rule 7), repeat the K pipeline (costs at the 4
  tiers, MILP, GGUF, llama-perplexity) on SmolLM2-360M and one 1-4 B model. Add one downstream metric (e.g. top-1
  agreement over long contexts, or a small task set).

## What I checked and found sound [V]
- KL computation: `mpq/eval.py` computes fp32 log-softmax and per-token KL(P‖Q), averages in float64 and splits by
  position. `kl[:, T//2:]` covers positions 256-510, the same 255 positions llama-perplexity scores with `-c 512`.
  Held-out references are fp32 in host RAM (9.94 GB per 32-sequence block), with no fp16 store. The GPU reproduces
  the CPU to 5.3e-5 relative.
- The paired bootstrap pairs by sequence, uses 10,000 resamples, a percentile interval and a fixed seed. The pairing
  is right. Its unit is the problem (finding 1).
- The held-out sets share no 32-token window with C1, C1p or C2 (`manifest.json` `shared_window_counts` all 0).
- Arms are compared at the same linear size. The GGUF files are bit-exact with the harness tensors (196/196).
