# Review: direction, alternatives, parked paths (mixed-precision-quantization, 2026-10-24)

Independent reviewer; did not write the work. Read: NORMS, README, INVENTORY, RESULTS (all sections), PREDICTIONS (round 1
and session K checks), research/ANALYSIS, PLAN_ROUND1, REVIEW_2026-10-23, QAT_PLAN, LLAMACPP_PORT_DESIGN, compression/TODO.md,
gguf-compression/README. No file changed except this one. Labels: **measured** (from a repo file), **estimate** (from what),
**hypothesis**, **literature (from memory, not checked against the primary text; NORMS 2.5 applies before any reuse)**.

## 1. Direction against the goal

### 1.1 The goal has no threshold, so no session could reach it
The 2026-10-20 goal is "near-lossless reduction from idx8 into 5-7 bpw". "Near-lossless" was never given a number
(ANALYSIS §5 decision 8 left it open; PLAN_ROUND1 §1 dropped it because it was out of reach at 3-4 bpw). Depending on the
threshold, the measured data put the goal in one of two places:

| "near-lossless" means | where it is met, from session K data | consequence |
|---|---|---|
| llama.cpp Q6_K-imat's error (KL 0.006618, positions 1-510, measured) | stock Q6_K already does it at 6.5625 bpw; our allocation at 0.976 of that size (6.40 bpw) on E1/E2 (measured) | goal met by stock llama.cpp; our contribution is 2.4% |
| llama.cpp Q8_0's error (0.001037, measured) | our smallest arm at that error is 0.973-0.986 of 8.5 bpw, i.e. 8.27-8.38 bpw (measured, probe/held-out); at 6.56 bpw our best KL is 0.004886, 4.7x Q8_0's (measured) | not reachable in 5-7 bpw by allocation over the current tiers. Closing a 4.7x gap needs about 1.1-1.7 bits at the measured 2.5-4x per bit (estimate) |

**Recommendation:** the author fixes the threshold in llama.cpp's own measure (KLD, positions 256-510, or a top-1
agreement), in its own commit. Every later step is then "smallest file at that error", and the two framings collapse into
one question.

### 1.2 What the sessions did against the goal
| work | on the goal? | note |
|---|---|---|
| A, B (2-4 bpw, 2026-10-19/20) | no (round 1 predates the 2026-10-20 goal) | gave the tools and the sensitivity/additivity facts; fine |
| adapter study (2026-10-20/21) | no: 3-4 bpw, after the goal was stated | closed correctly |
| C-G (2026-10-22/23) | yes in intent | built on an unvalidated metric; headlines reversed or shrunk (H, correction). About 1.5 days of desktop time whose conclusions mostly do not stand; the lesson is recorded (REVIEW rule 2) |
| D, exact/idx8 tier | the author's premise | **measured against the premise**: at 5-7 bpw the exact tier is used for 0-1 matrices (session K Q6_K/Q5_K_M arms), an RTN 8 tier beats it at 6 bpw on SmolLM2 (S), and the idx8 saving at the Q8_0 size is 4.77 MB of 467.9 MB (port design). "From idx8" no longer describes the method |
| steps 0-3, K (2026-10-23/24) | yes (secondary goal: beat llama.cpp) | converging; K is the first solid result |
| K ladder, BF16 promotions | confirmatory | low information: additivity already shown |
| RTN 7 tier (K) | yes | 0-5% at Q6_K size (measured): small |

### 1.3 What is realistically achievable with allocation alone
- **The allocation problem is close to exhausted on this model at matrix granularity.** With measured costs the additive
  model predicts arms to 0.97-1.04 (K, S; measured), and the MILP is exact under that model, so the remaining gap to the
  true optimum is a few per cent (estimate; a non-additive search such as EvoPress, arXiv 2410.14649, could at most
  recover that). Further gains must come from **better tiers**, **the embedding/head**, or **finer units**.
- **The gain is concentrated** (quick test on the existing costs, `session_k/evals.jsonl`, additive prediction, not
  measured as arms; script in this scratchpad, `conc.py`): starting from all-Q6_K and promoting matrices to Q8_0 by gain per
  bit (paying with Q5_K demotions at equal size), 1 matrix (`layers.2.mlp.down_proj`) gives 0.895 of pure Q6_K, 3 matrices
  0.833, 10 give 0.793, 27 give 0.759 (the MILP arm measured 0.743). About 40% of the gain is one matrix and 65% three
  (estimate). `layers.2.mlp.down_proj` alone holds 13.9% of the summed Q6_K cost. This is why llama.cpp's Q5_K_M
  (which already bumps `ffn_down`/`attn_v`) leaves less to gain (0.88) than pure-type Q6_K (0.74); and it means a
  three-line `--tensor-type` rule would capture most of the result (hypothesis to measure).
- **Part of the held-out gain is calibration coverage, not method.** The imatrix of every reference is on C1 (English)
  only (`RESULTS.md` l. 194, 544); our costs are on C1p + C2 (Catalan). E2 (Catalan) gives the lowest ratios (0.67-0.72 in
  llama.cpp); E3 (code, unseen by both) is the fair domain: 0.83-0.96 at the Q6_K and Q5_K_M sizes, 0.87 at Q4_K_M
  (measured). The honest headline is closer to the E3 numbers until an imatrix on C1+C2 is used.
- **Equivalence of the two framings (measured slope):** with KL falling 2.5-4x per bit, 0.74 of the KL at equal size is
  worth about 0.24 bpw, i.e. about 3.7% of a Q6_K file (RESULTS § smallest size); held-out the iso-error saving is
  0.5-2.4%. Both are the same small horizontal distance on a steep curve.

### 1.4 Which framing serves a user
A user picks a file to fit RAM/VRAM, then wants the least error; or picks a quality bar and wants the smallest file.
Neither "x of llama.cpp's KL" ratio is what they read. Recommend reporting the **Pareto front in llama.cpp's KLD**
(our files and all stock presets Q4_K_S...Q8_0, plus the strongest public mixed files, § 2) and the gain as **bpw saved
at equal error on the stock front** (the horizontal distance). "Less error at equal size" makes 0.74 sound large;
"2-4% smaller" is the same fact and is what a user would notice. The ratio framing should not lead any summary.

## 2. Alternatives not tried (or tried only outside 5-7 bpw)

| alternative | status here | relevance to 5-7 bpw / llama.cpp | note |
|---|---|---|---|
| **Stronger public baselines**: Unsloth "Dynamic 2.0" GGUFs, bartowski/ubergarm imatrix mixes | not compared | high | literature (from memory, uncertain): Unsloth describes choosing per-layer quant types by measured KL; that is this repo's method in a public product. Whether a Qwen3-0.6B-Base dynamic file exists is unknown. Novelty of "per-tensor types beat stock presets" is low (HAWQ-V3, Yao et al. 2021, solves the same ILP over measured sensitivities) |
| imatrix on the same domains as our costs (C1+C2, + code) | not done | high, cheap | removes the domain advantage of § 1.3 |
| GPTQ inside the 5-7 bpw tiers | session B only, 3-4 bits | medium | measured at 4 bits: 0.365 of RTN in-domain, 0.82 Catalan, 0.97 code: domain-dependent, and the imatrix k-quants already do weighted scale search. A GPTQ that emits k-quant codes would keep the file runnable (hypothesis: smaller gain than at 4 bits) |
| rounding/scale tuning of k-quant codes: AutoRound/SignRound (Cheng et al., arXiv 2309.05516), EfficientQAT, OmniQuant | QAT_PLAN written | highest of the quantizer options: format unchanged, stock llama.cpp runs it | literature (uncertain): Intel's auto-round exports GGUF k-quant types. SignRound is lighter than Block-AP and fits a 4 GB GPU at 0.6B (estimate). Start on the 3 matrices that carry 65% of the gain |
| non-uniform / trellis tiers: IQ4_XS, IQ4_NL (stock), IQ*_K and *_KT trellis types (ik_llama.cpp fork), QTIP (Tseng et al., arXiv 2406.11235) | IQ4_XS measured only as a whole file (B: 4.255 bpw) | medium at the Q4_K_M size, low at 6-7 | adding IQ4_XS/Q3_K as tiers costs one measure stage each (~1 h, estimate from K) and runs in stock llama.cpp; fork types do not run in stock llama.cpp |
| **ECSQ / entropy-coded tiers (track B)** | H9 held on weighted error: 0.47-0.51 bpw below RTN g128 at 3-5 bits, 0.28 below Q4_K (measured, no KL) | high for size, storage-only runtime | PLAN_ROUND1 §3 said a positive H9 "becomes the main line"; it was dropped with no recorded decision (§ 3). Estimate: 0.3-0.5 bpw at equal error at 6-7 bpw (from H9 and the RTN 8 code entropy 7.63 of 8 bits) = 4-8% of a Q6_K-size file, more than the allocation's 0.5-2.4%, and it stacks with it. Not a ggml type (variable stride, port design): decode at load or a new op |
| lossless coding of the final mixed GGUF | not combined | medium, storage-only | gguf-compression measured Q6_K at 96.68% and Q8_0 at 93.66% of file (index every 256 symbols; Llama-3.2-1B-Instruct, not this model): about 3.3% / 6.3%, larger than the iso-error saving, and additive to it (estimate) |
| rotations (QuaRot arXiv 2404.00456, SpinQuant arXiv 2405.16406), weight-only, R1 folded | a rotation baseline at 2-4 bits in round 1 | low at 5-7 bpw (hypothesis: incoherence matters most at ≤ 4 bits) | an R1 rotation folded into weights with RMSNorm gains absorbed would still be a standard GGUF (hypothesis; Qwen3's per-head q/k norms limit R2) |
| finer granularity (rows, input columns, hidden units) | units tried at 3-4 bpw: 0.834-0.922 vs matrix 0.831-0.879 (A, B; all positions) | low | no stock runtime; no measured gain over matrices |
| Fisher / second-order cost estimates (SqueezeLLM arXiv 2306.07629, HAWQ-V2) | not run ("laptop Fisher run on hold") | low at matrix level for 0.6B: a tier costs about 1 h on the desktop GPU (K, measured) | useful only for finer units or larger models; the activation-weighted proxy failed (H3, Spearman 0.27, measured), so any proxy needs the same validation |
| **embedding / tied head in the allocation** | fixed at RTN 8 / q8_0 in every arm | high near Q8_0, medium at Q4-5 | measured: the embedding-only base (all linears BF16) is 0.000195, 18.8% of Q8_0's KL and 2.9% of Q6_K-imat's; the tensor is 26% of the weights. Promoting or demoting it is one or two evaluations (estimate) |
| iso-error in llama.cpp's measure | harness only, no GGUF for the iso arms | high, cheap | building them reuses `session_h.py` (CPU, ~1-2 h, estimate) |
| non-additive search (EvoPress) | not run | low (§ 1.3) | — |
| longer contexts (> 512 tokens), downstream tasks | not measured | medium for a user claim | scope limit to state, not a priority |

## 3. Parked or half-done paths

INVENTORY § 4 plus what this review found; "blocker" is what the docs say, then this review's reading.

| path | state (measured / written) | blocker as written | reading |
|---|---|---|---|
| ECSQ in KL / in an allocation | weighted-error study only | "forgotten after round 1" | **forgotten**, against the plan's own rule (PLAN_ROUND1 §3). Highest-value parked path for size |
| entropy coding of k-quant codes in the mixed file | gguf-compression estimates only | no runtime | storage-only result available now at CPU cost |
| QAT / k-quant tuning | QAT_PLAN | author's go-ahead | waiting on a decision; feasible on the GTX 1050 Ti (estimate) |
| idx8 + Q7 in llama.cpp | design | author's go-ahead; Q7 gated by a Python step | idx8 part pays 4.77 MB at Q8_0 size only: drop it from this repo's plan; the Q7 Python gate is cheap |
| GPTQ in 5-7 bpw | not run since B | "no decision recorded" | forgotten |
| Fisher run | on hold | INVENTORY says "funds"; TODO says "on hold"; PLAN_ROUND1 says it needed the laptop's ~8 GB | **blocker is stale**: the desktop (32 GB) now runs everything; it is not a funds issue. Low priority anyway (§ 2) |
| H200 rental | on hold | funds | nothing planned needs it (ANALYSIS §4: no H200 up to OLMoE) |
| second model against llama.cpp | SmolLM2-360M against RTN only | SmolLM2's 960 columns are not multiples of 256 | **not a funds block**: pick a model with 256-divisible dims (Qwen3-1.7B-Base, Llama-3.2-1B); needs a 24 GB pod (~1-3 USD, estimate from session A's 0.9 USD) or the desktop CPU (days). REVIEW rule 7 requires it before any headline |
| fair-domain imatrix | not done | not identified before this review | new |
| embedding/head allocation | excluded since round 1 (a design choice for 3-bit budgets) | the reason (26% embedding at 3 bpw) does not apply at 5-8 bpw | new |
| iso-error GGUFs | harness only | — | half-done |
| sessions A, B, adapter on positions 1-510 | not re-measured | superseded metric | fine to leave (off-goal) |
| session I | not run | superseded by K iso | closed |
| speed of mixed files | SD up to 25% on WSL | a quiet machine | needed only once a runtime claim is made |
| MoE (round-1 scope) | not started | after the dense model | premature until the dense result survives a second model |
| downstream tasks | none | not planned | needed only if "near-lossless" is defined by tasks |
| stale to-do entries | `compression/TODO.md` "Running" still quotes the all-position headlines (C: 24-33%; F: 0.32-0.77; G: 0.44-0.52), and the Open item "measure the mixed arms between 5 and 7 bpw when a GPU is available" is done | — | NORMS 4.3/4.5: mark superseded with the date (the auto-memory entry quotes the same superseded numbers) |

## 4. Ranked next steps

| # | step | cost (estimate) | expected gain (estimate unless stated) | needs |
|---|---|---|---|---|
| 1 | Fix the "near-lossless" threshold in llama.cpp's KLD; restate the goal as "smallest file at that error"; update TODO/memory headlines | 0 | decides whether the 5-7 bpw goal is met (Q6_K level) or out of reach for allocation (Q8_0 level, § 1.1) | author decision |
| 2 | Fair references: imatrix on C1+C2 (and a code set; a fourth domain for the costs), rerun the K arms at the four sizes on E1-E3 and in llama.cpp; add the iso-error arms as GGUFs; plot the Pareto front with all stock presets | ~0.5 day desktop GPU + CPU | no gain; makes the headline honest. Expected: E2 ratios rise toward E3's (0.83-0.96 at Q6_K/Q5_K_M sizes) (hypothesis) | nothing |
| 3 | Embedding/head as an allocatable tensor (BF16/Q8_0/Q6_K/Q5_K) | 1-2 h desktop GPU | at the Q8_0 size up to ~0.19 of Q8_0's KL is the embedding (measured share); at Q4_K_M/Q5_K_M a demotion to Q6_K saves ~39 MB (155.6 M weights × 2 bits), ~9% of a Q4_K_M file, cost to measure | nothing |
| 4 | Test the concentration: Q6_K-imat file with only 1, 3, 10 matrices bumped (`--tensor-type`), measured | 1 h | if ≥ 0.8 of the MILP gain (additive estimate: 65% with 3), the result becomes a simple rule anyone can apply; also tells what a public dynamic quant would already capture | nothing |
| 5 | Lossless entropy coding of the best mixed GGUF (gguf-compression tools) | hours, CPU | ~3% at the Q6_K size, ~6% at Q8_0 (Llama-3.2-1B measurement, not this model), stacks with the allocation; storage only | decision: is a decode-at-load file acceptable |
| 6 | Second model with 256-divisible dims (Qwen3-1.7B-Base), session K pipeline, held-out + GGUF | ~1-3 USD 24 GB pod, or days of desktop CPU | scope; no gain by itself; required before any headline leaves the repo | small funds or time |
| 7 | Better tiers in the same format: SignRound/AutoRound-style rounding tuning of Q4_K/Q5_K/Q6_K, starting with the 3 dominant matrices (QAT_PLAN, narrowed) | 2-4 days code, hours GPU | hypothesis: 0.7-0.9 of the per-tier KL at 4-5 bpw, less at 6; combined with allocation possibly 0.6-0.7 of llama.cpp at equal size (≈ 0.3-0.5 bpw) | author go-ahead (QAT_PLAN) |
| 8 | ECSQ tiers measured in KL (uniform arms, then in the MILP) | 1-2 days code, ~2 h GPU | 0.3-0.5 bpw at equal error at 6-7 bpw (from H9's 0.28-0.51 at 3-5 bits); the only listed path that could move the Q8_0-level error toward 7.5 bpw when combined with 7 | author decision on storage-only formats; later a decoder (idx8-kernels) |
| 9 | Q7 Python gate (imatrix-weighted 7-bit quantizer costs) | ~1 h GPU + code | measured RTN 7 tier: 0-5%; best case per `r7_sensitivity.json` 0.84 at Q6_K size (hypothesis) | nothing; C code only if the gate passes |
| — | deprioritize: idx8 in llama.cpp for this repo (4.77 MB measured), finer granularity, Fisher at matrix level, rotations at ≥ 5 bpw, MoE, H200 | — | — | — |

Scope of this review: one model, the repository's own data; literature items are from memory and need checking against
the primary texts before any use.
