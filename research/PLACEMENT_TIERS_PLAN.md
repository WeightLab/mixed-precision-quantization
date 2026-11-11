# Session PT plan: placement step 2 over imatrix and tuned tiers, against llama.cpp's mixes (2026-11-10)

Asked by the author on 2026-11-10 (point 1 of the list after session AQ). Session AQ found step 2's joint arms (types
and `-ngl` chosen together) lose to llama.cpp's own mixes with an imatrix at the same VRAM budget: step 2 chose among
uniform `--pure` tiers without an imatrix. This session gives the joint choice the same tiers llama.cpp users get
(imatrix C3), and the tuned tiers of session AQ, and compares it with the mixes (plain and tuned) at the same budget.
Code `scripts/placement_tiers.py` (tests `tests/test_placement_tiers.py`, mutants M-PT1..M-PT5), job kinds `pquant`,
`splice`, `rm` added to `scripts/autoquant.sh`; predictions `PREDICTIONS.md` § Session PT, committed before the run.

## Model, data, files

Qwen3-1.7B, session AQ's BF16 GGUF, imatrix C3, base logits and texts (the desktop work directory of session AQ, kept
for this). KLD as session AQ: `llama-perplexity`, every layer on the GPU, positions 256-510 of the first 16 sequences
of C1p, C2, E1, E2, E3. The mixes' KLDs are session AQ's (`results/desktop/autoquant/run/`: same files, texts and
binaries).

## Search space

- Units: the 28 layers and the output matrix (step 2). `-ngl` placements only (the output and the last n - 1 layers).
- Layer types: Q8_0, Q6_K, Q5_K, Q4_K, and Q5_K+ / Q4_K+: attn_v and ffn_down at Q6_K, the pattern llama.cpp's Q5_K_M and
  Q4_K_M give 14 of the 28 layers (`results/desktop/placement_tiers/layout.json`). Every mix lies in the space.
- Output: Q8_0, Q6_K, Q5_K, Q4_K. Embedding: the reference mix's type (Q4_K, Q5_K, Q6_K; looked up on the CPU).
- Tier sets: `imat` (llama-quantize `--imatrix` C3, `--pure` with a types file) and `tuned` (each Q6_K/Q5_K/Q4_K
  linear replaced by the same tensor of a uniform file of its type tuned as session AQ: `qat_blockwise.py`, latent
  weights only, 2 epochs, keep best, C3). Q8_0 linears, the output and the embedding are not tuned.

## Costs (phase 1)

1. Uniform imatrix files Q8_0, Q6_K, Q5_K, Q4_K (output at the same type, embedding Q8_0); tuning of the Q6_K, Q5_K,
   Q4_K files (about 28 min each in session AQ).
2. All-Q8_0 KLD on C1p twice. Each layer alone at each of the five lower types (140 files): KLD on C1p; then its
   tensors replaced by the tuned ones (`splice`, which first checks that each untuned tensor equals the uniform file's
   byte for byte), KLD again. The output alone at Q6_K, Q5_K, Q4_K; the embedding alone at Q6_K, Q5_K, Q4_K.
3. Error model: all-Q8_0 + the sum of the units' increases + the embedding's (step 2's additive model). Time: step 1's
   rates per tensor type and side. VRAM: bytes of the GPU units' linears.

## Arms (phase 2)

For each tier set, budget (0.5 and 1.0 GB, step 2's) and mix (Q4_K_M, Q5_K_M, Q6_K): the mix at its largest `-ngl`
under the budget (ref; the tuned set's ref is the tuned mix), `eqtime` (least predicted KLD at the ref's predicted
time) and `eqkld` (least time at the ref's predicted KLD). 24 arms; each arm file built with llama-quantize (and
spliced for the tuned set), KLD on the five texts, timed against its ref in 5 interleaved rounds of `llama-bench -r 3`
(session AQ's part B).

## Questions

- With the tiers llama.cpp users have, does choosing layer types and `-ngl` together beat llama.cpp's mixes at the
  same budget and time? With the tuned tiers, the tuned mixes?
- How much of the error does one layer hold once an imatrix is used (step 2: layer 2, 60% without imatrix)?
- Does the additive error model hold on mixed files with an imatrix and with tuned tensors?

## Not covered

One model and one GPU; units are whole layers (llama.cpp's mixes choose by tensor; the + types cover their pattern
only); the tuned tiers come from uniform files, so a tuned tensor was tuned with neighbours of its own type.

## Cost and machine

Desktop only. *Estimates*: phase 1 about 5.5 h (tuning 1.5 h; 146 cost files at about 100 s), phase 2 about 1.5 h.
Disk: the three tuned files and one cost file at a time, about 7 GB beyond session AQ's files.

## Run log

- 2026-11-10 06:48 UTC: phase 1 started (commit 9b31c33), held ssh session; queue `scripts/queue_pt_ax_aq4.sh` started
  after it (commit fe01a93) to run phase 2, then sessions AX and AQ4.
- Phase 1 ended 11:42 UTC (4 h 54 min): tunings 42, 30, 30 min (Q6_K, Q5_K, Q4_K); 140 cost files about 62-67 s each.
  All 140 splices found every untuned tensor equal to the uniform file's (`pt1/splice.jsonl`). Logs `pt1/`.
- Phase 2 planned on the desktop 11:43 UTC (`plan2/plan.json`, `plan2/plan.txt`; the same arms as a plan run on the
  dev box); 306 jobs started 11:43 UTC.

## Session PB: BF16 as one more type (added 2026-11-10, run after sessions AX and AQ4)

Asked by the author on 2026-11-10 after phase 1: the imatrix moves which layers are sensitive, so which (if any) are
worth keeping at BF16 should be judged after it. BF16 joins the layer and output types of session PT (2 bytes per
weight; no tuned form).
- Rates: step 1 did not time BF16. A uniform BF16 file (embedding Q8_0) and the all-Q8_0 file in 3 interleaved
  rounds of `llama-bench -r 3`, GPU hidden (`-ngl 0`) and at `-ngl 15` (the BF16 file does not fit the card). Per
  side, BF16's rate = step 1's Q8_0 rate x BF16 / Q8_0 measured here; the GPU side from the split time less its CPU
  layers (`placement_tiers.py bf16-rates`).
- Costs: each layer and the output alone at BF16, the rest Q8_0, KLD on C1p (29 files); all-Q8_0 again as a check of
  phase 1's base. BF16's change is kept with its sign (a decrease), the quantized types' negative increases still
  clipped to 0.
- Plan: phase 2's 24 arms recomputed with BF16 allowed (`plan-bf16`); the arms that take BF16 for any unit get files,
  KLD on the five texts and interleaved timing against their ref; arms that do not are phase 2's.
Jobs `results/desktop/placement_tiers/plan_pb1/jobs_pb1.txt` (desktop queue `scripts/queue_pb.sh`). *Estimate*:
1 h for phase 1, up to 1.5 h for the evaluation.

### Session PB run log

- 2026-11-11 01:22-01:37 UTC: phase 1 (`results/desktop/placement_tiers/pb1/`, commit 54ba3c9), 101 jobs, all exit
  0 (15 min against the 1 h estimate). All-Q8_0 again: C1p KLD 0.003187, phase 1's value.
- 01:38 UTC: rates and plan (`pb2/plan.txt`, `plan_pb2/plan.json`): no arm takes BF16, so `jobs_pb2.txt` held only
  an empty line; the queue's `-s` test let it through and the runner logged `unknown job` for it (`pb2/run.log`),
  nothing was run. Nothing to evaluate.
