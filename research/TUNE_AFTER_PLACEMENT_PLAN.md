# Session TA plan: types and placement first, then the chosen file tuned as a whole (2026-11-11)

Asked by the author on 2026-11-11 after sessions PT, AX, AQ4 and PB. Session PT found that over imatrix tiers the
placement arms beat llama.cpp's mixes at equal time (E-mean KLD 0.68-0.93 of the mix), but that its tuned arms, built
from tuned layers spliced out of uniform tuned files, lose the whole-file tuning gain (Q6_K arms 1.30-1.43 of the tuned
mix). Question: if the arm's file is tuned as a whole after its types and placement are chosen, does it beat the tuned
mix at equal time?

## Design

- Model, texts, binaries and imatrix as sessions AQ and PT (Qwen3-1.7B at session AQ's revision; imatrix C3, the file
  kept in `results/desktop/autoquant/inputs/imatrix-C3.gguf`, copied in, not recomputed). The desktop work
  directory of those sessions was deleted on 2026-11-11, so the conversion, texts and base logits are rebuilt; session
  AQ's rebuild check (step 2's files, every printed digit equal) says this reproduces them.
- Arms: session PT's six eqtime arms over the imatrix tiers (`pa_00`, `pa_02`, `pa_04`, `pa_06`, `pa_08`, `pa_10`:
  Q4_K_M, Q5_K_M, Q6_K at 0.5 and 1.0 GB), rebuilt from their types files (`plan2/`), then tuned block-wise with
  session AQ's settings (`autoquant.sh` job `qat`: 2 epochs, keep-best, calibration C3, every type tuned).
- Controls: `pa_00` and `pa_08` untuned, KLD on the five texts, against session PT's logs.
- Score: KLD on C1p, C2, E1-E3 (16 x 512 tokens, every layer on the GPU), tuned arm / untuned arm and tuned arm /
  tuned mix of the same reference (session AQ's logs). Time: an arm's types and `-ngl` are unchanged by the tuning, so
  its time over the reference is session PT's measurement (tuned files share their source's timing, session AQ).
- Code `scripts/tune_after.py` (jobs, analysis; tests `tests/test_tune_after.py`, mutants M-TA1..M-TA3); queue
  `scripts/queue_ta.sh`. Jobs `results/desktop/tune_after/jobs_ta.txt`.

Not tested here: arms chosen with tuned costs (their costs are what failed); eqkld arms; other models.

## Cost

Desktop only. *Estimate* from session AQ's times: base logits 25 min, 6 tunings x 27-35 min, KLD and files 20 min:
about 4 h.

## Run log

2026-11-11, desktop (GTX 1050 Ti, patched build `work/llama.cpp-gqz-cuda`, as session PT), repo checkout 641799d
(`scripts/queue_ta.sh`). 07:54 UTC start, imatrix C3 copied from the repo (sha256 e698267d...); 73 jobs, all exit 0;
`TA_DONE` 11:51 UTC (3 h 57 min). Fetched to `results/desktop/tune_after/` without the tuned tensors (`*.npy`),
home paths stripped. Results `RESULTS.md` § Session TA. The tuned and source GGUFs stay on the desktop for the
stock-build control (`research/STOCK_CONTROL_PLAN.md`), which started after `TA_DONE`.
