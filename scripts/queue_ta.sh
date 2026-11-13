#!/bin/bash
# Desktop queue for session TA (research/TUNE_AFTER_PLACEMENT_PLAN.md): copies session AQ's imatrix C3 into a new work
# directory (sha256 checked), then runs the TA jobs with the runner.
#   env R=<checkout> SRC=<llama.cpp tree with build-cuda> PY=<python> C=<commit of R> bash queue_ta.sh
set -u
# exit lines: rc=$? saved first (norm 5.7); until 2026-11-13 they logged date's status, always 0
R=${R:?}; SRC=${SRC:?}; PY=${PY:?}; C=${C:?}
RUNS=~/compression/runs; W=~/compression/ta; O=$RUNS/ta
ts() { date -u +%FT%TZ; }
mkdir -p $W $O
IM=$R/results/desktop/autoquant/inputs/imatrix-C3.gguf
cp $IM $W/imatrix-C3.gguf
echo "$(ts) imatrix-C3.gguf $(sha256sum $W/imatrix-C3.gguf | cut -d' ' -f1)" | tee -a $O/queue.log
P2D=$R/results/desktop/placement_tiers/plan2
REPO=$R PY=$PY SRC=$SRC W=$W P2=$P2D TYPES_DIR=$P2D O=$O COMMIT=$C AQ_KEY=qwen3-1.7b \
  JOBS_A=$R/results/desktop/tune_after/jobs_ta.txt PARTB=0 bash $R/scripts/autoquant.sh > $O/nohup.out 2>&1 < /dev/null; rc=$?
echo "$(ts) ta: exit $rc" | tee -a $O/queue.log
echo TA_DONE | tee -a $O/queue.log
