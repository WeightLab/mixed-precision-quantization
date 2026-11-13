#!/bin/bash
# Desktop queue of 2026-11-10 (research/PLACEMENT_TIERS_PLAN.md, research/AUTOQUANT_MODELS_PLAN.md): waits for session
# PT phase 1 to end, plans PT phase 2 and runs it (checkout R, the code of phase 1), then sessions AX (SmolLM2-1.7B)
# and AQ4 (Qwen3-4B) from checkout R2 (the code of the AX/AQ4 commit). Each step logs to its run directory.
#   env R=<checkout of phase 1> R2=<checkout for AX/AQ4> PY=<python with torch> C2=<commit of R2> bash queue_pt_ax_aq4.sh
set -u
# exit lines: rc=$? saved first (norm 5.7); until 2026-11-13 they logged date's status, always 0
R=${R:?}; R2=${R2:?}; PY=${PY:?}; C2=${C2:?}
SRC=$R/work/llama.cpp-gqz-cuda; RUNS=~/compression/runs
ts() { date -u +%FT%TZ; }
# SKIP_PT=1: session PT done (resume after an interruption); AX_JOBS: the AX job list (default: all of part A)
until tail -2 $RUNS/pt1/run.log 2>/dev/null | grep -qE 'AQ_DONE|AQ_FAILED'; do sleep 60; done
echo "$(ts) phase 1 ended"
mkdir -p $RUNS/pt2 $RUNS/ax $RUNS/aq4
P2D=$R/results/desktop/placement_tiers/plan2
rc=1
if [ "${SKIP_PT:-0}" != 1 ]; then
  (cd $R && $PY scripts/placement_tiers.py plan $RUNS/pt1 $P2D) > $RUNS/pt2/plan.txt 2>&1; rc=$?
  echo "$(ts) plan: exit $rc"
fi
if [ $rc = 0 ]; then
  REPO=$R PY=$PY SRC=$SRC W=~/compression/autoquant P2=$P2D TYPES_DIR=$P2D O=$RUNS/pt2 COMMIT=9b31c33 \
    JOBS_A=$P2D/jobs_pt2.txt PARTB=0 bash $R/scripts/autoquant.sh > $RUNS/pt2/nohup.out 2>&1 < /dev/null; rc=$?
  echo "$(ts) pt2: exit $rc"
fi
REPO=$R2 PY=$PY SRC=$SRC W=~/compression/aq_smol P2=- O=$RUNS/ax COMMIT=$C2 AQ_KEY=smollm2-1.7b \
  AQ_MODEL=HuggingFaceTB/SmolLM2-1.7B AQ_DATA=smollm2-135m AQ_BLOCKS=0-23 PARTB=0 \
  JOBS_A=${AX_JOBS:-$R2/results/desktop/autoquant_models/plan_smollm2-1.7b/jobs_a.txt} \
  bash $R2/scripts/autoquant.sh > $RUNS/ax/nohup.out 2>&1 < /dev/null; rc=$?
echo "$(ts) ax: exit $rc"
REPO=$R2 PY=$PY SRC=$SRC W=~/compression/aq_4b P2=- O=$RUNS/aq4 COMMIT=$C2 AQ_KEY=qwen3-4b \
  AQ_MODEL=Qwen/Qwen3-4B AQ_DATA=qwen3-0.6b-base AQ_BLOCKS=0-35 AQ_KLD_NGL=21 \
  JOBS_A=$R2/results/desktop/autoquant_models/plan_qwen3-4b/jobs_a.txt \
  bash $R2/scripts/autoquant.sh > $RUNS/aq4/nohup.out 2>&1 < /dev/null; rc=$?
echo "$(ts) aq4: exit $rc"
echo QUEUE_DONE
