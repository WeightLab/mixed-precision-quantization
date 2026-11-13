#!/bin/bash
# Desktop queue for session PB (research/PLACEMENT_TIERS_PLAN.md § Session PB): waits for the first queue
# (scripts/queue_pt_ax_aq4.sh) to end, then PB phase 1 (BF16 rates and costs), the BF16 rates, the plan with BF16, and
# the evaluation of the arms that take BF16. Session PT's work directory and phase-1 logs are reused.
#   env R3=<checkout with the PB code> SRC=<llama.cpp tree with build-cuda> PY=<python> C3=<commit of R3> bash queue_pb.sh
set -u
# exit lines: rc=$? saved first (norm 5.7); until 2026-11-13 they logged date's status, always 0
R3=${R3:?}; SRC=${SRC:?}; PY=${PY:?}; C3=${C3:?}
RUNS=~/compression/runs; W=~/compression/autoquant
ts() { date -u +%FT%TZ; }
until grep -q QUEUE_DONE $RUNS/queue.log 2>/dev/null; do sleep 60; done
echo "$(ts) first queue ended"
mkdir -p $RUNS/pb1 $RUNS/pb2
P1=$R3/results/desktop/placement_tiers/plan_pb1 P2D=$R3/results/desktop/placement_tiers/plan_pb2
REPO=$R3 PY=$PY SRC=$SRC W=$W P2=$P1 TYPES_DIR=$P1 O=$RUNS/pb1 COMMIT=$C3 JOBS_A=$P1/jobs_pb1.txt PARTB=0 \
  bash $R3/scripts/autoquant.sh > $RUNS/pb1/nohup.out 2>&1 < /dev/null; rc=$?
echo "$(ts) pb1: exit $rc"
(cd $R3 && $PY scripts/placement_tiers.py bf16-rates $RUNS/pb1 && \
  $PY scripts/placement_tiers.py plan-bf16 $RUNS/pt1 $P2D $RUNS/pb1) > $RUNS/pb2/plan.txt 2>&1; rc=$?
echo "$(ts) rates and plan: exit $rc"
if [ $rc = 0 ] && [ -s $P2D/jobs_pb2.txt ]; then
  REPO=$R3 PY=$PY SRC=$SRC W=$W P2=$P2D TYPES_DIR=$P2D O=$RUNS/pb2 COMMIT=$C3 JOBS_A=$P2D/jobs_pb2.txt PARTB=0 \
    bash $R3/scripts/autoquant.sh > $RUNS/pb2/nohup.out 2>&1 < /dev/null; rc=$?
  echo "$(ts) pb2: exit $rc"
else
  echo "$(ts) pb2: no arm takes BF16 (or the plan failed), nothing to evaluate"
fi
echo PB_DONE
