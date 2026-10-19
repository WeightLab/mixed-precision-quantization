#!/bin/bash
# Session B on one rented 24 GB GPU (protocol: research/SESSION_B_PROTOCOL.md). Run from the repo root on the pod, after
# session A on the same pod (it reuses its environment and reads results/$MACHINE/session_a):
#   nohup bash pod/run_session_b.sh > /dev/null 2>&1 &
# Everything goes to $OUT/run.log; the last line is "ALL DONE" (or "FAILED <step>"). Every step skips work already done.
set -uo pipefail
MACHINE=${MACHINE:-rtx3090}
OUT=results/$MACHINE/session_b
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
step() { echo "=== $(date -u +%FT%TZ) $*"; }
fail() { echo "FAILED $*"; exit 1; }

step environment
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || fail nvidia-smi
echo "cgroup memory.max $(cat /sys/fs/cgroup/memory.max)"
pip install -q gguf==0.19.0 sentencepiece==0.2.2 2>&1 | grep -v "root user" | tail -2
pip list 2>/dev/null > "$OUT/pip.txt"

step llama.cpp build
[ -x work/llama.cpp/build/bin/llama-quantize ] || PY=python3 bash scripts/build_llamacpp.sh 30 || fail build
cp work/llama.cpp/BUILD_INFO.txt "$OUT/llamacpp_BUILD_INFO.txt"

step tests
python3 -m pytest -q -p no:cacheprovider tests/test_session_a.py tests/test_quant.py tests/test_eval.py tests/test_alloc.py 2>&1 | grep -vE "^Highs" | tail -3
[ "${PIPESTATUS[0]}" = 0 ] || fail tests

step hessians
[ -f work/b_H/meta.json ] || python3 scripts/prep_baselines.py hessians --out work/b_H --device cuda || fail hessians

step gptq
[ -f "$OUT/gptq.json" ] || python3 scripts/prep_baselines.py gptq --hdir work/b_H --out work/b_gptq --bits 2 3 4 6 8 \
    --workers 12 --manifest "$OUT/gptq.json" || fail gptq

step llama.cpp arms
python3 scripts/prep_baselines.py llamacpp --out work/b_llama --threads 30 --manifest "$OUT/llamacpp.json" \
    --types Q2_K Q3_K_S Q3_K_M Q3_K_L Q4_K_S Q4_K_M Q5_K_M IQ3_XXS IQ4_XS Q4_0 \
    --types-plain Q3_K_M Q4_K_M Q4_K_S Q4_0 --types-pure Q4_K_M || fail llamacpp

step session
python3 -X faulthandler scripts/session_b.py --out "$OUT" --machine "$MACHINE" --prev "results/$MACHINE/session_a" \
    --gptq-dir work/b_gptq --llama-manifest "$OUT/llamacpp.json" \
    --proxies results/devbox/proxies/qwen3-0.6b-base/p1_C1.json ${SESSION_ARGS:-} || fail session

step end
nvidia-smi --query-gpu=name,driver_version,clocks.sm,temperature.gpu,power.draw --format=csv
echo "ALL DONE"
