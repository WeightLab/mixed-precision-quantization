#!/bin/bash
# QAT run 5b (research/QAT_PLAN.md § Run 5b; PREDICTIONS.md § QAT run 5b), 2026-11-03. Code: rc3_code (95b95d6);
# plan and predictions committed in 1567290.
set -uo pipefail
C=~/compression/runs/rc3_code; O=~/compression/runs/r5b; PY=~/venv/bin/python; PG=~/venv_gpu/bin/python
cd $C; IDX=results/devbox/idx8_sizes/qwen3-0.6b-base.json; mkdir -p $O
step() { echo "$1 $(date -u +%FT%TZ)" | tee -a $O/chain.log; }
{ date -u; echo "code $(cat COMMIT), plan 1567290"; nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader; free -g | sed -n 2p; } > $O/conditions.txt
ARM=l/Q6_K-def/k-only/emb; LP=results/desktop/session_l/l_plan.json
step start
$PY -B scripts/qat_scale_diff.py --ref work/qat/r5_E --arm work/qat/r5_S --json $O/scale_diff_S.json > $O/scale_diff_S.log 2>&1
step "scale diff S (control) exit $?"
for v in S3 S10; do
  case $v in S3) LR=3e-3;; S10) LR=1e-2;; esac
  mkdir -p $O/$v
  $PG -B scripts/qat_blockwise.py --gguf work/llamacpp_m3/Q6_K-imat-pure.gguf --plan $LP --arm $ARM --llama-dir work/llamacpp_m3 \
    --student-emb work/session_l/emb/60/model.embed_tokens.npy --save-dir work/qat/r5b_$v --out $O/$v --blocks 0-27 --epochs 6 \
    --lr-s $LR --lr-d-rel 0 --keep-best --device cuda --calib C3 --tune-types Q8_0 Q6_K Q5_K > $O/$v/run_tune.log 2>&1
  step "tune $v exit $?"
  $PY -B scripts/qat_scale_diff.py --ref work/qat/r5_E --arm work/qat/r5b_$v --json $O/scale_diff_$v.json > $O/scale_diff_$v.log 2>&1
  step "scale diff $v exit $?"
  $PG -B scripts/qat_eval.py --stages eval --out $O/$v --arms-dir work/llamacpp_m3 --qat-dir work/qat/r5b_$v --plan $LP --arm $ARM \
    --work work/session_l --machine desktop --device cuda --ref-cache --pos-chunk 128 --batch 1 --workers 1 > $O/$v/run_eval.log 2>&1
  step "eval $v exit $?"
  k=q/m/l/Q6_K-def/k-only/emb-qat-r5$(echo $v | tr A-Z a-z)
  $PY -B scripts/qat_gguf.py --gguf work/r4_gguf/m_l_Q6_K-def_k-only_emb.gguf --qat-dir work/qat/r5b_$v \
    --file work/r4_gguf/$(echo $k | tr / _).gguf --out $O/${v}_gguf --key $k --tiers-from $LP:$ARM > $O/${v}_gguf.log 2>&1
  step "gguf $v exit $?"
  cp ~/compression/runs/rc/a1/r4/h2_kld.json $O/${v}_gguf/h2_kld.json  # GPU KLDs of run 4's arms and llama.cpp's files, not re-scored
  G=(--plan $O/${v}_gguf/qat_gguf_plan.json --out $O/${v}_gguf --llama-dir work/llamacpp_m3 --work work/r4_gguf --gpu --stock Q8_0 --stages h2)
  $PY -B scripts/session_h.py --idx8-sizes $IDX --threads 4 --machine desktop "${G[@]}" > $O/${v}_gguf/stdout_h2.log 2>&1
  $PY -B scripts/session_h.py --idx8-sizes $IDX --threads 4 --machine desktop "${G[@]}" --texts E1 E2 E3 --text-seqs 32 >> $O/${v}_gguf/stdout_h2.log 2>&1
  step "gpu h2 $v exit $?"
done
for f in $(grep -rIl "$HOME" $O 2>/dev/null); do sed -i "s#$HOME#~#g" $f; done
step "ALL DONE R5B"
