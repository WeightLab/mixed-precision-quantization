#!/bin/bash
# Session QA (PREDICTIONS QA): session QC's pipeline (pod/pod_run_qc.sh) on one AMD MI300X (ROCm, DigitalOcean AMD
# Developer Cloud droplet), after idx8-kernels' MI300X session 4 on the same droplet. Part 1: Qwen2.5-Coder-14B-Instruct
# as in QC (cross-vendor check of llama.cpp's HIP build and of the tuning on ROCm torch). Part 2: Qwen2.5-Coder-32B-
# Instruct (BF16 65.5 GB, too large for the A40's BF16 reference), only if enough time is left before STOP_AT (else SKIP,
# logged). Per model: BF16 GGUF -> imatrix C3 -> Q4_K_M -> block-wise tuning of every linear (QC's settings) -> the
# tuned file -> KLD against BF16 on C1p, E1, E3 (16 x 512 tokens, every layer on the GPU); Q8_0 as reference point;
# 14B also bartowski's Q4_K_M (QC's file) and a mixed-precision file (session QD's eqtime arm) tuned the same way. Needs: /root/x/venv (torch ROCm, transformers 5.17.0), /root/qa/types_eqtime.txt, /root/qa/mpq_qa.tar
# and COMMIT. Run in tmux. Ends with QA_DONE.
set -uo pipefail
W=/root/qa; O=$W/out; R=$W/repo; mkdir -p $O $R; LOG=$O/run.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
STOP_AT=${STOP_AT:-0}   # epoch seconds by which the work must end (the local watchdog's deadline minus a margin)
PY=/root/x/venv/bin/python; export HF_HOME=$W/hf
log "start; repo $(cat $W/COMMIT); gpu: $(amd-smi static -g 0 2>/dev/null | grep -m1 -i 'MARKET_NAME' | cut -d: -f2); cpu $(nproc); mem $(free -g | awk '/Mem:/{print $2}') GiB; disk $(df -h $W | awk 'NR==2{print $4}') free; stop at $(date -u -d @$STOP_AT +%T)"
tar -C $R -xf $W/mpq_qa.tar
$PY -m pip install -q tokenizers sentencepiece > $O/pip.log 2>&1
v=$($PY -c 'import torch, transformers; print(torch.__version__, torch.version.hip, transformers.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))') || { log "FATAL: python packages"; exit 1; }
log "python: $v"
(while true; do echo "=== $(date -u +%T)"; amd-smi metric -g 0 -u -p -c -m 2>&1 | grep -E "GFX_ACTIVITY|SOCKET_POWER|GFX_0:|^ +CLK:|USED_VRAM" | head -5; sleep 5; done) > $O/gpu_monitor.txt 2>&1 &
MON=$!

log "== llama.cpp 8f97d82da (QC's), HIP build; 14B download in the background"
fetch() { ( cd $R && AQ_KEY=$1 $PY scripts/autoquant.py fetch > $W/snapshot_$1.txt 2> $O/fetch_$1.err; echo "fetch $1 exit $?" >> $O/fetch.done ); }
fetch qwen2.5-coder-14b &
DL=$!
( $PY -c "from huggingface_hub import hf_hub_download as d; print(d('bartowski/Qwen2.5-Coder-14B-Instruct-GGUF', 'Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf', revision='5b379ec4bf71bafecb5f9081ad28b19939128988', local_dir='$W'))" > $O/bartowski.log 2>&1; echo "bartowski exit $?" >> $O/fetch.done ) &
DLB=$!
[ -d $W/llama.cpp ] || git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp $W/llama.cpp
(cd $W/llama.cpp && git checkout -q 8f97d82da) || { log "FATAL: checkout"; exit 1; }
$PY -m pip install -q -e $W/llama.cpp/gguf-py >> $O/pip.log 2>&1
t0=$(date +%s)
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -S $W/llama.cpp -B $W/llama.cpp/build -DGGML_HIP=ON -DGPU_TARGETS=gfx942 \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > $O/cmake.log 2>&1 &&
  cmake --build $W/llama.cpp/build --target llama-imatrix llama-quantize llama-perplexity -j20 > $O/build.log 2>&1; rc=$?
log "build exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || exit 1
LC=$W/llama.cpp/build/bin; T=16
cd $W
step() { local name=$1; shift; local t0=$(date +%s); "$@" > $O/$name.log 2>&1; local rc=$?; log "$name: exit $rc, $(( $(date +%s) - t0 )) s"; return $rc; }

# one model: autoquant key, tag, number of blocks, HF id
run_model() { local key=$1 tag=$2 nb=$3 M=$4
  log "== $tag ($M, $nb blocks)"
  local snap; snap=$(tail -1 $W/snapshot_$key.txt)
  step ${tag}_convert $PY $W/llama.cpp/convert_hf_to_gguf.py "$snap" --outtype bf16 --outfile $W/$tag-bf16.gguf || return 1
  log "$tag-bf16.gguf $(stat -c %s $tag-bf16.gguf) bytes, sha256 $(sha256sum $tag-bf16.gguf | cut -c1-16)"
  step ${tag}_texts bash -c "cd $R && AQ_KEY=$key $PY scripts/autoquant.py texts $W > $O/${tag}_texts.json" || return 1
  step ${tag}_tokcheck bash -c "cd $R && AQ_KEY=$key $PY scripts/autoquant.py tokcheck $O/${tag}_tokenizer_check.json" || log "$tag tokcheck: rows differ (see ${tag}_tokenizer_check.json)"
  for t in C1p E1 E3; do step ${tag}_base_$t $LC/llama-perplexity -m $tag-bf16.gguf -f $t.txt --kl-divergence-base ${tag}_base_$t.kld -ngl 99 -t $T -c 512 -b 512 || return 1; done
  step ${tag}_imatrix_C3 $LC/llama-imatrix -m $tag-bf16.gguf -f C3.txt -o $tag-imatrix-C3.gguf -ngl 99 -t $T -c 512 -b 512 || return 1
  cp $tag-imatrix-C3.gguf $O/
  step ${tag}_quant_Q4_K_M-C3 $LC/llama-quantize --imatrix $tag-imatrix-C3.gguf $tag-bf16.gguf ${tag}_Q4_K_M-C3.gguf Q4_K_M $T || return 1
  kld() { for t in C1p E1 E3; do step kld_${tag}_${1}_$t $LC/llama-perplexity -m ${tag}_$1.gguf -f $t.txt --kl-divergence-base ${tag}_base_$t.kld --kl-divergence -ngl 99 -t $T -c 512 -b 512
    log "  $(grep -E 'Mean +KLD|Same top p' $O/kld_${tag}_${1}_$t.log | tr -s ' ' | tr '\n' ' ')"; done; }
  kld Q4_K_M-C3
  step ${tag}_qat bash -c "cd $R && $PY scripts/qat_blockwise.py --gguf $W/${tag}_Q4_K_M-C3.gguf --save-dir $W/qat_$tag --out $O/${tag}_qat --blocks 0-$((nb - 1)) \
    --epochs 2 --lr-s 0 --lr-d-rel 0 --keep-best --device cuda --calib C3 --model $M --data-tag qwen3-0.6b-base \
    --tune-types Q4_K Q5_K Q6_K Q8_0" || return 1
  log "$tag qat: $(grep -c '"block"' $O/${tag}_qat/blocks.jsonl) blocks"
  step ${tag}_qatgguf bash -c "cd $R && $PY scripts/qat_gguf.py --gguf $W/${tag}_Q4_K_M-C3.gguf --qat-dir $W/qat_$tag --file $W/${tag}_Q4_K_M-C3-tuned.gguf --out $O/${tag}_qat --model $M" ||
    { [ -s $W/${tag}_Q4_K_M-C3-tuned.gguf ] && log "$tag qatgguf check failed; the file was written, kept and measured" || return 1; }
  log "$tag tuned file $(stat -c %s ${tag}_Q4_K_M-C3-tuned.gguf) bytes, sha256 $(sha256sum ${tag}_Q4_K_M-C3-tuned.gguf | cut -c1-16)"
  kld Q4_K_M-C3-tuned
  [ $tag = q14 ] && { ln -sf $W/Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf q14_bartowski.gguf; kld bartowski; }
  step ${tag}_quant_Q8_0 $LC/llama-quantize $tag-bf16.gguf ${tag}_Q8_0.gguf Q8_0 $T && kld Q8_0
  # 14B only: a mixed-precision file, session QD's eqtime arm (types_eqtime.txt from results/desktop/session_qd/phase1/
  # plan: 238 Q4_K, 94 Q5_K, 4 Q6_K linears, output Q6_K; made with this run's imatrix), tuned as a whole as in session TA
  if [ $tag = q14 ]; then
    step q14_quant_eqtime $LC/llama-quantize --imatrix $tag-imatrix-C3.gguf --pure --output-tensor-type q6_k --tensor-type-file $W/types_eqtime.txt \
      $tag-bf16.gguf q14_eqtime.gguf Q4_K $T && {
    kld eqtime
    step q14_qat_eqtime bash -c "cd $R && $PY scripts/qat_blockwise.py --gguf $W/q14_eqtime.gguf --save-dir $W/qat_q14_eqtime --out $O/q14_qat_eqtime --blocks 0-$((nb - 1)) \
      --epochs 2 --lr-s 0 --lr-d-rel 0 --keep-best --device cuda --calib C3 --model $M --data-tag qwen3-0.6b-base \
      --tune-types Q4_K Q5_K Q6_K Q8_0" &&
    step q14_qatgguf_eqtime bash -c "cd $R && $PY scripts/qat_gguf.py --gguf $W/q14_eqtime.gguf --qat-dir $W/qat_q14_eqtime --file $W/q14_eqtime-tuned.gguf --out $O/q14_qat_eqtime --model $M"
    [ -s q14_eqtime-tuned.gguf ] && { log "q14 eqtime tuned $(stat -c %s q14_eqtime-tuned.gguf) bytes, sha256 $(sha256sum q14_eqtime-tuned.gguf | cut -c1-16)"; kld eqtime-tuned; }
    rm -rf $W/qat_q14_eqtime; }
  fi
  log "$tag sizes: $(stat -c '%n %s' ${tag}_*.gguf | tr '\n' ' ')"
  rm -rf $W/qat_$tag ${tag}_Q8_0.gguf $tag-bf16.gguf ${tag}_base_*.kld $W/hf/hub/models--${M/\//--}; }

wait $DL $DLB; log "$(cat $O/fetch.done | tr '\n' ' ')"
# the 32B's download overlaps part 1
fetch qwen2.5-coder-32b &
DL32=$!
run_model qwen2.5-coder-14b q14 48 Qwen/Qwen2.5-Coder-14B-Instruct; log "part 1 (14B): exit $?"
wait $DL32; log "$(tail -1 $O/fetch.done)"
left=$(( STOP_AT - $(date +%s) ))
# part 2 needs about 2.5 h (estimate: QC's 94 min for the 14B on the A40, x 2.2 for 64 blocks of 1.7x the weights, / 2 for the MI300X)
if [ $left -gt 9000 ]; then run_model qwen2.5-coder-32b q32 64 Qwen/Qwen2.5-Coder-32B-Instruct; log "part 2 (32B): exit $?"
else log "SKIP part 2 (32B): $left s left before STOP_AT, under 9000"; fi
kill $MON 2>/dev/null; log "QA_DONE"
