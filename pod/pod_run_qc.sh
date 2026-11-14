#!/bin/bash
# Session QC (PREDICTIONS QC): session AQ's pipeline on Qwen2.5-Coder-14B-Instruct, on one rented GPU with at least
# 40 GB (BF16 on the GPU). BF16 GGUF -> imatrix C3 -> Q4_K_M with it -> block-wise tuning of every linear (session M's
# settings, as scripts/autoquant.sh's qat job) -> the tuned blocks written into a copy; KLD against BF16 for
# bartowski's Q4_K_M (gguf-compression sections 90-91), ours, ours tuned, and Q8_0, on C1p, E1 and E3 (code), 16 x 512
# tokens, every layer on the GPU. Uploaded as bundle/pod_run.sh (pod_session.sh runs that name) with mpq_qc.tar
# (scripts, mpq, data of the repo) and COMMIT. Out: logs, KLD logs, imatrix, the tuned file (fetched for the desktop).
set -uo pipefail
W=/workspace; B=$W/bundle; O=$W/out; R=$W/repo; mkdir -p $O $R; LOG=$O/run.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
MAXH=${MAXH:-4}
[ -n "${RUNPOD_POD_ID:-}" ] && ( sleep $((MAXH * 3600)); echo "self stop after $MAXH h" >> "$LOG"; { runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"; } ) > /dev/null 2>&1 &
log "gpu: $(nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader); cpu: $(nproc) x $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2); mem $(free -g | awk '/Mem:/{print $2}') GiB; disk $(df -h $W | awk 'NR==2{print $4}') free"
# the container's own limit (norm 8.1): free shows the host's RAM; the 2026-11-13 A40 pod killed a 59 GB load
log "cgroup memory.max: $(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)"
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
export PATH=/usr/local/cuda/bin:$PATH HF_HOME=$W/hf
command -v nvcc > /dev/null || { apt-get update -qq && apt-get install -y -qq cuda-toolkit-12-8 > $O/apt_cuda.log 2>&1; }
command -v cmake > /dev/null || { apt-get update -qq; apt-get install -y -qq cmake > /dev/null 2>&1; }
COMMIT=$(cat $B/COMMIT); log "repo commit $COMMIT; nvcc $(nvcc --version | grep -o 'release [0-9.]*')"
tar -C $R -xf $B/mpq_qc.tar
export AQ_KEY=qwen2.5-coder-14b
# the 2026-11-13 image (Ubuntu 24.04) refuses system pip installs (PEP 668): the first attempt ran without transformers
export PIP_BREAK_SYSTEM_PACKAGES=1
PY=python3; $PY -m pip install -q "transformers==5.17.0" safetensors huggingface_hub tokenizers sentencepiece > $O/pip.log 2>&1
v=$($PY -c 'import torch, transformers, huggingface_hub; print(torch.__version__, transformers.__version__, torch.cuda.is_available())') || { log "FATAL: python packages (pip.log)"; exit 1; }
log "python: $v"

log "== downloads and llama.cpp (download in the background)"
( cd $R && $PY scripts/autoquant.py fetch > $W/snapshot.txt 2> $O/fetch.err; echo "fetch exit $?" > $O/fetch.done
  $PY -c "from huggingface_hub import hf_hub_download as d; print(d('bartowski/Qwen2.5-Coder-14B-Instruct-GGUF', 'Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf', revision='5b379ec4bf71bafecb5f9081ad28b19939128988', local_dir='$W'))" > $O/bartowski.log 2>&1; echo "bartowski exit $?" >> $O/fetch.done ) &
DL=$!
git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp $W/llama.cpp && (cd $W/llama.cpp && git checkout -q 8f97d82da) || { log "FATAL: checkout"; exit 1; }
$PY -m pip install -q -e $W/llama.cpp/gguf-py >> $O/pip.log 2>&1
t0=$(date +%s)
cmake -S $W/llama.cpp -B $W/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CC -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > $O/cmake.log 2>&1 &&
  cmake --build $W/llama.cpp/build --target llama-imatrix llama-quantize llama-perplexity -j$(nproc) > $O/build.log 2>&1; rc=$?
log "build exit $rc, $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] || exit 1
LC=$W/llama.cpp/build/bin; T=$(( $(nproc) > 16 ? 16 : $(nproc) ))
wait $DL; log "$(cat $O/fetch.done | tr '\n' ' ')"
cd $W
step() { local name=$1; shift; local t0=$(date +%s); "$@" > $O/$name.log 2>&1; local rc=$?; log "$name: exit $rc, $(( $(date +%s) - t0 )) s"; return $rc; }
step convert $PY $W/llama.cpp/convert_hf_to_gguf.py "$(cat $W/snapshot.txt)" --outtype bf16 --outfile $W/aq-bf16.gguf || exit 1
log "aq-bf16.gguf $(stat -c %s aq-bf16.gguf) bytes, sha256 $(sha256sum aq-bf16.gguf | cut -c1-16)"
step texts bash -c "cd $R && $PY scripts/autoquant.py texts $W > $O/texts.json" || exit 1
step tokcheck bash -c "cd $R && $PY scripts/autoquant.py tokcheck $O/tokenizer_check.json" || log "tokcheck: rows differ (see tokenizer_check.json)"
for t in C1p E1 E3; do step base_$t $LC/llama-perplexity -m aq-bf16.gguf -f $t.txt --kl-divergence-base base_$t.kld -ngl 99 -t $T -c 512 -b 512 || exit 1; done
step imatrix_C3 $LC/llama-imatrix -m aq-bf16.gguf -f C3.txt -o imatrix-C3.gguf -ngl 99 -t $T -c 512 -b 512 || exit 1
cp imatrix-C3.gguf $O/
step quant_Q4_K_M-C3 $LC/llama-quantize --imatrix imatrix-C3.gguf aq-bf16.gguf aq_Q4_K_M-C3.gguf Q4_K_M $T || exit 1
ln -sf $W/Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf aq_bartowski.gguf
kld() { for t in C1p E1 E3; do step kld_${1}_$t $LC/llama-perplexity -m aq_$1.gguf -f $t.txt --kl-divergence-base base_$t.kld --kl-divergence -ngl 99 -t $T -c 512 -b 512
  log "  $(grep -E 'Mean +KLD|Same top p' $O/kld_${1}_$t.log | tr -s ' ' | tr '\n' ' ')"; done; }
# order changed 2026-11-13 (balance ~$2.4): the tuning and the two files it compares first, bartowski's and Q8_0 last
kld Q4_K_M-C3
step qat bash -c "cd $R && $PY scripts/qat_blockwise.py --gguf $W/aq_Q4_K_M-C3.gguf --save-dir $W/qat_t --out $O/qat --blocks 0-47 \
  --epochs 2 --lr-s 0 --lr-d-rel 0 --keep-best --device cuda --calib C3 --model Qwen/Qwen2.5-Coder-14B-Instruct --data-tag qwen3-0.6b-base \
  --tune-types Q4_K Q5_K Q6_K Q8_0" || exit 1
log "qat: $(grep -c '"block"' $O/qat/blocks.jsonl) blocks"
step qatgguf bash -c "cd $R && $PY scripts/qat_gguf.py --gguf $W/aq_Q4_K_M-C3.gguf --qat-dir $W/qat_t --file $W/aq_Q4_K_M-C3-tuned.gguf --out $O/qat --model Qwen/Qwen2.5-Coder-14B-Instruct" ||
  { [ -s $W/aq_Q4_K_M-C3-tuned.gguf ] && log "qatgguf check failed; the file was written, kept and measured" || exit 1; }
log "tuned file $(stat -c %s aq_Q4_K_M-C3-tuned.gguf) bytes, sha256 $(sha256sum aq_Q4_K_M-C3-tuned.gguf | cut -c1-16)"
kld Q4_K_M-C3-tuned
mv aq_Q4_K_M-C3-tuned.gguf $O/
kld bartowski
step quant_Q8_0 $LC/llama-quantize aq-bf16.gguf aq_Q8_0.gguf Q8_0 $T && kld Q8_0; rm -f aq_Q8_0.gguf
log "sizes: $(stat -c '%n %s' aq_*.gguf $O/aq_*.gguf Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf | tr '\n' ' ')"
log "ALL_DONE"
