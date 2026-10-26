#!/bin/bash
# Act floor on the desktop's GPU and CPU (PREDICTIONS.md § Act-floor GPU predictions, 2026-10-26).
# Same files and settings as research/cloud/act_floor/run_act_floor.sh; base logits per back-end.
set -uo pipefail
L=/mnt/f/wsl/dl; O=~/compression/runs/act_floor_gpu; W=~/compression/runs/act_floor_gpu_work
LL=~/compression/mixed-precision-quantization/work/llama.cpp; BC=$LL/build/bin; BG=$LL/build-cuda/bin
MODEL=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb*); TEXT=~/dl/wt2_test.txt
PY=~/venv/bin/python; export PYTHONPATH=$LL/gguf-py
mkdir -p $O/logs $W; cp $L/act_floor_twin.py $O/
sync_out() { mkdir -p $L/act_floor_gpu; cp -r $O/. $L/act_floor_gpu/; }
san() { sed "s#$W#<work>#g; s#$LL#<llama.cpp>#g; s#$MODEL#<model>#g; s#$TEXT#<test text>#g; s#$HOME#~#g"; }
sha() { echo "$(sha256sum "$W/$1" | cut -c1-64)  $1  $(stat -c %s "$W/$1") bytes" >> $O/gguf_sha256.txt; }
{ date -u; echo "llama.cpp $(git -C $LL describe --tags) $(git -C $LL rev-parse HEAD)"; nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader
  grep -m1 'model name' /proc/cpuinfo; nproc; free -g | sed -n 2p; ~/cuda-12.6/bin/nvcc --version | tail -1
  echo "model $(basename $MODEL)"; echo "model.safetensors $(sha256sum $MODEL/model.safetensors | cut -c1-64)"; echo "text $(sha256sum $TEXT | cut -c1-64)"; } | san > $O/conditions.txt
grep -q bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a $O/conditions.txt || { echo "FAILED: text sha differs" | tee -a $O/chain.log; sync_out; exit 1; }
step() { echo "$1 $(date -u +%FT%TZ)" | tee -a $O/chain.log; }
PPL=(-f "$TEXT" -c 512 --chunks 40 -t 4 -ctk f32 -ctv f32 -fa off)
run() { # name backend(cpu|gpu) gguf base
  local name=$1 be=$2 g=$3 base=$4 B=$BC X=(); [ $be = gpu ] && { B=$BG; X=(-ngl 99); }
  { echo "# kld $name on $be; $(date -u +%FT%TZ); command: llama-perplexity -m <$g> <test text> -c 512 --chunks 40 -t 4 -ctk f32 -ctv f32 -fa off ${X[*]} --kl-divergence --kl-divergence-base <$base>"
    $B/llama-perplexity -m $W/$g "${PPL[@]}" "${X[@]}" --kl-divergence --kl-divergence-base $W/$base 2>&1 | san
    echo "exit: ${PIPESTATUS[0]}"; } > $O/logs/kld_${name}_$be.txt
  step "kld $name $be: $(grep -a 'Mean    KLD' $O/logs/kld_${name}_$be.txt | head -1)"
}
base() { # backend
  local be=$1 B=$BC X=(); [ $be = gpu ] && { B=$BG; X=(-ngl 99); }
  { echo "# base logits on $be; $(date -u +%FT%TZ)"; $B/llama-perplexity -m $W/base-f32.gguf "${PPL[@]}" "${X[@]}" --kl-divergence-base $W/base_$be.kld 2>&1 | san
    echo "exit: ${PIPESTATUS[0]}"; echo "# sha256 $(sha256sum $W/base_$be.kld | cut -c1-64)"; } > $O/logs/base_$be.txt
  step "base $be: $(grep -a 'Final estimate' $O/logs/base_$be.txt)"
}
( while sleep 600; do sync_out; done ) & CP=$!
step start
$PY $LL/convert_hf_to_gguf.py $MODEL --outtype bf16 --outfile $W/base-bf16.gguf 2>&1 | grep -v "Writing:" | san > $O/logs/convert_bf16.txt; sha base-bf16.gguf
$PY -B $O/act_floor_twin.py $W/base-bf16.gguf $W/base-f32.gguf 2>&1 | san > $O/logs/twin_f32.txt; sha base-f32.gguf
for t in Q8_0 Q6_K Q5_K_S Q4_K_S; do
  $BC/llama-quantize --pure $W/base-bf16.gguf $W/base-$t.gguf $t 4 2>&1 | san > $O/logs/quantize_$t.txt; sha base-$t.gguf
  $PY -B $O/act_floor_twin.py $W/base-$t.gguf $W/base-$t-twin.gguf 2>&1 | san > $O/logs/twin_$t.txt; sha base-$t-twin.gguf
done
step "gguf done"; sync_out
base gpu; base cpu
run F32_vs_cpu_base gpu base-f32.gguf base_cpu.kld
run BF16 gpu base-bf16.gguf base_gpu.kld
for t in Q8_0 Q6_K Q5_K_S Q4_K_S; do run $t gpu base-$t.gguf base_gpu.kld; run ${t}_twin gpu base-$t-twin.gguf base_gpu.kld; done
sync_out
run BF16 cpu base-bf16.gguf base_cpu.kld
for t in Q8_0 Q6_K Q5_K_S Q4_K_S; do run $t cpu base-$t.gguf base_cpu.kld; run ${t}_twin cpu base-$t-twin.gguf base_cpu.kld; done
rm -f $W/*-twin.gguf
step "ALL DONE"; kill $CP; sync_out
