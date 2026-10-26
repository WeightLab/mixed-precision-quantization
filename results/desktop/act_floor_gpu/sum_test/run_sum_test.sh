#!/bin/bash
# Sum-term test (PREDICTIONS.md § Act-floor GPU sum-term test predictions, 2026-10-26).
set -uo pipefail
L=/mnt/f/wsl/dl; O0=~/compression/runs/act_floor_gpu; O=$O0/sum_test; W=~/compression/runs/act_floor_gpu_work
LL=~/compression/mixed-precision-quantization/work/llama.cpp; P=~/compression/runs/llama.cpp-sumtest
mkdir -p $O/logs
until grep -q "ALL DONE\|FAILED" $O0/chain.log; do sleep 30; done
sync_out() { mkdir -p $L/act_floor_gpu/sum_test; cp -r $O/. $L/act_floor_gpu/sum_test/; }
step() { echo "$1 $(date -u +%FT%TZ)" | tee -a $O/chain.log; }
export PATH=$HOME/cuda-12.6/bin:$PATH
step start
rm -rf $P; mkdir -p $P; tar -C $LL --exclude='./build*' -cf - . | tar -C $P -xf -
cp $L/patch_sum.py $O/; python3 $O/patch_sum.py $P/ggml/src/ggml-cuda/vecdotq.cuh | tee -a $O/chain.log
diff -u $LL/ggml/src/ggml-cuda/vecdotq.cuh $P/ggml/src/ggml-cuda/vecdotq.cuh | sed "s#$HOME#~#g" > $O/vecdotq.patch
grep -q "GGML_CUDA_FA " $P/ggml/CMakeLists.txt && FA=-DGGML_CUDA_FA=OFF || FA=
echo "FA flag: $FA" >> $O/chain.log
for m in 1 2; do
  cmake -S $P -B $P/build-m$m -DGGML_CUDA=ON $FA -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_CUDA_COMPILER=$HOME/cuda-12.6/bin/nvcc -DCUDAToolkit_ROOT=$HOME/cuda-12.6 \
    -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_FLAGS=-DACT_SUM_MODE=$m" "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,$HOME/cuda-12.6/lib64 -Wl,-rpath,$HOME/cuda-12.6/lib64" \
    "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-rpath,$HOME/cuda-12.6/lib64" > $O/cmake_m$m.log 2>&1 || { step "FAILED cmake m$m"; sync_out; exit 1; }
  cmake --build $P/build-m$m -j4 --target llama-perplexity > $O/build_m$m.log 2>&1 || { step "FAILED build m$m"; tail -30 $O/build_m$m.log; sync_out; exit 1; }
  grep -c "ACT_SUM_MODE=$m" $P/build-m$m/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/flags.make >> $O/chain.log
  step "built m$m"
  for t in Q8_0 Q6_K Q5_K_S Q4_K_S; do
    { echo "# kld $t, ACT_SUM_MODE=$m; $(date -u +%FT%TZ); llama-perplexity -m <base-$t.gguf> <test text> -c 512 --chunks 40 -t 4 -ctk f32 -ctv f32 -fa off -ngl 99 --kl-divergence --kl-divergence-base <base_gpu.kld>"
      $P/build-m$m/bin/llama-perplexity -m $W/base-$t.gguf -f ~/dl/wt2_test.txt -c 512 --chunks 40 -t 4 -ctk f32 -ctv f32 -fa off -ngl 99 \
        --kl-divergence --kl-divergence-base $W/base_gpu.kld 2>&1 | sed "s#$W#<work>#g; s#$P#<llama.cpp-sumtest>#g; s#$HOME#~#g"
      echo "exit: ${PIPESTATUS[0]}"; } > $O/logs/kld_${t}_m$m.txt
    step "m$m $t: $(grep -a 'Mean    KLD' $O/logs/kld_${t}_m$m.txt | head -1)"
  done
  sync_out
done
step "SUM TEST DONE"; sync_out
