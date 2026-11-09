#!/bin/bash
# PREDICTIONS PL1-PL4 (placement step 1): tokens/s by type on CPU and GPU, and a -ngl sweep. Desktop, llama.cpp 8f97d82da build.
#   env SRC=<llama.cpp tree with build-cuda> W=<dir with q3_17-bf16.gguf> COMMIT=<repo commit> [REPS=3] [RUN=1] bash placement_step1.sh
# RUN 2 (2026-11-09, after run 1's spreads of up to 13 tokens/s): REPS=6, results in placement1_r2
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench|llama-quantize" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; REPS=${REPS:-3}; RUN=${RUN:-1}; O=$W/placement1$([ $RUN = 1 ] || echo _r$RUN); mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
TYPES="Q8_0 Q6_K Q5_K Q4_K Q4_0 IQ4_XS Q3_K Q2_K"
bench() { local tag=$1; shift; "$@" -p 0 -n 64 -r $REPS -t 4 -o csv > $O/bench_$tag.csv 2> $O/bench_$tag.err; local rc=$?
  echo "bench $tag: exit $rc, $(tail -1 $O/bench_$tag.csv | awk -F, '{print $(NF-1), $NF}')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da (+ gqz_stream.patch, unused here); $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); $(nproc) x $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
  cmake --build $SRC/build-cuda --target llama-quantize llama-bench -j4 > $O/build.log 2>&1; rc=$?; echo "build exit $rc"; [ $rc = 0 ] || exit 1
  sha256sum q3_17-bf16.gguf > $O/sha256_src.txt
  for t in $TYPES; do
    f=pl_q3_17-$t.gguf
    [ -f $f ] || { $LC/llama-quantize --pure q3_17-bf16.gguf $f $t 4 > $O/quant_$t.log 2>&1; echo "quantize $t: exit $?"; }
    echo "size $t $(stat -c %s $f)"
  done
  for t in $TYPES; do bench cpu_$t env CUDA_VISIBLE_DEVICES= $LC/llama-bench -m pl_q3_17-$t.gguf; done
  for t in $TYPES; do bench gpu_$t $LC/llama-bench -m pl_q3_17-$t.gguf -ngl 99; done
  for t in Q8_0 Q4_K; do for n in 0 7 14 21 28 99; do bench ngl${n}_$t $LC/llama-bench -m pl_q3_17-$t.gguf -ngl $n; done; done
  echo PL_DONE
} 2>&1 | tee -a $O/run.log
