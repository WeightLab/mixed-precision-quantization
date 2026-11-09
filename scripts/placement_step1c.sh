#!/bin/bash
# PREDICTIONS PL1-PL6 judged on this run (placement run 1c): medians of 9 repetitions, every repetition kept (jsonl).
#   env SRC=<llama.cpp tree with build-cuda> W=<dir with pl_q3_17-*.gguf> COMMIT=<repo commit> bash placement_step1c.sh
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench|llama-quantize" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/placement1c; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
TYPES="Q8_0 Q6_K Q5_K Q4_K Q4_0 IQ4_XS Q3_K Q2_K"
bench() { local tag=$1; shift; "$@" -p 0 -n 64 -r 9 -t 4 -o jsonl > $O/bench_$tag.jsonl 2> $O/bench_$tag.err; local rc=$?
  echo "bench $tag: exit $rc, $(grep -o '"avg_ts": [0-9.]*' $O/bench_$tag.jsonl | tail -1)"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); $(nproc) x $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
  for t in $TYPES; do
    for rp in 0 1; do bench cpu_rp${rp}_$t env CUDA_VISIBLE_DEVICES= $LC/llama-bench -m pl_q3_17-$t.gguf --repack $rp; done
    bench gpu_$t $LC/llama-bench -m pl_q3_17-$t.gguf -ngl 99
  done
  for t in Q8_0 Q4_K Q4_0; do for n in 0 7 14 21 28 99; do bench ngl${n}_$t $LC/llama-bench -m pl_q3_17-$t.gguf -ngl $n; done; done
  echo PL1C_DONE
} 2>&1 | tee -a $O/run.log
