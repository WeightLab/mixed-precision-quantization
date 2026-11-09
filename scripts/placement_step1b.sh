#!/bin/bash
# PREDICTIONS PL5-PL6 (placement run 1b): the CPU repacked formats. Same files and build as placement_step1.sh.
#   env SRC=<llama.cpp tree with build-cuda> W=<dir with pl_q3_17-*.gguf> COMMIT=<repo commit> bash placement_step1b.sh
set -uo pipefail
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench|llama-quantize" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; O=$W/placement1b; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
TYPES="Q8_0 Q6_K Q5_K Q4_K Q4_0 IQ4_XS Q3_K Q2_K"
bench() { local tag=$1; shift; "$@" -p 0 -n 64 -r 6 -t 4 -o csv > $O/bench_$tag.csv 2> $O/bench_$tag.err; local rc=$?
  echo "bench $tag: exit $rc, $(tail -1 $O/bench_$tag.csv | awk -F, '{print $(NF-1), $NF}')"; }
{ echo "$(date -u +%FT%TZ) repo commit $COMMIT, llama.cpp 8f97d82da; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); $(nproc) x $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
  for t in $TYPES; do
    for rp in 0 1; do bench cpu_rp${rp}_$t env CUDA_VISIBLE_DEVICES= $LC/llama-bench -m pl_q3_17-$t.gguf --repack $rp; done
    for nh in 0 1; do bench ngl0_nh${nh}_$t $LC/llama-bench -m pl_q3_17-$t.gguf -ngl 0 --no-host $nh; done
  done
  for t in Q8_0 Q4_K Q4_0; do for n in 0 7 14 21 28 99; do bench ngl${n}_nh1_$t $LC/llama-bench -m pl_q3_17-$t.gguf -ngl $n --no-host 1; done; done
  echo PL1B_DONE
} 2>&1 | tee -a $O/run.log
