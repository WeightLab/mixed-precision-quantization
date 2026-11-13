#!/bin/bash
# Session QD timing: generation of the reference and the two arms, each at its own -ngl, interleaved over ROUNDS
# processes per file (llama-bench -p 0 -n 64 -r 3, 4 threads, stock build).
set -uo pipefail
LC=~/compression/mixed-precision-quantization/work/llama.cpp/build-cuda/bin; W=~/compression/qc14/w; O=~/compression/qc14/out/timing; mkdir -p $O
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
ROUNDS=${ROUNDS:-3}
echo "$(date -u +%FT%TZ) llama.cpp $(git -C ~/compression/mixed-precision-quantization/work/llama.cpp rev-parse --short HEAD); $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)" | tee $O/run.log
for r in $(seq 1 $ROUNDS); do for a in Q4_K_M-C3:19 eqtime:17 eqkld:19; do f=${a%:*}; n=${a#*:}
  $LC/llama-bench -m $W/aq_$f.gguf -ngl $n -t 4 -p 0 -n 64 -r 3 -o json > $O/${f}_r$r.json 2> $O/${f}_r$r.err; rc=$?
  echo "$(date -u +%FT%TZ) round $r $f ngl $n exit $rc $(nvidia-smi --query-gpu=clocks.sm,temperature.gpu --format=csv,noheader) $(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[0]['samples_ts'])" $O/${f}_r$r.json 2>&1)" | tee -a $O/run.log
done; done
echo TIME_DONE | tee -a $O/run.log
