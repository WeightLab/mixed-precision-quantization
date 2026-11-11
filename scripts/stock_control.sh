#!/bin/bash
# Stock-build control (PREDICTIONS.md § Stock-build control): the same files scored and timed with the patched desktop
# build (gguf-compression's tree, used since placement step 1) and a stock build of the same llama.cpp commit, in turn.
# Needs session TA's work directory (BF16 GGUF, base logits, imatrix C3, the pa_* arms and their tuned files).
#   env PATCHED=<tree with build-cuda> STOCK=<tree with build-cuda> W=<TA work dir> O=<out dir> COMMIT=<repo commit>
#       TYPES_DIR=<session PT plan2 dir> bash stock_control.sh
set -uo pipefail
PATCHED=${PATCHED:?}; STOCK=${STOCK:?}; W=${W:?}; O=${O:?}; COMMIT=${COMMIT:?}; TYPES_DIR=${TYPES_DIR:?}
pgrep -f "llama-perplexity|llama-bench|llama-quantize|llama-imatrix|qat_blockwise" > /dev/null && { echo "another run is active"; exit 1; }
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
mkdir -p $O; cd $W
ts() { date -u +%FT%TZ; }
lc() { [ $1 = patched ] && echo $PATCHED/build-cuda/bin || echo $STOCK/build-cuda/bin; }
{
echo "$(ts) repo commit $COMMIT; patched $(git -C $PATCHED rev-parse --short HEAD) ($(git -C $PATCHED status --short | wc -l) changed files), stock $(git -C $STOCK rev-parse --short HEAD) ($(git -C $STOCK status --short -uno | wc -l) changed files); $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
for b in patched stock; do echo "$b: $(sha256sum $(lc $b)/libggml-cuda.so.0.27.0 | cut -d' ' -f1) libggml-cuda; $(strings $(lc $b)/libggml-cuda.so.0.27.0 | grep -c LLAMA_MMVQ) LLAMA_MMVQ strings"; done

# files: llama.cpp's mixes (imatrix C3) and uniform --pure types, quantized by each build (the quantizer is not patched: same bytes)
for b in patched stock; do
  for m in Q4_K_M Q5_K_M Q6_K; do
    $(lc $b)/llama-quantize --imatrix imatrix-C3.gguf aq-bf16.gguf sc_${b}_$m-C3.gguf $m 4 > $O/quant_${b}_$m.log 2>&1; rc=$?
    echo "$(ts) quant $b $m-C3: exit $rc, sha256 $(sha256sum sc_${b}_$m-C3.gguf | cut -d' ' -f1)"
  done
done
for m in Q4_K_M Q5_K_M Q6_K; do cmp -s sc_patched_$m-C3.gguf sc_stock_$m-C3.gguf && echo "same bytes $m-C3" || echo "DIFFERENT bytes $m-C3"; mv sc_stock_$m-C3.gguf aq_$m-C3.gguf; rm -f sc_patched_$m-C3.gguf; done
for t in Q8_0 Q6_K Q5_K Q4_K; do
  $(lc stock)/llama-quantize --pure aq-bf16.gguf aq_pure_$t.gguf $t 4 > $O/quant_pure_$t.log 2>&1; echo "$(ts) quant pure $t: exit $?"
done

# KLD on C1p and E1, every layer on the GPU, both builds
for f in Q4_K_M-C3 Q5_K_M-C3 Q6_K-C3 pa_00 pa_04 pa_08 pa_00-tuned pa_08-tuned; do
  for t in C1p E1; do
    for b in patched stock; do
      $(lc $b)/llama-perplexity -m aq_$f.gguf -f $t.txt --kl-divergence-base base_$t.kld --kl-divergence -ngl 99 -t 4 -c 512 -b 512 > $O/kld_${b}_${f}_$t.log 2>&1; rc=$?
      echo "$(ts) kld $b $f $t: exit $rc, $(grep -E 'Mean +KLD' $O/kld_${b}_${f}_$t.log)"
    done
  done
done

# time: session PT's eqtime arms and their refs at their -ngl, and the pure types on the GPU; 5 rounds, builds in turn
PAIRS="pa_00:10 Q4_K_M-C3:8 pa_02:26 Q4_K_M-C3:25 pa_04:9 Q5_K_M-C3:7 pa_06:22 Q5_K_M-C3:21 pa_08:7 Q6_K-C3:6 pa_10:20 Q6_K-C3:19 pure_Q8_0:99 pure_Q6_K:99 pure_Q5_K:99 pure_Q4_K:99"
for r in 0 1 2 3 4; do
  for p in $PAIRS; do
    f=${p%:*}; n=${p#*:}
    for b in patched stock; do
      $(lc $b)/llama-bench -m aq_$f.gguf -p 0 -n 64 -t 4 --repack 0 -o jsonl -ngl $n -r 3 > $O/bench_${b}_${f}_n${n}_r$r.jsonl 2> $O/bench_${b}_${f}_n${n}_r$r.err; rc=$?
      echo "$(ts) bench $b $f -ngl $n r$r: exit $rc, $(grep -o '"avg_ts": [0-9.]*' $O/bench_${b}_${f}_n${n}_r$r.jsonl)"
    done
  done
done
echo SC_DONE
} 2>&1 | tee -a $O/run.log
