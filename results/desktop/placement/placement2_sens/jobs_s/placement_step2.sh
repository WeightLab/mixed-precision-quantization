#!/bin/bash
# Placement step 2 runner (PREDICTIONS PS1-PS7): reads jobs.txt (scripts/placement_step2.py) line by line.
#   base <text>                  BF16 logits of <text>.txt on the CPU (CUDA_VISIBLE_DEVICES=), base_<text>.kld
#   quant <tag> <out type> <f>   llama-quantize --pure Q8_0 with --tensor-type-file <f>, embedding q8_0 -> p2_<tag>.gguf
#   kld <tag> <text> [suffix]    llama-perplexity --kl-divergence on the GPU (-ngl 99), log kld_<tag>_<text>[_suffix].log
#   bench <tag> <name> <args..>  llama-bench -p 0 -n 64 -r 9 -t 4 --repack 0 -o jsonl <args>, bench_<name>.jsonl
#   rm <tag>                     delete p2_<tag>.gguf
#   env SRC=<llama.cpp tree with build-cuda> W=<work dir: q3_17-bf16.gguf, C1p.txt, E1.txt> J=<dir: jobs.txt, *.types.txt>
#       O=<output dir> COMMIT=<repo commit> bash placement_step2.sh
set -uo pipefail
set -f  # -ot patterns hold regex characters
pgrep -f "llama-gqz-prof|llama-perplexity|llama-bench|llama-batched-bench|llama-quantize" > /dev/null && { echo "another run is active"; exit 1; }
SRC=${SRC:?}; W=${W:?}; J=${J:?}; O=${O:?}; COMMIT=${COMMIT:?}; LC=$SRC/build-cuda/bin; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
ts() { date -u +%FT%TZ; }
{ echo "$(ts) repo commit $COMMIT, llama.cpp 8f97d82da; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); $(nproc) x $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2); jobs $(wc -l < $J/jobs.txt)"
  while read -r kind a b c; do
    case $kind in
      base) env CUDA_VISIBLE_DEVICES= $LC/llama-perplexity -m q3_17-bf16.gguf -f $a.txt --kl-divergence-base $O/base_$a.kld -t 4 -c 512 -b 512 > $O/base_$a.log 2>&1; rc=$?
            echo "$(ts) base $a: exit $rc, $(grep -o 'Final estimate: PPL = [0-9.]*' $O/base_$a.log)";;
      quant) $LC/llama-quantize --pure --token-embedding-type q8_0 --output-tensor-type $b --tensor-type-file $J/$c q3_17-bf16.gguf p2_$a.gguf Q8_0 4 > $O/quant_$a.log 2>&1; rc=$?
            echo "$(ts) quant $a: exit $rc, size $(stat -c %s p2_$a.gguf 2>/dev/null)";;
      kld) s=${c:+_$c}; $LC/llama-perplexity -m p2_$a.gguf -f $b.txt --kl-divergence-base $O/base_$b.kld --kl-divergence -ngl 99 -t 4 -c 512 -b 512 > $O/kld_${a}_$b$s.log 2>&1; rc=$?
            echo "$(ts) kld $a $b$s: exit $rc, $(grep -E 'Mean +KLD' $O/kld_${a}_$b$s.log)";;
      bench) $LC/llama-bench -m p2_$a.gguf -p 0 -n 64 -r 9 -t 4 --repack 0 -o jsonl $c > $O/bench_$b.jsonl 2> $O/bench_$b.err; rc=$?
            echo "$(ts) bench $b ($c): exit $rc, $(grep -o '"avg_ts": [0-9.]*' $O/bench_$b.jsonl | tail -1)";;
      rm) rm -f p2_$a.gguf; echo "$(ts) rm $a";;
      *) echo "unknown job: $kind $a $b $c";;
    esac
  done < $J/jobs.txt
  echo PS_DONE
} 2>&1 | tee -a $O/run.log
