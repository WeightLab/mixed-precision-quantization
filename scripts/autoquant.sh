#!/bin/bash
# Session AQ runner (research/AUTOQUANT_PLAN.md, PREDICTIONS AQ1-AQ9): part A (jobs_a.txt from scripts/autoquant.py jobs),
# then part B (jobs_b.txt, written here from part A's ngl.json). One job per line:
#   fetch                      the pinned Hugging Face snapshot of the model (AQ_KEY of scripts/autoquant.py, default
#                              qwen3-1.7b); its path in $O/snapshot.txt. AQ_MODEL, AQ_DATA and AQ_BLOCKS below must name the
#                              same model as AQ_KEY: the queue scripts set all four (scripts/queue_*.sh)
#   convert                    convert_hf_to_gguf.py --outtype bf16 -> aq-bf16.gguf
#   texts | tokcheck           scripts/autoquant.py texts / tokcheck
#   base <text>                BF16 logits on the CPU (CUDA_VISIBLE_DEVICES=), base_<text>.kld
#   imatrix <calib>            llama-imatrix on <calib>.txt on the CPU -> imatrix-<calib>.gguf
#   quant <name> <type> <calib|none>   llama-quantize [--imatrix imatrix-<calib>.gguf] -> aq_<name>.gguf
#   p2quant <name> <out type> <types file>   placement step 2's command (--pure Q8_0, embedding q8_0) -> aq_<name>.gguf
#   pquant <name> <out type> <embd type> <types file> <calib>   the same with an imatrix and the embedding type
#                                     (session PT; types files in $TYPES_DIR)
#   splice <name> <unit|all>          scripts/placement_tiers.py splice: tuned uniform blocks into aq_<name>.gguf
#   rm <name>                         delete aq_<name>.gguf
#   qat <name> <source> <calib>       scripts/qat_blockwise.py on aq_<source>.gguf (session M's settings), every linear
#   qatgguf <name> <source>           scripts/qat_gguf.py: the tuned blocks in a copy of aq_<source>.gguf -> aq_<name>.gguf
#   rmqat <name>                      delete the tuning's tensor directory
#   kld <name> <text> [suffix]        llama-perplexity --kl-divergence, every layer on the GPU
#   ngl                               scripts/autoquant.py ngl (unit bytes, -ngl per budget)
#   bench <name> <tag> <args..>       llama-bench -p 0 -n 64 -t 4 --repack 0 -o jsonl <args>
#   benchcpu <name> <tag> <args..>    the same with the GPU hidden (CUDA_VISIBLE_DEVICES=)
#   env REPO=<repo checkout> PY=<python with torch> SRC=<llama.cpp tree with build-cuda> W=<work dir>
#       P2=<step 2 plan dir> O=<output dir> COMMIT=<repo commit> [JOBS_A=<part A job list, to resume>]
#       [PARTB=0: part A only] [TYPES_DIR=<pquant types files>] [AQ_MODEL=<HF id>] [AQ_DATA=<data tag>]
#       [AQ_BLOCKS=<qat blocks, 0-27>] [AQ_KLD_NGL=<-ngl of the KLD runs, 99>] bash autoquant.sh
set -uo pipefail
pgrep -f "llama-perplexity|llama-bench|llama-quantize|llama-imatrix|qat_blockwise" > /dev/null && { echo "another run is active"; exit 1; }
REPO=${REPO:?}; PY=${PY:?}; SRC=${SRC:?}; W=${W:?}; P2=${P2:?}; O=${O:?}; COMMIT=${COMMIT:?}
TYPES_DIR=${TYPES_DIR:-$P2}; AQ_MODEL=${AQ_MODEL:-Qwen/Qwen3-1.7B}; AQ_DATA=${AQ_DATA:-qwen3-0.6b-base}; AQ_BLOCKS=${AQ_BLOCKS:-0-27}
LC=$SRC/build-cuda/bin; mkdir -p $W $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
ts() { date -u +%FT%TZ; }
free=$(df -B1 --output=avail $W | tail -1)
[ "$free" -ge 60000000000 ] || { echo "$(ts) only $free bytes free in the work dir, need 6e10"; exit 1; }
fatal() { echo "$(ts) FATAL: $*"; echo AQ_FAILED; exit 1; }

run_jobs() {
  while read -r kind a b c; do
    case $kind in
      fetch) (cd $REPO && $PY scripts/autoquant.py fetch) > $W/snapshot.txt 2> $O/fetch.err; rc=$?
             echo "$(ts) fetch: exit $rc"; [ $rc = 0 ] || fatal fetch;;
      convert) [ -f aq-bf16.gguf ] || { $PY $SRC/convert_hf_to_gguf.py "$(cat $W/snapshot.txt)" --outtype bf16 --outfile aq-bf16.gguf > $O/convert.log 2>&1; rc=$?
               echo "$(ts) convert: exit $rc"; [ $rc = 0 ] || fatal convert; }
               echo "$(ts) aq-bf16.gguf $(stat -c %s aq-bf16.gguf) bytes, sha256 $(sha256sum aq-bf16.gguf | cut -d' ' -f1)";;
      texts) (cd $REPO && $PY scripts/autoquant.py texts $W) > $O/texts.json 2> $O/texts.err; rc=$?
             echo "$(ts) texts: exit $rc"; [ $rc = 0 ] || fatal texts; sha256sum *.txt > $O/texts.sha256;;
      tokcheck) (cd $REPO && $PY scripts/autoquant.py tokcheck $O/tokenizer_check.json) > /dev/null 2> $O/tokcheck.err; rc=$?
                echo "$(ts) tokcheck: exit $rc"; [ $rc = 0 ] || fatal tokcheck;;
      base) env CUDA_VISIBLE_DEVICES= $LC/llama-perplexity -m aq-bf16.gguf -f $a.txt --kl-divergence-base base_$a.kld -t 4 -c 512 -b 512 > $O/base_$a.log 2>&1; rc=$?
            echo "$(ts) base $a: exit $rc, $(grep -o 'Final estimate: PPL = [0-9.]*' $O/base_$a.log)"; [ $rc = 0 ] || fatal base $a;;
      imatrix) env CUDA_VISIBLE_DEVICES= $LC/llama-imatrix -m aq-bf16.gguf -f $a.txt -o imatrix-$a.gguf -t 4 -c 512 -b 512 > $O/imatrix_$a.log 2>&1; rc=$?
               echo "$(ts) imatrix $a: exit $rc";;
      quant) im=(); [ "$c" = none ] || im=(--imatrix imatrix-$c.gguf)
             $LC/llama-quantize "${im[@]}" aq-bf16.gguf aq_$a.gguf $b 4 > $O/quant_$a.log 2>&1; rc=$?
             echo "$(ts) quant $a: exit $rc, size $(stat -c %s aq_$a.gguf 2>/dev/null)";;
      p2quant) $LC/llama-quantize --pure --token-embedding-type q8_0 --output-tensor-type $b --tensor-type-file $P2/$c aq-bf16.gguf aq_$a.gguf Q8_0 4 > $O/quant_$a.log 2>&1; rc=$?
               echo "$(ts) p2quant $a: exit $rc, size $(stat -c %s aq_$a.gguf 2>/dev/null)";;
      pquant) read -r e tf cal <<< "$c"
              $LC/llama-quantize --imatrix imatrix-$cal.gguf --pure --token-embedding-type $e --output-tensor-type $b --tensor-type-file $TYPES_DIR/$tf aq-bf16.gguf aq_$a.gguf Q8_0 4 > $O/quant_$a.log 2>&1; rc=$?
              echo "$(ts) pquant $a: exit $rc, size $(stat -c %s aq_$a.gguf 2>/dev/null)";;
      splice) (cd $REPO && $PY scripts/placement_tiers.py splice $W $a $b) >> $O/splice.jsonl 2> $O/splice_$a.err; rc=$?
              echo "$(ts) splice $a $b: exit $rc, $(tail -1 $O/splice.jsonl | cut -c1-120)";;
      rm) rm -f aq_$a.gguf; echo "$(ts) rm $a";;
      qat) (cd $REPO && $PY scripts/qat_blockwise.py --gguf $W/aq_$b.gguf --save-dir $W/qat_$a --out $O/qat_$a --blocks $AQ_BLOCKS \
              --epochs 2 --lr-s 0 --lr-d-rel 0 --keep-best --device cuda --calib $c --model $AQ_MODEL --data-tag $AQ_DATA \
              --tune-types Q4_K Q5_K Q6_K Q8_0) > $O/qat_$a.log 2>&1; rc=$?
           echo "$(ts) qat $a: exit $rc, $(grep -c '"block"' $O/qat_$a/blocks.jsonl 2>/dev/null) blocks";;
      qatgguf) (cd $REPO && $PY scripts/qat_gguf.py --gguf $W/aq_$b.gguf --qat-dir $W/qat_$a --file $W/aq_$a.gguf --out $O/qat_$a \
                  --model $AQ_MODEL) > $O/qatgguf_$a.log 2>&1; rc=$?
               echo "$(ts) qatgguf $a: exit $rc, size $(stat -c %s aq_$a.gguf 2>/dev/null)";;
      rmqat) rm -rf $W/qat_$a; echo "$(ts) rmqat $a";;
      kld) s=${c:+_$c}; $LC/llama-perplexity -m aq_$a.gguf -f $b.txt --kl-divergence-base base_$b.kld --kl-divergence -ngl ${AQ_KLD_NGL:-99} -t 4 -c 512 -b 512 > $O/kld_${a}_$b$s.log 2>&1; rc=$?
           echo "$(ts) kld $a $b$s: exit $rc, $(grep -E 'Mean +KLD' $O/kld_${a}_$b$s.log)";;
      ngl) (cd $REPO && $PY scripts/autoquant.py ngl $W $O) > $O/ngl.log 2>&1; rc=$?; echo "$(ts) ngl: exit $rc";;
      bench) $LC/llama-bench -m aq_$a.gguf -p 0 -n 64 -t 4 --repack 0 -o jsonl $c > $O/bench_$b.jsonl 2> $O/bench_$b.err; rc=$?
             echo "$(ts) bench $b ($c): exit $rc, $(grep -o '"avg_ts": [0-9.]*' $O/bench_$b.jsonl | tail -1)";;
      benchcpu) env CUDA_VISIBLE_DEVICES= $LC/llama-bench -m aq_$a.gguf -p 0 -n 64 -t 4 --repack 0 -o jsonl $c > $O/bench_$b.jsonl 2> $O/bench_$b.err; rc=$?
             echo "$(ts) benchcpu $b ($c): exit $rc, $(grep -o '"avg_ts": [0-9.]*' $O/bench_$b.jsonl | tail -1)";;
      *) echo "unknown job: $kind $a $b $c";;
    esac
  done < $1
}

{ echo "$(ts) repo commit $COMMIT, llama.cpp $(git -C $SRC rev-parse --short HEAD 2>/dev/null); $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); $(nproc) x $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2); $($PY -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)'); free $free bytes"
  JA=${JOBS_A:-$REPO/results/desktop/autoquant/plan/jobs_a.txt}
  echo "$(ts) part A: $(wc -l < $JA) jobs from $(basename $JA)"
  run_jobs $JA
  if [ "${PARTB:-1}" != 0 ]; then
    (cd $REPO && $PY scripts/autoquant.py bench-jobs $O/ngl.json $O); rc=$?
    echo "$(ts) bench-jobs: exit $rc"
    [ $rc = 0 ] && { echo "$(ts) part B: $(wc -l < $O/jobs_b.txt) jobs"; run_jobs $O/jobs_b.txt; }
  fi
  echo AQ_DONE
} 2>&1 | tee -a $O/run.log
