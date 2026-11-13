#!/bin/bash
# Session QC, desktop part (PREDICTIONS QD): types and -ngl chosen together for Qwen2.5-Coder-14B-Instruct on the GTX
# 1050 Ti (scripts/placement_qc.py). Phase 1: imatrix C3 from the Q8_0 file (the BF16 does not fit in RAM to run), the
# uniform --pure tiers Q4_K, Q5_K, Q6_K with it (Q8_0 as converted), our Q4_K_M-C3 (the reference), the proxies,
# Q8_0's logits on C1p, E1, E3 (the KLD reference: BF16 cannot run here), and the calibration files (all-Q4_K, and
# one group of 12 layers or the output at Q8_0) with their KLD on C1p. Phase 2 (after `placement_qc.py plan`): the
# arms built, KLD on C1p, E1, E3, and timing rounds against the reference, interleaved.
#   env W=<work dir with aq-bf16.gguf, aq_Q8_0.gguf> T=<dir with C3.txt C1p.txt E1.txt E3.txt> SRC=<llama.cpp tree>
#       REPO=<repo copy> PY=<python> O=<out dir> COMMIT=<commit> PHASE=1|2 [PLAN=<plan dir>] bash qc_desktop.sh
set -uo pipefail
W=${W:?}; T=${T:?}; SRC=${SRC:?}; REPO=${REPO:?}; PY=${PY:?}; O=${O:?}; COMMIT=${COMMIT:?}; PHASE=${PHASE:?}
LC=$SRC/build-cuda/bin; mkdir -p $O; cd $W
TK=$HOME/cuda-12.6; export PATH=$TK/bin:$PATH LD_LIBRARY_PATH=$TK/lib64:${LD_LIBRARY_PATH:-}
NGL_Q8=9      # Q8_0 file: layers on the GPU for imatrix, logits and KLD of the large files
NGL_KLD=12    # 8-12 GB files: KLD runs (12 layers of Q6_K fit with the buffers)
ts() { date -u +%FT%TZ; }
step() { local name=$1; shift; local t0=$(date +%s); "$@" > $O/$name.log 2>&1; local rc=$?; echo "$(ts) $name: exit $rc, $(( $(date +%s) - t0 )) s"; return $rc; }
kld() { local f=$1 t=$2 ngl=$3; step kld_${f}_$t $LC/llama-perplexity -m aq_$f.gguf -f $T/$t.txt --kl-divergence-base base_$t.kld --kl-divergence -ngl $ngl -t 4 -c 512 -b 512
  echo "  $(grep -E 'Mean +KLD' $O/kld_${f}_$t.log | tr -s ' ')"; }
groups() { for g in 0 1 2 3; do seq -s' ' $((g * 12)) $((g * 12 + 11)); done; }
{
echo "$(ts) phase $PHASE; repo commit $COMMIT; llama.cpp $(git -C $SRC rev-parse --short HEAD); $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
if [ $PHASE = 1 ]; then
  for t in C3 C1p E1 E3; do echo "$t.txt $(sha256sum $T/$t.txt | cut -c1-16)"; done
  echo "aq-bf16.gguf $(sha256sum aq-bf16.gguf | cut -c1-16); aq_Q8_0.gguf $(sha256sum aq_Q8_0.gguf | cut -c1-16)"
  [ -s imatrix-C3.gguf ] || step imatrix_C3 $LC/llama-imatrix -m aq_Q8_0.gguf -f $T/C3.txt -o imatrix-C3.gguf -ngl $NGL_Q8 -t 4 -c 512 -b 512 || exit 1
  cp imatrix-C3.gguf $O/
  for q in Q4_K Q5_K Q6_K; do [ -s aq_$q.gguf ] || step quant_$q $LC/llama-quantize --imatrix imatrix-C3.gguf --pure aq-bf16.gguf aq_$q.gguf $q 4; done
  [ -s aq_Q4_K_M-C3.gguf ] || step quant_Q4_K_M-C3 $LC/llama-quantize --imatrix imatrix-C3.gguf aq-bf16.gguf aq_Q4_K_M-C3.gguf Q4_K_M 4
  echo "sizes: $(stat -c '%n %s' aq_*.gguf | tr '\n' ' ')"
  step proxy $PY $REPO/scripts/placement_qc.py proxy --bf16 aq-bf16.gguf --imatrix imatrix-C3.gguf \
    --tier Q4_K=aq_Q4_K.gguf Q5_K=aq_Q5_K.gguf Q6_K=aq_Q6_K.gguf Q8_0=aq_Q8_0.gguf --out $O/proxy.json || exit 1
  for t in C1p E1 E3; do [ -s base_$t.kld ] || step base_$t $LC/llama-perplexity -m aq_Q8_0.gguf -f $T/$t.txt --kl-divergence-base base_$t.kld -ngl $NGL_Q8 -t 4 -c 512 -b 512; done
  kld Q4_K C1p $NGL_KLD
  g=0; groups | while read -r layers; do
    : > $W/types_g$g.txt; for i in $layers; do for l in attn_q attn_k attn_v attn_output ffn_gate ffn_up ffn_down; do echo "^blk\\.$i\\.$l\\.weight\$=q8_0" >> $W/types_g$g.txt; done; done
    step quant_g$g $LC/llama-quantize --imatrix imatrix-C3.gguf --pure --tensor-type-file $W/types_g$g.txt aq-bf16.gguf aq_g$g.gguf Q4_K 4
    kld g$g C1p $NGL_KLD; rm -f aq_g$g.gguf; g=$((g + 1)); done
  step quant_gout $LC/llama-quantize --imatrix imatrix-C3.gguf --pure --output-tensor-type q8_0 aq-bf16.gguf aq_gout.gguf Q4_K 4
  kld gout C1p $NGL_KLD; rm -f aq_gout.gguf
  for f in Q4_K_M-C3 Q5_K Q6_K; do kld $f C1p $NGL_KLD; done
  echo QD1_DONE
else
  PLAN=${PLAN:?}
  for k in eqtime eqkld; do [ -s $PLAN/types_$k.txt ] || continue
    ot=$($PY -c "import json; print(json.load(open('$PLAN/plan.json'))['arms']['$k']['output_type'].lower())")
    step quant_$k $LC/llama-quantize --imatrix imatrix-C3.gguf --pure --output-tensor-type $ot --tensor-type-file $PLAN/types_$k.txt aq-bf16.gguf aq_$k.gguf Q4_K 4
    echo "  aq_$k.gguf $(stat -c %s aq_$k.gguf) bytes"; done
  for f in Q4_K_M-C3 eqtime eqkld; do [ -s aq_$f.gguf ] || continue; for t in C1p E1 E3; do kld $f $t $NGL_KLD; done; done
  echo QD2_DONE
fi
} 2>&1 | tee -a $O/run_qd$PHASE.log
