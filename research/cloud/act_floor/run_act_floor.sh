#!/bin/bash
# How much of llama.cpp's KLD comes from its CPU kernels quantizing the activations?
# (2026-10-25, PREDICTIONS.md, ACT_FLOOR.md.) Steps, chosen with STEPS (default all, in order):
#   gguf   convert Qwen3-0.6B-Base to BF16; its F32 twin; llama-quantize --pure Q8_0 Q6_K Q5_K_S
#          Q4_K_S from the BF16 file (no imatrix)
#   base   base logits from the F32 twin
#   kld    KLD of the BF16 file, each quantized file and each dequantized twin (each twin is
#          written, run and deleted; its sha256 is kept in gguf_sha256.txt)
#   imatrix  imatrix from 128 x 512 tokens of TRAIN (wikitext-2-raw-v1 train rows joined with "")
#          on the BF16 file; llama-quantize --pure --imatrix Q8_0 and Q4_K_S
#   kld_imatrix  KLD of those two files and of their dequantized twins
#   kld_norepack  (not in the brief) KLD of each quantized file with -nr: weights stay in the
#          CPU_Mapped buffer, so the generic vec_dot kernels run instead of the AMX ones
# All llama-perplexity runs: -c 512 --chunks $CHUNKS -t 4 -ctk f32 -ctv f32 -fa off.
# MODEL_DIR: Qwen/Qwen3-0.6B-Base da87bfb608c14b7cf20ba1ce41287e8de496c0cd. LLAMA_DIR: llama.cpp
# b11727 (8f97d82) built for CPU (llama-perplexity, llama-quantize). TEXT: wikitext-2-raw-v1 test
# rows joined with "" (sha256 bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a).
# WORK: scratch directory for the GGUFs and the base logits (not committed). PYTHON: with numpy
# and the convert script's requirements. TYPES: quantized types (default Q8_0 Q6_K Q5_K_S Q4_K_S).
set -u
cd "$(dirname "$0")" || exit 1
: "${MODEL_DIR:?}" "${LLAMA_DIR:?}" "${TEXT:?}" "${WORK:?}"
TRAIN=${TRAIN:-}
PYTHON=${PYTHON:-python}
CHUNKS=${CHUNKS:-40}
TYPES=${TYPES:-Q8_0 Q6_K Q5_K_S Q4_K_S}
B="$LLAMA_DIR/build/bin"
export PYTHONPATH="$LLAMA_DIR/gguf-py"
mkdir -p logs "$WORK"
san() { sed "s#$WORK#<work>#g; s#$LLAMA_DIR#<llama.cpp>#g; s#$MODEL_DIR#<model>#g; s#$TEXT#<test text>#g; s#${TRAIN:-/nonexistent}#<train text>#g; s#$(dirname "$WORK")#<scratch>#g; s#$HOME#<home>#g"; }
sha() { echo "$(sha256sum "$WORK/$1" | cut -c1-64)  $1  $(stat -c %s "$WORK/$1") bytes  $(date -u +%FT%TZ)" >> gguf_sha256.txt; }
hdr() { echo "# $1; date: $(date -u +%FT%TZ); commit: $(git rev-parse --short HEAD); llama.cpp $(git -C "$LLAMA_DIR" describe --tags) $(git -C "$LLAMA_DIR" rev-parse HEAD); machine: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(nproc) cores"; }
PPL=(-f "$TEXT" -c 512 --chunks "$CHUNKS" -t 4 -ctk f32 -ctv f32 -fa off)
kld() { # name gguf [extra llama-perplexity arguments]
  local name=$1 g=$2; shift 2
  { hdr "kld $name"; echo "# command: llama-perplexity -m <$g> -f <wikitext-2 test joined> -c 512 --chunks $CHUNKS -t 4 -ctk f32 -ctv f32 -fa off --kl-divergence --kl-divergence-base <base> $*"
    "$B/llama-perplexity" -m "$WORK/$g" "${PPL[@]}" "$@" --kl-divergence --kl-divergence-base "$WORK/base_f32.kld" 2>&1 | grep -v "dev = CPU" | san
    echo "exit: ${PIPESTATUS[0]}"; } > "logs/kld_$name.txt"
}
for step in ${STEPS:-gguf base kld}; do case $step in
gguf)
  { hdr "convert"; echo "# command: convert_hf_to_gguf.py <Qwen3-0.6B-Base da87bfb> --outtype bf16"
    "$PYTHON" "$LLAMA_DIR/convert_hf_to_gguf.py" "$MODEL_DIR" --outtype bf16 --outfile "$WORK/base-bf16.gguf" 2>&1 | grep -v "Writing:" | san
    echo "exit: ${PIPESTATUS[0]}"; } > logs/convert_bf16.txt; sha base-bf16.gguf
  { hdr "f32 twin of bf16"; "$PYTHON" -B act_floor_twin.py "$WORK/base-bf16.gguf" "$WORK/base-f32.gguf" 2>&1 | san; echo "exit: ${PIPESTATUS[0]}"; } > logs/twin_f32.txt; sha base-f32.gguf
  for t in $TYPES; do
    { hdr "quantize $t"; echo "# command: llama-quantize --pure <base-bf16.gguf> <base-$t.gguf> $t"
      "$B/llama-quantize" --pure "$WORK/base-bf16.gguf" "$WORK/base-$t.gguf" "$t" 4 2>&1 | san
      echo "exit: ${PIPESTATUS[0]}"; } > "logs/quantize_$t.txt"; sha "base-$t.gguf"
  done ;;
base)
  { hdr "base logits"; echo "# command: llama-perplexity -m <base-f32.gguf> -f <wikitext-2 test joined> -c 512 --chunks $CHUNKS -t 4 -ctk f32 -ctv f32 -fa off --kl-divergence-base <base>"
    "$B/llama-perplexity" -m "$WORK/base-f32.gguf" "${PPL[@]}" --kl-divergence-base "$WORK/base_f32.kld" 2>&1 | grep -v "dev = CPU" | san
    echo "exit: ${PIPESTATUS[0]}"; echo "# base logits sha256: $(sha256sum "$WORK/base_f32.kld" | cut -c1-64), $(stat -c %s "$WORK/base_f32.kld") bytes"; } > logs/base_f32.txt ;;
kld)
  kld BF16 base-bf16.gguf
  for t in $TYPES; do
    kld "$t" "base-$t.gguf"
    { hdr "dequantized twin of $t"; "$PYTHON" -B act_floor_twin.py "$WORK/base-$t.gguf" "$WORK/base-$t-twin.gguf" 2>&1 | san; echo "exit: ${PIPESTATUS[0]}"; } > "logs/twin_$t.txt"; sha "base-$t-twin.gguf"
    kld "${t}_twin" "base-$t-twin.gguf"
    rm -f "$WORK/base-$t-twin.gguf"
  done ;;
imatrix)
  : "${TRAIN:?set TRAIN for the imatrix step}"
  { hdr "imatrix"; echo "# command: llama-imatrix -m <base-bf16.gguf> -f <wikitext-2 train joined> -c 512 --chunks 128 -t 4 -o <imatrix.gguf>"
    echo "# train text sha256: $(sha256sum "$TRAIN" | cut -c1-64)"
    "$B/llama-imatrix" -m "$WORK/base-bf16.gguf" -f "$TRAIN" -c 512 --chunks 128 -t 4 -o "$WORK/imatrix.gguf" 2>&1 | grep -v "dev = CPU" | san
    echo "exit: ${PIPESTATUS[0]}"; } > logs/imatrix.txt; sha imatrix.gguf
  for t in Q8_0 Q4_K_S; do
    { hdr "quantize $t with imatrix"; echo "# command: llama-quantize --pure --imatrix <imatrix.gguf> <base-bf16.gguf> <base-${t}_imatrix.gguf> $t"
      "$B/llama-quantize" --pure --imatrix "$WORK/imatrix.gguf" "$WORK/base-bf16.gguf" "$WORK/base-${t}_imatrix.gguf" "$t" 4 2>&1 | san
      echo "exit: ${PIPESTATUS[0]}"; } > "logs/quantize_${t}_imatrix.txt"; sha "base-${t}_imatrix.gguf"
    cmp -s "$WORK/base-$t.gguf" "$WORK/base-${t}_imatrix.gguf" && echo "base-${t}_imatrix.gguf is byte-identical to base-$t.gguf" >> logs/imatrix.txt \
      || echo "base-${t}_imatrix.gguf differs from base-$t.gguf" >> logs/imatrix.txt
  done ;;
kld_imatrix)
  for t in Q8_0_imatrix Q4_K_S_imatrix; do
    kld "$t" "base-$t.gguf"
    { hdr "dequantized twin of $t"; "$PYTHON" -B act_floor_twin.py "$WORK/base-$t.gguf" "$WORK/base-$t-twin.gguf" 2>&1 | san; echo "exit: ${PIPESTATUS[0]}"; } > "logs/twin_$t.txt"; sha "base-$t-twin.gguf"
    kld "${t}_twin" "base-$t-twin.gguf"
    rm -f "$WORK/base-$t-twin.gguf"
  done ;;
kld_norepack)
  for t in $TYPES; do kld "${t}_norepack" "base-$t.gguf" -nr; done ;;
esac; done
echo ALL DONE
