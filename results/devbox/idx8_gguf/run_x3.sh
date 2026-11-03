#!/bin/bash
# X3-X5 (PREDICTIONS.md § idx8 in a GGUF): logits of the BF16 and the idx8 file through the patched llama-perplexity
# without mmap, same binary and thread count; one control with the unpatched build. Run from the repo root.
set -u
W=work/idx8_gguf; O=results/devbox/idx8_gguf
P=work/llama.cpp-idx8/build/bin/llama-perplexity; P0=work/llama.cpp/build/bin/llama-perplexity
C=(-f $W/C1p.txt -c 512 -b 512 -t 4 --load-mode none)  # b11727 has no --no-mmap (first run failed on it: failed_no_mmap_flag/)
date -u +%FT%TZ > $O/x3_conditions.txt
git -C work/llama.cpp-idx8 rev-parse HEAD >> $O/x3_conditions.txt
grep -m1 "model name" /proc/cpuinfo >> $O/x3_conditions.txt
sha256sum $W/model-bf16.gguf $W/model-idx8.gguf $W/C1p.txt | sed 's|work/idx8_gguf/||' >> $O/x3_conditions.txt
t() { /usr/bin/time -v "$@"; }
t $P0 -m $W/model-bf16.gguf "${C[@]}" --kl-divergence-base $W/base_bf16_unpatched.kld > $O/bf16_unpatched.log 2>&1; echo "bf16 unpatched exit $?"
t $P  -m $W/model-bf16.gguf "${C[@]}" --kl-divergence-base $W/base_bf16.kld > $O/bf16.log 2>&1; echo "bf16 exit $?"
t $P  -m $W/model-idx8.gguf "${C[@]}" --kl-divergence-base $W/base_idx8.kld > $O/idx8.log 2>&1; echo "idx8 exit $?"
t $P  -m $W/model-idx8.gguf "${C[@]}" --kl-divergence-base $W/base_bf16.kld --kl-divergence > $O/idx8_kld.log 2>&1; echo "idx8 kld exit $?"
for f in base_bf16_unpatched base_idx8; do
  if cmp -s $W/base_bf16.kld $W/$f.kld; then echo "cmp base_bf16 $f: identical"; else echo "cmp base_bf16 $f: DIFFERENT"; fi
done
sha256sum $W/base_bf16.kld $W/base_idx8.kld $W/base_bf16_unpatched.kld | sed 's|work/idx8_gguf/||'
