#!/bin/bash
# Review 2026-10-28 cheap checks 1, 2, 4 (PREDICTIONS.md § Review 2026-10-28 cheap checks, 2026-11-03).
# GPU branch: check 1 (GPU re-score), check 2 tuning + harness eval + GGUF. CPU branch: suite, check 4, then check 2's
# llama.cpp scoring once its GGUFs exist.
set -uo pipefail
C=~/compression/runs/rc_code; O=~/compression/runs/rc; PY=~/venv/bin/python
cd $C; mkdir -p $O/a1/r4 $O/a1/m $O/a2/s0 $O/a2/s1 $O/a4
IDX=results/devbox/idx8_sizes/qwen3-0.6b-base.json
step() { echo "$1 $(date -u +%FT%TZ)" | tee -a $O/chain.log; }
H() { $PY -B scripts/session_h.py --idx8-sizes $IDX --threads 4 --machine desktop --stages h2 "$@"; }
{ date -u; echo "code commit $(cat COMMIT)"; echo "llama.cpp $(git -C work/llama.cpp rev-parse HEAD)"; cat work/llama.cpp/build-cuda/CMakeCache.txt 2>/dev/null | grep -E '^GGML_CUDA:|CMAKE_CUDA_ARCHITECTURES' 
  nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader; grep -m1 'model name' /proc/cpuinfo; nproc; free -g | sed -n 2p
  echo "model-bf16 llamacpp_f $(sha256sum work/llamacpp_f/model-bf16.gguf | cut -c1-64)"; echo "model-bf16 llamacpp_m3 $(sha256sum work/llamacpp_m3/model-bf16.gguf | cut -c1-64)"
  echo "imatrix-C3 $(sha256sum work/llamacpp_m3/imatrix-C3.gguf | cut -c1-64)"; } > $O/conditions.txt 2>&1
$PY - <<'PY'
import json
from pathlib import Path
O = Path.home() / "compression/runs/rc"
def merge(paths, out):
    arms = {}
    for p in paths:
        arms |= json.loads(Path(p).read_text())["arms"]
    (O / out).write_text(json.dumps({"source": "merged: " + ", ".join(paths), "arms": arms}, indent=1) + "\n")
r = "results/desktop/"
merge([r + "qat/run4/r4_gguf_plan.json", r + "qat/run4/Q6_gguf/qat_gguf_plan.json", r + "qat/run4/Q8_gguf/qat_gguf_plan.json"], "a1/r4_plan.json")
merge([r + "session_m/m_gguf_plan.json", r + "session_m/B_gguf/qat_gguf_plan.json"], "a1/m_plan.json")
(O / "a4/empty_plan.json").write_text(json.dumps({"source": "no arms: llama.cpp's files only", "arms": {}}) + "\n")
PY
cpu_branch() {
  step "cpu: suite start"; $PY -m pytest -q tests > $O/suite_code.txt 2>&1; step "cpu: suite $(tail -1 $O/suite_code.txt)"
  for t in Q3_K_S Q3_K_M IQ4_XS; do
    f=work/llamacpp_m3/$t-imat-defemb.gguf
    [ -f $f ] || work/llama.cpp/build/bin/llama-quantize --imatrix work/llamacpp_m3/imatrix-C3.gguf work/llamacpp_m3/model-bf16.gguf $f $t 4 > $O/a4/quantize_$t.log 2>&1
    echo "$(sha256sum $f | cut -c1-64)  $(basename $f)  $(stat -c %s $f) bytes" >> $O/a4/gguf_sha256.txt
  done
  step "cpu: a4 quantized"
  A4=(--plan $O/a4/empty_plan.json --out $O/a4 --llama-dir work/llamacpp_m3 --work work/n_gguf --stock Q3_K_S-imat-defemb Q3_K_M-imat-defemb IQ4_XS-imat-defemb)
  H "${A4[@]}" > $O/a4/stdout_h2.log 2>&1; H "${A4[@]}" --texts E1 E2 E3 --text-seqs 32 >> $O/a4/stdout_h2.log 2>&1
  step "cpu: a4 done"
  while [ ! -f $O/a2/GGUF_READY ]; do sleep 60; done
  for s in 0 1; do
    A2=(--plan $O/a2/s${s}_gguf/qat_gguf_plan.json --out $O/a2/s${s}_gguf --llama-dir work/llamacpp_m3 --work work/m_gguf --stock Q4_K_S-imat-pure)
    H "${A2[@]}" > $O/a2/s${s}_gguf/stdout_h2.log 2>&1; H "${A2[@]}" --texts E1 E2 E3 --text-seqs 32 >> $O/a2/s${s}_gguf/stdout_h2.log 2>&1
    step "cpu: a2 h2 seed $s done"
  done
}
cpu_branch & CPUPID=$!
step "gpu: a1 start"
A1R=(--plan $O/a1/r4_plan.json --out $O/a1/r4 --llama-dir work/llamacpp_m3 --work work/r4_gguf --gpu --stock Q8_0 Q6_K-imat-defemb)
H "${A1R[@]}" > $O/a1/r4/stdout_h2.log 2>&1; H "${A1R[@]}" --texts E1 E2 E3 --text-seqs 32 >> $O/a1/r4/stdout_h2.log 2>&1
step "gpu: a1 r4 done"
A1M=(--plan $O/a1/m_plan.json --out $O/a1/m --llama-dir work/llamacpp_m3 --work work/m_gguf --gpu --stock Q4_K_M-imat-defemb Q5_K_M-imat-defemb Q6_K-imat-defemb)
H "${A1M[@]}" > $O/a1/m/stdout_h2.log 2>&1; H "${A1M[@]}" --texts E1 E2 E3 --text-seqs 32 >> $O/a1/m/stdout_h2.log 2>&1
step "gpu: a1 m done"
for s in 0 1; do
  $PY -B scripts/qat_blockwise.py --gguf work/llamacpp_m3/Q4_K_S-imat-pure.gguf --save-dir work/qat/rc_q4_s$s --out $O/a2/s$s \
    --blocks 0-27 --epochs 2 --lr-s 0 --lr-d-rel 0 --keep-best --device cuda --calib C3 --seed $s > $O/a2/s$s/run_tune.log 2>&1
  step "gpu: a2 tune seed $s exit $?"
  $PY -B scripts/qat_eval.py --stages eval --out $O/a2/s$s --arms-dir work/llamacpp_m3 --qat-dir work/qat/rc_q4_s$s --pure-tier 40 \
    --machine desktop --device cuda --ref-cache --pos-chunk 128 --batch 1 --workers 1 > $O/a2/s$s/run_eval.log 2>&1
  step "gpu: a2 eval seed $s exit $?"
  $PY -B scripts/qat_gguf.py --gguf work/llamacpp_m3/Q4_K_S-imat-pure.gguf --qat-dir work/qat/rc_q4_s$s \
    --file work/m_gguf/q_pure_40-qat-s$s.gguf --out $O/a2/s${s}_gguf --key q/pure/40-qat-s$s > $O/a2/s${s}_gguf.log 2>&1
  step "gpu: a2 gguf seed $s exit $?"
done
touch $O/a2/GGUF_READY
$PY - > $O/a2/codes_compare.json <<'PY'
import json
from pathlib import Path
import numpy as np
W = Path("work/qat"); ref = W / "m_q4"; out = {}
for s in ("rc_q4_s0", "rc_q4_s1"):
    d = {"files": 0, "kblocks_bytes": 0, "kblocks_bytes_diff": 0, "npy_values": 0, "npy_values_diff": 0, "files_identical": 0}
    for f in sorted(ref.glob("*.kblocks.npy")):
        a, b = np.load(f), np.load(W / s / f.name)
        d["files"] += 1; d["kblocks_bytes"] += a.size; d["kblocks_bytes_diff"] += int((a.view(np.uint8) != b.view(np.uint8)).sum())
        d["files_identical"] += int(a.tobytes() == b.tobytes())
        n = f.name.replace(".kblocks.npy", ".npy"); x, y = np.load(ref / n), np.load(W / s / n)
        d["npy_values"] += x.size; d["npy_values_diff"] += int((x.view(np.uint32) != y.view(np.uint32)).sum())
    out[s + " vs m_q4"] = d
print(json.dumps(out, indent=1))
PY
step "gpu: a2 codes compared"
wait $CPUPID
for f in $(grep -rl "~" $O 2>/dev/null); do sed -i 's#~#~#g' $f; done
step "ALL DONE"
