#!/bin/bash
# Second chain (2026-11-03): check 2 again with the CUDA venv (the first attempt in run_rc.sh used ~/venv, whose torch
# is CPU-only: "Torch not compiled with CUDA enabled"), and check 3 (scripts/c3_costs.py).
set -uo pipefail
C=~/compression/runs/rc2_code; O=~/compression/runs/rc; PY=~/venv/bin/python; PG=~/venv_gpu/bin/python
cd $C; IDX=results/devbox/idx8_sizes/qwen3-0.6b-base.json
step() { echo "$1 $(date -u +%FT%TZ)" | tee -a $O/chain2.log; }
H() { $PY -B scripts/session_h.py --idx8-sizes $IDX --threads 4 --machine desktop "$@"; }
while ! grep -q 'ALL DONE' $O/chain.log 2>/dev/null; do sleep 60; done
step "start, code $(cat COMMIT)"
mkdir -p $O/a2_failed_cpu_torch; mv $O/a2/* $O/a2_failed_cpu_torch/ 2>/dev/null; mkdir -p $O/a2/s0 $O/a2/s1 $O/a3
cpu_a2() {
  while [ ! -f $O/a2/GGUF_READY ]; do sleep 60; done
  for s in 0 1; do
    [ -f $O/a2/s${s}_gguf/qat_gguf_plan.json ] || { step "cpu: a2 seed $s no GGUF plan, h2 skipped"; continue; }
    A2=(--plan $O/a2/s${s}_gguf/qat_gguf_plan.json --out $O/a2/s${s}_gguf --llama-dir work/llamacpp_m3 --work work/m_gguf --stock Q4_K_S-imat-pure --stages h2)
    H "${A2[@]}" > $O/a2/s${s}_gguf/stdout_h2.log 2>&1; H "${A2[@]}" --texts E1 E2 E3 --text-seqs 32 >> $O/a2/s${s}_gguf/stdout_h2.log 2>&1
    step "cpu: a2 h2 seed $s exit $?"
  done
}
cpu_a2 & CPUPID=$!
for s in 0 1; do
  $PG -B scripts/qat_blockwise.py --gguf work/llamacpp_m3/Q4_K_S-imat-pure.gguf --save-dir work/qat/rc_q4_s$s --out $O/a2/s$s \
    --blocks 0-27 --epochs 2 --lr-s 0 --lr-d-rel 0 --keep-best --device cuda --calib C3 --seed $s > $O/a2/s$s/run_tune.log 2>&1
  step "gpu: a2 tune seed $s exit $?"
  $PG -B scripts/qat_eval.py --stages eval --out $O/a2/s$s --arms-dir work/llamacpp_m3 --qat-dir work/qat/rc_q4_s$s --pure-tier 40 \
    --machine desktop --device cuda --ref-cache --pos-chunk 128 --batch 1 --workers 1 > $O/a2/s$s/run_eval.log 2>&1
  step "gpu: a2 eval seed $s exit $?"
  $PY -B scripts/qat_gguf.py --gguf work/llamacpp_m3/Q4_K_S-imat-pure.gguf --qat-dir work/qat/rc_q4_s$s \
    --file work/m_gguf/q_pure_40-qat-s$s.gguf --out $O/a2/s${s}_gguf --key q/pure/40-qat-s$s > $O/a2/s${s}_gguf.log 2>&1
  step "cpu: a2 gguf seed $s exit $?"
done
touch $O/a2/GGUF_READY
$PY - > $O/a2/codes_compare.json <<'PY'
import json
from pathlib import Path
import numpy as np
W = Path("work/qat"); ref = W / "m_q4"; out = {}
for s in ("rc_q4_s0", "rc_q4_s1"):
    d = {"files": 0, "files_identical": 0, "kblocks_bytes": 0, "kblocks_bytes_diff": 0, "npy_values": 0, "npy_values_diff": 0}
    for f in sorted(ref.glob("*.kblocks.npy")):
        g = W / s / f.name
        if not g.exists():
            d.setdefault("missing", []).append(f.name); continue
        a, b = np.load(f), np.load(g)
        d["files"] += 1; d["kblocks_bytes"] += a.nbytes
        d["kblocks_bytes_diff"] += int((a.view(np.uint8) != b.view(np.uint8)).sum()); d["files_identical"] += int(a.tobytes() == b.tobytes())
        n = f.name.replace(".kblocks.npy", ".npy"); x, y = np.load(ref / n), np.load(W / s / n)
        d["npy_values"] += x.size; d["npy_values_diff"] += int((x.view(np.uint32) != y.view(np.uint32)).sum())
    out[s + " vs m_q4"] = d
print(json.dumps(out, indent=1))
PY
step "a2 codes compared"
# check 3
C3A=(--out $O/a3 --arms-dir work/llamacpp_f --work work/session_l --machine desktop --device cuda --ref-cache --pos-chunk 128 --batch 1 --workers 1)
$PG -B scripts/c3_costs.py --stages measure --out $O/a3_dry "${C3A[@]:2}" --dry-run > $O/a3_dry.log 2>&1
step "gpu: a3 dry run exit $?"
$PG -B scripts/c3_costs.py --stages measure "${C3A[@]}" --probe-seqs 30 > $O/a3/run_measure.log 2>&1
step "gpu: a3 measure exit $?"
$PY -B scripts/c3_costs.py --stages plan --out $O/a3 --arms-dir work/llamacpp_f --work work/session_l > $O/a3/run_plan.log 2>&1
step "cpu: a3 plan exit $?"
wait $CPUPID
mkdir -p $O/a3/gguf; cp $O/a4/h2_kld.json $O/a3/gguf/h2_kld.json  # the C3 references' KLDs (check 4), not re-scored
G=(--plan $O/a3/c3_gguf_plan.json --out $O/a3/gguf --llama-dir work/llamacpp_f --work work/n_gguf)
H "${G[@]}" --imatrix work/llamacpp_f/imatrix-C1.gguf --stages h0 h1 > $O/a3/gguf/stdout_build.log 2>&1
step "cpu: a3 h0 h1 exit $?"
G[5]=work/llamacpp_m3
S3=(--stock Q3_K_S-imat-defemb Q3_K_M-imat-defemb IQ4_XS-imat-defemb --stages h2)
H "${G[@]}" "${S3[@]}" > $O/a3/gguf/stdout_h2.log 2>&1; H "${G[@]}" "${S3[@]}" --texts E1 E2 E3 --text-seqs 32 >> $O/a3/gguf/stdout_h2.log 2>&1
step "cpu: a3 h2 exit $?"
for f in $(grep -rIl "~" $O 2>/dev/null); do sed -i 's#~#~#g' $f; done
step "ALL DONE 2"
