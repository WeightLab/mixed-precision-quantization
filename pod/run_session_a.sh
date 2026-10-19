#!/bin/bash
# Session A on one rented 24 GB GPU (protocol: research/SESSION_A_PROTOCOL.md). Run from the repo root on the pod:
#   nohup bash pod/run_session_a.sh > /dev/null 2>&1 &
# Everything goes to $OUT/run.log; the last line is "ALL DONE" (or "FAILED <step>").
set -uo pipefail
MACHINE=${MACHINE:-rtx3090}
OUT=results/$MACHINE/session_a
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
step() { echo "=== $(date -u +%FT%TZ) $*"; }
fail() { echo "FAILED $*"; exit 1; }

step environment
nvidia-smi || fail nvidia-smi
nvidia-smi -q > "$OUT/nvidia_smi_q.txt"
free -g; df -h .; nproc; lscpu | grep 'Model name'; python3 -V
pip list 2>/dev/null > "$OUT/pip_before.txt"

step memory check "(NORMS 8.1: real limits, not the advertised ones)"
python3 - <<'PY' || fail memory-check
import torch, numpy as np
a = np.ones((8 * 2**30) // 8)  # 8 GiB host
print("host 8 GiB ok", a.sum() > 0)
del a
x = torch.empty(int(20 * 2**30 // 4), dtype=torch.float32, device="cuda")  # 20 GiB device
x.fill_(1.0); torch.cuda.synchronize(); print("device 20 GiB ok", torch.cuda.get_device_name(0))
PY

step install
pip install -q "transformers==5.17.0" "scipy==1.18.1" "accelerate==1.15.0" safetensors huggingface_hub pytest 2>&1 | tail -3
python3 -c "import torch, transformers, scipy, numpy; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'scipy', scipy.__version__, 'numpy', numpy.__version__)"
pip list 2>/dev/null > "$OUT/pip_after.txt"

step model download
python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-0.6B-Base', revision='da87bfb608c14b7cf20ba1ce41287e8de496c0cd'))" || fail download

step data manifest
python3 -c "
from mpq import data
bad = data.verify_manifest('qwen3-0.6b-base')
print('manifest mismatches:', bad)
assert not bad
" || fail manifest

step tests
python3 -m pytest -q -p no:cacheprovider tests/test_session_a.py tests/test_quant.py tests/test_eval.py tests/test_alloc.py 2>&1 | grep -vE "^Highs" | tail -5
[ "${PIPESTATUS[0]}" = 0 ] || fail tests

step session
python3 -X faulthandler scripts/session_a.py --out "$OUT" --machine "$MACHINE" \
    --proxies results/devbox/proxies/qwen3-0.6b-base/p1_C1.json ${SESSION_ARGS:-} || fail session

step end
nvidia-smi --query-gpu=name,driver_version,clocks.sm,temperature.gpu,power.draw --format=csv
echo "ALL DONE"
