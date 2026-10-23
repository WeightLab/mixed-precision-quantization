#!/usr/bin/env bash
# Clone and build llama.cpp (CPU only) at a pinned commit under work/llama.cpp.
#
# Usage: scripts/build_llamacpp.sh [JOBS]      (run from the repo root)
#   JOBS defaults to 2. With JOBS > 2 the build runs under `flock /tmp/mpq_heavy.lock`
#   (docs/INTERFACES.md: anything above ~400 MB of RAM takes the shared lock).
#
# Writes work/llama.cpp/BUILD_INFO.txt (commit from `git rev-parse HEAD`, cmake and
# compiler versions, date). cmake and ninja come from the repo venv (`pip install cmake ninja`).
# convert_hf_to_gguf.py runs with the venv's packages, not the versions pinned in
# requirements/requirements-convert_hf_to_gguf.txt (torch 2.11.0, transformers 4.57.6,
# numpy ~2.2.6): we use torch 2.14.1+cpu, transformers 5.17.0, numpy 2.5.4, plus
# `pip install "sentencepiece~=0.2.0"` (0.2.2; the Qwen2/Qwen3 converter imports it before
# falling back to the BPE vocab). Correctness with these versions is checked by the BF16
# round-trip tests in tests/test_baselines.py. The script checks that the converter imports.
set -euo pipefail

TAG="b11727"
COMMIT="8f97d82da33b5f4262a87b9c4208298378b8a165"   # refs/tags/b11727, 2026-10-19
JOBS="${1:-2}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/work/llama.cpp"
PY="${PY:-$ROOT/.venv/bin/python}"   # override on machines without the repo venv (pods: PY=python3)
export PATH="$ROOT/.venv/bin:$PATH"

mkdir -p "$ROOT/work"
if [ ! -d "$SRC/.git" ]; then
    git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$SRC"
fi
git -C "$SRC" fetch --tags origin
git -C "$SRC" checkout --detach "$COMMIT"
HEAD="$(git -C "$SRC" rev-parse HEAD)"
if [ "$HEAD" != "$COMMIT" ]; then
    echo "FAIL: HEAD $HEAD != pinned $COMMIT" >&2
    exit 1
fi

cmake -S "$SRC" -B "$SRC/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_METAL=OFF \
    -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DBUILD_SHARED_LIBS=OFF

TARGETS=(llama-quantize llama-imatrix llama-perplexity llama-tokenize llama-bench)
if [ "$JOBS" -gt 2 ]; then
    flock /tmp/mpq_heavy.lock cmake --build "$SRC/build" -j "$JOBS" --target "${TARGETS[@]}"
else
    cmake --build "$SRC/build" -j "$JOBS" --target "${TARGETS[@]}"
fi

"$PY" -c "import sys; sys.path.insert(0, '$SRC'); import sentencepiece, convert_hf_to_gguf" \
    || { echo "FAIL: convert_hf_to_gguf.py does not import with the venv" >&2; exit 1; }

{
    echo "tag: $TAG"
    echo "commit: $HEAD"
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "cmake: $(cmake --version | head -1)"
    echo "compiler: $(c++ --version | head -1)"
    echo "targets: ${TARGETS[*]}"
} | tee "$SRC/BUILD_INFO.txt"
