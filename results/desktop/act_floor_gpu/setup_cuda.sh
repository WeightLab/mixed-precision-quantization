#!/bin/bash
# CUDA 12.6.3 toolkit into ~/cuda-12.6 (no driver, no root), then a CUDA build of llama.cpp b11727 in build-cuda; wikitext-2 test text.
set -uo pipefail
L=/mnt/f/wsl/dl; O=~/compression/runs/act_floor_gpu; mkdir -p $O ~/dl
exec > >(tee -a $O/setup.log) 2>&1
date -u
cd ~/dl
[ -f cuda.run ] || wget -q -O cuda.run https://developer.download.nvidia.com/compute/cuda/12.6.3/local_installers/cuda_12.6.3_560.35.05_linux.run || { echo FAILED download; exit 1; }
sha256sum cuda.run
[ -x ~/cuda-12.6/bin/nvcc ] || sh cuda.run --silent --toolkit --toolkitpath=$HOME/cuda-12.6 --override --no-man-page --no-drm --tmpdir=$HOME/dl || { echo FAILED install; tail -30 /tmp/cuda-installer.log; exit 1; }
~/cuda-12.6/bin/nvcc --version | tail -2
export PATH=$HOME/cuda-12.6/bin:$PATH CUDAToolkit_ROOT=$HOME/cuda-12.6
cd ~/compression/mixed-precision-quantization/work/llama.cpp
git describe --tags; git status --short | head
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_CUDA_COMPILER=$HOME/cuda-12.6/bin/nvcc -DCUDAToolkit_ROOT=$HOME/cuda-12.6 -DCMAKE_BUILD_TYPE=Release "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,$HOME/cuda-12.6/lib64 -Wl,-rpath,$HOME/cuda-12.6/lib64" "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-rpath,$HOME/cuda-12.6/lib64" > $O/cmake.log 2>&1 || { echo FAILED cmake; tail -30 $O/cmake.log; exit 1; }
cmake --build build-cuda -j4 --target llama-perplexity > $O/build.log 2>&1 || { echo FAILED build; tail -30 $O/build.log; exit 1; }
ls -la build-cuda/bin/
# text
cd ~/dl
[ -f wt2_test.parquet ] || wget -q -O wt2_test.parquet "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet"
~/venv/bin/python -c "import pyarrow.parquet as pq; open('wt2_test.txt','w').write(''.join(pq.read_table('wt2_test.parquet').column('text').to_pylist()))" || echo FAILED text
sha256sum wt2_test.txt
date -u; echo SETUP DONE
mkdir -p $L/act_floor_gpu; cp $O/*.log $L/act_floor_gpu/
