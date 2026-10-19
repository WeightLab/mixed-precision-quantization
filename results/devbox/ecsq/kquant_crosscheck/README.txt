k-quant port check, 2026-10-19 (devbox). kqref.c linked against libggml-base.a of the local llama.cpp
build (commit 8f97d82da33b5f4262a87b9c4208298378b8a165, CMAKE_BUILD_TYPE=Release; its make_qx_quants /
make_q3_quants / make_qkx2_quants and quantize_row_q{3,4,5,6}_K_ref are textually identical to commit
098ce526b546b5a190327c1da82929cee051b9ac, from which mpq/ecsq.py was ported).
Build: gcc -O2 kqref.c <llama.cpp>/build/ggml/src/libggml-base.a -fopenmp -lm -lpthread -lstdc++ -o kqref
Run:   python compare.py <dir with kqref> compare.json   (from the repo root; Qwen3-0.6B-Base, 3 matrices)
compare.json: share of 256-weight blocks byte-identical between our packed fields and ggml's, and MSE of each.
gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
