"""Patch the min term of vec_dot_q4_K_q8_1_impl_mmq and vec_dot_q5_K_q8_1_impl_mmq (ggml-cuda/vecdotq.cuh) behind
ACT_SUM_MODE: 0 upstream (fp16 sum of the unquantized activations), 1 d * exact sum of the q8_1 values, 2 the same
rounded to fp16. Usage: python patch_sum.py VECDOTQ_CUH"""
import sys

p = sys.argv[1]
s = open(p).read()
OLD_DS = "        const float2 ds8f = __half22float2(ds8[i]);\n"
OLD_M = "        sumf_m += ds8f.y *   m[i]; // sum of q8_1 block * q4_K min val\n"
NEW_DS = (
    "        int sumi_s = 0;\n#pragma unroll\n        for (int j = 0; j < QI8_1; ++j) {\n"
    "            sumi_s = ggml_cuda_dp4a(0x01010101, u[i*QI8_1 + j], sumi_s);\n        }\n" + OLD_DS
)
NEW_M = (
    "#if ACT_SUM_MODE == 1\n        sumf_m += ds8f.x * (float) sumi_s * m[i];\n#elif ACT_SUM_MODE == 2\n"
    "        sumf_m += __half2float(__float2half(ds8f.x * (float) sumi_s)) * m[i];\n#else\n" + OLD_M + "#endif\n"
)
for name in ("vec_dot_q4_K_q8_1_impl_mmq(", "vec_dot_q5_K_q8_1_impl_mmq("):
    a = s.index("static __device__ __forceinline__ float " + name)
    b = s.index("\n}\n", a)
    body = s[a:b]
    assert body.count(OLD_DS) == 1 and body.count(OLD_M) == 1, name
    s = s[:a] + body.replace(OLD_DS, NEW_DS).replace(OLD_M, NEW_M) + s[b:]
s = s.replace('#pragma once\n', '#pragma once\n\n#ifndef ACT_SUM_MODE\n#define ACT_SUM_MODE 0\n#endif\n', 1)
assert "#define ACT_SUM_MODE 0" in s
open(p, "w").write(s)
print("patched", p)
