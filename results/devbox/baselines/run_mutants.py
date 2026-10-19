"""Apply each mutant (exact string replacement), run the named tests, restore. Prints one line per mutant."""
import shutil
import subprocess
import sys

ROOT = "~/proj3cts/compression/mixed-precision-quantization"
B = "mpq/baselines/"
T = "tests/test_baselines.py::"

MUTANTS = [
    ("M1 gptq Cholesky of H^-1 lower instead of upper", B + "gptq.py",
     "Hinv = torch.linalg.cholesky(Hinv, upper=True)", "Hinv = torch.linalg.cholesky(Hinv)",
     ["test_gptq_identity_hessian_is_rtn", "test_gptq_matches_naive_obs", "test_gptq_beats_rtn"]),
    ("M2 gptq no error feedback", B + "gptq.py",
     "            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)\n",
     "            pass\n",
     None),  # combined with M2b below in the same run
    ("M3 gptq lazy batch update removed", B + "gptq.py",
     "        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]\n", "        pass\n",
     ["test_gptq_matches_naive_obs", "test_gptq_beats_rtn"]),
    ("M4 gptq group params at block starts", B + "gptq.py",
     "            if c % group == 0:", "            if i == 0:",
     ["test_gptq_identity_hessian_is_rtn", "test_gptq_matches_naive_obs"]),
    ("M5 llamacpp no Q/K un-permutation", B + "llamacpp.py",
     "        undo_permute = arch in PERMUTED_ARCHS", "        undo_permute = False",
     ["test_gguf_roundtrip_bf16_smollm2", "test_gguf_roundtrip_bf16_tiny_qwen3"]),
    ("M6 llamacpp bytes = n_elements * type_size", B + "llamacpp.py",
     '"n_bytes_from_type": n // bs * ts,', '"n_bytes_from_type": n * ts,',
     ["test_gguf_quantize_bpw_and_load"]),
    ("M7 hqq fp16 rounding of scale/zero dropped", B + "hqq_wrap.py",
     '    h.meta["scale"] = h.meta["scale"].to(torch.float16).to(torch.float32)\n'
     '    h.meta["zero"] = h.meta["zero"].to(torch.float16).to(torch.float32)\n', "",
     ["test_hqq_decode_matches_counted_tensors", "test_hqq_error_decreases_with_bits"]),
    ("M8 hqq nbits ignored (always 4)", B + "hqq_wrap.py",
     "cfg = BaseQuantizeConfig(nbits=nbits, group_size=group)", "cfg = BaseQuantizeConfig(nbits=4, group_size=group)",
     ["test_hqq_error_decreases_with_bits", "test_hqq_decode_matches_counted_tensors"]),
    ("M9 awq 1/s not folded back", B + "awq_scale.py",
     "    return (rtn(Wd * s, bits, group, sym) / s).to(W.dtype)", "    return rtn(Wd * s, bits, group, sym).to(W.dtype)",
     ["test_awq_alpha0_is_rtn", "test_awq_best_not_worse_than_rtn", "test_awq_fold_into_norm_same_function"]),
    ("M10 awq exponent alpha + 0.5", B + "awq_scale.py",
     "s = mean_abs.to(torch.float64).pow(alpha)", "s = mean_abs.to(torch.float64).pow(alpha + 0.5)",
     ["test_awq_alpha0_is_rtn", "test_awq_best_not_worse_than_rtn"]),
    ("M11 rotate down_proj output side not rotated", B + "rotate.py",
     "        out[k] = (Q.T @ f64(k)).to(dtype)", "        out[k] = f64(k).to(dtype)",
     ["test_rotation_preserves_logits"]),
    ("M12 rotate norms not folded (weights kept, not multiplied)", B + "rotate.py",
     "        return (out[k].to(torch.float64) * g.to(torch.float64)).to(dtype)",
     "        return out[k].to(dtype)",
     ["test_rotation_preserves_logits"]),
    ("M13 rotate v/o head rotation on v only", B + "rotate.py",
     '            o = torch.einsum("dhj,ji->dhi", o.reshape(d, nq, hd), Hh).reshape(d, nq * hd)\n',
     "            pass\n",
     ["test_rotation_preserves_logits"]),
    ("M15 llamacpp un-permutation forced for every arch", B + "llamacpp.py",
     "        undo_permute = arch in PERMUTED_ARCHS", "        undo_permute = True",
     ["test_gguf_roundtrip_bf16_tiny_qwen3", "test_gguf_roundtrip_bf16_smollm2"]),
    ("M14 rotate_hessian without the 1/g scaling", B + "rotate.py",
     "        Hs = H / g[:, None] / g[None, :]", "        Hs = H",
     ["test_rotate_hessian_matches_recomputed"]),
]

M2_EXTRA = ("        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]\n", "        pass\n")


def run(label, path, old, new, tests, extra=None):
    full = f"{ROOT}/{path}"
    shutil.copy(full, full + ".orig")
    try:
        s = open(full).read()
        assert s.count(old) == 1, (label, s.count(old))
        s = s.replace(old, new)
        if extra:
            assert s.count(extra[0]) == 1
            s = s.replace(*extra)
        open(full, "w").write(s)
        r = subprocess.run([f"{ROOT}/.venv/bin/python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=line",
                            "-rA"] + [T + t for t in tests], cwd=ROOT, capture_output=True, text=True)
        out = r.stdout.splitlines()
        tbl = [ln for ln in out if ln.startswith("/") or ln.startswith("E ")]
        for ln in out:
            if ln.startswith(("PASSED", "FAILED", "SKIPPED", "ERROR")):
                print(f"{label} | {ln[:300]}", flush=True)
        for ln in tbl[:6]:
            print(f"{label} |   {ln[:300]}", flush=True)
    finally:
        shutil.move(full + ".orig", full)


sel = sys.argv[1:]
for m in MUTANTS:
    label, path, old, new, tests = m
    if sel and label.split()[0] not in sel:
        continue
    if label.startswith("M2 "):
        run(label + " (both updates removed)", path, old, new,
            ["test_gptq_identity_hessian_is_rtn", "test_gptq_matches_naive_obs", "test_gptq_beats_rtn"], M2_EXTRA)
    else:
        run(label, path, old, new, tests)
