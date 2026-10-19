import glob, os, subprocess, shutil, sys, re
M = [
 ("M-B1", "mpq/entropy_code.py", "        codes[s] = code\n        code += 1\n", "        codes[s] = code\n        code += 2\n", "tests/test_ecsq.py::test_roundtrip_blocks"),
 ("M-B2", "mpq/entropy_code.py", "        starts = index_offsets(enc.index)\n", "        starts = index_offsets(enc.index) * 0\n", "tests/test_ecsq.py::test_roundtrip_blocks"),
 ("M-B3", "mpq/entropy_code.py", '    out["total"] = out["table"] + out["stream"] + out["index"]\n', '    out["total"] = out["stream"] + out["index"]\n', "tests/test_ecsq.py::test_rate_counted_equals_encoded"),
 ("M-B4", "mpq/entropy_code.py", "        if d.max() <= maxlen:\n            out[nz] = d\n", "        if d.max() <= maxlen:\n            out[nz] = int(d.max())\n", "tests/test_ecsq.py::test_rate_vs_entropy"),
 ("M-B5", "mpq/ecsq.py", "    q = np.floor(a + F32(deadzone)).astype(np.int64)\n", "    q = np.floor(a).astype(np.int64)\n", "tests/test_ecsq.py::test_ecsq_fine_step"),
 ("M-B6", "mpq/ecsq.py", '    return fields["q"].size * b + fields["scale"].size * 16 + fields["zero"].size * b\n', '    return fields["q"].size * b + fields["zero"].size * b\n', "tests/test_ecsq.py::test_rtn_bpw_formula"),
 ("M-B7", "mpq/ecsq.py", "    step = fp16(c * base)\n", "    step = fp16(0.25 * base)\n", "tests/test_ecsq.py::test_ecsq_monotone"),
 ("M-B8", "mpq/ecsq.py", "    rec = dd * L - dm\n", "    rec = dd * L\n", "tests/test_ecsq.py::test_kquant_matches_gguf"),
 ("M-B10", "scripts/ecsq_study.py", '        out["wd"] = ecsq.weighted_error(W, R, H)\n', '        out["wd"] = ecsq.weighted_error(W, W, H)\n', "tests/test_ecsq.py::test_study_weighted_path"),
 ("M-B9", "mpq/entropy_code.py", "    g = np.diff(pos, prepend=-1) - 1\n", "    g = np.diff(pos, prepend=-1)\n", "tests/test_ecsq.py::test_positions_roundtrip"),
]
sel = sys.argv[1:] 
for mid, f, old, new, test in M:
    if sel and mid not in sel: continue
    src = open(f).read(); assert src.count(old) == 1, (mid, src.count(old))
    shutil.copy(f, f + ".bak")
    try:
        open(f, "w").write(src.replace(old, new))
        r = subprocess.run([".venv/bin/python", "-m", "pytest", "-q", "-x", test], capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines() if l.startswith(("FAILED", "E ")) or " passed" in l or " failed" in l]
        print(mid, "exit", r.returncode, "|", " || ".join(lines[:3])[:400], flush=True)
    finally:
        shutil.move(f + ".bak", f)
        # same size + same-second mtime would let Python reuse the mutant's .pyc: drop it
        d, b = os.path.split(f)
        for c in glob.glob(os.path.join(d, "__pycache__", b[:-3] + ".*.pyc")):
            os.remove(c)
