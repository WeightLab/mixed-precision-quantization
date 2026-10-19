"""Run each T3/T4/T6 mutant on a scratch copy of mpq/ + tests/ (the repo is never edited) and record failing tests.

Usage: python run_mutants_t3t4t6.py REPO OUTDIR [ID ...]
"""

import json
import os
import shutil
import subprocess
import sys

M = [
    # id, file, old, new, test file
    ("M-Q1", "mpq/quant.py", "q = np.rint(w[r0:r1].astype(np.float64) / s + z)",
     "q = np.floor(w[r0:r1].astype(np.float64) / s + z)", "tests/test_quant.py"),
    ("M-Q2", "mpq/quant.py", "    rows, cols = w.shape\n    L = (1 << bits) - 1\n    stats = QuantStats()",
     "    rows, cols = w.shape\n    L = (1 << bits)\n    stats = QuantStats()", "tests/test_quant.py"),
    ("M-Q3", "mpq/quant.py", "    if bits == 16:\n        return w.copy()\n    return quantize(w, bits, group).dequant()",
     "    if bits == 16:\n        return quantize(w, 8, group).dequant()\n    return quantize(w, bits, group).dequant()",
     "tests/test_quant.py"),
    ("M-Q4", "mpq/quant.py", "s16[above] = np.nextafter(s16[above], np.float16(0))",
     "s16[~above] = np.nextafter(s16[~above], np.float16(np.inf))", "tests/test_quant.py"),
    ("M-Q5", "mpq/quant.py", "    return np.repeat(a, group, axis=1)[:, :cols]",
     "    return np.concatenate([a[:, :1], np.repeat(a, group, axis=1)], axis=1)[:, :cols]", "tests/test_quant.py"),
    ("M-Q6", "mpq/quant.py", "        idx = perm[start : start + n]\n        if axis == 0:\n            out[idx, :] = block",
     "        idx = np.argsort(perm)[start : start + n]\n        if axis == 0:\n            out[idx, :] = block",
     "tests/test_quant.py"),
    ("M-Q7", "mpq/quant.py", "return kind, axis, np.repeat(units, dim // len(units))",
     "return kind, axis, np.tile(units, dim // len(units))", "tests/test_quant.py"),
    ("M-Q8", "mpq/quant.py", '    if kind == "col":\n        return 1', '    if kind == "col":\n        return 0',
     "tests/test_quant.py"),
    ("M-Q9", "mpq/quant.py", 'return 1 if name.endswith("down_proj") else 0', "return 0", "tests/test_quant.py"),
    ("M-K1", "mpq/pack.py", "acc |= p[:, i] << np.uint64(i * bits)", "acc |= p[:, 7 - i] << np.uint64(i * bits)",
     "tests/test_pack.py"),
    ("M-K2", "mpq/pack.py", '        pack_bits(t.codes, b)\n        + t.scales.astype("<f2").tobytes()\n',
     "        pack_bits(t.codes, b)\n", "tests/test_pack.py"),
    ("M-K3", "mpq/pack.py", 'f.write(pack_bits(idx.astype(np.uint8), rec["m"]) if rec["m"] else b"")',
     "pass", "tests/test_pack.py"),
    ("M-K4", "mpq/pack.py", '        + t.scales.astype("<f2").tobytes()\n', '        + t.scales.astype("<f4").tobytes()\n',
     "tests/test_pack.py"),
    ("M-K5", "mpq/pack.py", "    for b, r, c in shapes:\n        t, n = _decode_tier(",
     "    for b, r, c in shapes[::-1]:\n        t, n = _decode_tier(", "tests/test_pack.py"),
    ("M-W1", "mpq/bpw.py", "        nb = n // block * type_size\n",
     "        nb = n // block * (type_size - 2 if t.tensor_type.name == 'Q8_0' else type_size)\n",
     "tests/test_pack.py"),
    ("M-W2", "mpq/bpw.py", '        "bpw_total": 8 * size / n_total,\n        "bpw_nonemb": 8 * (size - emb_bytes)',
     '        "bpw_total": 8 * (size - off) / n_total,\n        "bpw_nonemb": 8 * (size - emb_bytes)',
     "tests/test_pack.py"),
    ("M-A1", "mpq/alloc.py", "-np.inf if lower_bits is None else lower_bits, budget_bits)",
     "-np.inf if lower_bits is None else lower_bits, np.inf)", "tests/test_alloc.py"),
    ("M-A2", "mpq/alloc.py", "    c = (-S if maximise else S).ravel()", "    c = (S if maximise else -S).ravel()",
     "tests/test_alloc.py"),
    ("M-A3", "mpq/alloc.py",
     "    idx = _place_by_order(ref, n_weights, rng.permutation(len(ref.tier_idx)))\n"
     "\n    def pick(cand):\n        return rng.choice(cand)\n\n    idx = _repair(idx, C, ref.size_bits, tol_bits, pick, pick)\n",
     "    idx = rng.integers(0, len(ref.tiers), len(ref.tier_idx))\n", "tests/test_alloc.py"),
    ("M-A4", "mpq/alloc.py", '    """One-tier moves (in increasing-size tier order) until |size - target| <= tol."""\n',
     '    """One-tier moves (in increasing-size tier order) until |size - target| <= tol."""\n    return idx\n',
     "tests/test_alloc.py"),
    ("M-A5", "mpq/alloc.py", "        order = np.lexsort((sk, su, -se))", "        order = np.lexsort((sk, su))",
     "tests/test_alloc.py"),
    ("M-A6", "mpq/alloc.py", "    eff = budget_bits - overhead\n", "    eff = budget_bits\n", "tests/test_alloc.py"),
    ("M-A7", "mpq/alloc.py", 'idx = _place_by_order(ref, n_weights, np.argsort(d, kind="stable"))',
     'idx = _place_by_order(ref, n_weights, np.argsort(-d, kind="stable"))', "tests/test_alloc.py"),
]


def main():
    repo, outdir = sys.argv[1], sys.argv[2]
    only = set(sys.argv[3:])
    os.makedirs(outdir, exist_ok=True)
    results = []
    for mid, f, old, new, sel in M:
        if only and mid not in only:
            continue
        work = os.path.join(outdir, "work", mid)
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        for d in ("mpq", "tests"):
            shutil.copytree(os.path.join(repo, d), os.path.join(work, d), ignore=shutil.ignore_patterns("__pycache__"))
        src = open(os.path.join(work, f)).read()
        count = src.count(old)
        if count != 1:
            results.append({"id": mid, "error": f"pattern found {count} times"})
            print(mid, "PATTERN", count, flush=True)
            continue
        open(os.path.join(work, f), "w").write(src.replace(old, new))
        r = subprocess.run([os.path.join(repo, ".venv/bin/python"), "-m", "pytest", sel, "-q", "-p", "no:cacheprovider",
                            "-W", "ignore"], cwd=work, capture_output=True, text=True, timeout=1800, check=False)
        failed = [ln.split(" ")[1] for ln in r.stdout.splitlines() if ln.startswith(("FAILED", "ERROR"))]
        lines = [ln for ln in r.stdout.strip().splitlines() if " passed" in ln or " failed" in ln]
        tail = lines[-1] if lines else r.stderr[-300:]
        results.append({"id": mid, "file": f, "returncode": r.returncode, "failed": failed, "summary": tail})
        print(mid, r.returncode, tail, flush=True)
        with open(os.path.join(outdir, f"{mid}.log"), "w") as fh:
            fh.write(r.stdout + r.stderr)
        shutil.rmtree(work, ignore_errors=True)
    with open(os.path.join(outdir, "mutants.json"), "w") as fh:
        json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
