"""Mutants of T1/T2/T9 (tests/MUTANTS.md). Usage: .venv/bin/python results/devbox/mutants_data_eval_noise/mutants_run.py <scratch dir> [names]

Each mutant is applied to a copy of mpq/, tests/ and data/<tag>/ in the scratch dir (the repo is never edited), then
the named test file is run; exit code 1 with a FAILED line = mutant caught."""
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[3]
SP = Path(sys.argv[1]); only = sys.argv[2:] 
PY = str(REPO / '.venv/bin/python')
CODE = [
 ("D3", "mpq/data.py", "flat = np.ascontiguousarray(win).reshape(-1, w)", "flat = np.ascontiguousarray(win[:, :1]).reshape(-1, w)", "tests/test_data.py::test_window_keys_detects_planted_leak"),
 ("D4", "mpq/data.py", 'if got != entry["sha256"]:', 'if False:', "tests/test_data.py::test_verify_manifest_detects_flip"),
 ("E1", "mpq/eval.py", "fp, fq = lp_ref.reshape(-1, V), lq.reshape(-1, V)", "fq, fp = lp_ref.reshape(-1, V), lq.reshape(-1, V)", "tests/test_eval.py"),
 ("E2", "mpq/eval.py", "m = token_metrics(log_probs(ref, x), lq, tg)", "m = token_metrics(log_probs(model_q, x), lq, tg)", "tests/test_eval.py"),
 ("E3", "mpq/eval.py", "p * (lpc - fq[i : i + _CHUNK])", "p * (lpc - fq[i : i + _CHUNK]).abs()", "tests/test_eval.py"),
 ("E4", "mpq/eval.py", "flip = top1_ref != lq.argmax(-1)", "flip = top1_ref == lq.argmax(-1)", "tests/test_eval.py"),
 ("E5", "mpq/eval.py", "tg = x[:, 1:]", "tg = x[:, :-1]", "tests/test_eval.py"),
 ("E6", "mpq/eval.py", "mb = b[idx].mean(axis=1)", "mb = b[rng.integers(0, m, size=(n, m))].mean(axis=1)", "tests/test_eval.py"),
 ("E7", "mpq/eval.py", 'np.percentile(d, [2.5, 97.5])', 'np.percentile(d, [5, 95])', "tests/test_eval.py"),
 ("E8", "mpq/eval.py", 'np.load(self.path / f"lp_{i:05d}.npy")', 'np.load(self.path / f"lp_{min(i + 1, len(self) - 1):05d}.npy")', "tests/test_eval.py"),
 ("E9", "mpq/eval.py", "            lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)\n", "", "tests/test_eval.py"),
 ("E10", "mpq/eval.py", "        if lp.dtype == torch.float16:\n            lp = lp.float()\n            lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)", "        lp = lp.float()\n        lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)", "tests/test_eval.py"),
 ("N1", "mpq/noise.py", "deff = var_seq / (var_tok / m)", "deff = var_seq / var_tok", "tests/test_noise.py"),
 ("N2", "mpq/noise.py", "r = paired_bootstrap(a[:n], b[:n], n=n_boot, seed=seed)", "r = paired_bootstrap(a, b, n=n_boot, seed=seed)", "tests/test_noise.py"),
 ("N3", "mpq/noise.py", "x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()", "bool(np.all(x == y))", "tests/test_noise.py"),
]
def fresh(name):
    d = SP / 'mut' / name
    if d.exists(): shutil.rmtree(d)
    d.mkdir(parents=True)
    for sub in ['mpq', 'tests']:
        shutil.copytree(REPO / sub, d / sub, ignore=shutil.ignore_patterns('__pycache__'))
    for tag in ['smollm2-135m', 'qwen3-0.6b-base']:
        shutil.copytree(REPO / 'data' / tag, d / 'data' / tag)
    return d
def run(d, target, env=None):
    import os
    e = dict(os.environ); e.update(env or {})
    r = subprocess.run([PY, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', target], cwd=d, capture_output=True, text=True, env=e)
    lines = [l for l in r.stdout.splitlines() if l.startswith('FAILED') or ' passed' in l or ' failed' in l or 'error' in l.lower()[:20]]
    return r.returncode, lines
res = {}
for name, f, old, new, target in CODE:
    if only and name not in only: continue
    d = fresh(name)
    s = (d / f).read_text(); assert s.count(old) == 1, (name, s.count(old))
    (d / f).write_text(s.replace(old, new))
    rc, lines = run(d, target)
    res[name] = (rc, lines); print(name, rc, lines, flush=True)
DATA = ["D1", "D2", "D5", "D6"]
for name in DATA:
    if only and name not in only: continue
    d = fresh(name); dd = d / 'data' / 'smollm2-135m'
    if name == "D1":
        c = np.load(dd/'C1.npy'); e = np.load(dd/'E1.npy'); c[17] = e[40]; np.save(dd/'C1.npy', c); t = "tests/test_data.py::test_sets_disjoint"
    if name == "D2":
        c = np.load(dd/'C1.npy'); c[5, 7] += 1; np.save(dd/'C1.npy', c); t = "tests/test_data.py::test_manifest_sha256"
    if name == "D5":
        e = np.load(dd/'E1.npy'); np.save(dd/'E1.npy', ((e + 1) % 49152).astype(np.int32)); t = "tests/test_data.py::test_round_trip"
    if name == "D6":
        c = np.load(dd/'C1.npy'); np.save(dd/'C1.npy', c.astype(np.int64)); t = "tests/test_data.py::test_shapes_dtype"
    rc, lines = run(d, t, {"MPQ_DATA_DIR": str(d / 'data')})
    res[name] = (rc, lines); print(name, rc, lines, flush=True)
json.dump(res, open(SP / ('mutants_%s.json' % ('_'.join(only) or 'all')), 'w'), indent=1)
