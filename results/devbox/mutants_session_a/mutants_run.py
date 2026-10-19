import shutil, subprocess, sys, os, tempfile
repo = sys.argv[1]
M = [
 ("M-S1", "lq = torch.log_softmax(q(input_ids=x).logits[:, :-1].float(), -1)", "lq = torch.log_softmax(q(input_ids=x).logits[:, 1:].float(), -1)"),
 ("M-S2", "kl = (lp.exp() * (lp - lq)).sum(-1)\n        flip", "kl = (lq.exp() * (lq - lp)).sum(-1)\n        flip"),
 ("M-S3", "    drop = 3\n", "    drop = 2\n"),
 ("M-S5", "float().numpy().copy() for n in", "float().numpy() for n in"),
 ("M-S4", 'if key[0] == "map" or key != self.cur[n]:', "if key != self.cur[n]:"),
]
for mid, old, new in M:
    d = tempfile.mkdtemp()
    shutil.copytree(repo, d + "/r", ignore=shutil.ignore_patterns(".git", ".venv", "results", "work", "data", "__pycache__"))
    f = d + "/r/scripts/session_a.py"; s = open(f).read(); assert s.count(old) == 1, mid
    open(f, "w").write(s.replace(old, new))
    r = subprocess.run([repo + "/.venv/bin/python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_session_a.py"], cwd=d + "/r", capture_output=True, text=True)
    print(mid, "exit", r.returncode, "|", [l for l in r.stdout.splitlines() if l.startswith("FAILED") or "passed" in l or "failed" in l][:4], flush=True)
    shutil.rmtree(d)
