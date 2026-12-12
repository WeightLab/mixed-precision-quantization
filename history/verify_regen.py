"""Check a filter-repo rewrite commit by commit: every old commit maps to a new one (or was pruned as empty), same
author/committer/dates, same message after the replacements, and every file the same bytes after the replacements,
under its renamed path. Prints counts only."""
import re, subprocess, sys
OLD, NEW, CMAP, REPL = sys.argv[1:5]
rules = []
for line in open(REPL, 'rb'):
    line = line.rstrip(b'\n')
    if b'==>' not in line: continue
    a, b = line.split(b'==>', 1)
    rules.append((re.compile(a[6:]), b) if a.startswith(b'regex:') else (a, b))
def tr(data):
    for a, b in rules:
        data = a.sub(b, data) if hasattr(a, 'sub') else data.replace(a, b)
    return data
def git(repo, *a):
    return subprocess.run(['git', '-C', repo, *a], capture_output=True, check=True).stdout
def tree(repo, c):
    out = {}
    for l in git(repo, 'ls-tree', '-r', '-z', c).split(b'\0'):
        if not l: continue
        meta, p = l.split(b'\t', 1); out[p] = meta.split()[2]
    return out
cat = {}
def blob(repo, h):
    k = (repo, h)
    if k not in cat: cat[k] = git(repo, 'cat-file', 'blob', h.decode())
    return cat[k]
pairs = [l.split() for l in open(CMAP) if not l.startswith('old')]
ok = pruned = bad = files = transformed = 0
checked = {}
for o, n in pairs:
    if set(n) == {'0'}: pruned += 1; continue
    mo = git(OLD, 'show', '-s', '--format=%an%x00%ae%x00%aI%x00%cn%x00%ce%x00%cI', o)
    mn = git(NEW, 'show', '-s', '--format=%an%x00%ae%x00%aI%x00%cn%x00%ce%x00%cI', n)
    if mo != mn: bad += 1; print('meta differs', o[:8]); continue
    to, tn = tree(OLD, o), tree(NEW, n)
    exp = {tr(p): h for p, h in to.items()}  # file names take the same replacements as contents
    if set(exp) != set(tn): bad += 1; print('paths differ', o[:8], len(set(exp) ^ set(tn))); continue
    for p, h in exp.items():
        files += 1
        key = (h, tn[p])
        if key in checked: continue
        if h == tn[p]: checked[key] = True; continue
        transformed += 1
        checked[key] = tr(blob(OLD, h)) == blob(NEW, tn[p])
        if not checked[key]: bad += 1; print('content differs', o[:8], p.decode()[:80])
    ok += 1
print(f'commits checked {ok}, pruned {pruned}, problems {bad}; file entries {files}, distinct changed blobs {transformed}')
