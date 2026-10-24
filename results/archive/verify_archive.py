"""Verify the archive member by member: sha256 of each member read from the xz stream against the two indexes.
Members carry a desktop/work/ prefix on every path (tar --transform applied to all members); paths are compared
with that prefix removed."""
import hashlib, sys, tarfile
A = "<archive dir>"
def norm(p):
    while p.startswith("desktop/work/"):
        p = p[len("desktop/work/") :]
    return p


want = {}
for name, prefix in (("devbox_index.tsv", "devbox/"), ("desktop_index.tsv", "")):  # the desktop copy of the dev box index has no devbox/ prefix
    for line in open(f"{A}/{name}"):
        f = line.rstrip("\n").split("\t")
        if f[0] == "bytes":
            continue
        want[norm(prefix + f[2])] = (int(f[0]), f[1], name)
seen, bad, extra = {}, [], []
with tarfile.open(f"{A}/mpq_raw_2026-10-24.tar.xz", "r|xz") as t:
    for m in t:
        if not m.isfile():
            continue
        h = hashlib.sha256()
        fh = t.extractfile(m)
        while b := fh.read(1 << 22):
            h.update(b)
        k = norm(m.name)
        if k not in want:
            extra.append(m.name)
            continue
        size, sha, _ = want[k]
        seen[k] = 1
        if m.size != size or h.hexdigest() != sha:
            bad.append(m.name)
missing = [k for k in want if k not in seen]
by = {}
for k in seen:
    by[want[k][2]] = by.get(want[k][2], 0) + 1
print("indexed", len(want), "matched", len(seen), "by index", by)
print("mismatched", len(bad), bad[:20])
print("missing", len(missing), missing[:20])
print("not in an index", len(extra), extra[:20])
sys.exit(1 if bad or missing else 0)
