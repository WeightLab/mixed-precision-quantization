"""Runs test_act_floor_twin against each mutant of act_floor_twin.py in mutations_act_floor_twin.json (NORMS 5.1).
Works on a copy in a temporary directory; the files here are not touched.

    python mutate_act_floor_twin.py > mutants_act_floor_twin.txt
"""

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("act_floor_twin.py", "test_act_floor_twin.py", "ggml_roundtrip.c")


def run(d):
    p = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "test_act_floor_twin"],
        cwd=d,
        capture_output=True,
        check=False,
        text=True,
    )
    failed = [
        ln.split()[1]
        for ln in p.stderr.splitlines()
        if ln.startswith(("FAIL:", "ERROR:"))
    ]
    return p.returncode, failed


muts = json.loads((HERE / "mutations_act_floor_twin.json").read_text())
print(
    f"# test_act_floor_twin against {len(muts)} mutants of act_floor_twin.py; date: "
    f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}"
)
caught = 0
with tempfile.TemporaryDirectory() as d:
    for f in FILES:
        shutil.copy(HERE / f, d)
    src = (HERE / "act_floor_twin.py").read_text()
    rc, failed = run(d)
    print(f"baseline (unmutated): exit {rc}, failing tests {failed}")
    assert rc == 0, "suite must be green before mutating"
    for m in muts:
        assert src.count(m["find"]) == 1, f"find string not unique: {m['name']}"
        (Path(d) / "act_floor_twin.py").write_text(src.replace(m["find"], m["replace"]))
        rc, failed = run(d)
        caught += rc != 0
        status = f"caught by {', '.join(failed)}" if rc else "SURVIVED"
        print(f"  {m['name']:55s} {status}")
    (Path(d) / "act_floor_twin.py").write_text(src)
    rc, _ = run(d)
    print(f"restored copy: exit {rc}")
print(f"{caught} of {len(muts)} mutants caught")
