"""Analysis of the act-floor GPU runs (PREDICTIONS.md § Act-floor GPU predictions, § sum-term test): mean KLD of each
pure file and of its dequantized F32 twin, on the desktop's GPU (CUDA) and CPU, each against the F32-twin base of the
same back-end; the gap (file - twin) next to the cloud CPU's (research/cloud/act_floor/summary.json); and, from
``sum_test/``, the Q4_K/Q5_K min-term patched builds. llama.cpp KLD over the second half of each 512-token chunk.
Writes ``analysis.{json,md}`` in ``--dir``.

    python scripts/analyze_act_floor_gpu.py --dir results/desktop/act_floor_gpu
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TYPES = ("Q8_0", "Q6_K", "Q5_K_S", "Q4_K_S")
BACKENDS = ("gpu", "cpu")
MODES = (1, 2)
CLOUD = Path("research/cloud/act_floor/summary.json")


def mean_kld(p: Path) -> float | None:
    """Mean KLD of a llama-perplexity log, or None if the log is missing or the run did not exit 0."""
    if not p.exists():
        return None
    t = p.read_text(errors="replace")
    if not re.search(r"^exit: 0$", t, re.MULTILINE):
        return None
    m = re.search(r"Mean\s+KLD:\s*(-?[\d.]+)", t)
    return float(m.group(1)) if m else None


def analyse(d: Path, cloud: dict | None = None) -> dict:
    L = d / "logs"
    A: dict = {"backends": {}, "control": {}}
    for be in BACKENDS:
        rows = {}
        for t in TYPES:
            q, tw = mean_kld(L / f"kld_{t}_{be}.txt"), mean_kld(L / f"kld_{t}_twin_{be}.txt")
            rows[t] = {"file": q, "twin": tw, "gap": None if q is None or tw is None else q - tw}
        A["backends"][be] = {"BF16": mean_kld(L / f"kld_BF16_{be}.txt"), "types": rows}
    A["control"]["gpu_f32_vs_cpu_base"] = mean_kld(L / "kld_F32_vs_cpu_base_gpu.txt")
    if cloud is not None:
        A["cloud_cpu_gap"] = cloud
    S = d / "sum_test" / "logs"
    if S.exists():
        gpu = A["backends"]["gpu"]["types"]
        A["sum_test"] = {}
        for m in MODES:
            r = {}
            for t in TYPES:
                q = mean_kld(S / f"kld_{t}_m{m}.txt")
                tw = gpu[t]["twin"]
                r[t] = {"file": q, "gap": None if q is None or tw is None else q - tw}
            A["sum_test"][f"mode{m}"] = r
    return A


def load_cloud(root: Path) -> dict[str, float]:
    p = root / CLOUD
    if not p.exists():
        return {}
    s = json.loads(p.read_text())
    return {t: s[t]["difference"] for t in TYPES if t in s}


def fmt(x: float | None) -> str:
    return "-" if x is None else f"{x:.6f}"


def report(A: dict) -> str:
    g, c = A["backends"]["gpu"]["types"], A["backends"]["cpu"]["types"]
    cl = A.get("cloud_cpu_gap", {})
    out = [
        "# Act-floor GPU analysis",
        "",
        "From `scripts/analyze_act_floor_gpu.py`; logs in `logs/` (and `sum_test/logs/`). Mean KLD against the F32-twin",
        "base of the same back-end; gap = file - twin.",
        "",
        "| type | GPU file | GPU twin | GPU gap | desktop CPU file | CPU twin | CPU gap | cloud CPU gap |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in TYPES:
        out.append(
            f"| {t} | {fmt(g[t]['file'])} | {fmt(g[t]['twin'])} | {fmt(g[t]['gap'])} | {fmt(c[t]['file'])} | "
            f"{fmt(c[t]['twin'])} | {fmt(c[t]['gap'])} | {fmt(cl.get(t))} |"
        )
    out += [
        "",
        (
            f"BF16 file: GPU {fmt(A['backends']['gpu']['BF16'])}, desktop CPU {fmt(A['backends']['cpu']['BF16'])}. "
            f"Control, GPU F32 twin against the CPU base: {fmt(A['control']['gpu_f32_vs_cpu_base'])}."
        ),
    ]
    if "sum_test" in A:
        out += [
            "",
            "Sum-term test (GPU; gap against the unpatched GPU twin): mode 0 is the unpatched build above, mode 1 the",
            "exact sum of the q8_1 values in the Q4_K/Q5_K min term, mode 2 that sum rounded to fp16.",
            "",
            "| type | mode 0 file | mode 0 gap | mode 1 file | mode 1 gap | mode 2 file | mode 2 gap |",
            "|---|---|---|---|---|---|---|",
        ]
        s1, s2 = A["sum_test"]["mode1"], A["sum_test"]["mode2"]
        for t in TYPES:
            out.append(
                f"| {t} | {fmt(g[t]['file'])} | {fmt(g[t]['gap'])} | {fmt(s1[t]['file'])} | {fmt(s1[t]['gap'])} | "
                f"{fmt(s2[t]['file'])} | {fmt(s2[t]['gap'])} |"
            )
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default="results/desktop/act_floor_gpu")
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    d = Path(a.dir)
    A = analyse(d, load_cloud(Path(a.root)))
    (d / "analysis.json").write_text(json.dumps(A, indent=1) + "\n")
    md = report(A)
    (d / "analysis.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
