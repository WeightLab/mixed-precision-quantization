"""Table of the act-floor runs (2026-10-25, ACT_FLOOR.md) from logs/kld_*.txt: mean KLD of each
quantized file and of its dequantized twin against the F32-twin base, their difference
(quantized - twin) and ratio (quantized / twin). Writes summary.json; the table goes to stdout.

python parse_act_floor.py > summary.txt
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TYPES = ("Q8_0", "Q6_K", "Q5_K_S", "Q4_K_S")
KEYS = ("Mean PPL(Q)", "Mean KLD", "Median KLD", "Same top p")
SUFFIX = ""  # set by main for the imatrix variants


def parse(name):
    p = HERE / "logs" / f"kld_{name}.txt"
    if not p.exists():
        return None
    text = p.read_text()
    m = re.search(r"^exit: (\d+)", text, re.MULTILINE)
    out = {"log": f"logs/{p.name}", "exit": int(m.group(1)) if m else None}
    m = re.search(r"computing over (\d+) chunks, n_ctx=(\d+)", text)
    out["chunks"], out["n_ctx"] = (
        (int(m.group(1)), int(m.group(2))) if m else (None, None)
    )
    for k in KEYS:
        m = re.search(
            re.escape(k).replace(r"\ ", r"\s+")
            + r"\s*:\s*(-?[\d.]+)(?:\s*±\s*([\d.]+))?",
            text,
        )
        if m:
            out[k] = [float(m.group(1)), float(m.group(2)) if m.group(2) else None]
    return out


def table(variants, show_bf16=True):
    res = {"BF16": parse("BF16")}
    print(
        "| type | quantized mean KLD | twin mean KLD | quantized - twin | quantized / twin | quantized same top p | twin same top p | logs |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for t in variants:
        q, w = parse(t), parse(f"{t}_twin")
        res[t] = {"quantized": q, "twin": w}
        if not (q and w and q["exit"] == 0 and w["exit"] == 0):
            print(
                f"| {t} | {'done' if q else 'not run'} | {'done' if w else 'not run'} | | | | | |"
            )
            continue
        a, b = q["Mean KLD"][0], w["Mean KLD"][0]
        res[t]["difference"], res[t]["ratio"] = a - b, a / b
        print(
            f"| {t} | {a:.6f} ± {q['Mean KLD'][1]:.6f} | {b:.6f} ± {w['Mean KLD'][1]:.6f} | "
            f"{a - b:.6f} | {a / b:.3f} | {q['Same top p'][0]:.3f}% | {w['Same top p'][0]:.3f}% | "
            f"{q['log']}, {w['log']} |"
        )
    r = res["BF16"]
    if r and show_bf16:
        print(
            f"\nBF16 file (activations rounded to BF16, weights exact): mean KLD "
            f"{r['Mean KLD'][0]:.6f} ± {r['Mean KLD'][1]:.6f}, same top p {r['Same top p'][0]:.3f}% ({r['log']})"
        )
    return res


print(
    "# summary.json; mean KLD against the F32 twin of the BF16 file, -c 512, 40 chunks, f32 caches, -fa off"
)
res = table(TYPES)
imat = [t + "_imatrix" for t in ("Q8_0", "Q4_K_S") if parse(t + "_imatrix")]
if imat:
    print("\n## with an imatrix (128 x 512 tokens of wikitext-2 train)")
    res["imatrix"] = table(imat, show_bf16=False)
nr = [t for t in TYPES if parse(f"{t}_norepack")]
if nr:
    print(
        "\n## generic CPU kernels (-nr, weights not repacked into the AMX buffer); not in the brief"
    )
    print(
        "| type | quantized, -nr | quantized, AMX (default) | twin | -nr - twin | -nr / twin | log |"
    )
    print("|---|---|---|---|---|---|---|")
    res["norepack"] = {}
    for t in nr:
        g, q, w = parse(f"{t}_norepack"), parse(t), parse(f"{t}_twin")
        if g["exit"] != 0 or "Mean KLD" not in g:
            print(f"| {t} | incomplete (exit {g['exit']}) | | | | | {g['log']} |")
            continue
        a_, q_, w_ = g["Mean KLD"][0], q["Mean KLD"][0], w["Mean KLD"][0]
        res["norepack"][t] = {"run": g, "difference": a_ - w_, "ratio": a_ / w_}
        print(
            f"| {t} | {a_:.6f} ± {g['Mean KLD'][1]:.6f} | {q_:.6f} | {w_:.6f} | {a_ - w_:.6f} | "
            f"{a_ / w_:.3f} | {g['log']} |"
        )
(HERE / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
