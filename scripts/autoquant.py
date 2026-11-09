"""Session AQ (research/AUTOQUANT_PLAN.md): an automatic pipeline from a Hugging Face model to tuned GGUF files, on
Qwen3-1.7B; and, at placement step 2's VRAM budgets, those files against step 2's joint arms.

Pipeline: BF16 GGUF -> llama.cpp imatrix on a calibration set (C3: English, Catalan, code) -> llama.cpp's own mixes
(Q4_K_M, Q5_K_M, Q6_K) -> block-wise tuning of every linear (scripts/qat_blockwise.py, session M's settings) -> the tuned
blocks written into a copy of the file (scripts/qat_gguf.py; same size and layout).

The token-id sets are the qwen3-0.6b-base ones (data/qwen3-0.6b-base): ``tokcheck`` shows the Qwen3-1.7B tokenizer
encodes their decoded text to the same ids, row by row.

    python scripts/autoquant.py fetch                                     # the pinned snapshot; prints its path
    python scripts/autoquant.py tokcheck <out.json>                        # tokenizer equality (any machine)
    python scripts/autoquant.py texts <work dir>                           # calibration and evaluation texts
    python scripts/autoquant.py jobs <step-2 plan dir> <out dir>           # part A jobs for scripts/autoquant.sh
    python scripts/autoquant.py ngl <work dir> <out dir>                   # unit bytes and -ngl per budget (desktop)
    python scripts/autoquant.py bench-jobs <ngl.json> <out dir>            # part B: interleaved timing rounds
    python scripts/autoquant.py analyze <eval dir>                         # analysis_aq.json and .md
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prep_baselines import KNOWN_REVISIONS

MODEL = "Qwen/Qwen3-1.7B"
REVISION = KNOWN_REVISIONS[MODEL]
DATA_TAG = "qwen3-0.6b-base"
SRC_TOKENIZER = ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
CALIB = ("C3", "C1")  # imatrix texts: all 128 sequences
EVAL = (
    "C1p",
    "C2",
    "E1",
    "E2",
    "E3",
)  # KLD texts: the first 16 sequences, as placement step 2's C1p.txt and E1.txt
EVAL_SEQS = 16
N_LAYER = 28
LINEARS = (
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
)
BUDGETS = (0.5e9, 1.0e9)
MIXES = ("Q4_K_M", "Q5_K_M", "Q6_K")
TUNE_TYPES = ("Q4_K", "Q5_K", "Q6_K", "Q8_0")
# placement step 2's files rebuilt (results/desktop/placement/placement2b_plan): the uniform --pure baselines and the
# joint arms; name -> (output tensor type, types file)
STEP2 = [
    f"a_{k}_{b}_{g}"
    for k in ("eqkld", "eqtime")
    for b in ("Q5_K", "Q6_K")
    for g in ("0.5GB", "1.0GB")
] + ["a_base_Q5_K_0.5GB", "a_base_Q6_K_0.5GB"]
ROUNDS = 5


def files_a() -> list[str]:
    """Every file part A scores, in the order of the KLD jobs."""
    out = ["Q8_0"]
    out += [f"{m}-C3" for m in MIXES] + [f"{m}-C3-tuned" for m in MIXES]
    out += ["Q4_K_M-C1"] + [f"{m}-none" for m in MIXES]
    return out + STEP2


def jobs(step2_plan: Path, out: Path) -> list[str]:
    """Part A, in the order the runner executes it: the cheap and decisive parts first."""
    j = ["fetch", "convert", "texts", "tokcheck"]
    j += [f"base {t}" for t in EVAL]
    j += ["imatrix C3", "quant Q8_0 Q8_0 none"] + [
        f"quant {m}-C3 {m} C3" for m in MIXES
    ]
    for m in (
        MIXES
    ):  # tune, write, score at once so a failure leaves the earlier files whole
        j += [
            f"qat {m}-C3-tuned {m}-C3 C3",
            f"qatgguf {m}-C3-tuned {m}-C3",
            f"rmqat {m}-C3-tuned",
        ]
    j += ["imatrix C1", "quant Q4_K_M-C1 Q4_K_M C1"] + [
        f"quant {m}-none {m} none" for m in MIXES
    ]
    p2jobs = {
        ln.split()[1]: ln.split()
        for ln in (step2_plan / "jobs.txt").read_text().splitlines()
        if ln.startswith("quant ")
    }
    for name in STEP2:
        _, tag, otype, tfile = p2jobs[name]
        j.append(f"p2quant {tag} {otype} {tfile}")
    j += [f"kld {f} {t}" for t in EVAL for f in files_a()]
    j += ["kld Q8_0 C1p r2", "ngl"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobs_a.txt").write_text("\n".join(j) + "\n")
    return j


def unit_bytes(gguf_path: Path) -> dict[str, int]:
    """Bytes of each unit as placement step 2 counts VRAM: the seven linears of blk.i, and output.weight."""
    import gguf

    r = gguf.GGUFReader(str(gguf_path))
    out = {f"blk.{i}": 0 for i in range(N_LAYER)} | {"output": 0}
    lin = re.compile(r"^blk\.(\d+)\.(" + "|".join(LINEARS) + r")\.weight$")
    for t in r.tensors:
        if m := lin.match(t.name):
            out[f"blk.{m.group(1)}"] += int(t.n_bytes)
        elif t.name == "output.weight":
            out["output"] += int(t.n_bytes)
    if not out["output"]:
        raise ValueError(f"{gguf_path}: no output.weight")
    return out


def max_ngl(units: dict[str, int], budget: float) -> int:
    """Largest -ngl whose GPU units (the output and the last n - 1 layers) fit the budget; 0 if the output alone does not."""
    n = 0
    for m in range(1, N_LAYER + 2):
        k = min(N_LAYER, m - 1)
        gpu = units["output"] + sum(
            units[f"blk.{i}"] for i in range(N_LAYER - k, N_LAYER)
        )
        if gpu > budget:
            break
        n = m
    return n


def ngl(work: Path, out: Path) -> dict:
    res = {}
    for f in files_a():
        if f.endswith("-tuned"):
            continue  # same layout as its source
        p = work / f"aq_{f}.gguf"
        u = unit_bytes(p)
        res[f] = {"units": u, "file_bytes": p.stat().st_size} | {
            f"ngl_{b / 1e9:.1f}GB": max_ngl(u, b) for b in BUDGETS
        }
    (out / "ngl.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def bench_keys(ng: dict) -> list[tuple[str, str, int]]:
    """(file, budget tag, -ngl) for part B: llama.cpp's mixes (C3 imatrix; tuned files share their timing), and
    step 2's uniform baselines and joint arms at their own budget."""
    keys = []
    for g in ("0.5GB", "1.0GB"):
        for f in [f"{m}-C3" for m in MIXES] + [
            "a_base_Q5_K_0.5GB",
            "a_base_Q6_K_0.5GB",
        ]:
            keys.append((f, g, ng[f][f"ngl_{g}"]))
        for f in STEP2:
            if f.endswith(g) and not f.startswith("a_base"):
                keys.append((f, g, ng[f][f"ngl_{g}"]))
    return keys


def bench_jobs(ngl_path: Path, out: Path, rounds: int = ROUNDS) -> list[str]:
    """Rounds of every (file, budget) in turn, so a slow spell of the desktop falls on all of them (step 2's run 2c)."""
    keys = bench_keys(json.loads(ngl_path.read_text()))
    j = [
        f"bench {f} {f}_{g}_r{r} -ngl {n} -r 3"
        for r in range(rounds)
        for f, g, n in keys
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobs_b.txt").write_text("\n".join(j) + "\n")
    return j


def parse_kld(log: Path) -> float:
    m = re.findall(r"Mean\s+KLD:\s+([-0-9.eE+]+)", log.read_text(errors="replace"))
    if not m:
        raise ValueError(f"no Mean KLD in {log}")
    return float(m[-1])


def bench_ms(p: Path) -> float:
    """Median ms per token over the repetitions of one llama-bench jsonl."""
    rec = [json.loads(x) for x in p.read_text().splitlines() if x.strip()][-1]
    return 1e3 / statistics.median(rec["samples_ts"])


RATIOS = {
    # name: (numerator file, denominator file)
    "tuned / untuned, Q4_K_M": ("Q4_K_M-C3-tuned", "Q4_K_M-C3"),
    "tuned / untuned, Q5_K_M": ("Q5_K_M-C3-tuned", "Q5_K_M-C3"),
    "tuned / untuned, Q6_K": ("Q6_K-C3-tuned", "Q6_K-C3"),
    "imatrix C3 / none, Q4_K_M": ("Q4_K_M-C3", "Q4_K_M-none"),
    "imatrix C3 / none, Q5_K_M": ("Q5_K_M-C3", "Q5_K_M-none"),
    "imatrix C3 / none, Q6_K": ("Q6_K-C3", "Q6_K-none"),
    "imatrix C3 / C1, Q4_K_M": ("Q4_K_M-C3", "Q4_K_M-C1"),
    "Q4_K_M tuned / Q5_K_M untuned": ("Q4_K_M-C3-tuned", "Q5_K_M-C3"),
    "Q5_K_M tuned / Q6_K untuned": ("Q5_K_M-C3-tuned", "Q6_K-C3"),
}


def analyze(ev: Path) -> dict:
    kld = {}
    for f in files_a():
        for t in EVAL:
            p = ev / f"kld_{f}_{t}.log"
            if p.exists():
                kld.setdefault(f, {})[t] = parse_kld(p)
    res = {"kld": kld, "ratios": {}, "sizes": {}, "qat_files": {}, "timing": {}}
    for name, (a, b) in RATIOS.items():
        if a in kld and b in kld:
            res["ratios"][name] = {
                t: kld[a][t] / kld[b][t] for t in EVAL if t in kld[a] and t in kld[b]
            }
    ngp = ev / "ngl.json"
    if ngp.exists():
        ng = json.loads(ngp.read_text())
        res["sizes"] = {f: v["file_bytes"] for f, v in ng.items()}
        if list(ev.glob("bench_*_r0.jsonl")):
            res["timing"] = timing(ev, ng)
    for p in sorted(ev.glob("qat_*/qat_gguf.json")):
        rec = json.loads(p.read_text())
        res["qat_files"][p.parent.name.removeprefix("qat_")] = {
            k: rec[k]
            for k in (
                "bytes",
                "source_bytes",
                "same_layout",
                "linears_equal",
                "tensors_written",
            )
        }
    (ev / "analysis_aq.json").write_text(json.dumps(res, indent=1) + "\n")
    (ev / "analysis_aq.md").write_text(markdown(res))
    return res


def timing(ev: Path, ng: dict, rounds: int = ROUNDS) -> dict:
    """Per budget, each file's time over Q5_K_M-C3's at the same budget: the median over rounds of the ratio of the
    round's medians (a slow round slows every file of it); with the absolute median ms per token."""
    out = {}
    for f, g, n in bench_keys(ng):
        ratios, ms = [], []
        for r in range(rounds):
            p, q = (
                ev / f"bench_{f}_{g}_r{r}.jsonl",
                ev / f"bench_Q5_K_M-C3_{g}_r{r}.jsonl",
            )
            if p.exists() and q.exists():
                a, b = bench_ms(p), bench_ms(q)
                ratios.append(a / b)
                ms.append(a)
        if ratios:
            out.setdefault(g, {})[f] = {
                "ngl": n,
                "time_over_Q5_K_M": statistics.median(ratios),
                "ms": statistics.median(ms),
                "rounds": len(ratios),
            }
    return out


def markdown(res: dict) -> str:
    lines = [
        "# Session AQ analysis",
        "",
        "KLD(BF16 || file), llama-perplexity, positions 256-510 of 16 x 512 tokens.",
        "",
    ]
    lines += ["| file | " + " | ".join(EVAL) + " |", "|---|" + "---|" * len(EVAL)]
    for f, v in res["kld"].items():
        lines.append(
            f"| {f} | "
            + " | ".join(f"{v[t]:.6f}" if t in v else "" for t in EVAL)
            + " |"
        )
    lines += ["", "| ratio | " + " | ".join(EVAL) + " |", "|---|" + "---|" * len(EVAL)]
    for name, v in res["ratios"].items():
        lines.append(
            f"| {name} | "
            + " | ".join(f"{v[t]:.3f}" if t in v else "" for t in EVAL)
            + " |"
        )
    for g, v in res.get("timing", {}).items():
        lines += [
            "",
            f"Budget {g}: time over Q5_K_M-C3 at the same budget (median of {ROUNDS} interleaved rounds).",
            "",
        ]
        lines += [
            "| file | -ngl | ms/token | time / Q5_K_M-C3 | KLD C1p | KLD E1 |",
            "|---|---|---|---|---|---|",
        ]
        for f, x in v.items():
            k = res["kld"].get(f, {})
            lines.append(
                f"| {f} | {x['ngl']} | {x['ms']:.2f} | {x['time_over_Q5_K_M']:.3f} | "
                f"{k.get('C1p', float('nan')):.6f} | {k.get('E1', float('nan')):.6f} |"
            )
    return "\n".join(lines) + "\n"


def tokcheck(out: Path) -> dict:
    """Decode every row of the sets with the source tokenizer; encode the text with both; count rows that differ."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    from mpq import data

    tok = {
        "src": Tokenizer.from_file(
            hf_hub_download(
                SRC_TOKENIZER[0], "tokenizer.json", revision=SRC_TOKENIZER[1]
            )
        ),
        "new": Tokenizer.from_file(
            hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
        ),
    }
    res = {"source": list(SRC_TOKENIZER), "model": [MODEL, REVISION], "sets": {}}
    for s in ("C1", "C3", *EVAL):
        ids = data.load_set(s, DATA_TAG)
        differ = 0
        for row in ids:
            text = tok["src"].decode(row.tolist(), skip_special_tokens=False)
            a = tok["new"].encode(text, add_special_tokens=False).ids
            b = tok["src"].encode(text, add_special_tokens=False).ids
            differ += a != b
        res["sets"][s] = {"rows": int(ids.shape[0]), "rows_differ": int(differ)}
    res["all_equal"] = all(v["rows_differ"] == 0 for v in res["sets"].values())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def texts(work: Path) -> dict:
    """The HF decoding (Qwen3-1.7B tokenizer) of C3 and C1 (all rows: imatrix) and of the first EVAL_SEQS rows of each
    evaluation set (KLD), as mpq.baselines.llamacpp.write_imatrix_text writes them."""
    from transformers import AutoTokenizer

    from mpq import data
    from mpq.baselines import llamacpp as lc

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    res = {}
    for s in CALIB + EVAL:
        ids = data.load_set(s, DATA_TAG)
        if s in EVAL:
            ids = ids[:EVAL_SEQS]
        res[s] = lc.write_imatrix_text(ids, tok, str(work / f"{s}.txt"))
    return res


def main() -> None:
    cmd, *args = sys.argv[1:]
    if cmd == "fetch":
        from huggingface_hub import snapshot_download

        print(snapshot_download(MODEL, revision=REVISION))
    elif cmd == "tokcheck":
        r = tokcheck(Path(args[0]))
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["all_equal"] else 1)
    elif cmd == "texts":
        print(json.dumps(texts(Path(args[0]))))
    elif cmd == "jobs":
        print("\n".join(jobs(Path(args[0]), Path(args[1]))))
    elif cmd == "ngl":
        print(
            json.dumps(
                {
                    k: {x: y for x, y in v.items() if x != "units"}
                    for k, v in ngl(Path(args[0]), Path(args[1])).items()
                },
                indent=1,
            )
        )
    elif cmd == "bench-jobs":
        print(len(bench_jobs(Path(args[0]), Path(args[1]))), "jobs")
    elif cmd == "analyze":
        print(markdown(analyze(Path(args[0]))))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
