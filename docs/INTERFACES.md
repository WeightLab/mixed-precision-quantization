# Interfaces between the round-1 tools (2026-10-19)

*Historical (noted 2026-12-12): the round-1 contract as written; later changes (7-bit tiers, k-quant types) are in the
code, not here.*

The tools of `research/PLAN_ROUND1.md` track A/B are written in parallel by several agents. This file fixes what they share
so the parts fit. Change it only together with every user of the changed part.

## Environment
- Python: `.venv/bin/python` in the repo root (torch CPU, transformers 5.17.0, safetensors, numpy, scipy, datasets, gguf,
  diptest, pytest, ruff). Run tests with `.venv/bin/python -m pytest tests/`.
- Machine: development box, 4 cores, **about 2.7 GB of free RAM shared by everyone**. Any process expected to use more than
  ~400 MB runs under the shared lock: `flock /tmp/mpq_heavy.lock <command>`. Development and tests use
  **HuggingFaceTB/SmolLM2-135M** (fp32 ≈ 540 MB); Qwen3-0.6B-Base runs are done by the coordinator, one at a time.
- Hugging Face cache: the default (`~/.cache/huggingface`). Pin model revisions by commit hash in code and record them.

## Layout
- `mpq/` package (one module per tool, below); `tests/` (pytest; every test file lists, in its docstring, the mutant(s)
  that make it fail, and `tests/MUTANTS.md` records each mutant run: mutant, test, observed failure); `scripts/` (command
  line entry points); `data/` (token-id sets, small; `data/raw/` ignored by git); `results/<machine>/<task>/` (every
  output, with `env_info.json`: date, git commit, command line, machine, library versions; logs via `tee`).
- No local paths or user names in committed files (NORMS 7.3); no commits by agents: the coordinator reviews and commits.

## Names and shapes
- A **matrix** is named by its module path without `.weight`, e.g. `model.layers.3.mlp.down_proj`. Linear weights are
  `[out_features, in_features]` (PyTorch layout). The embedding is `model.embed_tokens` (tied with the output head in both
  dev models).
- **Units** inside a matrix: `row` (output index), `col` (input index), `hidden` (MLP hidden unit j = row j of gate_proj and
  up_proj and column j of down_proj), `kvgroup` (a KV head and its query heads, across q/k/v rows and o columns). A unit id is
  `(matrix_or_layer, kind, index)`.
- **Quantization plan**: `dict[matrix_name -> spec]`, spec = `{"bits": int (2,3,4,8 or 16 = unchanged), "group": int,
  "maps": optional {kind: int array of bits per unit}}`. `mpq.quant.apply_plan(state_dict, plan) -> state_dict` returns
  dequantized fp32 tensors (what the harness evaluates). `mpq.pack.write(path, state_dict, plan)` writes the byte-exact
  container; `mpq.bpw.measure(path, n_nonemb, n_total)` reads bytes on disk.
- RTN: asymmetric, groups of `group` consecutive weights along the **input** dimension, fp16 scale and b-bit zero per group.
  Expected bpw for g128: b + (16 + b)/128 (2 → 2.140625, 3 → 3.1484375, 4 → 4.15625, 8 → 8.1875).

## Data
- `data/<set>.npy`: int32 `[n_seq, 512]` token ids for the tokenizer named in `data/manifest.json` (sources, revisions,
  offsets or article ids, sha256 of every file). Sets: C1, C1p (WikiText-2 raw train, disjoint windows), C2 (Catalan
  Wikipedia), E1 (WikiText-2 raw test), E2 (Catalan, disjoint articles), E3 (CPython stdlib code). 128 × 512 each (E3 64).
  One manifest per tokenizer (`data/<tokenizer-tag>/...` if both dev and Qwen tokenizers are needed).

## Evaluation
- `mpq.eval.evaluate(model_ref, model_q, ids, *, batch=1) -> dict` with per-token arrays `kl` (float32, nats), `flip`
  (bool), `dce` (float32), and per-sequence means; first position of each sequence not scored. The reference may be a live
  model or a reference store (`mpq.eval.RefStore`, full fp16 log-probs per sequence on disk, for when two models do not fit
  in RAM). `mpq.eval.paired_bootstrap(a_seq, b_seq, n=2000, seed=0)` returns mean difference, ratio of means, and 95% CIs.
- Proxies: `mpq.proxies` writes `results/<machine>/proxies/<model-tag>/<proxy>_<calib>.json`: `{matrix: {"b2": s, "b3": s,
  "b4": s, "params": n, "units": {kind: [s per unit at b3]}}}` plus the Hessian files it used (`H/<matrix>.npy`, fp32, input
  side, `X^T X / n_tokens`), which track B reads.

## As built (2026-10-19, T3/T4/T6)
- Bit widths {2,3,4,5,6,8} and 16; 16 is stored as bf16 (`pack.write` raises if a value is not exactly bf16).
- Tier map: ceil(log2(number of tiers)) bits per unit, charged identically by the allocator.
- RTN scale: fp16, range always includes 0, chosen so requantizing is idempotent; where no fp16 scale allows both ends
  within s/2, the group maximum may err by more (measured up to 0.636 s at 8 bits; `mpq/quant.py` docstring).
- Column tiers end with a partial group per row, so their bpw is slightly above b + (16+b)/128; the reported bpw is
  always the container's measured size.
- `bpw.measure(path, n_nonemb=None, n_total=None, emb_names=...)`; header counted as non-embedding. `gguf_bpw` counts
  tensor bytes only (the GGUF header carries the tokenizer) and needs the shared lock (~730 MB).
