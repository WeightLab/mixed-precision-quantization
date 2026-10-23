# Session S: a second model (SmolLM2-360M), 2026-10-23

Question: which findings on Qwen3-0.6B-Base carry over to a model of another family? The answer decides whether
fine-tuning the Qwen3 allocation is worth more resources (`research/REVIEW_2026-10-23.md` § 2, rule 7). Written
before any run; predictions in `PREDICTIONS.md` § Session S.

## Model and data

- `HuggingFaceTB/SmolLM2-360M` at f8027fd0eaeea54caa13c31d31b9fdc459c38b49: Llama architecture, 32 layers, hidden
  960, 224 linears (314,572,800 linear weights, from the shapes), tied embedding 49152 × 960. It fits the desktop
  GTX 1050 Ti in fp32 with the cached reference (RESULTS.md § GPU validation). Qwen3-1.7B does not (6.9 GB in fp32).
- Probe sets C1p[:16] and C2[:16] × 512 tokens of the `smollm2-135m` data tag: SmolLM2-360M's tokenizer files are
  byte-identical to SmolLM2-135M's (same git blob hashes on the Hub for tokenizer.json, vocab.json, merges.txt,
  tokenizer_config.json, special_tokens_map.json, checked 2026-10-23).
- 960 is not a multiple of 128: the last RTN group of each row has 64 weights; sizes count the exact number of groups.
- idx8 sizes: per-matrix estimates without a measured file (`results/devbox/idx8_sizes/smollm2-360m.json`, 10.78
  bits per weight); on Qwen3 the same estimate was within 0.01 bits per weight of the measurement.

## Design (`scripts/session_s.py`), all on positions 1-510, embedding RTN 8 in every arm

| phase | stages | evaluations | what it tests |
|---|---|---|---|
| 1 | `u`, `singles` | base, uniform RTN 4-8, 224 × RTN 4, 5, 6, 8 singles | position 0 share; which matrices hold position 0; concentration of costs; additivity on uniform arms |
| 2 | `plan`, `alloc` | about 10 arms and a random control | measured allocation / uniform at the same size, raw and idx8 exact tier |

Phase 2's predictions are written from phase 1's plan, before phase 2 runs, as in sessions C-G.

What would count as carrying over: SS-3 (concentration) and a phase-2 allocation at 5-6 bits per weight with the idx8
exact tier at most 0.85 of uniform (Qwen3: 0.78-0.81). If neither holds, the allocation result is model-specific and
the next step is not more Qwen3 tuning.

Not tested here: llama.cpp k-quant tiers and GGUF files (SmolLM2's 960-column matrices are not multiples of 256, so
llama.cpp falls back to other types for many tensors; a separate question).
