# Literature check: first-token sensitivity and per-matrix bit allocation (2026-10-23)

Search made by a Claude Code subagent on 2026-10-23 (arXiv HTML full texts through a fetch tool; not every paper read
end to end). "Verified" = the cited section was read; others are marked. Context: `RESULTS.md` § Session H.

## Per-layer / per-matrix allocation

- EvoPress (Sieberling et al., arXiv:2410.14649), verified: per-layer GPTQ widths searched with KL to the base model on
  ~64K tokens. Sec. 1: "error monotonicity does not hold generally for LLM compression"; lower sums of per-layer
  errors can perform worse (a caveat for our additive MILP). Scored positions not found.
- HIGGS (Malinovskii et al., arXiv:2411.17525), verified: per-layer allocation as a budgeted sum of errors (Sec. 5,
  CP-SAT); sensitivities from perplexity under injected noise (Alg. 3, App. B.2). Scored positions not stated.
- SliM-LLM (Huang et al., arXiv:2405.14917), verified: mixed precision per group inside a layer; Hessian salience
  (Def. 3.1). No evaluation pitfalls discussed.

## First-token outliers and quantization

- Massive Activations (Sun et al., arXiv:2402.17762), verified: huge activations on the starting token and first
  delimiters (Sec. 2.2, Fig. 1), appearing abruptly in an early layer (layer 2 of LLaMA2-7B, Sec. 2.1, Fig. 4);
  linked to attention sinks (Sec. 4).
- The Super Weight (Yu et al., arXiv:2411.07191), verified: "always found in the mlp.down_proj weight, always in an
  early layer" (Table 2: Llama-7B layer 2, Llama2-7B and Mistral-7B layer 1); produces the first-token super
  activation (Sec. 3.1); keeping that one scalar in FP16 under RTN helps (Sec. 4.2, Fig. 7). Qwen not tested.
- PrefixQuant (Chen et al., arXiv:2410.05265), verified: "the initial token is an outlier across almost all models"
  (Sec. 4.1); 2 tokens of 2048 hold 94.7% of 4-bit per-token activation error in Llama-2-7B (Fig. 1). Activation
  quantization.
- Activation spikes in GLU LLMs (Yang et al., arXiv:2405.14428), verified: spikes in down_proj inputs of early and
  late layers on BOS and first delimiters (Sec. 3); quantizing the top-4 spike modules takes LLaMA-2-7B perplexity
  7.37 → 11.77 (Table 1).
- IntactKV (Liu et al., arXiv:2403.01241), verified: lossless KV of pivot tokens (BOS, early punctuation) lowers error
  (Sec. 2.2, Fig. 2).
- KVQuant (Hooper et al., arXiv:2401.18079), verified: "disproportionately sensitive to quantization error in the
  first token" (Sec. 3.5); first token in fp16 at 2 bits, Llama-2-13B perplexity 23.34 → 9.59 (App. K, Table 13).
- StreamingLLM (Xiao et al., arXiv:2309.17453) and KVSink (arXiv:2508.04257): abstract only.

## Evaluation

- Accuracy is Not All You Need (Dutta et al., arXiv:2407.09141), verified: KL and flips over perplexity; nothing on
  positions.
- Rethinking Perplexity (Cheng et al., arXiv:2602.04099), verified: window length moves perplexity 57-62% (Sec. 2.1);
  no per-position breakdown.
- We found no paper that reports per-position KL for weight-only quantization with position 0 dominating the mean, or
  that warns that averaging over all positions inflates mixed-precision allocations. The reason llama-perplexity scores
  the second half of each chunk was not checked against its source.

## Bearing on our work (hypotheses)

- The first-token sensitivity is known for activations and KV caches; for weight-only allocations it would follow from
  the super-weight result if the matrices that fix our position 0 are early-layer down_proj (tested by
  `scripts/pos0_sensitivity.py`).
- Our single-matrix costs are additive; EvoPress reports that such sums can mis-rank compressed models.
