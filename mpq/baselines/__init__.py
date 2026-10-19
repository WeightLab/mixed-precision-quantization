"""Baseline quantizers of round 1 (research/PLAN_ROUND1.md section 2 point 7).

- ``llamacpp``: llama.cpp k-quants / IQ types (pinned commit), imatrix, GGUF -> dequantized HF state dict.
- ``gptq``: own GPTQ (Algorithm 1 of arXiv 2210.17323) and the group-wise RTN it rounds with.
- ``hqq_wrap``: HQQ through the ``hqq`` package.
- ``awq_scale``: AWQ-style activation-aware scaled RTN (scale search only).
- ``rotate``: weight-only, offline Hadamard rotation (QuaRot-style) followed by RTN or GPTQ.
"""
