# QAT run 4 analysis

From `scripts/analyze_qat_run4.py`; KLD in `src/`, `Q6_gguf/`, `Q8_gguf/` (`h2_kld.json`).

| ratio (llama.cpp mean KLD, positions 256-510) | C1p | C2 | E1 | E2 | E3 |
|---|---|---|---|---|---|
| Q6: tuned_over_untuned | 0.818 | 0.794 | 0.810 | 0.787 | 0.820 |
| Q6: tuned_over_llama_same_size | 0.639 | 0.602 | 0.643 | 0.608 | 0.691 |
| Q6: untuned_over_llama_same_size | 0.781 | 0.758 | 0.793 | 0.773 | 0.842 |
| Q6: tuned_over_llama_Q8_0 | 4.133 | 3.649 | 3.972 | 3.527 | 4.472 |
| Q6: untuned_over_llama_Q8_0 | 5.053 | 4.594 | 4.905 | 4.483 | 5.451 |
| Q8: tuned_over_untuned | 0.972 | 0.887 | 0.922 | 0.900 | 0.986 |
| Q8: tuned_over_llama_same_size | 0.890 | 0.779 | 0.832 | 0.767 | 0.962 |
| Q8: untuned_over_llama_same_size | 0.916 | 0.878 | 0.902 | 0.852 | 0.975 |
| Q8: tuned_over_llama_Q8_0 | 0.890 | 0.779 | 0.832 | 0.767 | 0.962 |
| Q8: untuned_over_llama_Q8_0 | 0.916 | 0.878 | 0.902 | 0.852 | 0.975 |
