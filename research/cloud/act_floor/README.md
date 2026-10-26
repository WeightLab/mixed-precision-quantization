# Activation-quantization floor in llama.cpp's CPU KLD (cloud session, 2026-10-25)

Result and method: `ACT_FLOOR.md`; predictions and their outcomes: `PREDICTIONS.md`.

Moved here on 2026-10-26 from WeightLab/mantissa-compression, branch `cloud/act-floor`, folder
`side_quests/llamacpp_act_floor/`, where the cloud session wrote it because it had no access to this repository. The
eight commits were carried over with `git format-patch` / `git am`, which keeps each commit's author date (the date it
was written) and changes its hash. Original hashes, in order, for checking the prediction date (3.1 in NORMS.md) on
that branch, which is kept:

| original (mantissa-compression) | here | what |
|---|---|---|
| 832b4cc | aad14ed | predictions, before any run |
| 0db3255 | e14cf4b | dequantized-twin writer, tests, mutants |
| d60bad9 | 9d88fbc | mutants rerun on the formatted code |
| d201f33 | a0e86de | GGUFs, base logits, buffer types |
| b997018 | 81fadf9 | KLD of quantized files and twins |
| 44092f6 | f217b36 | imatrix runs, GGUF comparison |
| c5e9d78 | 46d853c | no-repack runs, outcomes, ACT_FLOOR.md |
| 8cbe1c7 | 8a6e033 | format |

The paths in `PREDICTIONS.md` and `ACT_FLOOR.md` that name the old location are left as written.
