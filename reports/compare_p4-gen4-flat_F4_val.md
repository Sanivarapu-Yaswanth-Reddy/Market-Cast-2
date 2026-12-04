# Comparison on identical cells (F4 val)

Generated 2026-11-29T19:01:40 by `python -m marketcast eval compare`. Lower is better; change_pct < 0 means the model beats the reference. dm_p = Diebold-Mariano p-value on per-date mean losses (Newey-West, lag h+5). One fold and split only: not a gate result.

| model_id | reference_id | metric | h | cells | dates | model | reference | change_pct | dm_p | heldout_model | heldout_reference |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p4-gen4-flat-F4-s0 | p4-gen4-F4-s0 | qlike | 1 | 20265 | 41 | 0.3523 | 0.3442 | 2.352 | 1.596e-05 | 0.343 | 0.3347 |
| p4-gen4-flat-F4-s0 | p4-gen4-F4-s0 | qlike | 5 | 19959 | 41 | 0.2026 | 0.2 | 1.32 | 0.4762 | 0.2034 | 0.2012 |
| p4-gen4-flat-F4-s0 | p4-gen4-F4-s0 | qlike | 20 | 19428 | 41 | 0.1245 | 0.118 | 5.576 | 0.09737 | 0.1284 | 0.1234 |
| p4-gen4-flat-F4-s0 | p4-gen4-F4-s0 | crps | 1 | 20265 | 41 | 0.5166 | 0.5123 | 0.8341 | 0.3723 | 0.5094 | 0.5056 |
| p4-gen4-flat-F4-s0 | p4-gen4-F4-s0 | crps | 5 | 19959 | 41 | 0.6278 | 0.6193 | 1.376 | 0.2616 | 0.6184 | 0.6148 |
| p4-gen4-flat-F4-s0 | p4-gen4-F4-s0 | crps | 20 | 19428 | 41 | 0.6669 | 0.6807 | -2.024 | 0.4033 | 0.6601 | 0.6804 |
| p4-gen4-flat-F4-s0 | B0 | qlike | 1 | 20265 | 41 | 0.3523 | 0.4493 | -21.58 | 1.369e-40 | 0.343 | 0.437 |
| p4-gen4-flat-F4-s0 | B0 | qlike | 5 | 19959 | 41 | 0.2026 | 0.2981 | -32.04 | 3.904e-72 | 0.2034 | 0.298 |
| p4-gen4-flat-F4-s0 | B0 | qlike | 20 | 19428 | 41 | 0.1245 | 0.2269 | -45.12 | 1.404e-32 | 0.1284 | 0.2262 |
| p4-gen4-flat-F4-s0 | B0 | crps | 1 | 20265 | 41 | 0.5166 | 0.5162 | 0.06842 | 0.9259 | 0.5094 | 0.5103 |
| p4-gen4-flat-F4-s0 | B0 | crps | 5 | 19959 | 41 | 0.6278 | 0.6179 | 1.601 | 0.1268 | 0.6184 | 0.6131 |
| p4-gen4-flat-F4-s0 | B0 | crps | 20 | 19428 | 41 | 0.6669 | 0.6642 | 0.401 | 0.6131 | 0.6601 | 0.6598 |
