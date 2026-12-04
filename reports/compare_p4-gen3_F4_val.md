# Comparison on identical cells (F4 val)

Generated 2026-11-28T18:35:20 by `python -m marketcast eval compare`. Lower is better; change_pct < 0 means the model beats the reference. dm_p = Diebold-Mariano p-value on per-date mean losses (Newey-West, lag h+5). One fold and split only: not a gate result.

| model_id | reference_id | metric | h | cells | dates | model | reference | change_pct | dm_p | heldout_model | heldout_reference |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p4-gen3-F4-s0 | B0 | qlike | 1 | 20265 | 41 | 0.3427 | 0.4493 | -23.74 | 3.185e-46 | 0.3321 | 0.437 |
| p4-gen3-F4-s0 | B0 | qlike | 5 | 19959 | 41 | 0.201 | 0.2981 | -32.6 | 2.182e-44 | 0.2037 | 0.298 |
| p4-gen3-F4-s0 | B0 | qlike | 20 | 19428 | 41 | 0.1204 | 0.2269 | -46.94 | 8.604e-67 | 0.1286 | 0.2262 |
| p4-gen3-F4-s0 | B0 | crps | 1 | 20265 | 41 | 0.5233 | 0.5162 | 1.361 | 0.04399 | 0.5161 | 0.5103 |
| p4-gen3-F4-s0 | B0 | crps | 5 | 19959 | 41 | 0.6354 | 0.6179 | 2.829 | 0.04222 | 0.6282 | 0.6131 |
| p4-gen3-F4-s0 | B0 | crps | 20 | 19428 | 41 | 0.678 | 0.6642 | 2.067 | 0.1777 | 0.6739 | 0.6598 |
| p4-gen3-F4-s0 | B5 | qlike | 1 | 20265 | 41 | 0.3427 | 0.3446 | -0.5616 | 0.4066 | 0.3321 | 0.3315 |
| p4-gen3-F4-s0 | B5 | qlike | 5 | 19959 | 41 | 0.201 | 0.2113 | -4.892 | 0.0302 | 0.2037 | 0.2094 |
| p4-gen3-F4-s0 | B5 | qlike | 20 | 19428 | 41 | 0.1204 | 0.1629 | -26.09 | 3.859e-08 | 0.1286 | 0.1752 |
| p4-gen3-F4-s0 | B5 | crps | 1 | 20265 | 41 | 0.5233 | 0.508 | 2.999 | 0.002041 | 0.5161 | 0.5016 |
| p4-gen3-F4-s0 | B5 | crps | 5 | 19959 | 41 | 0.6354 | 0.614 | 3.481 | 0.08852 | 0.6282 | 0.608 |
| p4-gen3-F4-s0 | B5 | crps | 20 | 19428 | 41 | 0.678 | 0.7022 | -3.454 | 0.3004 | 0.6739 | 0.7072 |
| p4-gen3-F4-s0 | p3-det-F4-s0 | qlike | 1 | 20265 | 41 | 0.3427 | 0.3454 | -0.8057 | 0.05345 | 0.3321 | 0.333 |
| p4-gen3-F4-s0 | p3-det-F4-s0 | qlike | 5 | 19959 | 41 | 0.201 | 0.1995 | 0.7458 | 0.132 | 0.2037 | 0.2012 |
| p4-gen3-F4-s0 | p3-det-F4-s0 | qlike | 20 | 19428 | 41 | 0.1204 | 0.1173 | 2.684 | 0.001924 | 0.1286 | 0.123 |
