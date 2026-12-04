# Comparison on identical cells (F4 val)

Generated 2026-11-29T17:28:28 by `python -m marketcast eval compare`. Lower is better; change_pct < 0 means the model beats the reference. dm_p = Diebold-Mariano p-value on per-date mean losses (Newey-West, lag h+5). One fold and split only: not a gate result.

| model_id | reference_id | metric | h | cells | dates | model | reference | change_pct | dm_p | heldout_model | heldout_reference |
|---|---|---|---|---|---|---|---|---|---|---|---|
| b6-tft-F4-s0 | B5 | qlike | 1 | 20265 | 41 | 0.3516 | 0.3446 | 2.026 | 0.04325 | 0.3378 | 0.3315 |
| b6-tft-F4-s0 | B5 | qlike | 5 | 19959 | 41 | 0.2077 | 0.2113 | -1.682 | 0.6778 | 0.2071 | 0.2094 |
| b6-tft-F4-s0 | B5 | qlike | 20 | 19428 | 41 | 0.1259 | 0.1629 | -22.73 | 1.778e-05 | 0.1331 | 0.1752 |
| b6-tft-F4-s0 | B5 | crps | 1 | 20265 | 41 | 0.5137 | 0.508 | 1.127 | 0.001832 | 0.5055 | 0.5016 |
| b6-tft-F4-s0 | B5 | crps | 5 | 19959 | 41 | 0.6118 | 0.614 | -0.356 | 0.7517 | 0.6065 | 0.608 |
| b6-tft-F4-s0 | B5 | crps | 20 | 19428 | 41 | 0.6501 | 0.7022 | -7.427 | 0.001403 | 0.6469 | 0.7072 |
| b6-tft-F4-s0 | p4-gen4-F4-s0 | qlike | 1 | 20265 | 41 | 0.3516 | 0.3442 | 2.133 | 0.008771 | 0.3378 | 0.3347 |
| b6-tft-F4-s0 | p4-gen4-F4-s0 | qlike | 5 | 19959 | 41 | 0.2077 | 0.2 | 3.885 | 0.1035 | 0.2071 | 0.2012 |
| b6-tft-F4-s0 | p4-gen4-F4-s0 | qlike | 20 | 19428 | 41 | 0.1259 | 0.118 | 6.72 | 0.006033 | 0.1331 | 0.1234 |
| b6-tft-F4-s0 | p4-gen4-F4-s0 | crps | 1 | 20265 | 41 | 0.5137 | 0.5123 | 0.2799 | 0.7436 | 0.5055 | 0.5056 |
| b6-tft-F4-s0 | p4-gen4-F4-s0 | crps | 5 | 19959 | 41 | 0.6118 | 0.6193 | -1.203 | 0.3747 | 0.6065 | 0.6148 |
| b6-tft-F4-s0 | p4-gen4-F4-s0 | crps | 20 | 19428 | 41 | 0.6501 | 0.6807 | -4.497 | 0.05387 | 0.6469 | 0.6804 |
