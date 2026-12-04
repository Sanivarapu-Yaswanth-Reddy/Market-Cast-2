# Comparison on identical cells (F4 val)

Generated 2026-11-27T20:57:14 by `python -m marketcast eval compare`. Lower is better; change_pct < 0 means the model beats the reference. dm_p = Diebold-Mariano p-value on per-date mean losses (Newey-West, lag h+5). One fold and split only: not a gate result.

| model_id | reference_id | metric | h | cells | dates | model | reference | change_pct | dm_p | heldout_model | heldout_reference |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p3-det-F4-s0 | B0 | qlike | 1 | 101235 | 205 | 0.3783 | 0.4833 | -21.72 | 4.866e-74 | 0.3714 | 0.4794 |
| p3-det-F4-s0 | B0 | qlike | 5 | 99725 | 205 | 0.1972 | 0.2987 | -33.98 | 1.096e-39 | 0.2 | 0.2982 |
| p3-det-F4-s0 | B0 | qlike | 20 | 97072 | 205 | 0.118 | 0.2271 | -48.04 | 3.326e-37 | 0.1228 | 0.2235 |
| p3-det-F4-s0 | B5 | qlike | 1 | 101235 | 205 | 0.3783 | 0.3822 | -1.005 | 0.2472 | 0.3714 | 0.3757 |
| p3-det-F4-s0 | B5 | qlike | 5 | 99725 | 205 | 0.1972 | 0.21 | -6.079 | 0.0002444 | 0.2 | 0.2119 |
| p3-det-F4-s0 | B5 | qlike | 20 | 97072 | 205 | 0.118 | 0.162 | -27.14 | 9.696e-07 | 0.1228 | 0.1733 |
