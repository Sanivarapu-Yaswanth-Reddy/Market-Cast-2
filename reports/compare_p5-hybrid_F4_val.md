# Comparison on identical cells (F4 val)

Generated 2026-11-29T22:58:00 by `python -m marketcast eval compare`. Lower is better; change_pct < 0 means the model beats the reference. dm_p = Diebold-Mariano p-value on per-date mean losses (Newey-West, lag h+5). One fold and split only: not a gate result.

| model_id | reference_id | metric | h | cells | dates | model | reference | change_pct | dm_p | heldout_model | heldout_reference |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p5-hybrid-F4-s0 | B0 | qlike | 1 | 20265 | 41 | 0.3495 | 0.4493 | -22.22 | 1.445e-28 | 0.3405 | 0.437 |
| p5-hybrid-F4-s0 | B0 | qlike | 5 | 19959 | 41 | 0.2013 | 0.2981 | -32.48 | 1.355e-38 | 0.2026 | 0.298 |
| p5-hybrid-F4-s0 | B0 | qlike | 20 | 19428 | 41 | 0.118 | 0.2269 | -48 | 2.539e-68 | 0.1236 | 0.2262 |
| p5-hybrid-F4-s0 | B0 | crps | 1 | 20265 | 41 | 0.4895 | 0.5162 | -5.17 | 1.336e-18 | 0.4843 | 0.5103 |
| p5-hybrid-F4-s0 | B0 | crps | 5 | 19959 | 41 | 0.5817 | 0.6179 | -5.863 | 9.275e-12 | 0.5809 | 0.6131 |
| p5-hybrid-F4-s0 | B0 | crps | 20 | 19428 | 41 | 0.6373 | 0.6642 | -4.061 | 1.827e-05 | 0.6374 | 0.6598 |
| p5-hybrid-F4-s0 | p4-gen4-F4-s0 | qlike | 1 | 20265 | 41 | 0.3495 | 0.3442 | 1.523 | 0.0003813 | 0.3405 | 0.3347 |
| p5-hybrid-F4-s0 | p4-gen4-F4-s0 | qlike | 5 | 19959 | 41 | 0.2013 | 0.2 | 0.6734 | 0.3569 | 0.2026 | 0.2012 |
| p5-hybrid-F4-s0 | p4-gen4-F4-s0 | qlike | 20 | 19428 | 41 | 0.118 | 0.118 | 0.03809 | 0.9734 | 0.1236 | 0.1234 |
| p5-hybrid-F4-s0 | p4-gen4-F4-s0 | crps | 1 | 20265 | 41 | 0.4895 | 0.5123 | -4.445 | 5.796e-06 | 0.4843 | 0.5056 |
| p5-hybrid-F4-s0 | p4-gen4-F4-s0 | crps | 5 | 19959 | 41 | 0.5817 | 0.6193 | -6.072 | 7.96e-07 | 0.5809 | 0.6148 |
| p5-hybrid-F4-s0 | p4-gen4-F4-s0 | crps | 20 | 19428 | 41 | 0.6373 | 0.6807 | -6.378 | 0.003456 | 0.6374 | 0.6804 |
| p5-hybrid-F4-s0 | b6-tft-long-F4-s0 | qlike | 1 | 20265 | 41 | 0.3495 | 0.3522 | -0.7582 | 0.4153 | 0.3405 | 0.3407 |
| p5-hybrid-F4-s0 | b6-tft-long-F4-s0 | qlike | 5 | 19959 | 41 | 0.2013 | 0.2062 | -2.378 | 0.442 | 0.2026 | 0.2047 |
| p5-hybrid-F4-s0 | b6-tft-long-F4-s0 | qlike | 20 | 19428 | 41 | 0.118 | 0.1265 | -6.71 | 0.02027 | 0.1236 | 0.1326 |
| p5-hybrid-F4-s0 | b6-tft-long-F4-s0 | qlike | 63 | 20258 | 41 | 0.0967 | 0.07918 | 22.12 | 1.653e-12 | 0.1047 | 0.08223 |
| p5-hybrid-F4-s0 | b6-tft-long-F4-s0 | qlike | 126 | 20036 | 41 | 0.1246 | 0.1617 | -22.9 | 0.05251 | 0.1209 | 0.155 |
| p5-hybrid-F4-s0 | b6-tft-long-F4-s0 | qlike | 252 | 19599 | 41 | 0.2865 | 0.302 | -5.142 | 0.2414 | 0.2898 | 0.2929 |
| p5-hybrid-F4-s0 | b6-tft-long-F4-s0 | crps | 1 | 20265 | 41 | 0.4895 | 0.5151 | -4.96 | 2.657e-21 | 0.4843 | 0.5079 |
| p5-hybrid-F4-s0 | b6-tft-long-F4-s0 | crps | 5 | 19959 | 41 | 0.5817 | 0.6158 | -5.537 | 1.633e-14 | 0.5809 | 0.6097 |
| p5-hybrid-F4-s0 | b6-tft-long-F4-s0 | crps | 20 | 19428 | 41 | 0.6373 | 0.6593 | -3.342 | 0.401 | 0.6374 | 0.6572 |
| p5-hybrid-F4-s0 | b6-tft-long-F4-s0 | crps | 63 | 20258 | 41 | 0.6599 | 0.691 | -4.503 | 0.001186 | 0.637 | 0.6789 |
| p5-hybrid-F4-s0 | b6-tft-long-F4-s0 | crps | 126 | 20036 | 41 | 0.8311 | 0.868 | -4.249 | 0.1473 | 0.7693 | 0.8155 |
| p5-hybrid-F4-s0 | b6-tft-long-F4-s0 | crps | 252 | 19599 | 41 | 0.9532 | 0.9668 | -1.401 | 0.2867 | 0.8623 | 0.883 |
