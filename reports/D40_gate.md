# D-40 / D-43 gate: `p5-hybrid-{fold}-s0` on pooled F5, F6, F7 validation

Generated 2026-12-03T21:22:48 by `python -m marketcast eval gate` (dev_plan/08 rows D-40 and D-43; the code is tested in tests/test_gate.py).

## Verdict: **no return skill claimed beyond volatility**

| Gate | Pass | Detail |
|---|---|---|
| G1 returns | False | h20 True, h63 False (each: both references beaten, Holm p < 0.05, held-out sign negative) |
| G2 volatility | False | QLIKE below B2 at h20 and h63, Holm p < 0.05 |
| G3 calibration | False | raw 80 %: h20 0.7373, h63 0.7438; ACI: h20 0.7950, h63 0.7544; window 0.76-0.84; raw misses: [20, 63] |
| G4 joint | True | significantly worse: none |

## Every test (Holm within its family; change_pct < 0 = the model is better; dates = effective n)

| family | metric | h | reference | cells | dates | model_mean | reference_mean | change_pct | dm_p | heldout_change_pct | dm_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | crps | 20 | B0 | 50536 | 109 | 0.5438 | 0.5886 | -7.612 | 0 | -8.075 | 0 |
| G1 | crps | 20 | B2 | 50536 | 109 | 0.5438 | 0.5846 | -6.975 | 0 | -7.796 | 0 |
| G1 | crps | 63 | B0_L63 | 50613 | 102 | 0.6974 | 0.7197 | -3.094 | 0.1282 | -3.696 | 0.1282 |
| G1 | crps | 63 | B2_L63 | 50613 | 102 | 0.6974 | 0.7258 | -3.91 | 0.00038 | -4.93 | 0.00076 |
| G2 | qlike | 20 | B2 | 50536 | 109 | 0.1094 | 0.2177 | -49.75 | 0 | -50.94 | 0 |
| G2 | qlike | 63 | B2_L63 | 50613 | 102 | 0.2934 | 0.3464 | -15.3 | 0.618 | -16.1 | 0.618 |
| G4 | energy | 20 | B0 | 109 | 109 | 4.785 | 5.002 | -4.327 | 0.01213 | nan | 0.04854 |
| G4 | variogram | 20 | B0 | 109 | 109 | 209.9 | 203.3 | 3.245 | 0.1308 | nan | 0.3925 |
| G4 | energy | 63 | B0_L63 | 102 | 102 | 5.92 | 5.971 | -0.8559 | 0.4357 | nan | 0.8713 |
| G4 | variogram | 63 | B0_L63 | 102 | 102 | 225.2 | 223.8 | 0.6138 | 0.7203 | nan | 0.8713 |

Context: 3 model configurations are logged on these folds (multiple-testing context).

## Confirmation (pooled test years, read once, never used to choose)

G1 on the test years: **False** (h20 False, h63 False). A sign flip relative to validation withdraws the claim.

| family | metric | h | reference | cells | dates | model_mean | reference_mean | change_pct | dm_p | heldout_change_pct | dm_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | crps | 20 | B0 | 65833 | 137 | 0.5709 | 0.6015 | -5.076 | 0.00154 | -5.312 | 0.00618 |
| G1 | crps | 20 | B2 | 65833 | 137 | 0.5709 | 0.5966 | -4.294 | 0.04341 | -4.359 | 0.1302 |
| G1 | crps | 63 | B0_L63 | 74111 | 149 | 0.6593 | 0.6526 | 1.025 | 0.6807 | 1.012 | 1 |
| G1 | crps | 63 | B2_L63 | 74111 | 149 | 0.6593 | 0.6571 | 0.3343 | 0.9426 | 1.775 | 1 |
