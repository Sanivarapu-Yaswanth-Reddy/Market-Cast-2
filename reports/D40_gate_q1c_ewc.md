# D-40 / D-43 gate: `q1c-{fold}-s0` on pooled F5, F6, F7 validation

Generated 2026-12-06T12:22:18 by `python -m marketcast eval gate --spec d40` (dev_plan/08 rows D-40 and D-43; the code is tested in tests/test_gate.py).

## Verdict: **no return skill claimed beyond volatility**

| Gate | Pass | Detail |
|---|---|---|
| G1 returns | False | h20 False, h63 False (each: both references beaten, Holm p < 0.05, held-out sign negative) |
| G2 volatility | False | QLIKE below B2 at h20 and h63, Holm p < 0.05 |
| G3 calibration | True | raw 80 %: h20 0.8268, h63 0.8020; ACI: h20 0.8300, h63 0.8093; window 0.76-0.84; raw misses: none |
| G4 joint | True | significantly worse: none |

## Every test (Holm within its family; change_pct < 0 = the model is better; dates = effective n; DM variance: ewc)

| family | metric | h | reference | cells | dates | model_mean | reference_mean | change_pct | dm_p | heldout_change_pct | dm_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | crps | 20 | B0 | 50536 | 109 | 0.575 | 0.5886 | -2.307 | 0.09268 | -2.55 | 0.278 |
| G1 | crps | 20 | B2 | 50536 | 109 | 0.575 | 0.5846 | -1.634 | 0.1138 | -2.254 | 0.278 |
| G1 | crps | 63 | B0_L63 | 50613 | 102 | 0.7047 | 0.7197 | -2.083 | 0.1545 | -2.227 | 0.278 |
| G1 | crps | 63 | B2_L63 | 50613 | 102 | 0.7047 | 0.7258 | -2.908 | 0.03561 | -3.481 | 0.1425 |
| G2 | qlike | 20 | B2 | 50536 | 109 | 0.1045 | 0.2177 | -51.99 | 2e-05 | -52.1 | 5e-05 |
| G2 | qlike | 63 | B2_L63 | 50613 | 102 | 0.2794 | 0.3464 | -19.33 | 0.5414 | -19.72 | 0.5414 |
| G4 | energy | 20 | B0 | 109 | 109 | 4.91 | 5.002 | -1.831 | 0.3035 | nan | 1 |
| G4 | variogram | 20 | B0 | 109 | 109 | 203.6 | 203.3 | 0.1814 | 0.9512 | nan | 1 |
| G4 | energy | 63 | B0_L63 | 102 | 102 | 5.923 | 5.971 | -0.8061 | 0.6857 | nan | 1 |
| G4 | variogram | 63 | B0_L63 | 102 | 102 | 223.4 | 223.8 | -0.1598 | 0.9753 | nan | 1 |

Context: 16 model configurations are logged on these folds (multiple-testing context).

## Confirmation (pooled test years, read once, never used to choose)

G1 on the test years: **False** (h20 False, h63 False). A sign flip relative to validation withdraws the claim.

| family | metric | h | reference | cells | dates | model_mean | reference_mean | change_pct | dm_p | heldout_change_pct | dm_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | crps | 20 | B0 | 65833 | 137 | 0.5912 | 0.6015 | -1.713 | 0.07708 | -1.689 | 0.3083 |
| G1 | crps | 20 | B2 | 65833 | 137 | 0.5912 | 0.5966 | -0.9024 | 0.3074 | -0.6996 | 0.6147 |
| G1 | crps | 63 | B0_L63 | 74111 | 149 | 0.6421 | 0.6526 | -1.61 | 0.1202 | -1.55 | 0.3605 |
| G1 | crps | 63 | B2_L63 | 74111 | 149 | 0.6421 | 0.6571 | -2.283 | 0.3157 | -0.8062 | 0.6147 |
