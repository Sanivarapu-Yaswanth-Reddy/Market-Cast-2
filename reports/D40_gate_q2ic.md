# D-40 / D-43 gate: `q2ic-{fold}-s0` on pooled F5, F6, F7 validation

Generated 2026-12-05T20:32:59 by `python -m marketcast eval gate` (dev_plan/08 rows D-40 and D-43; the code is tested in tests/test_gate.py).

## Verdict: **no return skill claimed beyond volatility**

| Gate | Pass | Detail |
|---|---|---|
| G1 returns | True | h20 True, h63 True (each: both references beaten, Holm p < 0.05, held-out sign negative) |
| G2 volatility | False | QLIKE below B2 at h20 and h63, Holm p < 0.05 |
| G3 calibration | True | raw 80 %: h20 0.8215, h63 0.7978; ACI: h20 0.8241, h63 0.8039; window 0.76-0.84; raw misses: none |
| G4 joint | True | significantly worse: none |

## Every test (Holm within its family; change_pct < 0 = the model is better; dates = effective n)

| family | metric | h | reference | cells | dates | model_mean | reference_mean | change_pct | dm_p | heldout_change_pct | dm_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | crps | 20 | B0 | 50536 | 109 | 0.5729 | 0.5886 | -2.675 | 0.02594 | -2.952 | 0.02594 |
| G1 | crps | 20 | B2 | 50536 | 109 | 0.5729 | 0.5846 | -2.003 | 0.0009 | -2.657 | 0.0018 |
| G1 | crps | 63 | B0_L63 | 50613 | 102 | 0.7007 | 0.7197 | -2.633 | 0.00046 | -2.79 | 0.00137 |
| G1 | crps | 63 | B2_L63 | 50613 | 102 | 0.7007 | 0.7258 | -3.453 | 0 | -4.037 | 0 |
| G2 | qlike | 20 | B2 | 50536 | 109 | 0.1058 | 0.2177 | -51.38 | 0 | -52.46 | 0 |
| G2 | qlike | 63 | B2_L63 | 50613 | 102 | 0.2798 | 0.3464 | -19.21 | 0.4738 | -20.15 | 0.4738 |
| G4 | energy | 20 | B0 | 109 | 109 | 4.895 | 5.002 | -2.141 | 0.1331 | nan | 0.3994 |
| G4 | variogram | 20 | B0 | 109 | 109 | 204.9 | 203.3 | 0.8094 | 0.783 | nan | 1 |
| G4 | energy | 63 | B0_L63 | 102 | 102 | 5.913 | 5.971 | -0.9715 | 0.04975 | nan | 0.199 |
| G4 | variogram | 63 | B0_L63 | 102 | 102 | 224.8 | 223.8 | 0.4557 | 0.8288 | nan | 1 |

Context: 9 model configurations are logged on these folds (multiple-testing context).

## Confirmation (pooled test years, read once, never used to choose)

G1 on the test years: **False** (h20 False, h63 False). A sign flip relative to validation withdraws the claim.

| family | metric | h | reference | cells | dates | model_mean | reference_mean | change_pct | dm_p | heldout_change_pct | dm_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | crps | 20 | B0 | 65833 | 137 | 0.5946 | 0.6015 | -1.15 | 0.1697 | -1.141 | 0.6789 |
| G1 | crps | 20 | B2 | 65833 | 137 | 0.5946 | 0.5966 | -0.335 | 0.774 | -0.1466 | 1 |
| G1 | crps | 63 | B0_L63 | 74111 | 149 | 0.6545 | 0.6526 | 0.2914 | 0.6626 | 0.3938 | 1 |
| G1 | crps | 63 | B2_L63 | 74111 | 149 | 0.6545 | 0.6571 | -0.3938 | 0.8999 | 1.152 | 1 |
