# D-46 gate: `q10c-{fold}-s0` on pooled F5, F6, F7 validation

Generated 2026-12-06T12:23:05 by `python -m marketcast eval gate --spec d46` (dev_plan/08 rows D-46; the code is tested in tests/test_gate.py).

## Verdict: **two-week skill**

| Gate | Pass | Detail |
|---|---|---|
| G1 returns | True | h10 True (each: both references beaten, Holm p < 0.025, held-out sign negative) |
| G2 volatility | True | QLIKE below B2 at h10, Holm p < 0.025 |
| G3 calibration | True | raw 80 %: h10 0.8268; ACI: h10 0.8274; window 0.76-0.84; raw misses: none |
| G4 joint | True | significantly worse: none |

## Every test (Holm within its family; change_pct < 0 = the model is better; dates = effective n; DM variance: ewc)

| family | metric | h | reference | cells | dates | model_mean | reference_mean | change_pct | dm_p | heldout_change_pct | dm_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | crps | 10 | B0 | 55380 | 117 | 0.5644 | 0.5729 | -1.489 | 0.01184 | -1.487 | 0.02367 |
| G1 | crps | 10 | B2 | 55380 | 117 | 0.5644 | 0.5712 | -1.19 | 0.0165 | -1.406 | 0.02367 |
| G2 | qlike | 10 | B2 | 55380 | 117 | 0.1384 | 0.2413 | -42.65 | 2e-05 | -43.8 | 2e-05 |
| G4 | energy | 10 | B0 | 117 | 117 | 4.818 | 4.866 | -0.9928 | 0.1689 | nan | 0.3378 |
| G4 | variogram | 10 | B0 | 117 | 117 | 196.8 | 197.7 | -0.4885 | 0.7329 | nan | 0.7329 |

Context: 16 model configurations are logged on these folds (multiple-testing context).

## Confirmation (pooled test years, read once, never used to choose)

G1 on the test years: **False** (h10 False). A sign flip relative to validation withdraws the claim.

| family | metric | h | reference | cells | dates | model_mean | reference_mean | change_pct | dm_p | heldout_change_pct | dm_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | crps | 10 | B0 | 69525 | 143 | 0.5802 | 0.5859 | -0.9653 | 0.05336 | -0.9418 | 0.1067 |
| G1 | crps | 10 | B2 | 69525 | 143 | 0.5802 | 0.5839 | -0.62 | 0.2522 | -0.3754 | 0.2522 |
