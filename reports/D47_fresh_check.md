# D-47 fresh-years check: frozen F7 models on 2024-2025, two-week horizon

Generated 2026-12-06T12:52:03 by scripts/fresh_check.py (dev_plan/08 row D-47; DM variance EWC per D-48; Holm over the two G1 tests; alpha 0.05). Decision dates every 5th session, targets ending on or before 2025-12-31; the panel is cut at the vault.

**Verdict (primary q10c): NOT confirmed: the two-week return claim is withdrawn**

## q10c-fresh: G1 FAIL (primary, gated)

80 % coverage at h10: 0.8119; held-out change vs B0 / B2: [-0.294, -1.426] %

| metric | h | cells | dates | model | reference | change_pct | dm_p | heldout_model | heldout_reference | reference_id | dm_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| crps | 10 | 45371 | 93 | 0.561 | 0.5645 | -0.6097 | 0.2072 | 0.5563 | 0.5579 | B0-fresh | 0.2072 |
| crps | 10 | 45371 | 93 | 0.561 | 0.5688 | -1.365 | 0.087 | 0.5563 | 0.5643 | B2-fresh | 0.174 |

All rows (QLIKE, joint scores):

| metric | h | cells | dates | model | reference | change_pct | dm_p | heldout_model | heldout_reference | reference_id |
|---|---|---|---|---|---|---|---|---|---|---|
| crps | 10 | 45371 | 93 | 0.561 | 0.5645 | -0.6097 | 0.2072 | 0.5563 | 0.5579 | B0-fresh |
| qlike | 10 | 45371 | 93 | 0.171 | 0.2442 | -29.97 | 1e-05 | 0.1821 | 0.2624 | B0-fresh |
| energy | 10 | 93 | 93 | 4.965 | 4.956 | 0.1753 | 0.5737 | nan | nan | B0-fresh |
| variogram | 10 | 93 | 93 | 203.6 | 209 | -2.562 | 0.00362 | nan | nan | B0-fresh |
| crps | 10 | 45371 | 93 | 0.561 | 0.5688 | -1.365 | 0.087 | 0.5563 | 0.5643 | B2-fresh |
| qlike | 10 | 45371 | 93 | 0.171 | 0.3099 | -44.82 | 0.0011 | 0.1821 | 0.3219 | B2-fresh |
| energy | 10 | 93 | 93 | 4.965 | 5.059 | -1.873 | 0.1379 | nan | nan | B2-fresh |
| variogram | 10 | 93 | 93 | 203.6 | 210.8 | -3.428 | 0.1544 | nan | nan | B2-fresh |

## q10ic-fresh: G1 FAIL (reported, not gated)

80 % coverage at h10: 0.8123; held-out change vs B0 / B2: [-0.338, -1.47] %

| metric | h | cells | dates | model | reference | change_pct | dm_p | heldout_model | heldout_reference | reference_id | dm_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| crps | 10 | 45371 | 93 | 0.5609 | 0.5645 | -0.6418 | 0.1728 | 0.556 | 0.5579 | B0-fresh | 0.1769 |
| crps | 10 | 45371 | 93 | 0.5609 | 0.5688 | -1.397 | 0.08846 | 0.556 | 0.5643 | B2-fresh | 0.1769 |

All rows (QLIKE, joint scores):

| metric | h | cells | dates | model | reference | change_pct | dm_p | heldout_model | heldout_reference | reference_id |
|---|---|---|---|---|---|---|---|---|---|---|
| crps | 10 | 45371 | 93 | 0.5609 | 0.5645 | -0.6418 | 0.1728 | 0.556 | 0.5579 | B0-fresh |
| qlike | 10 | 45371 | 93 | 0.1708 | 0.2442 | -30.07 | 1e-05 | 0.1816 | 0.2624 | B0-fresh |
| energy | 10 | 93 | 93 | 4.965 | 4.956 | 0.1853 | 0.5726 | nan | nan | B0-fresh |
| variogram | 10 | 93 | 93 | 203.6 | 209 | -2.561 | 0.00319 | nan | nan | B0-fresh |
| crps | 10 | 45371 | 93 | 0.5609 | 0.5688 | -1.397 | 0.08846 | 0.556 | 0.5643 | B2-fresh |
| qlike | 10 | 45371 | 93 | 0.1708 | 0.3099 | -44.89 | 0.00094 | 0.1816 | 0.3219 | B2-fresh |
| energy | 10 | 93 | 93 | 4.965 | 5.059 | -1.863 | 0.133 | nan | nan | B2-fresh |
| variogram | 10 | 93 | 93 | 203.6 | 210.8 | -3.427 | 0.1532 | nan | nan | B2-fresh |
