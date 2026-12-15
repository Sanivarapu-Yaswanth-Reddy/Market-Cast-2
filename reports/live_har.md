# Trader's hub volatility model: pooled HAR-RV on 15-minute bars

Fitted 2026-12-12T17:00:29+00:00 by `python -m marketcast live fit` (src/marketcast/live/har.py).

- Fit pool: the 200 most traded MC500 members at the last 2025 session that have Angel One bars.
- Every fit and evaluation target ends on or before 2025-12-31 (vault, D-50). Live use reads 2026 bars as input only.
- Evaluation, set before any number: fit on targets ending <= 2023-12-31, test on decision dates in 2024-2025.
- QLIKE: lower is better; gain = HAR's improvement over the naive 22-session mean. Coverage: share of close-to-close
  returns inside +-1.645 forecast sigma (aim 90 %). Neighbouring decision dates overlap for h > 1.
- The market basket uses traded-value weights fixed at the end of 2025 for its whole history (composition look-ahead in
  the weights only; the volatility fit is not sensitive to it, but it is not point-in-time).

## Model in use: HAR

HAR-X adoption rule (pre-registered in live/har.py before any HAR-X number): (a) lower QLIKE at >= 5 of 6 horizons: 3 of 6 -> fail; (b) Holm-significant DM at >= 3: 0 -> fail; (c) coverage error 1.76 vs 1.74 points (limit +1) -> pass. Verdict: **keep HAR**.

| h | qlike_HAR | qlike_HARX | change_pct | p_dm | p_holm | cover_HAR | cover_HARX |
|---|---|---|---|---|---|---|---|
| 1 | 0.3852 | 0.382 | -0.84 | 0.5783 | 1 | 91.2 | 91.4 |
| 2 | 0.3103 | 0.3088 | -0.48 | 0.5852 | 1 | 91 | 91.1 |
| 3 | 0.279 | 0.2775 | -0.54 | 0.3817 | 1 | 91.1 | 91.1 |
| 7 | 0.2164 | 0.2166 | 0.07 | 0.9061 | 1 | 91.5 | 91.5 |
| 14 | 0.1692 | 0.1711 | 1.15 | 0.3473 | 1 | 92.8 | 92.8 |
| 20 | 0.1451 | 0.1458 | 0.48 | 0.6226 | 1 | 92.7 | 92.7 |

## Implied volatility (HAR-IV): stocks not adopted, basket adopted

Adoption rule (pre-registered in live/har.py before any HAR-IV number): stocks (a) lower QLIKE at >= 5 of 6 horizons: 6 -> pass; (b) Holm-significant DM at >= 3: 0 -> fail; (c) coverage error 0.78 vs 1.74 points (limit +1) -> pass. Basket: (a) 6 of 6 -> pass, (c) -> pass.

Inputs: near-month ATM implied volatility of the stock and of NIFTY at the previous session's close. Rows without an
implied volatility use the HAR forecast (share_with_iv = rows that had one). Same rows as HAR in every table.

### Stocks: the system the hub would run

| h | n | share_with_iv | qlike_base | qlike_iv | change_pct | p_dm | p_holm | cover_base | cover_iv |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 95955 | 73.7 | 0.3852 | 0.3784 | -1.78 | 0.1222 | 0.1937 | 91.2 | 90.3 |
| 2 | 95755 | 73.7 | 0.3103 | 0.3007 | -3.09 | 0.0591 | 0.1937 | 91 | 90 |
| 3 | 95555 | 73.6 | 0.279 | 0.2677 | -4.05 | 0.0382 | 0.1911 | 91.1 | 89.9 |
| 7 | 94755 | 73.6 | 0.2164 | 0.2045 | -5.51 | 0.0231 | 0.1385 | 91.5 | 90.5 |
| 14 | 93355 | 73.4 | 0.1692 | 0.1585 | -6.32 | 0.0592 | 0.1937 | 92.8 | 91.9 |
| 20 | 92155 | 73.3 | 0.1451 | 0.1346 | -7.22 | 0.0484 | 0.1937 | 92.7 | 91.9 |

### Stocks: only rows with an implied volatility (reported)

| h | n | share_with_iv | qlike_base | qlike_iv | change_pct | cover_base | cover_iv |
|---|---|---|---|---|---|---|---|
| 1 | 70704 | 100 | 0.3618 | 0.3525 | -2.57 | 91.4 | 90.1 |
| 2 | 70537 | 100 | 0.2914 | 0.2783 | -4.47 | 91.4 | 90 |
| 3 | 70370 | 100 | 0.2623 | 0.247 | -5.85 | 91.6 | 90 |
| 7 | 69702 | 100 | 0.2052 | 0.189 | -7.9 | 92 | 90.6 |
| 14 | 68533 | 100 | 0.1594 | 0.1448 | -9.14 | 93.4 | 92.2 |
| 20 | 67531 | 100 | 0.1358 | 0.1215 | -10.53 | 93.4 | 92.3 |

### Stocks: same-day implied volatility (reported; an upper bound for live option quotes)

| h | n | share_with_iv | qlike_base | qlike_iv | change_pct | cover_base | cover_iv |
|---|---|---|---|---|---|---|---|
| 1 | 95955 | 73.7 | 0.3852 | 0.3738 | -2.96 | 91.2 | 90.1 |
| 2 | 95755 | 73.7 | 0.3103 | 0.2948 | -4.98 | 91 | 89.8 |
| 3 | 95555 | 73.7 | 0.279 | 0.2625 | -5.91 | 91.1 | 89.7 |
| 7 | 94755 | 73.6 | 0.2164 | 0.2004 | -7.41 | 91.5 | 90.3 |
| 14 | 93355 | 73.5 | 0.1692 | 0.1558 | -7.91 | 92.8 | 91.8 |
| 20 | 92155 | 73.3 | 0.1451 | 0.1323 | -8.81 | 92.7 | 91.8 |

### Market basket (NIFTY implied volatility)

| h | n | share_with_iv | qlike_base | qlike_iv | change_pct | p_dm | p_holm | cover_base | cover_iv |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 496 | 100 | 0.4516 | 0.4402 | -2.53 | 0.6109 | 1 | 88.7 | 88.3 |
| 2 | 495 | 100 | 0.4289 | 0.4014 | -6.42 | 0.4379 | 1 | 88.5 | 87.1 |
| 3 | 494 | 100 | 0.4242 | 0.3869 | -8.78 | 0.4019 | 1 | 90.3 | 87.7 |
| 7 | 490 | 100 | 0.3757 | 0.3328 | -11.42 | 0.2612 | 1 | 90.6 | 89.6 |
| 14 | 483 | 100 | 0.2881 | 0.2677 | -7.1 | 0.2804 | 1 | 93 | 92.3 |
| 20 | 477 | 100 | 0.2393 | 0.2259 | -5.61 | 0.2726 | 1 | 94.8 | 94.3 |

## Market mood (past week, weighted toward today): variance stocks not adopted, basket not adopted; range stocks not adopted, basket not adopted

Inputs (pre-registered in live/har.py before any mood number): the basket's last five sessions weighted 1-5 toward today: m_rv (weighted turbulence), m_rel (against its month), m_dn / m_up (the week's fall or rise in normal-day units).

MOOD-V, stocks: (a) lower QLIKE at 3 of 6 -> fail; (b) Holm-significant at 0 -> fail; (c) coverage error 1.63 vs 1.74 -> pass. Basket: (a) 1 of 6 -> fail, (c) -> pass.

### MOOD-V stocks (the model in use vs + mood, same rows)

| h | n | qlike_base | qlike_mood | change_pct | p_dm | p_holm | cover_base | cover_mood |
|---|---|---|---|---|---|---|---|---|
| 1 | 95955 | 0.3852 | 0.3799 | -1.39 | 0.1937 | 1 | 91.2 | 91.2 |
| 2 | 95755 | 0.3103 | 0.3097 | -0.18 | 0.811 | 1 | 91 | 90.9 |
| 3 | 95555 | 0.279 | 0.2785 | -0.16 | 0.8266 | 1 | 91.1 | 90.9 |
| 7 | 94755 | 0.2164 | 0.2182 | 0.84 | 0.4722 | 1 | 91.5 | 91.4 |
| 14 | 93355 | 0.1692 | 0.172 | 1.65 | 0.3269 | 1 | 92.8 | 92.8 |
| 20 | 92155 | 0.1451 | 0.1462 | 0.78 | 0.6442 | 1 | 92.7 | 92.6 |

### MOOD-V basket

| h | n | qlike_base | qlike_mood | change_pct | p_dm | p_holm | cover_base | cover_mood |
|---|---|---|---|---|---|---|---|---|
| 1 | 496 | 0.4402 | 0.4255 | -3.34 | 0.6621 | 1 | 88.3 | 88.7 |
| 2 | 495 | 0.4014 | 0.4085 | 1.78 | 0.7171 | 1 | 87.1 | 87.5 |
| 3 | 494 | 0.3869 | 0.3897 | 0.73 | 0.7668 | 1 | 87.7 | 87.2 |
| 7 | 490 | 0.3328 | 0.3467 | 4.2 | 0.1405 | 0.5619 | 89.6 | 89.4 |
| 14 | 483 | 0.2677 | 0.2882 | 7.68 | 0.0429 | 0.2576 | 92.3 | 93.2 |
| 20 | 477 | 0.2259 | 0.2391 | 5.82 | 0.0484 | 0.2576 | 94.3 | 93.9 |

MOOD-R, stocks: (a) lower interval score at 3 of 6 -> fail; (b) Holm-significant at 0 -> fail; (c) coverage 88-92 % at every horizon -> pass. Basket: (a) 4 of 6 -> fail, (c) -> fail.

### MOOD-R stocks (range in use vs + mood, same rows)

| h | n | is_base | is_mood | is_change_pct | cover_base | cover_mood | width_change_pct | p_holm |
|---|---|---|---|---|---|---|---|---|
| 1 | 95955 | 0.0959 | 0.0957 | -0.1898 | 90.6 | 90.5 | -0.5805 | 0.6459 |
| 2 | 95755 | 0.1366 | 0.1366 | -0.0467 | 90.3 | 90.3 | -0.1394 | 1 |
| 3 | 95555 | 0.1663 | 0.1662 | -0.0329 | 90.4 | 90.3 | -0.1409 | 1 |
| 7 | 94755 | 0.2499 | 0.2506 | 0.2836 | 90.5 | 90.3 | -0.164 | 0.5742 |
| 14 | 93355 | 0.341 | 0.3414 | 0.1397 | 91.7 | 91.4 | -0.4304 | 1 |
| 20 | 92155 | 0.4142 | 0.4154 | 0.2943 | 91.5 | 91.2 | -0.2453 | 0.5742 |

### MOOD-R basket

| h | n | is_base | is_mood | is_change_pct | cover_base | cover_mood | width_change_pct | p_holm |
|---|---|---|---|---|---|---|---|---|
| 1 | 496 | 0.0417 | 0.0416 | -0.2717 | 88.3 | 89.5 | 6.021 | 1 |
| 2 | 495 | 0.0571 | 0.0566 | -0.9434 | 87.1 | 90.1 | 9.921 | 1 |
| 3 | 494 | 0.0682 | 0.0678 | -0.5938 | 87.7 | 91.1 | 11.39 | 1 |
| 7 | 490 | 0.0964 | 0.0995 | 3.248 | 89.6 | 93.7 | 13.45 | 0.6932 |
| 14 | 483 | 0.1299 | 0.1292 | -0.4788 | 92.3 | 95.2 | 7.488 | 1 |
| 20 | 477 | 0.1508 | 0.1538 | 1.961 | 94.3 | 95.8 | 5.519 | 1 |

## Ranges in use: confidence

Confidence-based ranges, adoption rule (pre-registered in live/har.py before any number): (a) lower interval score at >= 5 of 6 horizons: 6 -> pass; (b) Holm-significant DM at >= 3: 3 -> pass; (c) coverage 88-92 % at every horizon -> pass; (d) coverage 85-95 % in every confidence tercile -> pass. Verdict: **adopt confidence-based ranges**.

Interval score: width + 20 x distance outside (lower is better). `const` = one fitted multiplier for all (fat tails only), reported.

### Stocks

| h | n | is_fixed | is_adaptive | is_change_pct | cover_fixed | cover_adaptive | width_change_pct | k_range | cover_high_conf | cover_mid_conf | cover_low_conf | is_const_change_pct | cover_const | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 95955 | 0.0963 | 0.0959 | -0.3601 | 0.9123 | 0.9061 | -3.083 | 1.46-1.72 | 0.8991 | 0.9027 | 0.9105 | -0.2723 | 0.8997 | 0.1215 |
| 2 | 95755 | 0.137 | 0.1366 | -0.2717 | 0.9102 | 0.9034 | -3.31 | 1.50-1.68 | 0.9037 | 0.9028 | 0.9036 | -0.1718 | 0.9009 | 0.1215 |
| 3 | 95555 | 0.1668 | 0.1663 | -0.2878 | 0.9112 | 0.9038 | -3.147 | 1.51-1.67 | 0.9047 | 0.9036 | 0.9033 | -0.1809 | 0.9033 | 0.1215 |
| 7 | 94755 | 0.2511 | 0.2499 | -0.4923 | 0.9153 | 0.9054 | -4.183 | 1.49-1.65 | 0.9091 | 0.901 | 0.903 | -0.2492 | 0.9093 | 0.0476 |
| 14 | 93355 | 0.3449 | 0.341 | -1.127 | 0.9281 | 0.917 | -4.853 | 1.45-1.67 | 0.9203 | 0.9127 | 0.912 | -0.3681 | 0.9238 | 0.0001 |
| 20 | 92155 | 0.4191 | 0.4142 | -1.165 | 0.9273 | 0.9146 | -5.245 | 1.42-1.69 | 0.9172 | 0.9112 | 0.9115 | -0.2974 | 0.9236 | 0.002 |

### Market basket (reported, not gated)

| h | n | is_fixed | is_adaptive | is_change_pct | cover_fixed | cover_adaptive | width_change_pct | k_range | cover_high_conf | cover_mid_conf | cover_low_conf | is_const_change_pct | cover_const |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 496 | 0.0417 | 0.0417 | -0.0672 | 0.8831 | 0.9032 | 7.637 | 1.50-2.02 | 0.8839 | 0.8926 | 0.9191 | -0.3139 | 0.8952 |
| 2 | 495 | 0.0571 | 0.0567 | -0.698 | 0.8707 | 0.897 | 8.33 | 1.56-1.96 | 0.8839 | 0.8882 | 0.9149 | -0.367 | 0.9051 |
| 3 | 494 | 0.0682 | 0.0682 | -0.0166 | 0.8765 | 0.9231 | 13.33 | 1.58-2.12 | 0.9104 | 0.9181 | 0.9365 | -0.3789 | 0.915 |
| 7 | 490 | 0.0964 | 0.099 | 2.649 | 0.8959 | 0.9306 | 13.51 | 1.68-2.09 | 0.9014 | 0.9317 | 0.9519 | 2.661 | 0.9367 |
| 14 | 483 | 0.1299 | 0.1336 | 2.845 | 0.9234 | 0.9524 | 9.369 | 1.49-2.11 | 0.9345 | 0.9509 | 1 | 5.525 | 0.9586 |
| 20 | 477 | 0.1508 | 0.1566 | 3.86 | 0.9434 | 0.9727 | 8.686 | 1.47-2.10 | 0.955 | 0.981 | 1 | 10.05 | 0.9853 |

Basket range in use: **fixed**. Deviation from the pre-registration, disclosed: the rule said the basket follows the stock decision; because the confidence-based range scored worse on the basket (table above), the basket keeps the fixed range unless its own interval score is lower at >= 5 of 6 horizons. This keeps the status quo; it was decided after seeing the basket numbers.

## Stocks (pooled), HAR

| h | n | qlike_har | qlike_naive | gain_pct | cover90_har | cover90_naive | share_own |
|---|---|---|---|---|---|---|---|
| 1 | 95955 | 0.3852 | 0.4641 | 17 | 91.2 | 90.9 | 1 |
| 2 | 95755 | 0.3103 | 0.3761 | 17.5 | 91 | 90.5 | 1 |
| 3 | 95555 | 0.279 | 0.336 | 17 | 91.1 | 90.1 | 1 |
| 7 | 94755 | 0.2164 | 0.2673 | 19 | 91.5 | 90.1 | 1 |
| 14 | 93355 | 0.1692 | 0.2213 | 23.6 | 92.8 | 90.9 | 1 |
| 20 | 92155 | 0.1451 | 0.1994 | 27.3 | 92.7 | 90.6 | 1 |

## Stocks (pooled), HAR-X

| h | n | qlike_har | qlike_naive | gain_pct | cover90_har | cover90_naive | share_own |
|---|---|---|---|---|---|---|---|
| 1 | 95955 | 0.382 | 0.4641 | 17.7 | 91.4 | 90.9 | 1 |
| 2 | 95755 | 0.3088 | 0.3761 | 17.9 | 91.1 | 90.5 | 1 |
| 3 | 95555 | 0.2775 | 0.336 | 17.4 | 91.1 | 90.1 | 1 |
| 7 | 94755 | 0.2166 | 0.2673 | 19 | 91.5 | 90.1 | 1 |
| 14 | 93355 | 0.1711 | 0.2213 | 22.7 | 92.8 | 90.9 | 1 |
| 20 | 92155 | 0.1458 | 0.1994 | 26.9 | 92.7 | 90.6 | 1 |

## Market basket, HAR (reported, not gated)

| h | n | qlike_har | qlike_naive | gain_pct | cover90_har | cover90_naive | share_own |
|---|---|---|---|---|---|---|---|
| 1 | 496 | 0.4516 | 0.5823 | 22.4 | 88.7 | 86.9 | 1 |
| 2 | 495 | 0.4289 | 0.5262 | 18.5 | 88.5 | 87.7 | 1 |
| 3 | 494 | 0.4242 | 0.4966 | 14.6 | 90.3 | 87.9 | 1 |
| 7 | 490 | 0.3757 | 0.4354 | 13.7 | 90.6 | 86.9 | 1 |
| 14 | 483 | 0.2881 | 0.3584 | 19.6 | 93 | 91.5 | 1 |
| 20 | 477 | 0.2393 | 0.3136 | 23.7 | 94.8 | 92.7 | 1 |

## Market basket, HAR-X

| h | n | qlike_har | qlike_naive | gain_pct | cover90_har | cover90_naive | share_own |
|---|---|---|---|---|---|---|---|
| 1 | 496 | 0.4433 | 0.5823 | 23.9 | 89.7 | 86.9 | 1 |
| 2 | 495 | 0.4361 | 0.5262 | 17.1 | 86.7 | 87.7 | 1 |
| 3 | 494 | 0.4269 | 0.4966 | 14 | 89.7 | 87.9 | 1 |
| 7 | 490 | 0.3897 | 0.4354 | 10.5 | 89.4 | 86.9 | 1 |
| 14 | 483 | 0.308 | 0.3584 | 14.1 | 94 | 91.5 | 1 |
| 20 | 477 | 0.2468 | 0.3136 | 21.3 | 94.3 | 92.7 | 1 |
