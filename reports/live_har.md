# Trader's hub volatility model: pooled HAR-RV on 15-minute bars

Fitted 2026-12-08T13:18:31+00:00 by `python -m marketcast live fit` (src/marketcast/live/har.py).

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
| 1 | 496 | 0.042 | 0.0421 | 0.3472 | 0.8871 | 0.9093 | 6.608 | 1.49-1.96 | 0.9032 | 0.8986 | 0.9196 | -0.2379 | 0.8972 |
| 2 | 495 | 0.057 | 0.0566 | -0.5831 | 0.8848 | 0.901 | 8.256 | 1.54-1.98 | 0.897 | 0.8881 | 0.9144 | 0.2844 | 0.9131 |
| 3 | 494 | 0.0676 | 0.0697 | 3.229 | 0.9028 | 0.9332 | 13.48 | 1.52-2.09 | 0.9206 | 0.9145 | 0.9537 | 1.951 | 0.9312 |
| 7 | 490 | 0.0961 | 0.099 | 3.103 | 0.9061 | 0.949 | 12.39 | 1.68-2.02 | 0.9371 | 0.9492 | 0.9638 | 4.92 | 0.9571 |
| 14 | 483 | 0.1308 | 0.1322 | 1.102 | 0.9296 | 0.9586 | 6.606 | 1.42-2.06 | 0.9394 | 0.9702 | 0.9881 | 6.274 | 0.9648 |
| 20 | 477 | 0.1533 | 0.1616 | 5.404 | 0.9476 | 0.9769 | 10.31 | 1.51-2.10 | 0.986 | 0.9539 | 0.9909 | 11.49 | 0.9832 |

Basket range in use: **fixed**. Deviation from the pre-registration, disclosed: the rule said the basket follows the stock decision; because the confidence-based range scored worse on the basket (table above), the basket keeps the fixed range unless its own interval score is lower at >= 5 of 6 horizons. This keeps the status quo; it was decided after seeing the basket numbers.

## Stocks (pooled), HAR

| h | n | qlike_har | qlike_naive | gain_pct | cover90_har | cover90_naive |
|---|---|---|---|---|---|---|
| 1 | 95955 | 0.3852 | 0.4641 | 17 | 91.2 | 90.9 |
| 2 | 95755 | 0.3103 | 0.3761 | 17.5 | 91 | 90.5 |
| 3 | 95555 | 0.279 | 0.336 | 17 | 91.1 | 90.1 |
| 7 | 94755 | 0.2164 | 0.2673 | 19 | 91.5 | 90.1 |
| 14 | 93355 | 0.1692 | 0.2213 | 23.6 | 92.8 | 90.9 |
| 20 | 92155 | 0.1451 | 0.1994 | 27.3 | 92.7 | 90.6 |

## Stocks (pooled), HAR-X

| h | n | qlike_har | qlike_naive | gain_pct | cover90_har | cover90_naive |
|---|---|---|---|---|---|---|
| 1 | 95955 | 0.382 | 0.4641 | 17.7 | 91.4 | 90.9 |
| 2 | 95755 | 0.3088 | 0.3761 | 17.9 | 91.1 | 90.5 |
| 3 | 95555 | 0.2775 | 0.336 | 17.4 | 91.1 | 90.1 |
| 7 | 94755 | 0.2166 | 0.2673 | 19 | 91.5 | 90.1 |
| 14 | 93355 | 0.1711 | 0.2213 | 22.7 | 92.8 | 90.9 |
| 20 | 92155 | 0.1458 | 0.1994 | 26.9 | 92.7 | 90.6 |

## Market basket, HAR (reported, not gated)

| h | n | qlike_har | qlike_naive | gain_pct | cover90_har | cover90_naive |
|---|---|---|---|---|---|---|
| 1 | 496 | 0.4516 | 0.5823 | 22.4 | 88.7 | 86.9 |
| 2 | 495 | 0.4289 | 0.5262 | 18.5 | 88.5 | 87.7 |
| 3 | 494 | 0.4242 | 0.4966 | 14.6 | 90.3 | 87.9 |
| 7 | 490 | 0.3757 | 0.4354 | 13.7 | 90.6 | 86.9 |
| 14 | 483 | 0.2881 | 0.3584 | 19.6 | 93 | 91.5 |
| 20 | 477 | 0.2393 | 0.3136 | 23.7 | 94.8 | 92.7 |

## Market basket, HAR-X

| h | n | qlike_har | qlike_naive | gain_pct | cover90_har | cover90_naive |
|---|---|---|---|---|---|---|
| 1 | 496 | 0.4433 | 0.5823 | 23.9 | 89.7 | 86.9 |
| 2 | 495 | 0.4361 | 0.5262 | 17.1 | 86.7 | 87.7 |
| 3 | 494 | 0.4269 | 0.4966 | 14 | 89.7 | 87.9 |
| 7 | 490 | 0.3897 | 0.4354 | 10.5 | 89.4 | 86.9 |
| 14 | 483 | 0.308 | 0.3584 | 14.1 | 94 | 91.5 |
| 20 | 477 | 0.2468 | 0.3136 | 21.3 | 94.3 | 92.7 |
