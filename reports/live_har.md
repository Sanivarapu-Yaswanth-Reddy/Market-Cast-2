# Trader's hub volatility model: pooled HAR-RV on 15-minute bars

Fitted 2026-12-08T13:01:08+00:00 by `python -m marketcast live fit` (src/marketcast/live/har.py).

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
