# Q4.3 Market head (the tide): evaluation

Generated 2026-12-03T19:43:52 by `python -m marketcast.baselines.market_head` (src/marketcast/baselines/market_head.py). Folds F4, F5, F6, F7; horizons 20, 63, 84, 126.

Target: Z_M,h = sum of the next h daily log returns of the traded-value-weighted MC500 aggregate (`mkt_ell`, held-out companies excluded) / (EWMA sigma_M,t sqrt h). Variance target: the h-window sum of the Nifty 50 OHLC RV2 (`m_rv2`, rv_method = ohlc). B0-market: Z ~ N(0, s^2), s = training std of daily market z; variance h sigma^2 exp(2 mu_v + 2 sd_v^2). Tide = w_h x (equal-weighted sign-restricted univariate QR combination) + (1 - w_h) x B0, w_h chosen on the fold's validation dates. Layout (D-37): h <= 63 test = validation year + 1; h = 84, 126 test = validation year + 2.

Columns: CRPS is the quantile-integral CRPS (2 x mean pinball over 1,000 levels of the 11-knot quantile function, the same rule for every model) relative to B0-market on identical dates (negative = better); `comb` = the unshrunk combination (w = 1), `unc` = its unconditional quantiles (every slope zeroed); DM t = Newey-West (lag h) t of the daily CRPS difference tide - B0. R2 = out-of-sample R^2 of the median vs the training historical mean on NON-overlapping dates (every h-th date; n_nonov of them); CW p = one-sided Clark-West p (daily dates, Newey-West lag h). QLIKE: HAR-IV vs B0-market variance. n_eff = dates / h (independent windows).

## Interpretation (written by hand for the 2026-12-03 run; regenerating the file drops this section)

1. **The tide is within the literature's band and no better.** Pooled test CRPS vs B0-market: -0.9% (h=20), -1.6% (63), 0.0% (84), -0.2% (126); none significant at 5% (DM t -1.7, -1.9, n/a, -1.2). The expectations table allows 0% to -2% at 63, 0% to -1.5% at 84, about 0% at 126.
2. **Almost all of the gain over B0 comes from calibrating the unconditional distribution, not from the predictors.** The training std of Z_M,h is 1.16-1.27, but B0-market's scale (the daily z std) is 1.05, so B0-market is too narrow at long h. It also has zero drift. `unc` (every slope zeroed) already gets -2.1% / -2.0% at 20 / 63. Predictor-only skill (the combination median vs the unconditional median) is nil: pooled test R^2 -0.1%, +0.5%, -1.2%, -0.7%; Clark-West p 0.58, 0.10, 0.78, 0.71.
3. **R^2 vs the historical mean** (pooled test, non-overlapping): +2.1% (20; CW p 0.02), +0.2%, -1.9%, -3.2%, on 52 / 16 / 12 / 8 dates. The four cells above 10% were investigated (see Leak checks) and are not leaks:
   - The point-in-time rebuild of every input from truncated data is exact.
   - Making the predictors 21 sessions staler leaves R^2 unchanged.
   - In those cells the combination median is almost constant (sd <= 0.008). It sits at the training median of Z (+0.16..+0.21), which lies above the training mean (about 0, pulled down by 2008) because the distribution is negatively skewed. In the bull years 2021 and 2023 that median-vs-mean gap scores as "R^2". The F4 126 cell has 2 dates.
4. **w_h is not "small", it is noisy.** Per fold it flips between 0 and 1 (mean 0.60 / 0.65 / 0.00 / 0.25). The curves are nearly linear in w, because the combination differs from B0 mainly by a constant shift and widening. A w of 1 means "use the unconditional quantiles"; it says nothing about the predictors.
5. **Variance:** HAR-IV vs B0-market QLIKE, pooled test: -44%, -48%, -38%, -48% (validation: -15%, -24%, -22%, -3%). This is inside the expected -20% to -45% band, but per fold it is unstable: F4 validation +79% / +194% at 20 / 63, F6 test 84 +102%, F7 test 63 +81%. Only 24-72 anchors carry India VIX, which starts 2014-05. The fitted IV slope is 0.6-1.9 with a negative RV63 slope (collinearity). Neither the non-negative-slope HAR nor anchors every 5 sessions is better on validation at every horizon (variants table), so the specified OLS form is kept.
6. **Signs that the data contradicted (zeroed at most quantiles):**
   - tsmom_12_1 slopes negative at every h (reversal, not momentum).
   - brent_inr_21 is positive at 20-84.
   - fpi_3m is negative (contrarian).
   - vrp is negative at 63-126.
   - drawdown_252 is positive at 20 / 63 (short-horizon continuation) but kept at 84 / 126 (reversal).
   - in_term_spread is negative except in F7.
   Equal weighting over 12 predictors with these zeros keeps the combination close to the unconditional quantiles, which is the intended safety property.
7. **Series note:** `m_ell` in market.parquet is NOT the MC500 aggregate. It is the official Nifty 50 from 2012-07 and the aggregate only before (build.py line 155). The tide uses `mkt_ell` (the traded-value-weighted MC500 ex-held-out aggregate) with sigma recomputed by the same EWMA recipe; `--series m` switches to the spliced series. The two correlate at only 0.91 daily (std 1.23% vs 1.01%).

## Validation (w_h is chosen here: in-sample for w)

| fold | h | n | n_eff | w_h | CRPS tide | DM t | CRPS comb | CRPS unc | R2 tide | R2 comb | R2 comb vs unc | n_nonov | CW p tide | CW p comb | QLIKE HAR vs B0 | anchors (eff) | HAR n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F4 | 20 | 205 | 10.2 | 0.0 | +0.0% | n/a | +1.1% | +0.4% | +0.0% | -6.5% | -2.0% | 11 | 0.37 | 0.66 | +79.0% | 128 (134) | 37 |
| F4 | 63 | 162 | 2.6 | 0.0 | +0.0% | n/a | +1.6% | +1.5% | +6.2% | +5.6% | -0.3% | 3 | 0.16 | 0.17 | +193.9% | 126 (42) | 30 |
| F4 | 84 | 244 | 2.9 | 0.0 | +0.0% | n/a | +1.0% | +0.5% | +2.2% | +2.2% | -0.2% | 3 | 0.04 | 0.05 | -7.2% | 125 (31) | 28 |
| F4 | 126 | 244 | 1.9 | 0.0 | +0.0% | n/a | +8.6% | +7.7% | +35.9% | -29.7% | -10.9% | 2 | 0.00 | 1.00 | +27.5% | 123 (20) | 24 |
| F5 | 20 | 211 | 10.6 | 1.0 | -1.6% | -2.60 | -1.6% | -1.5% | -2.6% | -2.6% | -0.3% | 11 | 0.66 | 0.66 | -22.9% | 139 (146) | 48 |
| F5 | 63 | 168 | 2.7 | 1.0 | -0.3% | -1.52 | -0.3% | -0.1% | +0.6% | +0.6% | -0.0% | 3 | 0.34 | 0.34 | -29.2% | 137 (46) | 41 |
| F5 | 84 | 250 | 3.0 | 0.0 | +0.0% | n/a | +0.7% | +0.9% | +0.3% | +0.7% | +0.1% | 3 | 0.82 | 0.83 | -28.4% | 136 (34) | 39 |
| F5 | 126 | 250 | 2.0 | 1.0 | -2.1% | -2.19 | -2.1% | -2.1% | +2.2% | +2.2% | +2.0% | 2 | 0.00 | 0.00 | -21.3% | 134 (22) | 35 |
| F6 | 20 | 209 | 10.4 | 1.0 | -3.2% | -1.74 | -3.2% | -2.6% | +31.0% | +31.0% | +3.9% | 11 | 0.00 | 0.00 | -41.3% | 151 (159) | 60 |
| F6 | 63 | 166 | 2.6 | 1.0 | -0.6% | -1.68 | -0.6% | -0.0% | +3.7% | +3.7% | +1.0% | 3 | 0.00 | 0.00 | -40.2% | 149 (50) | 53 |
| F6 | 84 | 248 | 3.0 | 0.0 | +0.0% | n/a | +0.5% | +0.4% | +3.1% | +4.4% | -2.5% | 3 | 0.02 | 0.01 | -59.8% | 148 (37) | 51 |
| F6 | 126 | 248 | 2.0 | 0.0 | +0.0% | n/a | +1.7% | +0.7% | +0.7% | +1.4% | -3.6% | 2 | 0.10 | 0.25 | -65.7% | 146 (24) | 47 |
| F7 | 20 | 209 | 10.4 | 0.4 | -0.2% | -0.13 | +0.2% | +0.3% | -0.7% | -7.2% | -1.6% | 11 | 0.56 | 0.56 | +13.2% | 163 (171) | 72 |
| F7 | 63 | 166 | 2.6 | 0.6 | -0.4% | -0.10 | -0.2% | -0.2% | -1.9% | -4.7% | -4.7% | 3 | 0.59 | 0.51 | -7.7% | 161 (54) | 65 |
| F7 | 84 | 248 | 3.0 | 0.0 | +0.0% | n/a | +5.4% | +4.7% | +4.7% | -6.5% | -5.4% | 3 | 0.22 | 0.71 | +6.8% | 160 (40) | 63 |
| F7 | 126 | 248 | 2.0 | 0.0 | +0.0% | n/a | +4.6% | +3.5% | +2.5% | +0.2% | +0.4% | 2 | 0.30 | 0.46 | +12.7% | 158 (26) | 59 |

### Pooled over folds (val)

| h | n | n_nonov | mean w_h | CRPS tide | DM t | CRPS comb | CRPS unc | R2 tide | R2 comb | R2 comb vs unc | CW p tide | CW p comb | CW p comb vs unc | CW p comb (daily, NW) | QLIKE HAR vs B0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 834 | 44 | 0.60 | -1.2% | -2.16 | -0.9% | -0.9% | +0.6% | -0.8% | -0.4% | 0.32 | 0.38 | 0.76 | 0.35 | -14.6% |
| 63 | 662 | 12 | 0.65 | -0.3% | -0.48 | +0.0% | +0.2% | +1.0% | +0.9% | -0.2% | 0.07 | 0.16 | 0.63 | 0.09 | -24.2% |
| 84 | 990 | 12 | 0.00 | +0.0% | n/a | +1.5% | +1.3% | +1.0% | +1.0% | -0.4% | 0.19 | 0.26 | 0.76 | 0.36 | -21.6% |
| 126 | 990 | 8 | 0.25 | -0.8% | -1.26 | +2.4% | +1.7% | +1.8% | +1.3% | -0.6% | 0.27 | 0.25 | 0.60 | 0.26 | -3.3% |

## Test (out of sample)

| fold | h | n | n_eff | w_h | CRPS tide | DM t | CRPS comb | CRPS unc | R2 tide | R2 comb | R2 comb vs unc | n_nonov | CW p tide | CW p comb | QLIKE HAR vs B0 | anchors (eff) | HAR n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F4 | 20 | 250 | 12.5 | 0.0 | +0.0% | n/a | -1.8% | -1.7% | +0.0% | -1.3% | -0.7% | 13 | 0.51 | 0.55 | -47.0% | 128 (134) | 37 |
| F4 | 63 | 250 | 4.0 | 0.0 | +0.0% | n/a | +0.4% | +0.3% | +0.8% | +0.7% | -0.1% | 4 | 0.62 | 0.65 | -51.1% | 126 (42) | 30 |
| F4 | 84 | 248 | 3.0 | 0.0 | +0.0% | n/a | -1.5% | +0.1% | -13.2% | -13.3% | +1.5% | 3 | 0.97 | 0.97 | -68.3% | 125 (31) | 28 |
| F4 | 126 | 248 | 2.0 | 0.0 | +0.0% | n/a | -5.0% | -4.5% | -12.1% | +2.3% | -0.8% | 2 | 0.86 | 0.18 | -62.7% | 123 (20) | 24 |
| F5 | 20 | 248 | 12.4 | 1.0 | -1.8% | -1.08 | -1.8% | -1.4% | +23.3% | +23.3% | +3.0% | 13 | 0.00 | 0.00 | -66.7% | 139 (146) | 48 |
| F5 | 63 | 248 | 3.9 | 1.0 | +0.5% | +0.70 | +0.5% | +0.6% | -3.4% | -3.4% | +0.5% | 4 | 0.98 | 0.98 | -64.2% | 137 (46) | 41 |
| F5 | 84 | 248 | 3.0 | 0.0 | +0.0% | n/a | -0.7% | -0.3% | +0.6% | -0.1% | -1.1% | 3 | 0.29 | 0.28 | +35.3% | 136 (34) | 39 |
| F5 | 126 | 248 | 2.0 | 1.0 | -1.9% | -1.89 | -1.9% | -1.4% | +2.0% | +2.0% | +2.4% | 2 | 0.05 | 0.05 | +26.0% | 134 (22) | 35 |
| F6 | 20 | 248 | 12.4 | 1.0 | +0.2% | +0.14 | +0.2% | +0.6% | -7.4% | -7.4% | -0.7% | 13 | 0.60 | 0.60 | +8.4% | 151 (159) | 60 |
| F6 | 63 | 248 | 3.9 | 1.0 | -0.0% | -0.04 | -0.0% | +0.1% | -0.8% | -0.8% | -0.8% | 4 | 0.72 | 0.72 | +13.2% | 149 (50) | 53 |
| F6 | 84 | 245 | 2.9 | 0.0 | +0.0% | n/a | +0.6% | +0.1% | +1.2% | -0.2% | -2.8% | 3 | 0.00 | 0.09 | +101.5% | 148 (37) | 51 |
| F6 | 126 | 245 | 1.9 | 0.0 | +0.0% | n/a | +1.1% | +0.3% | +0.3% | +0.1% | -2.2% | 2 | 0.00 | 0.00 | +15.0% | 146 (24) | 47 |
| F7 | 20 | 245 | 12.2 | 0.4 | -2.4% | -2.37 | -5.7% | -5.0% | +3.5% | +11.7% | +0.8% | 13 | 0.00 | 0.00 | -21.6% | 163 (171) | 72 |
| F7 | 63 | 245 | 3.9 | 0.6 | -4.7% | -5.85 | -7.7% | -6.3% | -0.8% | +3.1% | +3.5% | 4 | 1.00 | 0.00 | +80.6% | 161 (54) | 65 |
| F7 | 84 | 246 | 2.9 | 0.0 | +0.0% | n/a | -0.8% | -0.7% | -7.3% | +3.7% | +2.9% | 3 | 0.51 | 0.43 | -63.1% | 160 (40) | 63 |
| F7 | 126 | 246 | 2.0 | 0.0 | +0.0% | n/a | -1.0% | -1.1% | -7.1% | +2.0% | +1.8% | 2 | 0.53 | 0.51 | -77.6% | 158 (26) | 59 |

### Pooled over folds (test)

| h | n | n_nonov | mean w_h | CRPS tide | DM t | CRPS comb | CRPS unc | R2 tide | R2 comb | R2 comb vs unc | CW p tide | CW p comb | CW p comb vs unc | CW p comb (daily, NW) | QLIKE HAR vs B0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 991 | 52 | 0.60 | -0.9% | -1.69 | -2.5% | -2.1% | +2.1% | +3.2% | -0.1% | 0.02 | 0.09 | 0.58 | 0.06 | -44.1% |
| 63 | 991 | 16 | 0.65 | -1.6% | -1.93 | -2.5% | -2.0% | +0.2% | +0.8% | +0.5% | 0.43 | 0.25 | 0.10 | 0.27 | -48.2% |
| 84 | 987 | 12 | 0.00 | +0.0% | n/a | -0.3% | -0.1% | -1.9% | -1.1% | -1.2% | 0.81 | 0.78 | 0.78 | 0.62 | -37.5% |
| 126 | 987 | 8 | 0.25 | -0.2% | -1.24 | -0.6% | -0.9% | -3.2% | +1.0% | -0.7% | 0.86 | 0.05 | 0.71 | 0.05 | -47.5% |

Dispersion check (why `unc` beats B0): training std of Z_M,h vs the B0 scale s (mean over folds): h=20: 1.27 vs 1.05, h=63: 1.24 vs 1.05, h=84: 1.20 vs 1.05, h=126: 1.16 vs 1.05.

## Leak checks (automated)

- Point-in-time rebuild on 8 validation / test dates (2019-01-01, 2019-07-01, 2020-05-07, 2020-11-03, 2021-06-07, 2022-01-03, 2022-07-04, 2023-07-03): max |difference| of the predictors and HAR inputs = 0; missing-value pattern identical: True.
- F4 h=126 val (R2 tide +35.9%, comb -29.7%, 2 non-overlapping dates): comb median R2 with X[t-21] -24.7% vs -29.7% fresh; comb median ranges +0.10..+0.12 (sd 0.008); unconditional median +0.10 vs training mean +0.08; realised mean of y -0.02; R2 comb vs the unconditional median -10.9%.
- F5 h=20 test (R2 tide +23.3%, comb +23.3%, 13 non-overlapping dates): comb median R2 with X[t-21] +23.5% vs +23.3% fresh; comb median ranges +0.18..+0.19 (sd 0.003); unconditional median +0.16 vs training mean -0.00; realised mean of y +0.46; R2 comb vs the unconditional median +3.0%.
- F6 h=20 val (R2 tide +31.0%, comb +31.0%, 11 non-overlapping dates): comb median R2 with X[t-21] +31.0% vs +31.0% fresh; comb median ranges +0.20..+0.21 (sd 0.003); unconditional median +0.18 vs training mean -0.01; realised mean of y +0.52; R2 comb vs the unconditional median +3.9%.
- F7 h=20 test (R2 tide +3.5%, comb +11.7%, 13 non-overlapping dates): comb median R2 with X[t-21] +11.5% vs +11.7% fresh; comb median ranges +0.21..+0.23 (sd 0.005); unconditional median +0.21 vs training mean +0.04; realised mean of y +0.74; R2 comb vs the unconditional median +0.8%.

## Sensitivity variants (pooled over folds)

The specified head is `spec`. The other rows change one choice each; they were added AFTER the first run (F4 validation QLIKE of the OLS HAR at h = 20 / 63 was +79% / +194% on ~30-37 HAR anchors; per-fold w_h flips between 0 and 1). Any switch must be justified by the VALIDATION columns only.

| variant | what | h | val CRPS tide | val QLIKE | val mean w | test CRPS tide | test R2 tide | test R2 vs unc | test QLIKE |
|---|---|---|---|---|---|---|---|---|---|
| spec | as specified: anchors every 21, w_h on the fold's validation year, OLS HAR | 20 | -1.2% | -14.6% | 0.60 | -0.9% | +2.1% | -0.1% | -44.1% |
| spec | as specified: anchors every 21, w_h on the fold's validation year, OLS HAR | 63 | -0.3% | -24.2% | 0.65 | -1.6% | +0.2% | +0.5% | -48.2% |
| spec | as specified: anchors every 21, w_h on the fold's validation year, OLS HAR | 84 | +0.0% | -21.6% | 0.00 | +0.0% | -1.9% | -1.2% | -37.5% |
| spec | as specified: anchors every 21, w_h on the fold's validation year, OLS HAR | 126 | -0.8% | -3.3% | 0.25 | -0.2% | -3.2% | -0.7% | -47.5% |
| w_expanding | w_h on the pooled validation years of folds <= k (walk-forward pooled validation) | 20 | -1.1% | -14.6% | 0.75 | -1.8% | +4.0% | -0.1% | -44.1% |
| w_expanding | w_h on the pooled validation years of folds <= k (walk-forward pooled validation) | 63 | -0.1% | -24.2% | 0.20 | -1.4% | +0.0% | +0.5% | -48.2% |
| w_expanding | w_h on the pooled validation years of folds <= k (walk-forward pooled validation) | 84 | +0.0% | -21.6% | 0.00 | +0.0% | -1.9% | -1.2% | -37.5% |
| w_expanding | w_h on the pooled validation years of folds <= k (walk-forward pooled validation) | 126 | +0.0% | -3.3% | 0.00 | +0.0% | -3.3% | -0.7% | -47.5% |
| har_nonneg | HAR slopes constrained >= 0 | 20 | -1.2% | -13.0% | 0.60 | -0.9% | +2.1% | -0.1% | -21.4% |
| har_nonneg | HAR slopes constrained >= 0 | 63 | -0.3% | -22.5% | 0.65 | -1.6% | +0.2% | +0.5% | -25.6% |
| har_nonneg | HAR slopes constrained >= 0 | 84 | +0.0% | -29.7% | 0.00 | +0.0% | -1.9% | -1.2% | -44.0% |
| har_nonneg | HAR slopes constrained >= 0 | 126 | -0.8% | -5.2% | 0.25 | -0.2% | -3.2% | -0.7% | -43.0% |
| every5 | anchors every 5 sessions (QR and HAR) | 20 | -1.3% | -14.9% | 0.57 | -0.5% | +1.5% | -0.0% | -33.9% |
| every5 | anchors every 5 sessions (QR and HAR) | 63 | -0.8% | -22.5% | 0.62 | -1.7% | +0.7% | +0.2% | -34.7% |
| every5 | anchors every 5 sessions (QR and HAR) | 84 | -0.3% | -18.7% | 0.25 | +0.0% | -2.0% | -1.8% | -33.8% |
| every5 | anchors every 5 sessions (QR and HAR) | 126 | -1.3% | +4.1% | 0.25 | -0.0% | -3.1% | -0.6% | -41.0% |

## Predictors that survived the sign restriction

Cell: quantiles (of 11) whose slope kept its declared sign / standardised median slope (b_0.5 x sd(x), Z units per 1 sd, before restriction) / training anchors with the predictor. Sign column = the declared sign.

### h = 20

| predictor | sign | F4 | F5 | F6 | F7 |
|---|---|---|---|---|---|
| vrp | + | 5/11 -0.01 n=49 | 5/11 +0.04 n=60 | 6/11 +0.01 n=72 | 6/11 +0.01 n=84 |
| tsmom_12_1 | + | 2/11 -0.06 n=128 | 1/11 -0.06 n=139 | 2/11 -0.09 n=151 | 3/11 -0.04 n=163 |
| tsmom_3m | + | 7/11 +0.04 n=128 | 6/11 +0.04 n=139 | 6/11 +0.02 n=151 | 8/11 +0.02 n=163 |
| us_ret_21 | + | 5/11 +0.02 n=128 | 5/11 +0.03 n=139 | 3/11 +0.06 n=151 | 5/11 +0.05 n=163 |
| brent_inr_21 | - | 3/11 +0.06 n=128 | 3/11 +0.06 n=139 | 1/11 +0.09 n=151 | 0/11 +0.08 n=163 |
| usdinr_21 | - | 5/11 +0.01 n=128 | 5/11 +0.01 n=139 | 6/11 -0.01 n=151 | 5/11 -0.01 n=163 |
| us10y_chg_21 | - | 7/11 -0.26 n=128 | 8/11 -0.01 n=139 | 5/11 +0.00 n=151 | 5/11 +0.01 n=163 |
| in_term_spread | + | 3/11 +0.08 n=80 | 4/11 +0.10 n=91 | 2/11 +0.12 n=103 | 5/11 +0.19 n=115 |
| fpi_3m | + | 7/11 -0.02 n=128 | 7/11 -0.03 n=139 | 4/11 -0.03 n=151 | 2/11 -0.05 n=163 |
| dispersion_21 | - | 1/11 +0.08 n=128 | 1/11 +0.08 n=139 | 4/11 +0.01 n=151 | 3/11 +0.03 n=163 |
| connectedness_63 | + | 4/11 -0.01 n=128 | 4/11 -0.02 n=139 | 5/11 -0.02 n=151 | 5/11 -0.04 n=163 |
| drawdown_252 | - | 5/11 +0.05 n=128 | 6/11 +0.05 n=139 | 7/11 +0.03 n=151 | 5/11 +0.06 n=163 |

### h = 63

| predictor | sign | F4 | F5 | F6 | F7 |
|---|---|---|---|---|---|
| vrp | + | 4/11 -0.21 n=47 | 5/11 -0.25 n=58 | 5/11 -0.03 n=70 | 5/11 -0.01 n=82 |
| tsmom_12_1 | + | 0/11 -0.14 n=126 | 0/11 -0.14 n=137 | 1/11 -0.16 n=149 | 1/11 -0.14 n=161 |
| tsmom_3m | + | 5/11 +0.07 n=126 | 5/11 +0.06 n=137 | 5/11 +0.05 n=149 | 5/11 +0.12 n=161 |
| us_ret_21 | + | 5/11 +0.02 n=126 | 5/11 +0.02 n=137 | 5/11 +0.03 n=149 | 4/11 +0.09 n=161 |
| brent_inr_21 | - | 2/11 +0.08 n=126 | 2/11 +0.08 n=137 | 1/11 +0.12 n=149 | 1/11 +0.15 n=161 |
| usdinr_21 | - | 10/11 -0.01 n=126 | 9/11 -0.01 n=137 | 7/11 -0.01 n=149 | 5/11 -0.05 n=161 |
| us10y_chg_21 | - | 7/11 -0.03 n=126 | 7/11 -0.03 n=137 | 4/11 -0.00 n=149 | 3/11 +0.04 n=161 |
| in_term_spread | + | 3/11 -0.23 n=78 | 2/11 -0.18 n=89 | 1/11 -0.15 n=101 | 5/11 +0.27 n=113 |
| fpi_3m | + | 3/11 -0.01 n=126 | 2/11 -0.14 n=137 | 2/11 -0.30 n=149 | 3/11 -0.24 n=161 |
| dispersion_21 | - | 1/11 +0.11 n=126 | 1/11 +0.11 n=137 | 3/11 +0.03 n=149 | 6/11 +0.19 n=161 |
| connectedness_63 | + | 2/11 -0.03 n=126 | 3/11 -0.03 n=137 | 6/11 +0.01 n=149 | 5/11 -0.12 n=161 |
| drawdown_252 | - | 5/11 +0.05 n=126 | 6/11 +0.04 n=137 | 9/11 +0.04 n=149 | 8/11 +0.08 n=161 |

### h = 84

| predictor | sign | F4 | F5 | F6 | F7 |
|---|---|---|---|---|---|
| vrp | + | 5/11 -0.28 n=46 | 4/11 -0.33 n=57 | 5/11 -0.07 n=69 | 5/11 -0.04 n=81 |
| tsmom_12_1 | + | 3/11 -0.18 n=125 | 3/11 -0.21 n=136 | 3/11 -0.22 n=148 | 4/11 -0.17 n=160 |
| tsmom_3m | + | 6/11 +0.11 n=125 | 4/11 +0.09 n=136 | 4/11 +0.02 n=148 | 4/11 +0.12 n=160 |
| us_ret_21 | + | 2/11 +0.06 n=125 | 2/11 -0.05 n=136 | 2/11 -0.05 n=148 | 3/11 -0.02 n=160 |
| brent_inr_21 | - | 0/11 +0.10 n=125 | 0/11 +0.08 n=136 | 1/11 +0.12 n=148 | 3/11 +0.14 n=160 |
| usdinr_21 | - | 5/11 +0.05 n=125 | 5/11 +0.04 n=136 | 5/11 +0.08 n=148 | 6/11 +0.04 n=160 |
| us10y_chg_21 | - | 5/11 -0.07 n=125 | 5/11 -0.04 n=136 | 4/11 -0.07 n=148 | 4/11 -0.04 n=160 |
| in_term_spread | + | 5/11 -0.15 n=77 | 0/11 -0.16 n=88 | 0/11 -0.07 n=100 | 3/11 +0.26 n=112 |
| fpi_3m | + | 6/11 -0.15 n=125 | 4/11 -0.16 n=136 | 3/11 -0.20 n=148 | 3/11 -0.23 n=160 |
| dispersion_21 | - | 0/11 +0.10 n=125 | 2/11 +0.10 n=136 | 4/11 -0.11 n=148 | 2/11 +0.03 n=160 |
| connectedness_63 | + | 2/11 -0.05 n=125 | 4/11 -0.05 n=136 | 6/11 +0.16 n=148 | 6/11 +0.09 n=160 |
| drawdown_252 | - | 5/11 -0.11 n=125 | 6/11 -0.11 n=136 | 8/11 -0.10 n=148 | 7/11 -0.07 n=160 |

### h = 126

| predictor | sign | F4 | F5 | F6 | F7 |
|---|---|---|---|---|---|
| vrp | + | 6/11 -0.14 n=44 | 2/11 -0.26 n=55 | 4/11 -0.08 n=67 | 5/11 -0.03 n=79 |
| tsmom_12_1 | + | 0/11 -0.31 n=123 | 0/11 -0.28 n=134 | 0/11 -0.24 n=146 | 0/11 -0.29 n=158 |
| tsmom_3m | + | 4/11 +0.07 n=123 | 4/11 +0.07 n=134 | 3/11 +0.05 n=146 | 5/11 +0.04 n=158 |
| us_ret_21 | + | 4/11 -0.11 n=123 | 3/11 -0.20 n=134 | 3/11 -0.14 n=146 | 4/11 -0.13 n=158 |
| brent_inr_21 | - | 9/11 -0.03 n=123 | 8/11 -0.05 n=134 | 6/11 -0.16 n=146 | 8/11 -0.04 n=158 |
| usdinr_21 | - | 5/11 +0.11 n=123 | 5/11 +0.10 n=134 | 6/11 +0.12 n=146 | 6/11 +0.11 n=158 |
| us10y_chg_21 | - | 8/11 -0.07 n=123 | 8/11 -0.09 n=134 | 7/11 -0.08 n=146 | 7/11 -0.06 n=158 |
| in_term_spread | + | 10/11 -0.12 n=75 | 2/11 -0.16 n=86 | 2/11 -0.16 n=98 | 6/11 +0.21 n=110 |
| fpi_3m | + | 3/11 -0.15 n=123 | 4/11 -0.10 n=134 | 4/11 -0.12 n=146 | 5/11 -0.12 n=158 |
| dispersion_21 | - | 3/11 +0.19 n=123 | 3/11 +0.06 n=134 | 4/11 -0.02 n=146 | 4/11 +0.03 n=158 |
| connectedness_63 | + | 2/11 -0.12 n=123 | 3/11 -0.11 n=134 | 5/11 +0.08 n=146 | 4/11 +0.04 n=158 |
| drawdown_252 | - | 8/11 -0.19 n=123 | 8/11 -0.24 n=134 | 9/11 -0.24 n=146 | 8/11 -0.20 n=158 |

## Predictor definitions (source, lag, declared sign and reason)

| predictor | source | point-in-time lag | sign | reason |
|---|---|---|---|---|
| vrp | NSE EOD India VIX (market.parquet `vix`) and Nifty 50 OHLC RV2 | session t close (EOD exception) | + | implied above realised variance is a risk premium that predicts higher returns at 1-6 months (Bollerslev-Tauchen-Zhou 2009) |
| tsmom_12_1 | MC500 aggregate `mkt_ell` | rows t-251..t-21 | + | a positive 12-1 month trend persists for up to a year in equity indices (Moskowitz-Ooi-Pedersen 2012) |
| tsmom_3m | MC500 aggregate `mkt_ell` | rows t-62..t | + | the same time-series momentum at a quarterly lookback (Moskowitz-Ooi-Pedersen 2012) |
| us_ret_21 | FRED NASDAQCOM | as of t 15:30 IST: US close of calendar day <= t-1 | + | lagged US returns lead non-US markets, not the reverse (Rapach-Strauss-Zhou 2013) |
| brent_inr_21 | FRED DCOILBRENTEU x DEXINUS | as of t 15:30 IST: prints of day <= t-1 | - | oil price rises predict lower returns at a monthly lag; India is a net oil importer (Driesprong-Jacobsen-Maat 2008) |
| usdinr_21 | FRED DEXINUS | as of t 15:30 IST: prints of day <= t-1 | - | rupee depreciation marks global-dollar tightening and FPI risk-off, which persists (Miranda-Agrippino-Rey 2020) |
| us10y_chg_21 | FRED DGS10 | as of t 15:30 IST: prints of day <= t-1 | - | rising US yields tighten global financial conditions and pull flows out of EM (Miranda-Agrippino-Rey 2020) |
| in_term_spread | FRED INDIRLTLT01STM - IRSTCI01INM156N (monthly) | month end + 35 days | + | a steep term spread signals high expected returns over the business cycle (Campbell 1987; Fama-French 1989) |
| fpi_3m | NSDL FPI_EQUITY_NET (monthly) | first day of the next month 09:00 IST | + | net foreign buying is price pressure in an inelastic market (Gabaix-Koijen 2021); weak since 2015 |
| dispersion_21 | panel z, MC500 ex-held-out | rows t-20..t | - | high cross-sectional return dispersion predicts lower market returns (Maio 2016) |
| connectedness_63 | panel z, MC500 ex-held-out | rows t-62..t | + | high average correlation is high systematic risk and predicts higher market returns (Pollet-Wilson 2010) |
| drawdown_252 | MC500 aggregate `mkt_ell` | rows t-251..t | - | a deeper drawdown (more negative) precedes higher returns: time-varying risk premium / valuation reversion |
