# Q4.1 Estimated loadings and sector correlations

Generated 2026-12-03T19:43:54 by `python -m marketcast graph loadings` (`graph/loadings.py`, tests `tests/test_loadings.py`). Cache `data/graph/loadings.npz`.

Everything below is MEASURED from the cache unless marked *hypothesis*. Statistics use refreshes before the vault start (2026-01-01) only and held-in MC500 members on the refresh day unless stated; the cache itself covers every panel row (a data builder, as `graph dependence`).

## Build

- build time: 90 s (4-core laptop, numpy only)
- refreshes: 976 in the cache (2007-02-06..2026-11-09, every 5 sessions); 934 before the vault
- companies: 2399 (231 held-out); sectors: 23 (`Unclassified` = sector -1, gamma 0)
- window 104 weeks of 5-session log returns; < 52 valid weeks -> sector prior
- market factor M vs `market.parquet` mkt_ell (the tide target): max |diff| 1.39e-09 over 5210 sessions (same formula, recomputed)

## Cross-section at the last pre-vault refresh (2025-12-31)

MC500 held-in members: 423; with a joint fit (>= 52 weeks, sector regressor present): 411; short history (prior, FLAG_SHORT): 12; gamma from prior (sole member, FLAG_GAMMA_PRIOR): 0; no sector: 1.

| loading | median | IQR | raw median | raw IQR | mean shrink 1-w | share with w < 0.5 |
|---|---|---|---|---|---|---|
| beta | 1.110 | 0.912-1.309 | 1.081 | 0.816-1.379 | 0.295 | 0.117 |
| gamma | 0.469 | 0.293-0.736 | 0.492 | 0.219-0.875 | 0.466 | 0.443 |

Common share of weekly variance (beta^2 var M + gamma^2 var X_S) / (that + resid var), joint fits: median 0.314, IQR 0.238-0.422. Weekly market vol 0.0252 (0.182 annualised).

Traded-value weighting: the 50 most traded joint-fit stocks have median beta 0.898 (raw 0.833) against 1.126 for the rest; median gamma 0.558 vs 0.456. M is the 60-day median traded-value-weighted MC500 (the spec's stand-in until free-float weights, gap G4), so high-turnover names weigh more than their market cap and large, steady banks can show betas well below 1.

Held-out companies: 231; with their own fit at this refresh: 161 (their rows exist because they are scored; no aggregate, prior, tau^2, matrix, variance or nu uses them; `test_heldout_columns_never_move_held_in_values`).

### Per sector

| sector | members_on_day | MC500_joint_fits | median_beta | median_gamma | sec_vol_ann | R_ok |
|---|---|---|---|---|---|---|
| Automobile and Auto Components | 44 | 28 | 1.069 | 0.372 | 0.111 | True |
| Capital Goods | 126 | 64 | 1.165 | 0.384 | 0.151 | True |
| Chemicals | 52 | 21 | 0.858 | 0.770 | 0.113 | True |
| Construction | 33 | 12 | 1.203 | 0.505 | 0.272 | True |
| Construction Materials | 13 | 8 | 0.929 | 0.621 | 0.137 | True |
| Consumer Durables | 41 | 12 | 1.021 | 0.406 | 0.125 | True |
| Consumer Services | 40 | 16 | 0.983 | 0.251 | 0.154 | True |
| Diversified | 2 | 1 | 1.034 | 0.048 | 0.216 | True |
| Fast Moving Consumer Goods | 51 | 23 | 0.949 | 0.479 | 0.132 | True |
| Financial Services | 107 | 78 | 1.133 | 0.363 | 0.069 | True |
| Forest Materials | 2 | 0 | nan | nan | 0.236 | True |
| Healthcare | 80 | 39 | 0.952 | 0.793 | 0.112 | True |
| Information Technology | 46 | 24 | 1.215 | 0.777 | 0.192 | True |
| Media Entertainment & Publication | 11 | 3 | 0.951 | 0.458 | 0.202 | True |
| Metals & Mining | 29 | 16 | 1.167 | 0.849 | 0.171 | True |
| Oil Gas & Consumable Fuels | 17 | 12 | 1.284 | 0.726 | 0.114 | True |
| Power | 29 | 18 | 1.230 | 0.583 | 0.156 | True |
| Realty | 21 | 11 | 1.068 | 0.649 | 0.162 | True |
| Services | 20 | 9 | 1.086 | 0.015 | 0.127 | True |
| Telecommunication | 14 | 11 | 1.201 | 0.271 | 0.176 | True |
| Textiles | 17 | 3 | 1.021 | 0.504 | 0.198 | True |
| Unclassified | 73 | 0 | nan | nan | 0.145 | True |
| Utilities | 4 | 2 | 1.375 | 0.310 | 0.299 | True |

## Over time (pre-vault; per year: mean over ~4 refreshes of the cross-sectional median; nu at the year's last refresh)

| year | refreshes | median_beta | median_gamma | mean_shrink_beta | mean_shrink_gamma | nu_year_end | nu_mkt_year_end | mkt_vol_ann |
|---|---|---|---|---|---|---|---|---|
| 2007 | 46 | 1.013 | 0.346 | 0.374 | 0.577 | 6.691 | 7.953 | 0.285 |
| 2008 | 49 | 0.899 | 0.335 | 0.294 | 0.528 | 7.168 | 5.333 | 0.485 |
| 2009 | 48 | 0.850 | 0.327 | 0.245 | 0.483 | 7.169 | 4.630 | 0.561 |
| 2010 | 50 | 0.860 | 0.292 | 0.222 | 0.444 | 5.628 | 4.078 | 0.404 |
| 2011 | 50 | 0.897 | 0.266 | 0.225 | 0.510 | 5.828 | 4.818 | 0.255 |
| 2012 | 49 | 0.890 | 0.243 | 0.181 | 0.525 | 6.733 | 5.313 | 0.263 |
| 2013 | 50 | 0.873 | 0.210 | 0.196 | 0.544 | 6.664 | 5.548 | 0.225 |
| 2014 | 48 | 0.902 | 0.281 | 0.225 | 0.545 | 6.757 | 5.529 | 0.202 |
| 2015 | 50 | 1.002 | 0.350 | 0.255 | 0.529 | 6.988 | 5.377 | 0.214 |
| 2016 | 49 | 1.044 | 0.365 | 0.257 | 0.536 | 7.055 | 5.511 | 0.225 |
| 2017 | 50 | 1.059 | 0.360 | 0.234 | 0.521 | 7.177 | 5.807 | 0.182 |
| 2018 | 49 | 1.109 | 0.317 | 0.237 | 0.521 | 6.915 | 6.601 | 0.178 |
| 2019 | 49 | 1.051 | 0.294 | 0.203 | 0.545 | 6.687 | 6.754 | 0.199 |
| 2020 | 50 | 0.983 | 0.374 | 0.228 | 0.464 | 6.538 | 5.349 | 0.279 |
| 2021 | 49 | 0.956 | 0.446 | 0.277 | 0.493 | 6.698 | 5.576 | 0.276 |
| 2022 | 50 | 1.003 | 0.501 | 0.364 | 0.519 | 6.796 | 5.792 | 0.188 |
| 2023 | 49 | 1.058 | 0.501 | 0.357 | 0.485 | 6.943 | 5.964 | 0.167 |
| 2024 | 49 | 1.063 | 0.493 | 0.358 | 0.429 | 6.860 | 5.914 | 0.152 |
| 2025 | 50 | 1.098 | 0.475 | 0.302 | 0.449 | 6.961 | 5.876 | 0.182 |

## Down-market vs up-market sector correlation (Longin-Solnik)

Mean off-diagonal of the Ledoit-Wolf correlation of weekly sector excess returns, sectors valid in both matrices (excluding Unclassified), over all 934 pre-vault refreshes: R_down 0.010, R_up 0.008; R_down > R_up in 49.4% of refreshes. Sectors with >= 5 members only: R_down 0.008, R_up 0.004. Expectation down > up for the EXCESS returns the copula uses: **DOES NOT HOLD** on this measure.

Same estimator on TOTAL sector returns R_S = X_S + M: R_down 0.405, R_up 0.249, down > up in 99.7% of refreshes. Pooled over all pre-vault weeks (plain correlation, diagnostic only, not point in time):

| weeks | n | excess X_S mean offdiag | total R_S mean offdiag |
|---|---|---|---|
| M < 0 | 409 | 0.035 | 0.546 |
| M >= 0 | 590 | 0.013 | 0.385 |
| M <= p10 (-0.044) | 100 | 0.069 | 0.465 |
| M >= p90 (0.039) | 100 | 0.026 | 0.415 |

Reading: the down-market tightening documented by Longin-Solnik is large in the total returns, i.e. it travels mostly through the common market factor, which the decomposition carries via beta * M (the tide draw). What is left in the sector excess returns is small in level (compare the two pooled columns), and over a 104-week window split in two regimes it is below the estimation noise, so the rolling R_down and R_up differ little. Correlations conditioned on M are themselves biased by the conditioning (Boyer-Gibson-Loretan); compare rows within a column, not against an unconditional value.

Note: excess returns X_S = R_S - M are constrained to a traded-value-weighted sum of about zero, so their mean off-diagonal correlation is pulled negative by construction (equal-weighted pairs); the down-vs-up comparison is the informative part, not the level. Each regime matrix uses about half of 104 weeks (n_down median 43), so single-refresh values are noisy; Ledoit-Wolf intensity median down 0.60, up 0.55.

| year | down_mean_offdiag | up_mean_offdiag | share_down>up | down_(>=5 members) | up_(>=5 members) |
|---|---|---|---|---|---|
| 2007 | 0.014 | -0.001 | 0.978 | 0.013 | -0.003 |
| 2008 | 0.039 | 0.007 | 1.000 | 0.040 | 0.005 |
| 2009 | 0.044 | 0.010 | 1.000 | 0.044 | 0.007 |
| 2010 | 0.026 | 0.010 | 1.000 | 0.024 | 0.008 |
| 2011 | 0.005 | 0.006 | 0.360 | 0.002 | 0.005 |
| 2012 | -0.005 | 0.006 | 0.020 | -0.007 | 0.004 |
| 2013 | -0.007 | 0.004 | 0.000 | -0.009 | -0.000 |
| 2014 | -0.000 | 0.004 | 0.000 | -0.004 | -0.008 |
| 2015 | 0.002 | -0.002 | 0.940 | -0.001 | -0.011 |
| 2016 | 0.001 | 0.001 | 0.408 | -0.002 | -0.006 |
| 2017 | 0.006 | 0.010 | 0.000 | 0.004 | 0.006 |
| 2018 | 0.007 | 0.004 | 0.612 | 0.006 | 0.002 |
| 2019 | 0.003 | -0.001 | 0.939 | 0.000 | -0.001 |
| 2020 | 0.009 | 0.014 | 0.500 | 0.009 | 0.017 |
| 2021 | 0.011 | 0.031 | 0.000 | 0.011 | 0.033 |
| 2022 | 0.013 | 0.023 | 0.260 | 0.011 | 0.020 |
| 2023 | 0.009 | 0.007 | 0.673 | 0.007 | 0.003 |
| 2024 | 0.006 | 0.010 | 0.102 | 0.001 | 0.005 |
| 2025 | 0.005 | 0.002 | 0.620 | 0.000 | -0.001 |

## Stress-mixing degrees of freedom nu

Pooled ML Student-t dof of EWMA-standardised (lambda 0.97, past weeks only) weekly M and X_S, expanding window, bounds (3.0, 50.0). Last pre-vault refresh: nu 6.96, nu_mkt 5.88; range over pre-vault refreshes 4.97-8.54 (nu_mkt 3.00-8.28). On planted t(5) data the estimator returns 3.3-8 (test); a noisy standardiser biases it slightly low (measured offline on iid t(5): median 4.8 at lambda 0.97).

## Hypotheses (not measured here)

- *hypothesis*: weekly-estimated loadings transfer to 63/84/126-session horizons (no long-horizon beta check yet; Q4.4 acceptance 'common share from loadings matches the simulated paths' is where it gets tested).
- *hypothesis*: part of the low gamma level (median 0.47; 44% of joint fits get less than half their own estimate) is errors-in-variables attenuation from noisy leave-one-out sector aggregates and low-variance currents (Financials' excess return is small because Financials dominate M). Shown on synthetic data (tests: a tiny current gives 3x the gamma se and about half shrinkage), not measured here.
- *hypothesis*: the pooled marginal dof is a fair stand-in for the copula's shared stress dof; a t-copula fit on ranks would measure joint tails directly.
- *hypothesis*: traded-value weights approximate free-float weights well enough for M and X_S until G4 lands.
