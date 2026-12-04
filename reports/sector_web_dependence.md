# Sector-web dependence values (D-38)

Generated 2026-11-29T22:55:18 by `python -m marketcast graph dependence` (build 515 s). Cache: `data/graph/dependence.npz`, 234 monthly refreshes 2007-06-29..2026-11-13.

Everything below uses refreshes before the vault start (2026-01-01) only, and held-in companies only. The cross-section is the refresh of **2025-12-31** (trailing windows ending that day); time averages use refreshes from 2010 on.

Method (graph/dependence.py): winsorised daily log returns; each parent is the traded-value-weighted return of its OTHER held-in MC1000 children (leave-one-out); 250-session beta and R2, downside beta, 500-session tail co-crash P(child worst 5% | parent worst 5%) (0.05 = independent), 1-day lead-lag, 3-year beta on 21-session returns. Stock betas are empirical-Bayes shrunk toward the leave-one-out industry mean. Point in time: refresh r uses rows <= r.

## A. Most and least industry-dependent stocks (MC500, held-in)

R2 = share of the stock's daily variance explained by its leave-one-out industry (423 MC500 stocks with a value). Median R2 0.26, interquartile 0.16-0.38; median shrunk beta 0.83; median co-crash 0.40.

### Most dependent (top 20 by R2)

| symbol | industry | R2 | R2_3y_avg | beta | beta_raw | beta_down | cocrash | ll_parent_leads | beta21_3y |
|---|---|---|---|---|---|---|---|---|---|
| NMDC | Metals & Mining | 0.72 | 0.46 | 1.04 | 1.05 | 1.09 | 0.56 | 0.05 | 0.53 |
| IRCON | Construction | 0.69 | 0.56 | 1.25 | 1.28 | 1.03 | 0.64 | 0.11 | 1.03 |
| DLF | Realty | 0.68 | 0.58 | 0.87 | 0.87 | 0.90 | 0.56 | 0.06 | 0.79 |
| SAIL | Metals & Mining | 0.67 | 0.55 | 1.11 | 1.13 | 1.06 | 0.68 | 0.02 | 0.68 |
| OBEROIRLTY | Realty | 0.67 | 0.50 | 0.94 | 0.95 | 0.99 | 0.48 | 0.08 | 0.86 |
| VEDL | Metals & Mining | 0.64 | 0.41 | 0.98 | 0.99 | 1.13 | 0.52 | 0.04 | 0.52 |
| RCF | Chemicals | 0.64 | 0.51 | 1.37 | 1.40 | 1.46 | 0.68 | 0.14 | 1.29 |
| TATASTEEL | Metals & Mining | 0.64 | 0.49 | 0.87 | 0.87 | 0.99 | 0.60 | 0.07 | 0.38 |
| TECHM | Information Technology | 0.64 | 0.53 | 0.95 | 0.96 | 0.96 | 0.56 | 0.03 | 0.84 |
| NATIONALUM | Metals & Mining | 0.63 | 0.49 | 1.20 | 1.23 | 1.25 | 0.64 | 0.03 | 0.63 |
| RVNL | Construction | 0.62 | 0.38 | 1.16 | 1.19 | 1.07 | 0.52 | 0.08 | 0.85 |
| HAL | Capital Goods | 0.62 | 0.50 | 0.99 | 0.99 | 1.14 | 0.60 | 0.08 | 1.01 |
| LTM | Information Technology | 0.62 | 0.54 | 1.04 | 1.05 | 1.03 | 0.48 | 0.03 | 0.92 |
| BANKINDIA | PSU Banks | 0.61 | 0.52 | 1.22 | 1.22 | 1.40 | 0.56 | 0.02 | 1.00 |
| GODREJPROP | Realty | 0.61 | 0.50 | 1.01 | 1.04 | 1.05 | 0.72 | 0.04 | 1.03 |
| CANBK | PSU Banks | 0.60 | 0.66 | 1.15 | 1.15 | 1.30 | 0.60 | 0.09 | 1.11 |
| BEL | Capital Goods | 0.60 | 0.53 | 0.88 | 0.88 | 0.87 | 0.48 | 0.04 | 0.96 |
| NBCC | Construction | 0.59 | 0.38 | 1.00 | 1.02 | 1.01 | 0.48 | 0.08 | 0.94 |
| MPHASIS | Information Technology | 0.59 | 0.52 | 1.15 | 1.18 | 1.04 | 0.52 | 0.08 | 0.94 |
| RITES | Construction | 0.59 | 0.41 | 0.98 | 0.99 | 0.88 | 0.48 | 0.11 | 0.88 |

### Least dependent (bottom 20 by R2)

| symbol | industry | R2 | R2_3y_avg | beta | beta_raw | beta_down | cocrash | ll_parent_leads | beta21_3y |
|---|---|---|---|---|---|---|---|---|---|
| GODREJIND | Diversified | 0.01 | 0.02 | 0.28 | 0.17 | 0.67 | 0.20 | -0.01 | 0.61 |
| INDIACEM | Construction Materials | 0.03 | 0.22 | 0.57 | 0.41 | 0.44 | 0.20 | -0.03 | 0.97 |
| CCL | Fast Moving Consumer Goods | 0.04 | 0.08 | 0.70 | 0.54 | 0.88 | 0.16 | 0.07 | 0.92 |
| ORIENTCEM | Construction Materials | 0.04 | 0.15 | 0.50 | 0.35 | 0.43 | 0.20 | 0.11 | 0.88 |
| GODFRYPHLP | Fast Moving Consumer Goods | 0.04 | 0.07 | 0.93 | 0.84 | 0.99 | 0.20 | 0.01 | 0.92 |
| ITI | Telecommunication | 0.05 | 0.10 | 0.56 | 0.50 | 0.79 | 0.44 | 0.16 | 0.95 |
| ANANDRATHI | Financial Services | 0.05 | 0.06 | 0.36 | 0.30 | 0.59 | 0.20 | -0.01 | 0.74 |
| MEDANTA | Healthcare | 0.05 | 0.12 | 0.47 | 0.41 | 0.42 | 0.24 | 0.03 | 0.88 |
| CUPID | Fast Moving Consumer Goods | 0.05 | 0.03 | 0.84 | 0.73 | 1.22 | 0.08 | 0.04 | 0.93 |
| NAZARA | Media Entertainment & Publication | 0.05 | 0.13 | 0.40 | 0.31 | 0.64 | 0.36 | 0.09 | 0.65 |
| MOSCHIP | Information Technology | 0.05 | 0.05 | 0.70 | 0.63 | 0.85 | nan | 0.10 | nan |
| TANLA | Information Technology | 0.06 | 0.05 | 0.61 | 0.52 | 0.86 | 0.24 | 0.23 | 0.88 |
| CRAFTSMAN | Automobile and Auto Components | 0.06 | 0.08 | 0.62 | 0.51 | 0.79 | 0.24 | -0.02 | 0.92 |
| ASIANPAINT | Consumer Durables | 0.07 | 0.12 | 0.24 | 0.22 | 0.15 | 0.16 | 0.08 | 0.70 |
| BLACKBUCK | Services | 0.07 | 0.05 | 0.64 | 0.57 | 0.73 | nan | 0.11 | nan |
| VIMTALABS | Healthcare | 0.07 | 0.05 | 0.93 | 0.95 | 1.11 | 0.20 | 0.15 | 0.89 |
| AUBANK | Banks - Other | 0.07 | 0.05 | 0.27 | 0.24 | 0.30 | 0.16 | 0.09 | 0.65 |
| LALPATHLAB | Healthcare | 0.08 | 0.16 | 0.45 | 0.41 | 0.53 | 0.16 | 0.15 | 0.86 |
| BERGEPAINT | Consumer Durables | 0.08 | 0.21 | 0.36 | 0.34 | 0.20 | 0.20 | 0.11 | 0.71 |
| BHARTIARTL | Telecommunication | 0.08 | 0.09 | 0.18 | 0.16 | 0.42 | 0.20 | 0.10 | 0.23 |

### Per sector (median over its MC500 stocks)

| sector | n | median_R2 | median_beta | median_cocrash | median_ll_parent_leads |
|---|---|---|---|---|---|
| Metals & Mining | 16 | 0.47 | 0.93 | 0.50 | 0.04 |
| Construction | 12 | 0.45 | 0.82 | 0.48 | 0.09 |
| Realty | 11 | 0.44 | 0.92 | 0.44 | 0.08 |
| Power | 18 | 0.37 | 0.99 | 0.46 | 0.04 |
| Construction Materials | 8 | 0.35 | 0.79 | 0.42 | 0.08 |
| Oil Gas & Consumable Fuels | 12 | 0.34 | 0.93 | 0.44 | 0.07 |
| Information Technology | 29 | 0.29 | 0.87 | 0.28 | 0.08 |
| Capital Goods | 67 | 0.28 | 0.88 | 0.46 | 0.09 |
| Financial Services | 78 | 0.27 | 0.81 | 0.40 | 0.06 |
| Chemicals | 21 | 0.25 | 0.83 | 0.40 | 0.10 |
| Textiles | 3 | 0.25 | 0.73 | 0.32 | 0.12 |
| Unclassified | 1 | 0.24 | 1.33 | nan | 0.13 |
| Automobile and Auto Components | 28 | 0.24 | 0.88 | 0.36 | 0.09 |
| Healthcare | 40 | 0.24 | 0.82 | 0.38 | 0.07 |
| Media Entertainment & Publication | 3 | 0.23 | 0.61 | 0.40 | 0.09 |
| Utilities | 2 | 0.22 | 0.59 | 0.38 | 0.03 |
| Telecommunication | 11 | 0.20 | 0.79 | 0.40 | 0.02 |
| Services | 9 | 0.19 | 0.69 | 0.36 | 0.09 |
| Consumer Durables | 12 | 0.17 | 0.67 | 0.28 | 0.04 |
| Fast Moving Consumer Goods | 23 | 0.15 | 0.86 | 0.24 | 0.10 |
| Consumer Services | 18 | 0.15 | 0.57 | 0.29 | 0.13 |
| Diversified | 1 | 0.01 | 0.28 | 0.20 | -0.01 |

## B. Up the tree (leave-one-out parents)

Industries, sectors or macro sectors that are their parent's only child have no leave-one-out parent and are left out (most industries equal their sector: the NSE basic-industry level is gap G3).

### Industry -> sector

| child | parent | beta | R2 | R2_avg_2010+ | beta_down | cocrash | beta21_3y |
|---|---|---|---|---|---|---|---|
| Banks - Other | Financial Services | 0.70 | 0.17 | 0.22 | 0.68 | 0.16 | 1.38 |
| Financial Services | Financial Services | 1.26 | 0.56 | 0.63 | 1.22 | 0.52 | 1.00 |
| PSU Banks | Financial Services | 0.82 | 0.48 | 0.58 | 0.99 | 0.52 | 0.72 |
| Private Banks | Financial Services | 0.42 | 0.42 | 0.60 | 0.32 | 0.36 | 0.39 |
| Healthcare | Healthcare | 0.81 | 0.58 | 0.38 | 0.93 | 0.56 | 0.66 |
| Pharmaceuticals | Healthcare | 0.71 | 0.58 | 0.38 | 0.84 | 0.56 | 0.52 |

### Sector -> macro sector

| child | parent | beta | R2 | R2_avg_2010+ | beta_down | cocrash | beta21_3y |
|---|---|---|---|---|---|---|---|
| Capital Goods | Industrials | 0.70 | 0.74 | 0.62 | 0.85 | 0.68 | 0.59 |
| Construction | Industrials | 1.05 | 0.74 | 0.62 | 1.16 | 0.68 | 1.07 |
| Realty | Consumer Discretionary | 1.18 | 0.61 | 0.52 | 1.33 | 0.64 | 1.38 |
| Consumer Durables | Consumer Discretionary | 0.83 | 0.59 | 0.50 | 0.89 | 0.56 | 0.78 |
| Automobile and Auto Components | Consumer Discretionary | 0.64 | 0.58 | 0.52 | 0.62 | 0.56 | 0.51 |
| Metals & Mining | Commodities | 1.07 | 0.57 | 0.48 | 1.19 | 0.68 | 0.77 |
| Chemicals | Commodities | 0.72 | 0.55 | 0.47 | 0.98 | 0.76 | 0.54 |
| Consumer Services | Consumer Discretionary | 0.98 | 0.52 | 0.45 | 1.11 | 0.52 | 1.02 |
| Textiles | Consumer Discretionary | 1.09 | 0.52 | 0.54 | 1.19 | 0.72 | 1.20 |
| Power | Utilities | 0.44 | 0.40 | 0.14 | 0.54 | 0.56 | 0.28 |
| Utilities | Utilities | 0.92 | 0.40 | 0.14 | 1.13 | 0.56 | 0.35 |
| Media Entertainment & Publication | Consumer Discretionary | 0.80 | 0.38 | 0.47 | 1.09 | 0.52 | 0.94 |
| Construction Materials | Commodities | 0.46 | 0.38 | 0.39 | 0.40 | 0.44 | 0.28 |
| Forest Materials | Commodities | 0.83 | 0.36 | 0.27 | 0.84 | 0.48 | 0.65 |

### Macro sector -> market

| child | parent | beta | R2 | R2_avg_2010+ | beta_down | cocrash | beta21_3y |
|---|---|---|---|---|---|---|---|
| Commodities | MARKET | 1.10 | 0.80 | 0.70 | 1.30 | 0.76 | 0.97 |
| Unclassified | MARKET | 1.30 | 0.78 | 0.70 | 1.35 | 0.68 | 1.20 |
| Consumer Discretionary | MARKET | 0.98 | 0.77 | 0.80 | 0.97 | 0.84 | 0.89 |
| Financial Services | MARKET | 0.85 | 0.73 | 0.70 | 0.78 | 0.80 | 0.72 |
| Utilities | MARKET | 1.18 | 0.70 | 0.64 | 1.15 | 0.72 | 1.60 |
| Industrials | MARKET | 1.33 | 0.66 | 0.76 | 1.45 | 0.68 | 1.63 |
| Healthcare | MARKET | 0.78 | 0.64 | 0.43 | 0.92 | 0.56 | 0.65 |
| Services | MARKET | 0.98 | 0.62 | 0.49 | 0.97 | 0.64 | 1.05 |
| Energy | MARKET | 0.78 | 0.58 | 0.54 | 0.74 | 0.72 | 0.91 |
| Fast Moving Consumer Goods | MARKET | 0.56 | 0.49 | 0.51 | 0.55 | 0.52 | 0.55 |
| Telecommunication | MARKET | 0.92 | 0.45 | 0.30 | 1.06 | 0.56 | 1.14 |
| Information Technology | MARKET | 0.69 | 0.33 | 0.26 | 0.58 | 0.32 | 0.52 |
| Diversified | MARKET | 0.67 | 0.23 | 0.38 | 0.68 | 0.40 | 0.89 |

## C. Sector lead-lag matrix

Cell [row a, column b] = 100 x corr(sector a return on day t-1, sector b return on day t), averaged over the monthly 250-session estimates from 2010 (about the full-sample value). With 250 days one estimate has a standard error of about 6 (in these units), so single cells below ~10 are noise. The diagonal is each sector's own first-order autocorrelation. Columns of thin, illiquid aggregates (Unclassified, Forest Materials, Textiles) "follow" everything: their prices update late (non-synchronous trading), which is a stale-price effect, not an economic link. The same effect makes Unclassified look tied to other sectors in the partial correlations below.

| lead (t-1) \ follow (t) | Auto | CapGoods | Chemicals | Constr | ConstrMat | ConsDur | ConsSvc | Diversified | FMCG | Financials | Forest | Healthcare | IT | Media | Metals | Oil&Gas | Power | Realty | Services | Telecom | Textiles | Unclass | Utilities |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Auto | 6 | 9 | 10 | 8 | 5 | 8 | 9 | 6 | 4 | 4 | 11 | 5 | 2 | 4 | 1 | 5 | 4 | 4 | 8 | 2 | 8 | 15 | 12 |
| CapGoods | 6 | 11 | 13 | 10 | 5 | 8 | 8 | 7 | 4 | 3 | 11 | 4 | 1 | 5 | 2 | 4 | 6 | 4 | 10 | 1 | 11 | 19 | 11 |
| Chemicals | 4 | 8 | 11 | 9 | 4 | 9 | 9 | 5 | 5 | 1 | 11 | 4 | 1 | 4 | 1 | 4 | 4 | 4 | 6 | 2 | 10 | 17 | 12 |
| Constr | 3 | 8 | 9 | 9 | 3 | 5 | 6 | 6 | 3 | 2 | 9 | 2 | -1 | 3 | 1 | 3 | 6 | 3 | 9 | 0 | 10 | 15 | 9 |
| ConstrMat | 4 | 9 | 11 | 9 | 6 | 8 | 7 | 6 | 4 | 2 | 9 | 5 | 2 | 5 | 2 | 3 | 4 | 3 | 6 | 1 | 8 | 14 | 12 |
| ConsDur | 5 | 10 | 11 | 7 | 5 | 9 | 9 | 4 | 5 | 3 | 10 | 3 | 2 | 4 | 0 | 3 | 4 | 5 | 8 | 1 | 9 | 14 | 11 |
| ConsSvc | 2 | 7 | 8 | 6 | 2 | 6 | 6 | 4 | 2 | 1 | 6 | 5 | 1 | 4 | 0 | 3 | 3 | 4 | 6 | 1 | 7 | 13 | 10 |
| Diversified | 3 | 8 | 8 | 8 | 5 | 6 | 6 | 2 | 6 | 2 | 8 | 5 | 1 | 4 | 1 | 3 | 3 | 4 | 8 | 2 | 7 | 13 | 9 |
| FMCG | 5 | 9 | 10 | 8 | 5 | 8 | 8 | 5 | 4 | 3 | 10 | 5 | 1 | 4 | 0 | 4 | 4 | 4 | 7 | 2 | 10 | 15 | 11 |
| Financials | 6 | 12 | 12 | 13 | 6 | 9 | 9 | 6 | 5 | 6 | 11 | 5 | 1 | 6 | 4 | 5 | 7 | 6 | 10 | 2 | 11 | 17 | 12 |
| Forest | 2 | 5 | 7 | 5 | 1 | 4 | 5 | 3 | 2 | 1 | 7 | 2 | 0 | 2 | 1 | 2 | 2 | 1 | 5 | -1 | 4 | 11 | 6 |
| Healthcare | 5 | 8 | 11 | 8 | 4 | 8 | 8 | 4 | 6 | 2 | 9 | 8 | 1 | 5 | -0 | 4 | 4 | 5 | 7 | 2 | 9 | 16 | 10 |
| IT | 1 | 4 | 7 | 3 | 2 | 4 | 5 | 4 | 2 | 2 | 5 | 5 | 5 | 4 | 1 | 4 | -0 | 2 | 3 | -0 | 5 | 7 | 7 |
| Media | 5 | 10 | 11 | 11 | 6 | 9 | 9 | 6 | 4 | 4 | 11 | 6 | 3 | 5 | 3 | 5 | 6 | 6 | 8 | 2 | 11 | 17 | 11 |
| Metals | 3 | 8 | 10 | 9 | 3 | 5 | 7 | 4 | 2 | 1 | 8 | 4 | -1 | 4 | 2 | 4 | 7 | 3 | 8 | -0 | 8 | 15 | 11 |
| Oil&Gas | 3 | 6 | 7 | 6 | 2 | 3 | 4 | 3 | 1 | 1 | 8 | 2 | -0 | 4 | 0 | 4 | 5 | 3 | 6 | 1 | 6 | 11 | 7 |
| Power | 2 | 7 | 9 | 8 | 2 | 3 | 6 | 5 | 1 | 0 | 8 | 1 | -2 | 3 | 0 | 3 | 6 | 2 | 7 | -1 | 8 | 14 | 9 |
| Realty | 5 | 11 | 11 | 11 | 5 | 7 | 7 | 6 | 3 | 3 | 9 | 4 | 0 | 5 | 3 | 4 | 7 | 4 | 8 | 2 | 10 | 17 | 9 |
| Services | 4 | 7 | 9 | 9 | 4 | 8 | 7 | 4 | 3 | 2 | 7 | 3 | -0 | 5 | 0 | 3 | 5 | 3 | 8 | 2 | 7 | 14 | 8 |
| Telecom | 1 | 6 | 5 | 5 | 3 | 3 | 3 | 3 | -0 | 1 | 6 | -1 | -2 | 1 | -0 | 2 | 2 | 2 | 3 | -1 | 4 | 7 | 8 |
| Textiles | 3 | 9 | 11 | 9 | 4 | 7 | 7 | 5 | 4 | 2 | 11 | 4 | -0 | 4 | 2 | 4 | 5 | 5 | 8 | -0 | 10 | 18 | 10 |
| Unclass | 4 | 9 | 12 | 9 | 4 | 7 | 8 | 6 | 4 | 2 | 10 | 5 | 2 | 4 | 1 | 5 | 6 | 4 | 7 | 1 | 10 | 21 | 12 |
| Utilities | 0 | 3 | 3 | 4 | 2 | 3 | 2 | 3 | 0 | -0 | 4 | -1 | 0 | 2 | -0 | 0 | 4 | 1 | 2 | 0 | 4 | 8 | 7 |

### Strongest lead-lag links after removing the market's and the follower's own previous day

`partial_ll` = mean partial correlation; `share` = fraction of monthly refreshes where |t| >= 2 with the same sign (a stable link shows a high share; ~5% is what chance gives). These are the candidates for a data-driven `sec` edge type (`dependence.sector_edges`).

| leader (t-1) | follower (t) | ll | partial_ll | share_|t|>=2_same_sign |
|---|---|---|---|---|
| Financial Services | Construction | 0.127 | 0.060 | 0.130 |
| Power | Healthcare | 0.010 | -0.060 | 0.193 |
| Oil Gas & Consumable Fuels | Consumer Durables | 0.030 | -0.057 | 0.193 |
| Power | Consumer Durables | 0.035 | -0.057 | 0.146 |
| Financial Services | Metals & Mining | 0.040 | 0.056 | 0.172 |
| Oil Gas & Consumable Fuels | Consumer Services | 0.039 | -0.054 | 0.172 |
| Financial Services | Capital Goods | 0.124 | 0.050 | 0.182 |
| Information Technology | Power | -0.004 | -0.050 | 0.120 |
| Power | Capital Goods | 0.069 | -0.047 | 0.224 |
| Media Entertainment & Publication | Unclassified | 0.170 | 0.047 | 0.068 |
| Oil Gas & Consumable Fuels | Utilities | 0.068 | -0.046 | 0.067 |
| Financial Services | Consumer Durables | 0.094 | 0.045 | 0.214 |
| Oil Gas & Consumable Fuels | Unclassified | 0.111 | -0.045 | 0.188 |
| Power | Construction Materials | 0.019 | -0.045 | 0.161 |
| Oil Gas & Consumable Fuels | Construction | 0.058 | -0.045 | 0.146 |

### Strongest contemporaneous partial correlations (same day, all other sectors held fixed)

| sector_a | sector_b | partial_corr |
|---|---|---|
| Chemicals | Unclassified | 0.240 |
| Textiles | Unclassified | 0.209 |
| Capital Goods | Construction | 0.196 |
| Financial Services | Realty | 0.175 |
| Construction | Power | 0.174 |
| Automobile and Auto Components | Financial Services | 0.174 |
| Forest Materials | Unclassified | 0.158 |
| Construction | Unclassified | 0.151 |
| Metals & Mining | Oil Gas & Consumable Fuels | 0.148 |
| Metals & Mining | Power | 0.142 |
| Capital Goods | Unclassified | 0.142 |
| Oil Gas & Consumable Fuels | Power | 0.133 |
| Construction | Realty | 0.132 |
| Automobile and Auto Components | Capital Goods | 0.129 |
| Consumer Durables | Fast Moving Consumer Goods | 0.125 |

## D. Global drivers: estimated vs curated exposures (`configs/edges_global.yaml`, reviewed: false)

Per driver and sector over the monthly refreshes from 2010: `t_median` = median t-stat of the sector return on the driver alone; `t_excess_median` = median t-stat of the driver in  sector ~ 1 + market_without_sector + driver, i.e. exposure BEYOND what the market itself carries (the relevant number for a sector-specific edge). Drivers are the as-of series the model sees (data/global_align.py): a US or commodity move of day d enters Indian session d+1, so these are overnight effects. Monthly drivers have about 36 points per estimate and little power.

Verdict rules: strong = |t_excess median| >= 2 or |t_excess| >= 2 in at least half the refreshes; weak = |t_excess median| < 1 and |t_excess| >= 2 in under a quarter of them.

### Flagged for owner review

| driver | sector | curated | corr_median | t_median | t_excess_median | share_|t_excess|>=2 | verdict |
|---|---|---|---|---|---|---|---|
| CREDIT | Information Technology |  | -0.22 | -3.44 | -2.83 | 0.85 | NOT curated, strong evidence (review) |
| GLOBAL_VOL | Information Technology |  | -0.22 | -3.62 | -2.41 | 0.59 | NOT curated, strong evidence (review) |
| AGRI | Automobile and Auto Components | yes | -0.03 | -0.17 | 0.37 | 0.05 | curated, NO evidence (review) |
| AGRI | Chemicals | yes | 0.01 | 0.06 | 0.54 | 0.15 | curated, NO evidence (review) |
| AGRI | Fast Moving Consumer Goods | yes | -0.07 | -0.44 | -0.45 | 0.04 | curated, NO evidence (review) |
| AGRI | Textiles | yes | 0.00 | 0.00 | 0.54 | 0.02 | curated, NO evidence (review) |
| ASIA_EQ | Automobile and Auto Components | yes | 0.04 | 0.67 | 0.34 | 0.07 | curated, NO evidence (review) |
| ASIA_EQ | Metals & Mining | yes | 0.05 | 0.74 | 0.07 | 0.04 | curated, NO evidence (review) |
| CREDIT | Financial Services | yes | -0.12 | -1.90 | 0.23 | 0.00 | curated, NO evidence (review) |
| CREDIT | Realty | yes | -0.11 | -1.73 | 0.57 | 0.00 | curated, NO evidence (review) |
| FLOWS | Financial Services | yes | 0.21 | 1.28 | 0.79 | 0.04 | curated, NO evidence (review) |
| FLOWS | Information Technology | yes | 0.03 | 0.20 | -0.20 | 0.05 | curated, NO evidence (review) |
| GLOBAL_VOL | Financial Services | yes | -0.19 | -2.99 | -0.09 | 0.14 | curated, NO evidence (review) |
| INDIA_MACRO | Capital Goods | yes | 0.08 | 0.42 | 0.13 | 0.02 | curated, NO evidence (review) |
| INDIA_MACRO | Construction Materials | yes | 0.04 | 0.25 | -0.01 | 0.09 | curated, NO evidence (review) |
| INDIA_MACRO | Consumer Durables | yes | 0.09 | 0.53 | 0.36 | 0.02 | curated, NO evidence (review) |
| INDIA_MACRO | Fast Moving Consumer Goods | yes | 0.10 | 0.56 | 0.36 | 0.02 | curated, NO evidence (review) |
| INDIA_RATES | Automobile and Auto Components | yes | -0.02 | -0.10 | 0.21 | 0.13 | curated, NO evidence (review) |
| INDIA_RATES | Construction | yes | -0.08 | -0.46 | -0.39 | 0.05 | curated, NO evidence (review) |
| INDIA_RATES | Financial Services | yes | -0.00 | -0.01 | 0.83 | 0.18 | curated, NO evidence (review) |
| INDIA_RATES | Power | yes | -0.04 | -0.21 | -0.11 | 0.06 | curated, NO evidence (review) |
| INDIA_RATES | Realty | yes | -0.05 | -0.29 | -0.41 | 0.10 | curated, NO evidence (review) |
| METALS | Automobile and Auto Components | yes | -0.03 | -0.18 | 0.22 | 0.06 | curated, NO evidence (review) |
| METALS | Capital Goods | yes | 0.05 | 0.26 | 0.56 | 0.04 | curated, NO evidence (review) |
| METALS | Construction Materials | yes | -0.02 | -0.12 | 0.09 | 0.08 | curated, NO evidence (review) |
| METALS | Metals & Mining | yes | 0.03 | 0.20 | -0.12 | 0.05 | curated, NO evidence (review) |
| OIL | Automobile and Auto Components | yes | 0.03 | 0.41 | -0.64 | 0.11 | curated, NO evidence (review) |
| OIL | Chemicals | yes | 0.05 | 0.77 | -0.04 | 0.03 | curated, NO evidence (review) |
| OIL | Consumer Durables | yes | 0.01 | 0.18 | -0.39 | 0.24 | curated, NO evidence (review) |
| POLICY_UNC | Capital Goods | yes | -0.01 | -0.08 | -0.43 | 0.03 | curated, NO evidence (review) |
| POLICY_UNC | Financial Services | yes | -0.00 | -0.02 | -0.47 | 0.06 | curated, NO evidence (review) |
| USD | Information Technology | yes | -0.08 | -1.32 | -0.55 | 0.12 | curated, NO evidence (review) |
| USDINR | Healthcare | yes | -0.00 | -0.05 | 0.97 | 0.14 | curated, NO evidence (review) |
| USDINR | Information Technology | yes | -0.02 | -0.30 | 0.37 | 0.16 | curated, NO evidence (review) |
| USDINR | Metals & Mining | yes | -0.08 | -1.24 | -0.28 | 0.19 | curated, NO evidence (review) |
| USDINR | Oil Gas & Consumable Fuels | yes | -0.07 | -1.08 | -0.17 | 0.08 | curated, NO evidence (review) |
| USDINR | Textiles | yes | -0.08 | -1.28 | -0.50 | 0.04 | curated, NO evidence (review) |
| US_EQ | Healthcare | yes | 0.14 | 2.15 | 0.15 | 0.06 | curated, NO evidence (review) |
| US_RATES | Financial Services | yes | -0.01 | -0.08 | -0.10 | 0.12 | curated, NO evidence (review) |
| US_RATES | Information Technology | yes | 0.03 | 0.49 | 0.20 | 0.13 | curated, NO evidence (review) |
| US_RATES | Realty | yes | 0.02 | 0.24 | 0.07 | 0.07 | curated, NO evidence (review) |

### Per driver (`*` = curated edge)

| driver | data | strongest sectors (t_excess median) | curated sectors |
|---|---|---|---|
| VIX_IN | daily, 1-session changes | Financial Services -2.6*; Information Technology -1.5; Automobile and Auto Components -1.3; Fast Moving Consumer Goods -1.3 | Financial Services |
| USDINR | daily, 1-session changes | Healthcare +1.0*; Consumer Durables -0.7; Forest Materials -0.6; Financial Services -0.5 | Healthcare, Information Technology, Metals & Mining, Oil Gas & Consumable Fuels, Textiles |
| OIL | daily, 1-session changes | Services -1.8*; Metals & Mining +1.7; Oil Gas & Consumable Fuels +0.9*; Construction Materials -0.8 | Automobile and Auto Components, Chemicals, Consumer Durables, Oil Gas & Consumable Fuels, Services |
| US_RATES | daily, 1-session changes | Metals & Mining +1.5; Healthcare -0.8; Fast Moving Consumer Goods -0.6; Consumer Durables -0.5 | Financial Services, Information Technology, Realty |
| USD | daily, 1-session changes | Metals & Mining -1.4*; Healthcare +0.8; Financial Services -0.7; Information Technology -0.5* | Information Technology, Metals & Mining |
| US_EQ | daily, 1-session changes | Information Technology +3.5*; Textiles -1.6; Power -1.6; Services -1.0 | Healthcare, Information Technology |
| ASIA_EQ | daily, 1-session changes | Information Technology +0.9; Financial Services -0.7; Healthcare +0.6; Utilities +0.6 | Automobile and Auto Components, Metals & Mining |
| GLOBAL_VOL | daily, 1-session changes | Information Technology -2.4; Power +1.3; Metals & Mining -1.0*; Textiles +0.7 | Financial Services, Metals & Mining |
| CREDIT | daily, 1-session changes | Information Technology -2.8; Telecommunication +1.8; Power +1.8; Services +1.4 | Construction, Financial Services, Realty |
| INDIA_RATES | monthly, 21-session blocks | Financial Services +0.8*; Healthcare -0.8; Fast Moving Consumer Goods -0.5; Services -0.5 | Automobile and Auto Components, Construction, Financial Services, Power, Realty |
| INDIA_MACRO | monthly, 21-session blocks | Utilities +0.6; Power +0.5; Metals & Mining +0.5; Chemicals +0.5 | Capital Goods, Construction Materials, Consumer Durables, Fast Moving Consumer Goods |
| FLOWS | monthly, 21-session blocks | Power -1.0; Oil Gas & Consumable Fuels -1.0; Diversified +1.0; Consumer Durables +0.9 | Financial Services, Information Technology |
| METALS | monthly, 21-session blocks | Chemicals +1.4; Textiles +1.0; Consumer Durables +0.9; Capital Goods +0.6* | Automobile and Auto Components, Capital Goods, Construction Materials, Metals & Mining |
| AGRI | monthly, 21-session blocks | Telecommunication -1.0; Realty +0.6; Diversified +0.6; Textiles +0.5* | Automobile and Auto Components, Chemicals, Fast Moving Consumer Goods, Textiles |
| POLICY_UNC | daily, 1-session changes | Power -0.6; Financial Services -0.5*; Capital Goods -0.4*; Consumer Durables +0.3 | Capital Goods, Financial Services |

### Market (held-in MC1000 aggregate) on each driver

| driver | corr_median | t_median | R2_median |
|---|---|---|---|
| MARKET | 0.884 | 29.810 | 0.782 |
| VIX_IN | -0.565 | -10.706 | 0.319 |
| USDINR | -0.089 | -1.398 | 0.008 |
| OIL | 0.058 | 0.920 | 0.006 |
| US_RATES | 0.006 | 0.099 | 0.005 |
| USD | -0.125 | -1.986 | 0.016 |
| US_EQ | 0.215 | 3.379 | 0.046 |
| ASIA_EQ | 0.036 | 0.564 | 0.005 |
| GLOBAL_VOL | -0.210 | -3.376 | 0.044 |
| CREDIT | -0.130 | -1.921 | 0.017 |
| INDIA_RATES | -0.090 | -0.525 | 0.031 |
| INDIA_MACRO | 0.104 | 0.603 | 0.015 |
| FLOWS | 0.173 | 1.022 | 0.030 |
| METALS | 0.014 | 0.080 | 0.025 |
| AGRI | -0.056 | -0.325 | 0.018 |
| POLICY_UNC | 0.005 | 0.076 | 0.002 |

## E. Most driver-sensitive stocks (univariate t-stat; candidates for per-company `glob_stock` edges, |t| > 3)

| driver | most sensitive MC500 stocks (t-stat, refresh 2025-12-31) |
|---|---|
| OIL | ONGC +4.8; OIL +4.4; THERMAX +3.2; MPHASIS +3.0; POLICYBZR +2.9; TRANSRAILL +2.9 |
| USDINR | EIDPARRY -3.2; INDUSTOWER +2.9; JWL -2.9; SWSOLAR -2.7; FORCEMOT -2.7; ITCHOTELS -2.6 |
| US_EQ | MPHASIS +5.7; BHARATFORG +5.4; EDELWEISS +5.4; VEDL +5.3; TATASTEEL +5.3; MARKSANS +5.2 |
| US_RATES | IPCALAB +3.8; DIVISLAB +3.7; ANANTRAJ +3.5; SHAKTIPUMP +3.5; BALUFORGE +3.2; INDIAMART +2.9 |
| METALS | JSWSTEEL -3.6; DIVISLAB -3.4; MUTHOOTFIN -3.1; RAINBOW -3.0; ADANIGREEN -3.0; HDFCLIFE -2.8 |

## F. External sources that would sharpen these values (NOT downloaded; ask the owner first)

| source | what it adds | available_at rule (PIT) |
|---|---|---|
| MOSPI supply-use / input-output tables (India, 2015-16 base and later releases) | true inter-sector input shares, a structural `sec` edge weight to compare with section C | publication date of each table release (they appear years after the reference year); never back-filled before release |
| Quarterly shareholding patterns (promoter, FPI, DII, public; NSE/BSE filings) | ownership concentration and FPI share: flow sensitivity per company | filing date (due 21 days after quarter end); use the exchange's dissemination timestamp |
| Promoter pledge disclosures (SAST / Reg. 31 filings) | forced-selling tail risk; stocks whose co-crash with the sector should be higher | disclosure timestamp of each filing |
| Segment reporting in quarterly / annual results (Ind AS 108) | revenue mix by business and geography: export (USD-INR) and commodity exposure per company | results filing timestamp (45 days after quarter end, 60 after year end) |
| Annual-report export share and import intensity | per-company USD-INR and input-cost exposure | annual-report filing date (AGM notice) |
| ALFRED vintages of FRED macro series (gap G16) | removes revision look-ahead from IIP / trade drivers | vintage date of each value |

## G. How the model uses these values

`Fabric(panel, use, edge_features=True)` gives every edge a float32 feature row [E, 9] (column 0 = the old scalar: shrunk correlation on `corr`, 0 elsewhere):

- tree edges (up and down, child's values): scalar0, beta-1, r2, beta_down-1, cocrash, 5*ll_parent_leads, 5*ll_child_leads, beta21-1, has
- corr edges: rho_shrunk_120d, rho_d, rho_21, 5*ll_peer_leads, 5*ll_recv_leads, tail, has, pad, pad
- glob edges (curated pairs only): scalar0, corr, r2, t/5, t_excess/5, has, pad, pad, pad
- global -> market rows of `up3`: zeros (sector-level statistics only).

`EdgeAttention(n_edge_feat=9)` adds sum_f w[r, f, head] * feat_f to the attention score with w [n_rel, 9, heads] zero-initialised (an old [n_rel, heads] w loads into column 0), and `Processor(edge_gate=True)` adds a zero-initialised per-edge term to the down-pass sensitivity gate, so a warm-started model starts exactly where the old one was. Default: off; with n_edge_feat = 1 the layer keeps the old [n_rel, heads] layout, so default models, their checkpoints and their optimizer state are unchanged.
