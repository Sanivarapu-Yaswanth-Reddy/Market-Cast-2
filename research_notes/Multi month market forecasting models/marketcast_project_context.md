# MarketCast project context: what exists and what a 3-6 month forecasting model must fit

Local-source research, read-only, 2026-12-02. All sources are files in `C:\Users\PC\OneDrive\Desktop\Market Cast` (links are file URLs). Numbers are quoted exactly as written in the files. "Sessions" = NSE trading days (20 ≈ month, 63 ≈ quarter, 84 ≈ 4 months, 126 ≈ half-year, 252 ≈ year).

## 1. Product requirements: targets, horizons, universe, outputs, rules, success criteria

### Takeaway
MarketCast was specified as a probabilistic scenario engine for Indian equities: a joint distribution over the next 1-20 sessions for about 500 NSE stocks, read out as quantiles, volatility, Nifty trend odds and affected sectors. On 2026-11-29 the owner extended it (D-37) to 20/63/126/252-session horizons. 20 and 63 are the "primary", gated tier. 126 and 252 are an "outlook" tier that is always labelled low confidence. Strict point-in-time, walk-forward, vault and held-out-stock rules apply to everything.

### Cited Findings
- Mission: "a probabilistic scenario engine for Indian equities. Every evening it produces M coherent sample paths (64 to 1,000) of the next 1 to 20 trading days for every stock in a 500-stock universe". There are four outputs: per-stock return quantiles, per-stock and index volatility, Nifty 50 trend odds and most-affected sectors. The spec says the engine "never outputs buy or sell calls". — [dev_plan/00_START_HERE.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/00_START_HERE.md)
- Formal problem: a joint distribution over H = 1…20 of volatility-scaled returns z_{i,t+k} and log realized volatility v_{i,t+k} for N ≈ 500 stocks (the MC500 universe), represented as M coherent paths (64 for research, up to 1,000 for product queries). All four outputs come from the same paths, so they cannot contradict each other. — [dev_plan/01_PRODUCT_SPEC.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/01_PRODUCT_SPEC.md)
- The four targets:
  - **T1 returns:** horizons 1/5/20, fair CRPS on z plus energy and variogram scores. "Honest expectation: little skill in the median; value in spread, skew, tails".
  - **T2 volatility:** QLIKE; "most forecastable target, main source of skill".
  - **T3 trend:** P(up/sideways/down), P(DD ≥ 5%/10%), P(stress) at 5/20; "direction ≈ base rate".
  - **T4 sectors:** abnormal return and Δvol, outlook and shock modes.
  - Trend rule: up if R > +0.5σ_{t,h}, down if R < −0.5σ_{t,h}.
  - Source: [dev_plan/01_PRODUCT_SPEC.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/01_PRODUCT_SPEC.md)
- Target definitions:
  - z_{i,t+1} = ℓ_{i,t+1}/σ̂_{i,t}, where σ̂ is EWMA with λ = 0.94.
  - Z_{i,t,h} = L_{i,t,h}/(σ̂_{i,t}·√h).
  - Realized variance = overnight² + Garman–Klass, from daily OHLC only.
  - "Targets are never clipped. Inputs are."
  - Loss weights are proportional to the square root of the 60-day median turnover, capped at 5.
  - Source: [dev_plan/03_FEATURES_AND_TARGETS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/03_FEATURES_AND_TARGETS.md)
- Long horizons (D-37, owner, 2026-11-29): "Horizons in sessions: 1, 5, 20 (month), 63 (quarter), 126 (half-year), 252 (year)".
  - Tiers: "primary = 20 and 63 (validated, gated, selected on; the only horizons where skill is claimed), outlook = 126 and 252 (always labelled low confidence, wider adaptive bands, never selected on, never presented as accurate)".
  - The owner's rationale: "news, public opinion and technological or social shifts can overturn long-range outcomes".
  - Sources: [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md); [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md); [src/marketcast/horizons.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/horizons.py)
- Direct-head loss weights are `LOSS_WEIGHT = {1: 0.5, 5: 0.5, 20: 1.0, 63: 1.0, 126: 0.5, 252: 0.25}`, each divided by √(h/20) above a month to account for overlapping windows. — [src/marketcast/horizons.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/horizons.py); [configs/model/p5_hybrid.yaml](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/configs/model/p5_hybrid.yaml)
- Long-horizon target (`targets/long_horizon.py`): Z_{t,h} = L_{t,h}/(σ̂_t√h).
  - A window is valid if the stock traded on ≥ 80% of the window's sessions (MIN_COVER = 0.8), traded in one of its last 5 sessions, and has no unexplained jump above 40%.
  - Stocks that exit inside the window "are NOT scored… This biases long-horizon outcomes towards survivors; `exit_share` is reported".
  - Source: [src/marketcast/targets/long_horizon.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/targets/long_horizon.py)
- Universe: MC500 is self-built by traded value (D-03), with 43 rebalances from 2005-09-30 to 2026-09-30 and 500 members each.
  - Overlap with the official Nifty 500 is 80.8% by count and 92.4% by traded value (target 95%: missed).
  - An MC1000 universe also exists (747-1000 members).
  - Source: [reports/P1_universe_check.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/P1_universe_check.md)
- Non-negotiable rules:
  1. Point-in-time or nothing (`available_at ≤ cutoff(t)`, cutoff 15:30 IST, D-11).
  2. company_id = ISIN[:9]; never join on ticker.
  3. Survivorship-inclusive universe.
  4. Raw data is immutable.
  5. Walk-forward only: "Purge 20 trading days and embargo 20 more".
  6. "The vault is sealed. Calendar 2026 (from 2026-01-01) is the final holdout… exactly once per model version".
  7. Held-out stocks: the named 20 plus a stratified top-up to 15% "never enter any training batch, feature normalizer, graph statistic fit or training-time market aggregate".
  8. Harness before model.
  9. Log every run.
  10. "No LLM ever produces or edits a forecast number".
  11. No public stock-specific views until the owner has legal advice (SEBI RA/IA rules).
  - Source: [dev_plan/00_START_HERE.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/00_START_HERE.md)
- Held-out set: 231 companies (20 named + 211 stratified) = 15.2% of the 1,515 companies ever in MC500. Infosys was excluded from the top-up by the owner (D-27). — [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md); [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)
- Walk-forward folds:
  - F1-F9 train from 2008-01-01 with expanding windows. Validation years run 2016…2024 and test years 2017…2025 (F4: val 2019, test 2020).
  - The Vault trains to 2024, validates on 2025 and tests from 2026-01-01.
  - `horizon: 20`, `embargo: 20`. Fast mode uses F2, F4, F6, F8.
  - Source: [configs/folds.yaml](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/configs/folds.yaml)
- Long-horizon fold rule (D-37): "a target (t, h) is usable only if t + h ≤ next split start − E".
  - "h > 63 use a long test year = validation year + 2 (F4: val 2019, test 2020, long test 2021); F9's long test would be 2026 (vault), so it has none".
  - "outlook parts are refused as model-selection parts".
  - Source: [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)
- Original success criteria (01 §4):
  1. Beat GARCH, DCC-GARCH, historical simulation and the factor model on CRPS and energy score, with DM tests.
  2. "nominal 90% ranges cover 88–92%" in calm and stressed slices.
  3. Kupiec and Christoffersen VaR backtests pass at 95% and 99%.
  4. A risk-targeted portfolio has lower drawdowns after costs.
  5. T3 and T4 ship only if they beat base rates.
  - Source: [dev_plan/01_PRODUCT_SPEC.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/01_PRODUCT_SPEC.md)
- Gate G4 criteria: "90% intervals cover 88–92% in calm and in stressed slices; energy score beats DCC-GARCH (B3) with DM p < 0.05; CRPS beats B0–B5; VaR backtests pass at 95% and 99%". G6 (live) requires "≥ 3 months of live forecasts whose 90% coverage is within ±3 pp of the backtest and whose CRPS is within 10% of backtest". — [dev_plan/06_BUILD_PLAN.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/06_BUILD_PLAN.md)
- D-40 pre-registered gate for the hybrid (2026-12-02, written before any F5-F7 result). Decision data are the pooled F5-F7 validation years (2020-2022); F4 val 2019 is excluded because about a dozen configurations were already chosen on it.
  - **G1 returns:** fair CRPS below B2 (GJR-GARCH) and B0 (EWMA) at h = 20 and h = 63, with every Holm-adjusted p < 0.05 and the held-out change of the same sign.
  - **G2 volatility:** QLIKE below B2 at 20 and 63.
  - **G3 calibration:** raw 80% coverage within 0.76-0.84 at 20 and 63, or ACI coverage inside that range with the miss reported.
  - **G4 joint:** energy score at h = 20 not significantly worse than B0.
  - Confirmation set: pooled F4-F7 test years.
  - "Outlook (126, 252): no gate; reported with raw and ACI coverage, always labelled low confidence".
  - Source: [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)
- The product JSON per portfolio query includes `horizon_days`, `n_paths`, outcome range p05/p50/p95, VaR/ES 95/99, prob_drawdown 5%/10%, risk contributions, market_trend and sectors_most_exposed. The explanation layer may only restate JSON numbers, and a validator checks them. — [dev_plan/01_PRODUCT_SPEC.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/01_PRODUCT_SPEC.md)
- Users, in build order: owner-internal research now; a household "outcome fan" app (portfolio-level only, legal review first); a B2B risk API later, which needs a licensed NSE feed. Out of scope: intraday trading, buy/sell calls and "any claim of beating the market on returns". — [dev_plan/01_PRODUCT_SPEC.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/01_PRODUCT_SPEC.md)

### Inferences
- A 3-6 month model has to fit the existing framework:
  - The target is σ̂-scaled log return Z_{t,h} plus h-window realized variance.
  - The output is distributional: quantiles or paths, never point forecasts.
  - It is scored by CRPS, QLIKE, energy/variogram and coverage against B0/B2 with Holm-adjusted DM tests.
  - Purge/embargo is set per horizon, and the vault stays sealed.
- The planned "monthly/quarterly skill" claim rests on 20 and 63 sessions. 126 sessions is explicitly an un-gated outlook.

### Gaps
- No 84-session (4-month) horizon exists anywhere in the code or plan. The horizon list is fixed at 1, 5, 20, 63, 126, 252 in `horizons.py`.
- The design-source document (claude.ai artifact E8cLgVbfFh1kcL3Y9dQS6v) was not read, because it is outside the folder.

## 2. Current architecture: what is actually implemented

### Takeaway
The production candidate is `p5-hybrid` (17,349,803 parameters):
- **Trunk:** a GraphCast/WeatherNext-style encode-process-decode network over a 4-level "sector fabric": stock → industry → sector → macro sector → market, plus 16 global nodes and correlation-peer edges.
- **Daily generator:** FGN-style conditional LayerNorm noise, plus per-node noise and factor heads, gives daily paths.
- **Hybrid direct heads (D-37):** added on a noise-free processor pass. They output 11 quantiles, a log-variance and a Gaussian-factor copula per horizon (1/5/20/63/126/252).
- **Long-memory input:** 27 numbers (12 × 21-session blocks).

### Cited Findings
- Planned dimensions (04): T = 60 history days, F_s ≈ 80 stock channels, d_e = 128, d = 256.
  - Temporal encoder: 4 pre-LN Transformer blocks, 4 heads, d_ff 512.
  - Processor: 10 layers (cfg 8-12), 8 heads, d_ff 1024, with up/down/across passes plus an MLP.
  - FGN: ε ~ N(0, I_16) → MLP(16→128→128) → CondLN gain/bias, zero-initialised.
  - Training: fair CRPS; AdamW with lr 3e-4.
  - Source: [dev_plan/04_MODEL_ARCHITECTURE.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/04_MODEL_ARCHITECTURE.md)
- Implemented p5_hybrid config:
  - `d: 256, d_e: 128, enc_layers: 4, enc_heads: 4, enc_ff: 512, proc_layers: 8, proc_heads: 8, proc_ff: 1024, dropout: 0.1, noise_dim: 16, cond_dim: 128, long_context: true, horizon_heads: [1, 5, 20, 63, 126, 252]`
  - Warm start from `runs/p4-gen4-F4-s0/ckpt_best.pt`, lr 1.0e-4, `freeze_short_steps: 1500`, `n_samples: 4`.
  - Model selection uses `metric_parts` including `pinball_h20, pinball_h63, qlike_h63, basket_h63` and excludes h > 63.
  - Source: [configs/model/p5_hybrid.yaml](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/configs/model/p5_hybrid.yaml)
- Feature store holds 5,398 dates × 2,399 stocks × 53 channels, below the planned 60-120; it was built once with per-fold normaliser statistics (D-24). — [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md); [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)
- Graph:
  - 27 industries, 23 sectors and 13 macro sectors. There is no basic-industry level (gap G3), so the tree has 3 levels below the market.
  - 234 monthly correlation refreshes, with a mean of 2.87 of 10 neighbours replaced per refresh.
  - The graph uses plain index arrays with its own scatter-softmax and no PyTorch Geometric (D-23).
  - Sources: [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md); [reports/P1_sector_coverage.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/P1_sector_coverage.md); [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)
- Edge types implemented: `EDGE_TYPES = ["up0", "up1", "up2", "up3", "down3", "down2", "down1", "down0", "corr", "glob"]`.
  - `corr` is each stock's top-10 peers by shrunk 120-day correlation, ρ̃ = 0.5ρ̂ + 0.5·(sector-pair mean).
  - `glob` is global node → sector from `configs/edges_global.yaml`.
  - D-38 edge features (`N_EDGE_FEAT = 9`) exist but are switched off by default.
  - `supply` and `group` edges are not implemented.
  - Source: [src/marketcast/graph/fabric.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/graph/fabric.py)
- Edge attention scores add `lam[rel]·log_w + bias[rel] + feat_term`, which is a significance prior (60-day median traded-value share, D-07) plus a learned scalar per relation type and head. — [src/marketcast/model/fabric_attn.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/model/fabric_attn.py)
- Processor layer: `up`, `down` (sigmoid per-node gate; per-edge gate optional under D-38), `across` (corr) and `glob`, each an `EdgeAttention`. — [src/marketcast/model/processor.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/model/processor.py)
- FGN `CondLN`: "LayerNorm(x) * (1 + gamma(c)) + beta(c)". The gamma and beta maps are shared across node types and scaled by learned per-type gain vectors (D-26). `NOISE_DIM = 16`, `N_NODE_TYPES = 6`. — [src/marketcast/model/fgn.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/model/fgn.py)
- Generative heads have gone through several revisions:
  - **D-28:** per-node noise (`node_noise_dim: int = 4`), a factor structure with 8 market factors, and a basket energy score.
  - **D-31:** market-relative CRPS.
  - **D-33:** scale-first heads, z_i = m_i(√(1−ρ_i)u_i + √ρ_i f_i) + g with ρ starting at 0.30.
  - **D-34:** Tukey-h fat tails (h starts at 0.12) and basket CRPS over 8 random 32-stock baskets.
  - Sources: [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md); [src/marketcast/model/marketcast.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/model/marketcast.py)
- `HorizonHeads` (D-37):
  - Per horizon: an 11-quantile monotone head (grid 0.01…0.99, pinball loss), log variance s_h = 2 ln σ̂_t + ln h + δ_h (QLIKE), and loadings on 8 factors plus a common share ρ_h.
  - Joint samples: g_i = √(1−ρ_i)u_i + √ρ_i f_i, then x_i = Q_i(g_i).
  - "UNTRAINED = THE BASELINE": the heads start as an EWMA random walk with equicorrelation 0.3.
  - For h ≤ 20 the scorer can couple the direct marginals to the rollout ranks (ensemble copula coupling). For h > 20 it uses the copula.
  - Source: [src/marketcast/model/horizon_heads.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/model/horizon_heads.py)
- Long-memory input: "12 blocks of 21 sessions ending at t… block return… block vol… plus the 252-session momentum…, the drawdown… and the share of traded days… N_LONG = 27". It is passed through a zero-initialised MLP and added to stock states. — [src/marketcast/targets/long_horizon.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/targets/long_horizon.py)
- Rollout (L8): an autoregressive 20-step daily rollout that updates price channels and holds non-price channels at their last value (D-13). Path monitor: "share of paths with any |cumulative return| > 60% in 20 days must be < 0.1%". — [dev_plan/04_MODEL_ARCHITECTURE.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/04_MODEL_ARCHITECTURE.md)
- Regime handling: adaptive conformal inference on PIT values, lagged by h (`eval/conformal.py`). — [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)
- Swing trend (`readout/swing.py`): sector up/sideways/down at 20 and 63 sessions. A call is "issued only when p ≥ 0.5 and ≥ 20 similar past calls hit ≥ 45 %", and each call carries numeric evidence with `available_at`. — [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)
- B6 Temporal Fusion Transformer benchmark (D-36, `model/tft.py`): 3.14 M parameters, per stock, no graph, with 11 monotone quantiles plus log-variance per horizon. `b6-tft-long` covers the long horizons. — [runs/b6-tft-long-F4-s0/summary.json](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/runs/b6-tft-long-F4-s0/summary.json); [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)
- Baselines implemented: B0 EWMA random walk (Student-t), B1 filtered historical simulation, B2 GARCH/GJR (skew-t), and B5 LightGBM quantile, with long-horizon versions of B0/B1/B2 (`_L252`). B3 DCC-GARCH and B4 factor model are "Not written yet". — [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)

### Inferences
- The 63-session forecast today is a direct quantile head on one noise-free pass of the sector-web trunk, with a Gaussian-factor copula for joint draws. It is not a compounded 63-step simulation.
- Any 3-6 month design can reuse this pattern: direct marginals plus copula or ECC. Adding an 84-session horizon means adding one more head to a tuple.
- The daily rollout is designed for 20 steps only. Holding non-price channels flat over 63-126 steps would be a poor assumption.

### Gaps
- The exact per-layer parameter split and the content of `heads.py` `_scale_heads` were not read line by line.
- `live/` contains only an `__init__.py` docstring; no nightly pipeline code exists.

## 3. Data on disk: sources and date range

### Takeaway
The data is NSE end-of-day only:
- Cash, delivery and F&O bhavcopies plus index closes, running 2005-01-03 to 2026-11-13 (5,398 sessions).
- FRED (40 series), IIMA India factors, NSDL monthly FPI flows and RBI rate changes.
- A one-day NSE reference snapshot from 2026-11-16.

Missing:
- Fundamentals, dividends, shareholding, results dates, news/sentiment and daily flows.
- Historical sector classification and index membership.

The data folder now lives outside the project, at `Desktop\data`.

### Cited Findings
- Raw inventory (all acceptance checks PASS):
  | Source | Files | Range |
  |---|---|---|
  | cm_bhavcopy | 5,398 | 2005-01-03 to 2026-11-13 |
  | delivery_mto | 5,398 | 2005-01-03 to 2026-11-13 |
  | fo_bhavcopy | 4,163 | 2010-01-04 to 2026-11-13 |
  | indices_close_all | 3,531 | 2012-07-02 to 2026-11-13 |
  | factors | 15 | |
  | global | 40 | |
  | flows | 1 | |
  | nse/reference | 39 | |
  - 2026 has 213 session files.
  - Source: [reports/P0_raw_inventory.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/P0_raw_inventory.md)
- Processed equity panel: "equity 8.64 M rows (4.8% fund/ETF) 2005-01-03 to 2026-11-13, 5,398 sessions". Security master has 4,192 keys and 1,096 exits (reason known for 79). — [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- "Update data past 2026-11-13 (last date currently in data/processed)" is listed as future item E1. — [dev_plan/10_FUTURE_DIRECTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/10_FUTURE_DIRECTIONS.md)
- The data folder was moved to `Desktop\data` on 2026-11-20. The `MARKETCAST_DATA` env var (D-29) points to it; it holds about 7 GB. A listing of `..\data` shows `features, graph, pit, processed, raw, targets, manifest.csv`. `processed/equity_daily.parquet` is 535,400,684 bytes, dated 11/16/2026. — [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md); directory listing of `C:\Users\PC\OneDrive\Desktop\data`
- `configs/data.yaml` start dates:
  - `cash: 2005-01-03`, `fo: 2010-01-04`, `indices: 2012-07-02`
  - `udiff_switch: 2024-07-08`, `cutoff_ist: "15:30"`
  - Corporate actions are `source: inferred`, because NSE PREVCLOSE is not split/bonus-adjusted (D-22).
  - Source: [configs/data.yaml](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/configs/data.yaml)
- Other sources: FRED (US 2y/10y, Fed funds, dollar index, USD/INR, Brent, WTI, CBOE VIX, Nasdaq, Nikkei, credit spreads, IMF commodity prices; India CPI, IIP, 10y, call rate, M3, trade, FX reserves) and the IIMA four-factor library (Oct 1993 to Dec 2025).
  - FRED values are "latest revised numbers, not first releases".
  - Pre-2011 bhavcopies have no ISIN column.
  - Source: [README_DATA.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/README_DATA.md)
- Sixteen global nodes are defined (MARKET, VIX_IN, USDINR, BRENT/WTI, US_RATES, USD, US_EQ, ASIA_EQ, GLOBAL_VOL, CREDIT, INDIA_RATES, INDIA_MACRO, FLOWS, METALS, AGRI, POLICY_UNC). Fundamentals ("≈10, later") and text event tokens (P5) are planned and not built. — [dev_plan/03_FEATURES_AND_TARGETS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/03_FEATURES_AND_TARGETS.md)
- The curated global → sector exposure file is marked `reviewed: false` ("first draft from general knowledge, UNREVIEWED"). — [configs/edges_global.yaml](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/configs/edges_global.yaml)
- D-38 evidence check of the curated global → sector edges: "Of 46 curated global→sector pairs only US_EQ→IT (t_excess +3.5) and VIX_IN→Financials (−2.6) are clearly supported, 5 are in between… and 39 show no exposure beyond the market".
  - Industry explains "a median 26 % of a stock's daily variance (IQR 16-38 %)".
  - "No stable economic sector→sector lag: the strongest partial lead-lag is 0.06".
  - Source: [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)
- Sector map: 751 companies from constituent lists, 245 manual, 1,254 keyword, 1,489 unclassified. Unclassified share of MC500 traded value is below 1% from 2008. The snapshot classification is applied to all history (`hindsight_class`, D-08). — [reports/P1_sector_coverage.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/P1_sector_coverage.md)
- Known data gaps (02 §gaps):
  | Gap | Missing data |
  |---|---|
  | G1 | historical index membership |
  | G2 | dividends / total returns |
  | G3 | NSE four-level classification history |
  | G4 | shares outstanding, free float, promoter holding and pledges |
  | G5 | results dates and announcements |
  | G6 | daily FPI/DII flows |
  | G7 | ASM/GSM and circuit history |
  | G8 | consensus estimates and business-group links (paid) |
  | G9 | macro vintages |
  | G10 | VIX/Nifty before 2012-07 |
  | G12 | rainfall |
  | G14 | news text |
  | G15 | official corporate-action table |
  - Source: [dev_plan/02_DATA_CONTRACT.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/02_DATA_CONTRACT.md)
- Research done for item C6 (2026-11-30): none of these are on disk: supplier/customer shares, MOSPI input-output tables, segment revenue, promoter holding/pledge, per-stock FII/DII holding, dividend history, or bulk/block deal history. "Customer-level supplier shares are the weakest: likely unobtainable for most names". — [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- D-37 rationale: "dividends (G2) and fundamentals (G4, G5) matter more at a year and are still missing (price return understates total return by ~1–1.5 % a year)". — [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)
- "The raw data contains no weekend sessions (budget Saturdays 2015-02-28, 2020-02-01, 2025-02-01 are absent)". — [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)

### Inferences
- History for training decision dates runs 2008-2025: about 18 years. At a 63- or 126-session horizon that gives only about 70 or 35 non-overlapping windows per stock, and they are strongly cross-correlated. That limits what any 3-6 month model can learn about direction.
- The data most relevant to 3-6 month drift is missing: valuation, earnings, dividends, ownership and flows. Only price, volume, derivatives and macro are on disk.

### Gaps
- The exact list of the 40 FRED series files and the raw folder contents were not enumerated (instructions: no raw reads beyond listings).
- The date-coverage reports P1_corp_action_check.md and data_quality.txt were not opened.

## 4. Current results and problems

### Takeaway
Every learned model shows its clearest skill on volatility, beating EWMA on QLIKE by 22-48% at 1-20 sessions. Per-stock return skill is modest: the hybrid is −4% to −6% CRPS vs B0 at 1-20 sessions on one fold.

At the quarter (63), the hybrid's return CRPS is only −0.8% vs B0 (not significant) and −1.2% vs B2. At the half-year (126) it is worse than both baselines.

Recurring problems:
- Excess simulated co-movement: about 0.38-0.40 vs a realised 0.26.
- The hybrid overfits after step 1,000, with its h63 joint parts degrading.
- The trend head is worse than chance.
- All results are from fold F4 and one seed; the pooled F5-F7 runs that decide the D-40 gate are still pending.

### Cited Findings
- p5-hybrid on F4 val 2019 (41 dates, about 20k cells; `reports/compare_p5-hybrid_F4_val.md`):
  - **vs B0:** QLIKE h1/h5/h20 −22.22% / −32.48% / −48%; return CRPS h1/h5/h20 −5.17% / −5.863% / −4.061% (DM p 1.8e-05 at h20).
  - **vs p4-gen4:** CRPS −4.445 / −6.072 / −6.378% (h20 p 0.003456); QLIKE h20 +0.038% (equal).
  - **vs b6-tft-long:** CRPS h63 −4.503% (p 0.001186), h126 −4.249% (p 0.1473), h252 −1.401% (p 0.2867); QLIKE h63 +22.12% worse (p 1.653e-12), h126 −22.9%.
  - Absolute values: CRPS h63 0.6599, h126 0.8311, h252 0.9532; QLIKE h63 0.0967, h126 0.1246, h252 0.2865.
  - Source: [reports/compare_p5-hybrid_F4_val.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/compare_p5-hybrid_F4_val.md)
- Hybrid long-horizon results vs baselines (log entry 2026-11-29):
  - CRPS: "h63 -0.8% vs B0 (n.s.), -1.2% vs B2; h126 +5.5% vs B0 and +3.8% vs B2 (worse); h252 +2.0% vs B0 (worse), -2.8% vs B2".
  - QLIKE: "Long horizons: QLIKE -52..-38% vs B0/B2, but QLIKE h252 is +14.8% WORSE than B2 (p 0.004)".
  - "Reading: quarter is the only long horizon with a real return edge; half-year/year are outlook tier, as expected."
  - Source: [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- B6-long vs B0 (L252 layout): "QLIKE -15..-63%; CRPS h63 +3.8%, h126 +12.0%, h252 +3.7% (worse)". — [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- Calibration of p5-hybrid, 80% band, raw → ACI:
  | h | Raw | ACI |
  |---|---|---|
  | 1 | 0.8532 | 0.8532 |
  | 5 | 0.8043 | 0.8043 |
  | 20 | 0.7684 | 0.7684 |
  | 63 | 0.7838 | 0.7831 |
  | 126 | 0.7028 | 0.8077 |
  | 252 | 0.6423 | 0.7595 |
  - 90% band at h126: raw 0.8114 → ACI 0.8682.
  - Source: [reports/calibration_p5-hybrid-F4-s0_F4_val.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/calibration_p5-hybrid-F4-s0_F4_val.md)
- p5-hybrid summary: `status: early_stopped`, `steps: 6000`, `minutes: 210.9`, `params: 17349803`, `best_skill: 0.0716`, `best_xcorr: 0.3849`, `xcorr_real: 0.2602`, `best_cov80: 0.7791`, `flags_seen: ["overfitting", "trend_frozen"]`. — [runs/p5-hybrid-F4-s0/summary.json](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/runs/p5-hybrid-F4-s0/summary.json)
- Hybrid overfitting (ladder B1):
  - "val metric best at step 1000; train/val gap 0.034 -> 0.138 by step 5000". p4-gen4 does not show this (gap 0.025-0.045).
  - "the decline is in the long joint parts: basket_h63 0.754 -> 1.159 (+54 %), pinball_h63 +10 %, common share hcorr_h63 0.32 -> 0.13".
  - Hypotheses: the h63 copula common share collapses on training data; and "overlapping 63-day windows give few independent quarters (~44 in 2008-2018), so the long heads can fit the training years' paths".
  - A proposed test run costing about US$3 needs the owner's OK.
  - Source: [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- Joint dependence: "the hybrid's VARIOGRAM score is 11.1 % worse than B0 at h20 (Holm p < 0.0001) and +5 / +7 % at h1 / h5, while energy is 1.6-2.4 % better". — [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md); [reports/workforce_audit_2026-12-02.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/workforce_audit_2026-12-02.md)
- Co-movement excess, history:
  - The first CPU runs (pure FGN) simulated cross-stock correlation "0.999 (realised 0.175)" (D-28).
  - The full p4-gen re-collapsed 0.88 → 0.99 (D-31).
  - p4-gen3 reached 0.48-0.61 vs 0.26.
  - p4-gen4 reached 0.40 at its best step (later re-estimated with one estimator as "simulated 0.384 vs realised 0.303").
  - Sources: [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md); [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- Cause analysis:
  - The flat (no-graph) ablation "drifted to the same excess co-movement as p4-gen4 (pooled 0.31 → 0.49 vs realised 0.26), so the web is not the cause". The likely cause is the shared CondLN noise reaching every stock's scale, ρ, loadings and correction.
  - Variant A (`scale_source: calm`) peaked at 0.35 and variant B at 0.43 (realised 0.26), with QLIKE h20 0.1295 for both vs 0.128 for p4-gen4. "A is the candidate… neither reaches 0.26". Neither is scored yet.
  - Removing the graph cost volatility skill: QLIKE +2.4% at h1 (p < 0.001) and +5.6% at h20 (p 0.097).
  - Sources: [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md); [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- The realised co-movement estimate itself is unstable: "realised co-movement is 0.26 pooled… but 0.17 as the mean of per-date estimates (median 0.11)". On 12 other dates the realised figure was 0.44. — [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- Trend head:
  - Its cross-entropy is above ln 3 = 1.099: hybrid 1.14 / 1.31, p4-gen4 1.22 / 1.30.
  - A constant training-prior predictor scores 1.048-1.104 across F2-F7, beating uniform on 5 of 6 folds.
  - "the learned head (1.22-1.31) is genuinely over-confident". The proposal is to retire it in favour of path-based trend.
  - p3-det's trend head "overfit after about step 3,000".
  - Sources: [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md); [dev_plan/10_FUTURE_DIRECTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/10_FUTURE_DIRECTIONS.md)
- Swing-trend backtest (smoke model) at h63: absolute "up" calls in the (0.0, 0.4] bin hit 0.077 (n 13); sideways (0.4, 0.5] hit 0.294 (n 17). This is a smoke-model track record only. — [reports/swing_track_p5-hybrid-F4-s0-smoke_val.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/swing_track_p5-hybrid-F4-s0-smoke_val.md)
- Volatility level bias check (B3, lvr = log(realised/forecast), B0 F4 val): "bias h1 -0.15, h5 -0.04, h20 +0.01, h63 +0.04, h126 +0.32, h252 +0.62".
  - B6-long shows the same miss at 126/252, because "windows from 2019 dates run into the 2020 crash".
  - With the level fixed, B6-long still beats B0 (h63 0.076 vs 0.207), so "the learned models' QLIKE edge is cross-sectional, not level".
  - Source: [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- Earlier models:
  - p3-det QLIKE 0.378 / 0.197 / 0.118 vs B5 LightGBM 0.382 / 0.210 / 0.162 (−1% n.s. / −6% / −27%).
  - B6-TFT vs B5: return CRPS h20 −7.4% (p 0.001); vs p4-gen4 −4.5% (p 0.054). "It learns h20 quantiles directly instead of compounding daily paths" (this motivated the hybrid).
  - Source: [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- Baselines on pooled test years (B0, F1-F9):
  - h20 CRPS 0.6065 held-in / 0.6024 held-out; cov90 0.8815; QLIKE 0.2134.
  - B5 is strongest at 1-5 days (h1 CRPS 0.5396) but miscalibrated at h20 (cov80 0.7316, CRPS 0.6487).
  - Runs logged at that time: 36.
  - Source: [reports/scorecard_baselines.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/scorecard_baselines.md)
- Multiple testing: "About a dozen configurations… were all judged on the same year, F4 val 2019". Holm correction has since been added; the hybrid vs p4-gen4 CRPS h20 p goes 0.0035 → 0.035 after Holm. — [reports/workforce_audit_2026-12-02.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/workforce_audit_2026-12-02.md); [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- Status of pending work (2026-12-02):
  - p5-hybrid F5/F6/F7 were moved to flex T4 (`max_steps 3000`, 10 h cap) after L4 capacity failures. "F1-F3 skipped: the p4-gen4 F4 init saw data to 2018 (leak)".
  - Hybrid test-year scoring on CPU was "not feasible, needs a GPU job".
  - No G1-G6 gate report exists in `reports/`. `dev_plan/state/G2.done` does not exist, and all neural runs used the G2 override.
  - Source: [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- Reproducibility: every run records `git_commit: "nogit"` (git is not on PATH). The data-snapshot hash was mtime-based before the fix. — [reports/workforce_audit_2026-12-02.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/workforce_audit_2026-12-02.md)

### Inferences
- At 63 sessions the hybrid's return edge over B0 is small and not yet significant on F4 (−0.8% n.s.). Its advantage at 63 is mainly in QLIKE (volatility) and over B6-long. At 126 it loses to EWMA/GARCH on CRPS.
- On present evidence, a viable 3-6 month model should be sold on calibrated ranges and volatility, not direction. Regime-adaptive calibration (ACI) is essential beyond 63 sessions, because raw coverage drops to 0.70 at 126.
- The overfitting signature (common share at h63 falling 0.32 → 0.13, basket loss +54%) suggests the long-horizon dependence parameters need strong regularisation, pooling or fixing (for example, shrinkage toward realised factor correlations). The small count of independent quarters (~44) is the binding constraint.
- The co-movement excess is a daily-generator problem (shared CondLN noise), not a graph problem. For long horizons, the copula path (direct heads) sidesteps it, but its own ρ is unstable.

### Gaps
- No F5-F7 (pooled) results exist yet, so no gate verdict for 20/63 has been reached.
- The hybrid's `_L252` long-test-year (2021) scores were "lost" when the job failed ("hybrid _L252 pass lost"). The h126/h252 numbers in the compare file are on the F4 val layout.
- Variants A and B (D-39) are unscored. B3 DCC and B4 factor baselines do not exist.

## 5. Compute and budget constraints, and the owner's wishes for future directions

### Takeaway
Training runs on Google Cloud Vertex AI under a hard owner ceiling of US$290 total. Runs use a single L4 or T4 GPU and cost roughly US$4-12 each, and GPU capacity in us-central1 has been the practical blocker. The owner's local GPU is an RTX 50-series with 8 GB of VRAM. The owner's stated wishes:
- Price fans.
- Sentiment, news, event, flow and "future demand" features.
- Supplier, group and sector-to-sector edges.
- Edge weights computed from quantified company traits.
- Free-float weights.
- Lead-lag edges.
- Attention interpretability.
- A live rolling check.

All of these are subject to point-in-time and ablation rules.

### Cited Findings
- Budget: "Owner ceiling: US$290 total (cannot pay more)". — [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- D-30: GPU training runs as "Vertex AI custom jobs (g2-standard-8 + 1 NVIDIA L4, us-central1)", with a "hard spend cap 'MarketCast cap' Rs 20,000/month on Vertex AI", an "alert budget Rs 24,000 on all services", a "job timeout per submit (max 12 h)" and checkpoints synced every 10 minutes. — [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)
- Per-run cost estimates:
  - p5-hybrid-F4: "timeout 8 h (at most about US$8)".
  - Calm variants: "at most about US$12 together".
  - T4 flex: "about US$0.73/h, so at most ~US$7.3 a run and ~US$22 for all three".
  - The graph model runs at "2.1 s/step", against 0.23 s/step for the flat run.
  - Sources: [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md); [reports/workforce_audit_2026-12-02.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/workforce_audit_2026-12-02.md)
- Capacity problems: "us-central1 L4 capacity is the blocker". The on-demand T4 quota is "effectively 0 for this project", so jobs use flex T4. — [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- Local machines:
  - Data PC: 15.7 GB RAM, 8 CPU threads, no GPU.
  - GPU machine: "NVIDIA RTX 50-series", "VRAM 8 GB". "8 GB is the default-config threshold… drop to d = 192 if a 10-step toy run exceeds about 7 GB peak".
  - Source: [reports/P0_environment.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/P0_environment.md)
- Planned compute: "the model is 5–15 M parameters. One run should take a few hours on a single modern GPU". — [dev_plan/00_START_HERE.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/00_START_HERE.md)
- Planned tuning: "Small validation-only search, about 8 short cloud runs on the fast folds (estimate US$20-40, within the US$290 ceiling)". "Lower the trend-head weight `w_trend` or stop that head early". — [dev_plan/10_FUTURE_DIRECTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/10_FUTURE_DIRECTIONS.md)
- Owner's future directions (10_FUTURE_DIRECTIONS.md, 2026-11-27, with additions on 2026-11-29):
  - **A. Price fans:** "price_{t+k} = close_t * exp(sum of simulated log returns)", with quantiles (median, 10-90%, 5% tail). `readout/price.py` and the dashboard card are still to do. "Expectation: the median will stay close to today's price; the value is in the width and tails."
  - **B. Sentiment and events** (each added one at a time by ablation): news sentiment, social/search interest, earnings dates and surprises, RBI/Budget/election/GDP dates, FII/DII flows, PCR/skew/VIX term structure, bulk/block deals, pledges and insider trades.
  - **B, forward-looking "demand" sources:** GST collections, SIAM/FADA auto sales, Grid-India power demand, Union Budget sector allocations, search interest, news sentiment, RBI sectoral credit. "None is on disk; ask the owner before any download". "Sentiment models… must be frozen or trained only on text published before each fold's training cutoff".
  - **C. Sector web:**
    1. Supplier-customer and business-group edges for the top 100.
    2. Sector → sector edges from input-output tables.
    3. Free-float mcap weights (G4).
    4. Lead-lag edges.
    5. Attention interpretability.
    6. "Per-edge dependence weights from quantified company traits" (revenue/purchase share, segment overlap, promoter holding, pledge, FII/DII change, dividend consistency): "Quantified traits only, no free-text descriptions".
    7. Edge-by-edge co-movement ablation.
    8. Per-edge down gate.
    9. Shared-noise channel.
  - **E. Live:** update data past 2026-11-13 and run "a rolling live check, separate from the Vault".
  - Acceptance rule for every idea: "An idea is kept only if it beats the current model on identical cells… on held-in and held-out companies."
  - Source: [dev_plan/10_FUTURE_DIRECTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/10_FUTURE_DIRECTIONS.md)
- Owner standing approval: "overrides are allowed for this and future changes 'if it means a better model'" (the G2 gate override). — [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- Escalation rules: the agent must ask before it "spend[s] money (paid data, GPU rental, APIs)" or changes "a gate threshold, the target definitions, the trend rule or the vault boundary". — [dev_plan/00_START_HERE.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/00_START_HERE.md)
- Paid data defaults to "no paid data" (Q-01). NSE internal `/api/` endpoints are forbidden (D-17), so filings data needs browser exports or a licensed feed. — [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)

### Inferences
- A viable design has to train in roughly ≤ 4-8 GPU-hours per fold on an L4/T4 (or fit in 8 GB locally), across about 4-9 folds and preferably several seeds. That rules out much larger models or big hyperparameter sweeps within the remaining US$290.
- Cheap per-stock models (B6-TFT at 3.1 M parameters and 59 minutes; LightGBM on CPU) are budget-friendly complements to the 17 M-parameter graph trunk.
- The owner's sentiment, event and fundamental wishes all depend on data that is not on disk and needs owner-approved acquisition, plus point-in-time timestamps.

### Gaps
- Total cloud spend so far is not recorded in one place; only per-run estimates are logged ("no compute billed yet" as of 2026-11-26).
- No measured GPU-memory figure for the local 8 GB RTX card exists. The GPU-machine record is "TO FILL".

## 6. Gaps between what exists and a model forecasting 63/84/126 sessions ahead with daily updates

### Takeaway
The repository already has most of the scaffolding for 63- and 126-session forecasts: targets, per-horizon purge, direct quantile/variance/copula heads, long-memory input, ACI calibration, long baselines and a pre-registered gate for 20/63.

What is missing:
- An 84-session horizon.
- Pooled multi-fold evidence of skill.
- Stable long-horizon dependence.
- Slow-moving drivers: fundamentals, dividends, flows, sentiment, events.
- Survivorship-correct long outcomes.
- Data after 2026-11-13.
- Any nightly or live pipeline.

### Cited Findings
- Horizons are hard-coded as `SHORT = (1, 5, 20)`, `LONG = (63, 126, 252)`, `PRIMARY = (20, 63)`, `OUTLOOK = (126, 252)`. There is no 84. — [src/marketcast/horizons.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/horizons.py)
- 126 is "outlook… never gated, never presented as accurate". D-40 gives no gate for outlook horizons. — [src/marketcast/horizons.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/horizons.py); [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)
- D-37 notes: "2008–2025 holds about 17 independent yearly outcomes per stock, cross-correlated, so yearly skill is measurable only by pooling folds and drift is close to unpredictable". — [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)
- Long-test layout: h > 63 needs "long test year = validation year + 2", and "F9's long test would be 2026 (vault), so it has none". — [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)
- Survivorship: long windows where the stock exits are not scored, "gap G15". — [src/marketcast/targets/long_horizon.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/targets/long_horizon.py)
- Rollout assumptions: non-price channels "persist at last value during rollout" (D-13), and global nodes are "held flat in v1". These rules are written for a 20-step rollout. — [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md); [dev_plan/04_MODEL_ARCHITECTURE.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/04_MODEL_ARCHITECTURE.md)
- Daily-update design: P6.1 plans a nightly pipeline ("20:30 IST on each session: download today's raw files → validate → rebuild today's rows → features → forecast… freeze: sha256… ledger.csv… must finish before 09:15 IST"). P6.2 plans live scoring "as outcomes arrive (1, 5, 20 days later)". The `live/` package is empty. — [dev_plan/06_BUILD_PLAN.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/06_BUILD_PLAN.md); [src/marketcast/live/__init__.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/live/__init__.py)
- Refit cadence planned: "S5 rolling refit | quarterly, expanding window | track skill decay between refits". — [dev_plan/04_MODEL_ARCHITECTURE.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/04_MODEL_ARCHITECTURE.md)
- Inference cost: "A 32-scenario model rollout took 261 s while training and baselines shared the CPU". "CPU scoring of the graph model is not feasible" for full test years. — [reports/progress_log.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)
- Regime risks noted: "skill decays after structural shifts (T+1, SEBI F&O rules)", with before/after slices at "T+1 2023-01-27; SEBI F&O changes from 2024-11-20". — [dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md); [dev_plan/05_EVALUATION_HARNESS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/05_EVALUATION_HARNESS.md)
- Statistical note in the harness: "Multi-day VaR and trend tests use non-overlapping windows (every h-th date) or block bootstrap; overlapping labels make the effective sample about 1/h of the row count". — [dev_plan/05_EVALUATION_HARNESS.md](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/05_EVALUATION_HARNESS.md)

### Inferences
Gap list for a 63/84/126-session, daily-updated model. These are judgements drawn from the cited files.
1. **Horizon plumbing.** Add 84 to `horizons.py` (a new tier decision), to the per-horizon purge `target_limits`, the long-test layout, the loss weights and the baselines. An 84- or 126-session horizon also needs an owner-approved tier change if it is to be "gated" rather than "outlook".
2. **Evidence.** Skill at 63 is so far one fold and one seed, and not significant vs B0. Pooled F5-F7 (D-40) and confirmation on F4-F7 test years are prerequisites. For 84 and 126, a new pre-registered gate is needed before results are seen.
3. **Long-horizon dependence.** The copula ρ collapses (0.32 → 0.13) and basket_h63 worsens. Stronger priors or shrinkage are needed (fixed factor loadings, realised-correlation targeting, or subsampled targets every 21 rows, as the ladder B1 test proposes).
4. **Drivers for 3-6 months.** Price/volume/derivatives data alone gives little drift skill. Fundamentals and valuation (G4/G5), dividends (G2, about 1-1.5%/yr bias), daily flows (G6), and news/sentiment/event and macro-demand data (10 §B) are all absent and need owner-approved, point-in-time acquisition.
5. **Survivorship at long horizons.** Exits are dropped (G15). Delisting returns are needed to score 84-126-session outcomes honestly.
6. **Calibration under regime shift.** Raw 80% coverage at 126 is 0.70. ACI is lagged by h (26 dates at h126), so it adapts slowly. Daily updating needs online recalibration that respects the lag.
7. **Daily operation.**
   - Data stops at 2026-11-13, and there is no live/nightly pipeline, frozen-forecast ledger or live scoring.
   - Graph-model inference needs a GPU: full-year CPU scoring proved infeasible.
   - Long-horizon live forecasts can only be scored 63-126 sessions later, so G6 ("≥ 3 months of live forecasts") would cover at most one or two 63-day outcomes and none at 126.
8. **Reproducibility.** Git is not installed (`nogit`), and the cloud code bundles were assembled by scratch scripts. This matters for a model refit on a quarterly schedule.
9. **Budget fit.** With a US$290 cap and about US$4-12 per fold-run, a 4-fold × 2-seed evaluation of a new long-horizon variant costs roughly US$30-100. Smaller per-stock models (TFT/LightGBM on the direct-quantile pattern) or reuse of the frozen trunk with only the new heads trained are the affordable routes.

### Gaps
- The design doc's original reasoning for "20 vs 63 vs 126" tiers beyond the owner's quote was not available locally.
- No measurement exists anywhere in the folder of skill at 84 sessions, or of direction or trend skill at 63/126 with the final model. Only the smoke swing backtest exists.
- How much of the US$290 has been spent is unknown from the files.
