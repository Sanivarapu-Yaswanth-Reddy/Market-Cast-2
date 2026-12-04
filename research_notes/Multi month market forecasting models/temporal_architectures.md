# Multivariate Temporal Prediction Architectures (Statistical + Deep) and Their Evidence on Financial Data

Scope: architectures for multivariate, multi-horizon forecasting, to choose components for a model forecasting 3-6 months ahead (about 63-126 trading days) from daily data. Research date: 2026-12-02.

Sourcing note for the report writer: items marked **[V]** were verified by fetching or searching in this session. Items marked **[K]** come from the researcher's background knowledge of well-known primary papers. The link points to the canonical primary source, but the specific wording or numbers were NOT re-fetched in this session. Treat [K] numbers as "to confirm" before quoting them as exact figures.

---

## 1. Classical baselines (VAR/BVAR, dynamic factor models, GARCH/DCC, state-space/Kalman, regime switching) and how they compare with deep models on financial data

### Takeaway
On financial returns, simple baselines are very hard to beat out of sample: random walk, historical mean, low-dimensional linear and shrinkage models, and tree ensembles on engineered features. Classical econometric models still define the benchmark for volatility and covariance. Deep or foundation models only beat these in specific, data-rich setups such as cross-sectional panels with many stocks and characteristics, or finance-native pretraining. Even then, the gains are small in R² terms and fragile to transaction costs.

### Cited Findings
- **Iterated vs direct (VAR/AR context), 171 US monthly macro series, 1959-2002:** iterated AR forecasts typically beat direct forecasts, especially when long lags can be selected. Their relative advantage grows with horizon. Iterated forecasts are more efficient if correctly specified, while direct forecasts are more robust to misspecification. — [Marcellino, Stock & Watson 2006, J. Econometrics (PDF)](https://scholar.harvard.edu/sites/scholar.harvard.edu/files/stock/files/comparisondirectiteratedmultisteparmethods.pdf) [V]
- **Factor-augmented VAR follow-up:** iterated forecasts dominate direct ones when estimation error is first-order, as in small samples and long horizons. Direct forecasts may dominate under dynamic misspecification. — [CEPR DP7139](https://cepr.org/publications/dp7139) [V]
- **Volatility (where classical models are strongest):** in a 2026 comparison of TSFMs with econometric realized-volatility benchmarks, TSFMs needed fine-tuning to compete with HAR. Zero-shot performance was not consistently better than HAR. — [Forecasting Realized Volatility with TSFMs vs Econometric Benchmarks, arXiv 2607.05291](https://arxiv.org/html/2607.05291v1) [V, from search summary]
- **Intraday volatility:** in a preregistered index-futures study, one TSFM beat HAR for 5-minute volatility but not the EWMA already contained in its input. — [Upadhyay 2026, arXiv 2611.12141](https://arxiv.org/abs/2611.12141) [V]
- **Daily equity returns, linear vs ML vs TSFM (US, 2001-2023 OOS, about 10.17K securities):**
  - Linear baselines (OLS+Huber, LASSO, Ridge, Elastic Net, PCR) and tree ensembles were compared.
  - CatBoost was the strongest hurdle, with R²_OOS ≈ −0.03% to −0.25% and directional accuracy ≈ 51%.
  - Even the best model had negative R²_OOS against the zero forecast, yet CatBoost long-short portfolios had gross Sharpe 5.7-6.7.
  - Under 40 bps costs, every specification had negative net Sharpe.
  — [Rahimikia, Ni & Wang, "Re(Visiting) TSFMs in Finance", arXiv 2511.18578 (v1 Nov 2025, v2 Nov 2026)](https://arxiv.org/html/2511.18578) [V]
- **Monthly cross-sectional US equity returns (Gu, Kelly & Xiu, RFS 2020):** trees and (feed-forward) neural nets beat OLS on size, book-to-market and momentum. They reached monthly OOS R² of 1.39-1.80% on portfolios. Neural nets gave positive OOS R² for every factor portfolio, and a NN-based S&P 500 timing strategy had OOS Sharpe 0.77 versus 0.51 for buy-and-hold. The gains are attributed to nonlinear predictor interactions. — [NBER w25398](https://www.nber.org/system/files/working_papers/w25398/w25398.pdf) [V]
- **The historical mean is hard to beat for equity-premium forecasting:** Welch & Goyal (2008) showed that most predictors fail out of sample against the historical mean, and Campbell & Thompson (2008) showed small but economically meaningful gains under sign and positivity restrictions. — [Welch & Goyal 2008, RFS](https://academic.oup.com/rfs/article-abstract/21/4/1455/1565737) [K]
- **What each classical model does [K]:**
  - **VAR/BVAR:** linear joint dynamics. Minnesota or other shrinkage priors (BVAR) make larger systems feasible.
  - **Dynamic factor models (Stock & Watson):** compress many series into a few latent factors, which are then forecast. This is a strong baseline for macro panels.
  - **GARCH/DCC (Engle 2002):** univariate conditional variances plus dynamic conditional correlations. These are the workhorse for covariance and risk forecasts.
  - **State-space/Kalman filtering:** latent-state models with exact likelihood and native handling of missing data and time-varying parameters.
  - **Markov regime-switching (Hamilton 1989):** state-dependent means and variances, useful for bull/bear or high/low-volatility regimes.
  
  Sources: [Engle 2002 DCC, JBES](https://www.tandfonline.com/doi/abs/10.1198/073500102288618487); [Hamilton 1989, Econometrica](https://www.jstor.org/stable/1912559). [K]

### Inferences
- At a 63-126 day horizon with daily data, the number of non-overlapping target observations is tiny: about 2-4 per year per asset. This favours low-variance estimators such as shrinkage linear models, factor models, BVAR and iterated small models. That is consistent with the Marcellino-Stock-Watson finding that iterated or structured models win in small samples and at long horizons.
- Classical models remain the right choice for the risk side of the forecast (volatility, correlations, regime probabilities). Deep models are better positioned to add nonlinear cross-sectional signal, as in Gu-Kelly-Xiu, than to forecast the level of index returns.
- Any architecture should be benchmarked against at least four baselines:
  - a random walk or zero-return forecast;
  - the historical mean;
  - a shrinkage linear model or BVAR on the same features;
  - a gradient-boosted tree model (CatBoost or LightGBM).

### Gaps
- No 2024-2026 head-to-head study was found that compares BVAR, DFM or regime-switching models against modern deep architectures specifically at a 3-6 month equity horizon.
- DCC versus deep covariance forecasting evidence was not fetched in this session.

---

## 2. Deep sequence models: what each does, strengths, weaknesses, benchmark evidence

### Takeaway
On the standard long-term forecasting (LTSF) benchmarks (ETT, Weather, Electricity, Traffic, Exchange), simple linear models (DLinear) and channel-independent patch Transformers (PatchTST) are competitive with or better than elaborate Transformers (Informer, Autoformer, FEDformer). Once tuning is equalized, rankings among modern models are largely statistically indistinguishable: there is "no champion". For finance, trained-from-scratch deep sequence models (N-BEATS, N-HiTS, PatchTST, iTransformer) show no reliable edge over a random walk on single-stock returns.

### Cited Findings
**Benchmark-level evidence**
- **"There are no Champions in LTSF" (arXiv 2502.14045; TMLR 01/2026):**
  - The authors trained over 3,500 networks on 14 datasets, comparing DLinear, PatchTST, iTransformer, TimeMixer, TimeXer and iPatch.
  - A Friedman test across the six models gave statistic 1.14, p = 0.95, so there was no real champion.
  - Dropping single horizons changed the winner on the ETT/Weather/Exchange subset: TimeXer, DLinear or iTransformer depending on which horizon was removed.
  - Hyperparameter tuning improved DLinear on Weather-96 by 15.1% (MSE 0.198 to 0.168). A fixed 96-step lookback disadvantages DLinear.
  - On the **Exchange-rate** (financial) dataset, models clustered at MAE ≈ 0.56-0.59 and TimeMixer failed to converge. PatchTST beat DLinear there.
  — [arXiv 2502.14045](https://arxiv.org/html/2502.14045v1) [V]
- **TFB benchmark (PVLDB 2024):** 21 univariate methods on 8,068 univariate series and 14 multivariate methods on 25 datasets. It is notable for including statistical methods in multivariate evaluation. — [TFB, arXiv 2403.20150](https://arxiv.org/html/2403.20150v4) [V]
- **Small 2026 cross-channel study:** over 20 conditions, mean MSE ranks were iTransformer 2.45, PatchTST 2.70 and DLinear 3.65 (last). — [arXiv 2609.32187](https://arxiv.org/pdf/2609.32187) [V, search summary only]

**Finance-specific evidence**
- **Single stocks (GOOG, AAPL, AMZN, JPM, META), Sep 2014-Feb 2026, 20-business-day horizon, 10 rolling origins, 512 context:**
  - Trained-from-scratch N-BEATS, N-HiTS, PatchTST, iTransformer and KAN were compared with zero-shot TSFMs and a random walk.
  - iTransformer won only the two META tasks, and TSFMs won 8 of 10 tasks.
  - Skill over the random walk was about 10⁻³. Diebold-Mariano rejected equal accuracy only for 2 model-task pairs.
  — [Noguer i Alonso & Franklin, arXiv 2606.27100 (Aug 2026)](https://arxiv.org/html/2606.27100) [V]
- **M6 (see section 6):** a comparative study within the M6 special issue found that simple ML approaches outperformed more complex deep-learning models for predicting the relative performance of assets. — [IJF, "Predicting the relative performance among financial assets"](https://www.sciencedirect.com/science/article/abs/pii/S0169207024001365) [V, abstract-level]

**Per-architecture notes** (design [K]; primary sources linked)

| Model | What it does | Strengths | Weaknesses / evidence |
|---|---|---|---|
| **LSTM/GRU** | Gated recurrent state over time | Native sequential inductive bias; handles covariates | Slow; long-range memory limited; typically beaten on LTSF benchmarks by linear/patch models [K] |
| **DeepAR** ([arXiv 1704.04110](https://arxiv.org/abs/1704.04110)) | Global autoregressive RNN that outputs distribution parameters; trained across many related series | Probabilistic; global model across series; covariates | Iterative rollout, so errors accumulate at long horizons [K] |
| **TCN** | Dilated causal convolutions | Parallel; large receptive field | Fixed receptive field; few finance wins reported [K] |
| **N-BEATS** ([arXiv 1905.10437](https://arxiv.org/abs/1905.10437)) | Deep MLP stacks with backcast/forecast residual blocks; interpretable trend/seasonality basis | Won against the M4 winner without domain-specific features [K]; direct multi-horizon output | Univariate; no covariates in the original design |
| **N-HiTS** ([arXiv 2201.12886](https://arxiv.org/abs/2201.12886)) | N-BEATS plus multi-rate pooling and hierarchical interpolation for long horizons | Cheap; strong on long horizons [K] | Univariate core; weak in finance (2606.27100) |
| **Temporal Fusion Transformer** ([arXiv 1912.09363](https://arxiv.org/abs/1912.09363)) | LSTM encoder-decoder plus variable selection networks plus interpretable attention; quantile outputs | Explicitly separates static, past-observed and known-future covariates; multi-horizon quantiles; interpretability | Heavy; data-hungry [K] |
| **Informer / Autoformer / FEDformer** ([2012.07436](https://arxiv.org/abs/2012.07436), [2106.13008](https://arxiv.org/abs/2106.13008), [2201.12740](https://arxiv.org/abs/2201.12740)) | Efficient-attention Transformers with ProbSparse attention, series decomposition with auto-correlation, and frequency-domain attention | Direct long-horizon generation | Beaten by DLinear on standard LTSF (Zeng et al.) [K] |
| **DLinear / NLinear** ([Zeng et al., AAAI 2023, arXiv 2205.13504](https://arxiv.org/abs/2205.13504)) | Trend/remainder decomposition plus one linear layer per component, mapping lookback directly to horizon | Showed that Transformer LTSF gains were largely illusory; extremely low variance; channel-independent | Linear only; cannot exploit cross-variable interactions [K] |
| **PatchTST** ([arXiv 2211.14730](https://arxiv.org/abs/2211.14730)) | Splits series into patches as tokens; channel-independent Transformer; RevIN | Strong LTSF results; long lookbacks are cheap | Ignores cross-series dependence by design |
| **iTransformer** ([arXiv 2310.06625](https://arxiv.org/abs/2310.06625)) | Inverts tokens: each variate's whole history is one token, and attention runs across variates | Explicit cross-variable mixing; scales with many series | Attention over many noisy variates can overfit [K] |
| **Crossformer** (ICLR 2023) | Two-stage attention over time and dimension with segment embedding | Models cross-dimension dependence | Often unstable or weak on benchmarks [K] |
| **TimesNet** ([arXiv 2210.02186](https://arxiv.org/abs/2210.02186)) | Reshapes 1D series into 2D by FFT-detected periods; 2D convolution (Inception) | General multi-task backbone | Relies on periodicity, which is weak in returns [K] |
| **TSMixer** ([arXiv 2303.06053](https://arxiv.org/abs/2303.06053)) | All-MLP mixing across time and features; TSMixer-Ext supports covariates | Simple; cross-variable mixing; reported strong on M5 with covariates [K] | Mixing can hurt on noisy data [K] |
| **TiDE** ([arXiv 2304.08424](https://arxiv.org/abs/2304.08424)) | MLP encoder-decoder with dynamic and static covariates and a linear residual | Fast; direct multi-horizon; known-future covariates | Point forecasts in the base form [K] |
| **S4 / Mamba variants** (S-Mamba [2403.11144](https://arxiv.org/html/2403.11144v2), TimeMachine [2403.09898](https://arxiv.org/html/2403.09898v2), MambaTS [2405.16440](https://arxiv.org/pdf/2405.16440)) | Selective state-space layers with linear-time sequence modelling | S-Mamba uses bidirectional Mamba across variates plus an FFN over time, and claims strong accuracy with lower compute on 13 datasets including finance [V]. TimeMachine uses a quadruple multi-scale Mamba [V]. | MambaTS finds that variable ordering substantially affects results [V], a fragility for cross-variable modelling |
| **xLSTM** ([arXiv 2405.04517](https://arxiv.org/abs/2405.04517)); time-series variants (xLSTMTime, xLSTM-Mixer); TiRex (xLSTM-based TSFM) | Exponentially gated LSTM with matrix memory | Recurrent state tracking; TiRex is a top-tier zero-shot model (section 3) | Fewer independent replications [K] |

### Inferences
- For daily financial data at 63-126 days, the deep-model literature supports these choices:
  - a direct multi-horizon head of the DLinear, N-HiTS, TiDE or PatchTST style, rather than an autoregressive decoder;
  - instance normalization;
  - small capacity, evaluated with proper statistical tests (Friedman, sign, Diebold-Mariano) rather than average MSE.
- TFT and TiDE are the deep architectures whose design natively matches "observed covariates + known-future calendar/event covariates + quantile multi-horizon output".
- Standard LTSF benchmark wins tell little about finance. The only financial dataset in that suite (Exchange) shows models clustered together. Single-stock studies show near-zero skill over a random walk.

### Gaps
- No peer-reviewed study was found that evaluates PatchTST, iTransformer, TFT or Mamba on equity returns specifically at 3-6 month horizons with proper OOS testing.
- xLSTM-Mixer, TSMixer and TimesNet numbers were not retrieved this session.
- TFB's per-model rankings were not retrieved; see the TFB repo.

---

## 3. Time-series foundation models (TSFMs) and their evaluation on financial returns, including 2025-2026

### Takeaway
On general benchmarks (GIFT-Eval, fev-bench), the 2025-2026 frontier is a tight cluster: Chronos-2, TimesFM-2.5/3.0, TiRex, Toto and Moirai-2.0, with Chronos-2 leading in late 2025. On financial returns, zero-shot TSFMs are weak to useless:
- strongly negative R²_OOS on daily stock returns;
- 0 of 160 cells beating a no-change forecast on intraday index futures;
- skill of about 10⁻³ over a random walk at 20 days.

Finance-native pretraining at scale is the only route shown to make them competitive.

### Cited Findings
**General benchmark standings**
- **Chronos-2 (Amazon, Oct 2025):**
  - *Architecture:* T5-encoder-style model that alternates time attention with **group attention** across series in a group. This enables multivariate targets plus past-only, known-future and categorical covariates without architectural changes.
  - *Output and context:* 21 quantiles (0.01-0.99) from a multi-patch head in one forward pass. Context is 2,048 steps, extended to 8,192.
  - *fev-bench (SQL):* win rate 90.7% and skill 47.3%, versus TiRex 80.8%/42.6%, TimesFM-2.5 75.9%/42.3%, Toto-1.0 66.6%/40.7% and Moirai-2.0 61.1%/39.3%.
  - *GIFT-Eval (WQL):* 81.9%/51.4%, versus TimesFM-2.5 77.5%/51.0%, TiRex 76.5%/50.2%, Toto 67.4%/48.6% and Moirai-2.0 64.4%/48.4%.
  - *Effect of in-context learning (ICL):* only modest gains on multivariate tasks, where univariate Chronos-2 already beat natively multivariate Toto. The largest ICL gains came on tasks with covariates.
  - The paper contains no finance-specific evaluation.
  — [Chronos-2, arXiv 2510.15821](https://arxiv.org/html/2510.15821v1) [V]
- **Moirai 2.0 (Salesforce, Nov 2025):** the authors report it ranks 5th of 37 foundation models on GIFT-Eval. — [arXiv 2511.11698](https://arxiv.org/html/2511.11698v3) [V, search summary]
- **2026 standings:**
  - A Feb 2026 paper reports Toto and Moirai2 close to Chronos-2 and TimesFM-2.5. Its own model is statistically indistinguishable from Chronos-2, TimesFM-2.5 and Timer-S1. — [arXiv 2602.06909](https://arxiv.org/pdf/2602.06909) [V, search summary]
  - A later 2026 paper lists TimesFM 3.0 ahead of TimesFM 2.5, Moirai 2 and Toto 2.0 on its own GIFT-Eval difficulty splits. — [arXiv 2610.26251](https://arxiv.org/pdf/2610.26251) [V, search summary]
  - A GitHub issue claims Chronos-2 was first on GIFT-Eval as of April 2026, which is unverified. — [skaters issue #329](https://github.com/microprediction/skaters/issues/329) [V, secondary]
- **Background on the other models** [K]:
  - TimesFM (Google; decoder-only, patched) — [arXiv 2310.10688](https://arxiv.org/abs/2310.10688)
  - Chronos v1 (tokenized values, T5) and Chronos-Bolt — [arXiv 2403.07815](https://arxiv.org/abs/2403.07815)
  - Moirai (any-variate attention, mixture distribution output) — [arXiv 2402.02592](https://arxiv.org/abs/2402.02592)
  - Lag-Llama (decoder-only with lag features; Student-t output) — [arXiv 2310.08278](https://arxiv.org/abs/2310.08278)
  - TimeGPT (Nixtla, closed API) — [arXiv 2310.03589](https://arxiv.org/abs/2310.03589)
  - MOMENT (masked-reconstruction encoder) — [arXiv 2402.03885](https://arxiv.org/abs/2402.03885)
  - Toto (Datadog, observability data) — [arXiv 2505.14766](https://arxiv.org/abs/2505.14766)
  - TiRex (NX-AI, xLSTM-based) — [arXiv 2505.23719](https://arxiv.org/abs/2505.23719)
  - Sundial (THUML, flow-matching generative) — [arXiv 2502.00816](https://arxiv.org/abs/2502.00816)
  - GIFT-Eval benchmark — [arXiv 2410.10393](https://arxiv.org/abs/2410.10393)

**Financial evidence**
- **Rahimikia, Ni & Wang (Nov 2025 / Nov 2026), "Re(Visiting) TSFMs in Finance".** Daily excess returns in 94 countries, 1990-2023, with 2001-2023 OOS; one-day horizon; windows of 5/21/252/512.
  - *Zero-shot Chronos-Large:* R²_OOS −46.86/−23.84/−2.49/−1.37%. Long-short Sharpe was 2.92 at 512 days, versus 6.39 for CatBoost.
  - *Fine-tuned Chronos-Large:* R²_OOS −17.02/−2.30/−1.85/−1.89%, with best Sharpe only 0.07. Fine-tuning did not close the gap and worsened results at 512 days.
  - *TimesFM 2 (500M):* negative long-short returns at all windows.
  - *Finance-native pretraining from scratch:*
    - Chronos-Small reached R²_OOS −0.65/−0.59%, accuracy 51.36% and Sharpe 4.89/5.42 at 252/512 days.
    - With global returns plus JKP characteristics (about 1.7B observations), TimesFM-20M gained about 12-13 percentage points of R²_OOS and reached Sharpe 7.62 at 512 days, above CatBoost's 6.39.
    - Gaussian-process synthetic augmentation gave comparable gains.
  - *Costs:* all strategies had negative net Sharpe at 40 bps.
  — [arXiv 2511.18578](https://arxiv.org/html/2511.18578) [V]
- **Noguer i Alonso & Franklin (Aug 2026).** Five mega-cap stocks, 20-day horizon, zero-shot TimeGPT, TimesFM-2.5, Moirai-2.0, Chronos and Chronos-2.
  - TSFMs won 8 of 10 tasks; Moirai-2.0 and TimesFM-2.5 had the best average ranks.
  - Skill over the random walk was about 10⁻³, and DM rejections occurred in only 2 cases.
  - The authors call the gains "small and sparse" and see TSFMs as "useful practical priors", not alpha sources.
  - The study was univariate only, with no covariates or trading evaluation.
  — [arXiv 2606.27100](https://arxiv.org/html/2606.27100) [V]
- **Upadhyay (Nov 2026), preregistered study.** E-mini NQ and ES futures; Chronos-Bolt, Chronos-2, TimesFM 2.5, Moirai 2.0 and TiRex (Kronos tested separately); horizons of 5-120 minutes.
  - **0 of 160** model×representation×horizon×market cells beat no-change, with Hansen SPA p = 1.000. A retrospective hold-out gave 0 of 120.
  - Input representation (prices, log returns, vol-standardized returns, volume clock) changed forecast magnitude, not accuracy.
  - Within-day RankIC of +0.35 from a trivial revert-to-mean rule was about 95% reproduced by a sign-randomized null, so the metric is misleading.
  — [arXiv 2611.12141](https://arxiv.org/abs/2611.12141) [V]
- **Survey caveats:** general TSFM benchmarks optimise forecasting loss, not tradable excess return, and TSFM pretraining corpora may overlap the intended financial test period (look-ahead leakage). — [ACM survey on TSFMs in finance](https://dl.acm.org/doi/full/10.1145/3785706.3785728) [V, search summary]
- **Realized volatility:** TSFMs needed fine-tuning to compete with HAR. — [arXiv 2607.05291](https://arxiv.org/html/2607.05291v1) [V, search summary]

### Inferences
- For a 3-6 month model, zero-shot TSFMs are best used in one of three ways: as a feature or prior (for example the quantile forecasts of volatility or of slow-moving macro covariates), as an ensemble member, or as a baseline. They should not be the core return predictor.
- Chronos-2's group attention with known-future covariates is the most architecturally relevant TSFM for the multivariate, covariate-rich setup, but it has no finance validation.
- Leakage is a serious risk: pretraining corpora of 2024-2026 models may include the financial series and periods used for backtests. Prefer a backtest window after each model's data cutoff, or finance-native pretraining with controlled dates.

### Gaps
- No study evaluated TSFMs on equity or index returns at 63-126 day horizons.
- No finance evaluation was found for Sundial, Toto, Lag-Llama or MOMENT specifically.
- TimeGPT finance evidence exists only inside 2606.27100, and its specific results were not separated out.

---

## 4. Handling of cross-variable dependence, exogenous and known-future covariates, long horizons, non-stationarity, and probabilistic output

### Takeaway
There is a design split between channel-independent models (DLinear, PatchTST, N-HiTS, most TSFMs) and channel-mixing models (iTransformer, Crossformer, TSMixer, S-Mamba, Chronos-2 group attention, Moirai any-variate attention). Channel independence is often more robust on noisy data. Mixing pays off mainly when there are informative covariates. Instance normalization (RevIN) is the standard fix for distribution shift. Quantile or distribution heads with CRPS/WQL evaluation are standard in TSFMs and TFT.

### Cited Findings
- **Chronos-2:** multivariate in-context learning gave only modest gains over univariate inference on multivariate tasks, while covariate tasks gave the largest gains. Group attention supports past-only, known-future and categorical covariates and outputs 21 quantiles. — [arXiv 2510.15821](https://arxiv.org/html/2510.15821v1) [V]
- **PatchTST vs iTransformer:** PatchTST applies a channel-independent Transformer to patches, while iTransformer treats each variate's history as a token and attends across variates. — [TSFLab, arXiv 2610.40901](https://arxiv.org/pdf/2610.40901) [V, search summary]
- **S-Mamba:** a linear tokenization per variate, bidirectional Mamba across variates for inter-variate correlation, and an FFN for temporal dependence. — [arXiv 2403.11144](https://arxiv.org/html/2403.11144v2) [V]
- **MambaTS:** the order in which variables are scanned substantially affects forecasting, which complicates cross-variable modelling with SSMs. — [arXiv 2405.16440](https://arxiv.org/pdf/2405.16440) [V]
- **Input representation in finance:** price, return, volatility-standardized return and volume clock all changed forecast magnitude, not accuracy, for TSFMs on index futures. — [arXiv 2611.12141](https://arxiv.org/abs/2611.12141) [V]
- **RevIN** normalizes each input instance by its own mean and variance and denormalizes the output, and is designed for distribution shift. — [Kim et al., ICLR 2022](https://openreview.net/forum?id=cGDAkQo1C0p) [K]
- **TFT** has separate encoders for static, past-observed and known-future inputs plus a quantile loss. — [arXiv 1912.09363](https://arxiv.org/abs/1912.09363) [K]
- **TiDE and TSMixer-Ext** feed future covariates directly into the decoder. — [TiDE 2304.08424](https://arxiv.org/abs/2304.08424); [TSMixer 2303.06053](https://arxiv.org/abs/2303.06053) [K]
- **Moirai** handles arbitrary numbers of variates via flattening plus variate-ID encodings, and outputs a mixture distribution. — [arXiv 2402.02592](https://arxiv.org/abs/2402.02592) [K]

### Inferences
Recommended component pattern for a 63-126 day daily-data model:
- **Normalization:** per-instance normalization (RevIN-like) or vol-standardized returns as targets.
- **Temporal encoder:** a channel-independent encoder shared across assets (a global model), so data from all assets trains the temporal component.
- **Cross-asset information:** a light, regularized mixing stage, such as an iTransformer-style attention over assets/factors or explicit factor or sector inputs. A fully mixed deep model on noisy returns is not recommended.
- **Known-future covariates:** calendar, scheduled FOMC/CPI/earnings dates, enters the decoder as in TFT or TiDE.
- **Output:** a quantile head scored with CRPS/WQL. Evaluate both calibration and economic metrics (rank IC and portfolio performance net of costs), since accuracy metrics can mislead (the RankIC null issue in 2611.12141).

### Gaps
- No quantitative finance-specific evidence was found comparing channel independence with mixing on equity returns.
- RevIN's effect on financial return series has not been evaluated in the sources found.

---

## 5. Direct vs iterative (autoregressive rollout) multi-step forecasting for long horizons

### Takeaway
This is a bias-variance trade-off:
- **Iterated** forecasts are more efficient when the one-step model is correctly specified. They win in small samples and at long horizons in linear macro settings.
- **Direct** forecasts are more robust to misspecification and avoid compounding errors.

Modern deep LTSF models are almost all direct (multi-output) forecasters. For nonlinear deep models trained on noisy returns, the direct approach is the safer default.

### Cited Findings
- **Marcellino, Stock & Watson (2006):** iterated forecasts typically beat direct ones, with the advantage increasing with horizon, especially with long lag selection. Iterated is efficient if correctly specified, and direct is robust to misspecification. — [PDF](https://scholar.harvard.edu/sites/scholar.harvard.edu/files/stock/files/comparisondirectiteratedmultisteparmethods.pdf) [V]
- **FAVAR evidence:** iterated forecasts dominate when estimation error is first-order (small samples, long horizons), while direct forecasts may dominate under dynamic misspecification. — [CEPR DP7139](https://cepr.org/publications/dp7139) [V]
- **McElroy (2015):** direct-iterated discrepancies arise chiefly from the method of fitting. — [Census working paper](https://www.census.gov/content/dam/Census/library/working-papers/2015/adrm/mcelroyjof2015.pdf) [V, search summary]
- **Zeng et al. (DLinear):** the comparison attributed part of the Transformer LTSF "progress" to evaluating direct multi-step (DMS) forecasting against iterated (IMS) baselines that suffer error accumulation. DLinear itself is a DMS model. — [arXiv 2205.13504](https://arxiv.org/abs/2205.13504) [K]
- **Design choices in recent models:** Chronos-2's multi-patch quantile head produces long horizons in one pass without rollout heuristics. — [arXiv 2510.15821](https://arxiv.org/html/2510.15821v1) [V] DeepAR and Lag-Llama are autoregressive samplers that generate sample paths. — [DeepAR 1704.04110](https://arxiv.org/abs/1704.04110) [K]

### Inferences
- For 63-126 trading-day horizons on daily data, iterating a daily model 126 times compounds misspecification. The noisy daily return model is almost certainly misspecified. Preferred options:
  - **(a)** A direct model that targets cumulative h-day returns (or quantiles of them) at a few horizons, such as 21, 63 and 126 days, with one shared encoder and several horizon heads.
  - **(b)** A small, well-specified iterated model (BVAR or factor-VAR) on monthly-aggregated data as a complementary baseline. This follows the MSW and FAVAR evidence that iterated linear models win when estimation error dominates.
- Overlapping h-day targets create serially correlated errors. This requires purged or embargoed cross-validation and HAC or Diebold-Mariano inference.

### Gaps
- No deep-learning-specific direct vs iterated comparison on financial data was retrieved. Taieb et al.'s multi-step strategy reviews were not fetched.

---

## 6. Evidence from forecasting competitions (M4, M5, M6), with emphasis on M6 (financial)

### Takeaway
M6 (2022-23) showed that beating the market is extremely hard even for forecasting specialists:
- only 23.3% of teams beat the forecasting benchmark, 28.8% beat the investment benchmark, and 6.7% beat both;
- forecast accuracy and investment performance were only weakly linked;
- most participants were overconfident;
- simple ML beat complex deep learning.

M4 and M5 showed that combinations, hybrids and global gradient-boosted models win on general data, and that pure deep learning was not dominant.

### Cited Findings
- **M6 design:**
  - 100 assets (50 S&P 500 stocks and 50 ETFs), 12 submission points one every 4 weeks, over a live run of about one year.
  - Participants submitted probabilities that each asset's 4-week return falls in each of five quintiles of relative performance, scored by ranked probability score (RPS). Equal 0.2 probabilities give RPS 0.16, the benchmark.
  - Participants also submitted portfolio weights, scored by an information-ratio (IR) variant.
  — [Benchmarking M6 Competitors, arXiv 2406.19105 / IJF 2025](https://arxiv.org/abs/2406.19105); [M6 main paper, IJF 41(4) 2025, pp. 1315-1354](https://ideas.repec.org/a/eee/intfor/v41y2025i4p1315-1354.html) [V]
- **M6 headline results:**
  - Over the 48-week run, only **23.3%** of teams produced more precise forecasts than the benchmark, **28.8%** built better portfolios, and only **6.7%** achieved both.
  - The authors emphasize the difficulty of beating the market, the weak link between forecasts and investment decisions, the value of information exchange and the "wisdom of crowds", and the usefulness of risk models in turning predictions into investment choices.
  — [Makridakis et al., IJF 2025 (RePEc abstract)](https://ideas.repec.org/a/eee/intfor/v41y2025i4p1315-1354.html); [arXiv 2310.13357](https://arxiv.org/pdf/2310.13357) [V, abstract-level; full text not readable in this session]
- **M6 consistency:** only 1.8% of participants beat the benchmark in all 12 months. — [Quasi-average predictions and regression to the trend, IJF](https://www.sciencedirect.com/science/article/abs/pii/S0169207024001341) [V, search summary]
- **M6 overconfidence:** most participants were measurably overconfident. — [Avoiding overconfidence: Evidence from the M6, IJF](https://www.sciencedirect.com/science/article/abs/pii/S016920702400102X) [V]
- **M6 methods:** simple ML approaches outperformed more complex deep-learning models in predicting relative asset performance. — [IJF S0169207024001365](https://www.sciencedirect.com/science/article/abs/pii/S0169207024001365) [V, abstract-level]
- **Winning-team method:** the team ranked 1st in the duathlon (overall) and 4th in forecasting used a meta-learning model with hypernetworks for the quintile predictions. — [arXiv 2406.19105](https://arxiv.org/abs/2406.19105) [V, search summary]
- **Adaptive-volatility submission:** one participant paper proposed an adaptive volatility method for probabilistic quintile forecasting in M6. — [arXiv 2303.01855](https://arxiv.org/pdf/2303.01855) [V, title-level]
- **Benchmark critique:**
  - The organizers' investment benchmark did not really follow the market, so there were simple ways to outperform it.
  - Most competitors did not significantly outperform randomly selected long-only and long-short portfolios, though they beat random short-only portfolios.
  — [Benchmarking M6 Competitors, arXiv 2406.19105](https://arxiv.org/abs/2406.19105) [V]
- **M4 (2018, 100k series):** the winner was Smyl's ES-RNN hybrid (exponential smoothing plus LSTM), and combinations ranked highly. Pure ML methods did poorly. N-BEATS later beat the M4 winner. — [M4 results, IJF 2020](https://www.sciencedirect.com/science/article/pii/S0169207019301128) [K]
- **M5 (2020, Walmart hierarchical sales):** LightGBM-based global models with exogenous features dominated the accuracy track. — [M5 accuracy results, IJF 2022](https://www.sciencedirect.com/science/article/pii/S0169207021001874) [K]

### Inferences
- M6 is the closest analogue to the user's task: monthly-ish horizon, cross-asset, probabilistic, and decision-linked. Its lessons point to five design principles:
  - forecast relative performance or ranks and quantiles rather than point returns;
  - keep models simple, such as GBMs or linear models on robust features;
  - calibrate probabilities, which guards against overconfidence;
  - use a separate risk model (covariance, GARCH/DCC-like) to turn forecasts into positions;
  - ensemble across models and approaches.
- Accuracy metrics and investment value diverge in M6, in Rahimikia et al. and in Upadhyay. The evaluation harness must report both, plus statistical significance against naive benchmarks and random-portfolio nulls.
- M4 and M5 suggest hybrid statistical plus ML and global gradient-boosting components are strong defaults, with deep models as ensemble members rather than the sole engine.

### Gaps
- The full M6 paper text (winners' identities, RPS/IR correlation figure, crowd-ensemble numbers) could not be extracted: the PDF was binary-only in fetch, and ResearchGate returned 403.
- The exact date range (widely reported as Feb 2022 to Feb 2023) was not verified in this session.
- M4 and M5 details are from background knowledge [K] and were not re-fetched.
