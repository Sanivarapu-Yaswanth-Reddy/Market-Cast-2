# Predictability of Stock, Sector and Market Returns and Volatility at 3-6 Month Horizons, and Honest Evaluation

Note on verification: claims marked **[verified]** were confirmed in search results or fetched pages this session. Claims marked **[from paper, number not re-verified this session]** are standard results of well-known papers. The source link points to the paper, but the specific figure was recalled rather than read from the fetched text. The report writer should present those as approximate or check them.

---

## 1. Aggregate market return predictability (Welch-Goyal, Campbell-Thompson, Rapach-Strauss-Zhou, Cochrane), OOS R², Stambaugh bias, overlapping observations

### Takeaway
At the index level, out-of-sample (OOS) predictability is small and unstable. Honest monthly OOS R² is about 0-1%, and quarterly about 1-4% at best for combination or sign-restricted models. Most single predictors fail to beat the historical mean. The 2024 Goyal-Welch-Zafirov update confirms that most newer predictors also fail OOS. The large long-horizon R² values in the literature (multi-year) are mostly a mechanical artefact of persistent predictors and overlapping observations.

### Cited Findings
- Goyal, Welch and Zafirov, "A Comprehensive 2022 Look at the Empirical Performance of Equity Premium Prediction," RFS 37(11), 2024, pp. 3490-3557. It re-tests the 17 original Welch-Goyal variables plus 29 variables from 26 papers published after 2008, with data through end-2021 **[verified]** — [EconPapers](https://econpapers.repec.org/RePEc:oup:rfinst:v:37:y:2024:i:11:p:3490-3557.)
- In that update, over a third of the newer variables lose significance even in-sample. Of those still significant, about half perform poorly OOS. Only a small set performs reasonably both in and out of sample **[verified]** — [SFI abstract](https://sfi.ch/en/publications/a-comprehensive-2022-look-at-the-empirical-performance-of-equity-premium-prediction)
- Welch and Goyal (2008, RFS 21(4)) found that the standard predictors (dividend yield, earnings-price, book-to-market, term spread, etc.) mostly had negative OOS R² relative to the historical mean, especially after the mid-1970s, and that a kitchen-sink regression was badly negative OOS **[from paper, number not re-verified this session]** — [Goyal-Welch 2024 update page, which links the original](https://ideas.repec.org/a/oup/rfinst/v37y2024i11p3490-3557..html)
- Campbell and Thompson (2008, RFS 21:1509-1531): many predictors beat the historical average OOS once weak restrictions are imposed. The restrictions are that the coefficient has the theoretically expected sign and the forecast equity premium is non-negative. Restricting coefficient magnitudes to steady-state values (e.g., Gordon growth for D/P) improves results further. The OOS explanatory power is "small, but nonetheless economically meaningful for mean-variance investors" **[verified]** — [NBER w11468](https://nber.org/papers/w11468); [Harvard DASH](https://dash.harvard.edu/entities/publication/73120378-7dd1-6bd4-e053-0100007fdf3b)
- Campbell-Thompson's key benchmark: monthly OOS R² of about 0.5% is economically meaningful. For a mean-variance investor, the proportional gain in expected return is roughly R²/S², where S² is the squared monthly Sharpe ratio (about 0.012 for the market). So a 0.5% monthly R² can raise expected portfolio returns by on the order of 40% relative to buy-and-hold **[from paper, number not re-verified this session]** — [NBER w11468](https://nber.org/papers/w11468)
- Rapach, Strauss and Zhou (2010, RFS 23(2):821-862): model uncertainty and instability doom individual predictive regressions. An equal-weighted (mean) combination of univariate forecasts beats the historical average consistently over time and is linked to the real economy (business-cycle variation). The study uses quarterly US data with about 12-15 predictors **[verified]** — [WashU profile](https://profiles.wustl.edu/en/publications/out-of-sample-equity-premium-prediction-combination-forecasts-and/); [Timmermann subset-regression WP](https://rady.ucsd.edu/_files/faculty-research/timmermann/subsetregression_november-7-2012.pdf)
- The headline quarterly OOS R² for the mean combination in Rapach-Strauss-Zhou is about 3.6% (1965-2005 evaluation). Individual predictors are mostly negative or near zero **[from paper, number not re-verified this session]** — [IDEAS](https://ideas.repec.org/a/oup/rfinst/v23y2010i2p821-862.html)
- Gu, Kelly and Xiu: a neural-network forecast used to time the S&P 500 earns an annualized OOS Sharpe of 0.77, against 0.51 for buy-and-hold. This shows that even the best ML index timing adds only moderately **[verified]** — [NBER w25398](https://nber.org/papers/w25398); [AQR PDF](https://www.aqr.com:443/-/media/AQR/Documents/Journal-Articles/Empirical-Asset-Pricing-in-Machine-Learning.pdf?sc_lang=en)
- Kelly, Malamud and Zhou, "The Virtue of Complexity in Return Prediction" (JF 79(1), 2024): very high-parameter (ridgeless) market-timing models can deliver economically large timing Sharpe ratios even when OOS R² is negative, "as long as the R² is not too negative." This is a crucial point for evaluation: R² and economic value can disagree **[verified]** — [Yale-hosted JF PDF](https://economics.yale.edu/sites/default/files/2024-01/The%20Journal%20of%20Finance%20-%202023%20-%20KELLY%20-%20The%20Virtue%20of%20Complexity%20in%20Return%20Prediction%20%281%29.pdf); [NBER w30217](https://nber.org/system/files/working_papers/w30217/w30217.pdf)
- Critiques of the complexity result: one paper argues the apparent virtue is "an illusion" because the strategy reduces to volatility-timed momentum, and on artificial data it delivers negative abnormal OOS returns. A Fed FEDS 2025-089 FX application finds the gains are fragile and rarely significant **[verified]** — [NBER conference paper](https://conference.nber.org/conf_papers/f221481/f221481.pdf); [Fed FEDS 2025-089](https://www.federalreserve.gov/econres/feds/files/2025089pap.pdf)
- Farmer, Schmidt and Timmermann, "Pockets of Predictability" (JF 78(3), 2023): US return predictability is local in time, with short bursts separated by long periods of none. A replication (Cakici, Fieberg, Neumaier, Poddig, Zaremba) found a coding error that leaked future information into pocket classification, and fixing it "qualitatively alters the findings." The original authors replied in March 2024 with a corrected version, so the claim remains contested. This is itself a cautionary tale about look-ahead leakage in published work **[verified]** — [EconPapers JF](https://econpapers.repec.org/RePEc:bla:jfinan:v:78:y:2023:i:3:p:1279-1341); [Replication](https://open.icm.edu.pl/items/4d871d48-1837-4e2c-868e-ddaf079545d7); [Reply](https://rady.ucsd.edu/_files/faculty-research/timmermann/Reply-to-Replication-Study.pdf)
- Cochrane ("The Dog That Did Not Bark," RFS 2008, and his 2011 JF presidential address) argues that D/P predicts returns rather than dividend growth. Regression R² rises with horizon (single-digit at 1 year, much larger at 5 years) because the predictor is highly persistent **[from paper, number not re-verified this session]** — no source fetched this session; see Gaps
- Stambaugh (1999, JFE) bias: when the predictor is persistent (AR(1) near 1) and its innovations correlate negatively with return innovations, as for D/P, the OLS slope is biased upward in finite samples and standard t-statistics over-reject. Boudoukh, Richardson and Whitelaw ("The Myth of Long-Horizon Predictability," RFS 2008) show that long-horizon R² and slopes rise roughly in proportion to horizon under the null, because of overlapping observations and predictor persistence. So long-horizon evidence adds little beyond the short-horizon evidence **[from paper, number not re-verified this session]** — no source fetched this session; see Gaps

### Inferences
- **Realistic targets for an index-level 3-6 month model:** OOS R² of 1-5% on non-overlapping quarterly or semiannual returns would be good. Anything above about 10% at 3-6 months on a broad index should be treated as a probable leak or overfit until proven otherwise. With overlapping monthly-sampled 3- or 6-month returns, the R² looks bigger mechanically, so report non-overlapping or HAC/Hodrick-corrected statistics.
- Combination forecasts, sign and magnitude restrictions, and shrinkage toward the historical mean are the robust tools at index level. Use the historical mean (or zero excess return) as the mandatory benchmark.
- Evaluate economic value (certainty-equivalent gain, Sharpe of a timing rule) alongside R², because they can disagree (Kelly-Malamud-Zhou).

### Gaps
- I could not access the full Goyal-Welch-Zafirov 2024 tables in this session, so I have no exact OOS R² per variable for the 2022 update.
- The exact Rapach-Strauss-Zhou quarterly R² (about 3.6%) and the Campbell-Thompson monthly R² values were recalled, not re-read this session.
- I fetched no source for Cochrane, Stambaugh, or Boudoukh-Richardson-Whitelaw. They are cited from domain knowledge and should be checked.

---

## 2. Cross-sectional predictability at 1-6 month horizons (Gu-Kelly-Xiu etc.), decay with horizon, ranking vs level

### Takeaway
Cross-sectional (relative-return, ranking) predictability is much stronger than time-series (level) predictability. Monthly stock-level OOS R² is under 1% (e.g., about 0.3-0.4% for the best ML models in Gu-Kelly-Xiu), yet long-short decile portfolios can earn annualized Sharpe ratios well above 1 before costs. Much of that comes from small, illiquid stocks and shrinks after costs and after publication.

### Cited Findings
- Gu, Kelly and Xiu, "Empirical Asset Pricing via Machine Learning," RFS 33(5):2223-2273 (2020). The best tree model (GBRT) achieved a monthly stock-level OOS R² of 0.34%. An earlier working-paper version said ML-based portfolio strategies earn annualized Sharpe ratios "in excess of 2.0" **[verified]** — [NBER w25398](https://nber.org/papers/w25398); [Cambridge CRERC WP citing GKX GBRT 0.34%](https://www.landecon.cam.ac.uk/sites/default/files/2024-08/CRERC_2024-02%20WP.pdf)
- Other GKX figures:
  - Monthly OOS R²: NN3 about 0.40%, RF about 0.33%, OLS with 3 characteristics about 0.16%, and OLS with all about 900 predictors about -3.5%. Unregularized high-dimensional regression is badly overfit.
  - Equal-weighted NN long-short decile Sharpe about 2.4, value-weighted about 1.3.
  - Annual-horizon stock R² is larger, at a few percent.
  - The dominant predictors are price trends (short-term reversal, momentum), liquidity and volatility.

  **[from paper, number not re-verified this session]** — [AQR PDF of GKX](https://www.aqr.com:443/-/media/AQR/Documents/Journal-Articles/Empirical-Asset-Pricing-in-Machine-Learning.pdf?sc_lang=en)
- A REIT application of GKX-style ML found a neural-network peak OOS R² of 0.40%. This confirms the order of magnitude for monthly asset-level R² outside the GKX sample **[verified]** — [Cambridge CRERC 2024-02 WP](https://www.landecon.cam.ac.uk/sites/default/files/2024-08/CRERC_2024-02%20WP.pdf)
- McLean and Pontiff (JF 2016) studied 97 published predictors:
  - The average in-sample monthly long-short return was 0.582%.
  - Out-of-sample but pre-publication, it fell to 0.402% (about 26% lower, attributed to statistical bias or data mining).
  - Post-publication, it fell to 0.264% (about 58% lower). The extra roughly 32% is attributed to informed trading.

  **[verified]** — [CFA Institute digest](https://rpc.cfainstitute.org/research/cfa-digest/2016/06/does-academic-research-destroy-stock-return-predictability-digest-summary); [EconPapers](https://econpapers.repec.org/RePEc:bla:jfinan:v:71:y:2016:i:1:p:5-32)
- Jensen, Kelly and Pedersen, "Is There a Replication Crisis in Finance?" (JF 78(5), 2023) covers 153 factors in 93 countries. With a Bayesian approach, the replication rate rises to about 82% (82.4%), against 35% in Hou-Xue-Zhang (2020). Most factors replicate and hold up OOS, but "a non-trivial minority" fail **[verified]** — [NBER w28432](https://www.nber.org/papers/w28432); [Alpha Architect summary](https://alphaarchitect.com/factors-are-global-respectable-and-repeatable/)
- Hou, Xue and Zhang (RFS 2020, "Replicating Anomalies") found that about 65% of 452 anomalies fail a t ≥ 1.96 hurdle once microcaps are controlled for (NYSE breakpoints and value weighting), which is the 35% replication rate above **[verified via JKP comparison]** — [Alpha Architect](https://alphaarchitect.com/factors-are-global-respectable-and-repeatable/)
- Look-ahead bias can erase ML alpha. Zhang, Zhu and Linnainmaa, "Man versus Machine Learning Revisited" (RFS 38(12), 2025), show that the advantage of a random-forest analyst-forecast model over classical methods came from look-ahead bias, and removing it erases the alpha. The original authors concede the leakage in certain horizons but dispute the overall conclusion **[verified]** — [IDEAS RFS 2025](https://ideas.repec.org/a/oup/rfinst/v38y2025i12p3768-3790..html); [SSRN 4899584](https://papers.ssrn.com/abstract=4899584); [SSRN reply 5154044](https://papers.ssrn.com/abstract=5154044)
- Lehigh research (Yan) argues that ML return results in the literature are biased upward by look-ahead bias, though ML strategies still show positive but smaller performance after correction **[verified]** — [Lehigh Business](https://business.lehigh.edu/news/lehigh-business-magazine/issue-no-8-fall-2022/are-machine-learning-investment-returns)

### Inferences
- **Decay with horizon:** At 3-6 months, short-term reversal (1-month) and other fast signals contribute little. Momentum (12-1), value, quality, profitability, low-risk and earnings-revision signals carry more of the predictive weight. Monthly R² of about 0.3-0.4% does not scale linearly. Expect perhaps a few percent R² on 6-month stock returns at best, concentrated in ranking rather than level.
- **Ranking vs level:** For a 3-6 month model, the honest product is relative ordering (rank IC, decile spread) of stocks or sectors, not point forecasts of index level. Use Spearman rank IC per cross-section. Monthly rank ICs of about 0.02-0.05 are typical of good factor models; this is practitioner lore, not verified this session.
- Discount any backtest of a long-short spread by roughly 25-60% for data mining and post-publication decay (McLean-Pontiff), then further for costs.

### Gaps
- I did not retrieve GKX Table 1 directly (the PDF fetch returned binary), so the per-model R² and Sharpe figures beyond GBRT 0.34% and S&P timing 0.77/0.51 are recalled.
- I found no clean published curve of cross-sectional R² or IC versus horizon for 1, 3 and 6 months in this session.
- Transaction-cost-adjusted ML Sharpe figures (e.g., Avramov, Cheng and Metzker, "Machine Learning vs. Economic Restrictions," Management Science 2023, which find ML profits concentrate in hard-to-arbitrage stocks) were not verified this session.

---

## 3. Volatility predictability by horizon, drawdown/crash prediction, regime/recession prediction

### Takeaway
Volatility is far more predictable than returns. Next-month realized-variance regressions routinely reach R² of about 0.6-0.85 with HAR and implied-volatility inputs. Predictability declines with horizon as volatility mean-reverts, and beyond a few months implied volatility and long-run averages do much of the work. Crash, drawdown and recession probabilities are only modestly predictable. The yield-curve signal for recessions works best at 2-6 quarter horizons.

### Cited Findings
- A HAR model using implied variance at three maturities (HAR-IV) beats HAR-RV in and out of sample. Its in-sample adjusted R² for next-month realized variance is 0.859, against 0.635 using only monthly implied variance **[verified]** — [AEA 2018 paper](https://aeaweb.org/conference/2018/preliminary/paper/eiKFaF6T)
- In EUR/USD FX, implied-volatility models improve forecasts by up to 17.3% (1-day), 42.1% (1-week) and 22.8% (1-month). For longer horizons, implied volatility was not better than historical volatility **[verified]** — [Essex/zbw volatility paper](https://zbw.eu/econis-archiv/bitstream/11159/653597/1/1884942792_0.pdf)
- A Federal Reserve paper on S&P 500 realized volatility finds that the best model depends on horizon. Markov-switching HAR is best at short horizons, ARFIMA generally leads at the monthly horizon, and 5-day is intermediate. Corsi's (2009) HAR is the standard benchmark **[verified]** — [Fed FEDS 2025-061](https://www.federalreserve.gov/econres/feds/files/2025061r1pap.pdf)
- **India:**
  - GARCH augmented with India VIX outperforms plain GARCH for Nifty volatility (MAE/RMSE), using 5-minute realized variance from NSE data **[verified]** — [IIM Calcutta WPS 688/797](https://studentlive.iimcal.ac.in/sites/all/files/pdfs/wps_688.pdf)
  - GJR-GARCH augmented with India VIX performs best across various horizons OOS **[verified]** — [Delhi Business Review](https://indianjournals.com/article/dbr-17-2-006)
  - India VIX is "efficient to predict" realized volatility **[verified]** — [Springer 2013](https://link.springer.com/article/10.1007/s40196-013-0025-4)
  - GARCH is slightly better than LSTM for Nifty 50 volatility OOS **[verified]** — [MDPI Economies 2022](https://mdpi.com/2227-7099/10/5/102)
- For recessions, the Treasury term spread (Estrella-Mishkin 1998) is the classic leading indicator, with peak predictive power about 2-6 quarters ahead. ML recession models add little beyond spread, credit spreads and financial conditions OOS **[from literature, not verified this session]** — see Gaps

### Inferences
- **Volatility at 3-6 months:** A sensible stack is HAR on daily RV with weekly, monthly and quarterly components, plus the implied-volatility term structure (India VIX, which is 30-day) and a long-run mean anchor. Expect R² for log realized volatility over the next 3 months well above any return model, perhaps 0.3-0.6 (inference), falling further at 6 months. Volatility forecasts are the most defensible component of a 3-6 month product.
- Drawdown and crash probabilities are best framed as conditional on the volatility forecast (high volatility and high drawdown risk co-move) and scored with the Brier score and reliability diagrams, not accuracy.
- Regime/recession probabilities: use macro-financial indicators (term spread, credit spreads); evaluate with Brier score and AUC with purged walk-forward splits.

### Gaps
- I found no source giving an explicit R² decay curve for volatility forecasts over 1, 3 and 6 months; the 0.3-0.6 figure is my inference.
- Estrella-Mishkin and crash-prediction evidence (e.g., bubble or crash-probability papers such as Greenwood-Shleifer-You 2019, "Bubbles for Fama") were not verified this session.
- I found no India-specific HAR-RV study with India VIX at multi-month horizons; this appears to be a literature gap.

---

## 4. Directional-accuracy claims in ML papers and why they are inflated (look-ahead, survivorship, snooping, backtest overfitting, DSR/PBO, purging/embargo, costs)

### Takeaway
Claimed directional hit rates of 55-60%+, especially for daily or index direction, are usually inflated by leakage, snooping and missing costs. Honest, leak-free evaluations typically land at about 50-53%, often indistinguishable from naive baselines. Multiple-testing corrections (t > 3, deflated Sharpe, PBO) and purged/embargoed cross-validation are the standard defences.

### Cited Findings
- Harvey, Liu and Zhu, "...and the Cross-Section of Expected Returns" (RFS 29(1), 2016), argue that given extensive data mining, a new factor should clear t > 3.0 rather than 2.0, and that "most claimed research findings in financial economics are likely false." A later NBER paper by Harvey and Sancetta reiterates the t ≥ 3.0 cutoff **[verified]** — [NBER w20592](https://nber.org/papers/w20592); [NBER w34898](https://www.nber.org/system/files/working_papers/w34898/w34898.pdf)
- Bailey and López de Prado's Deflated Sharpe Ratio (DSR) corrects for selection bias under multiple testing and for non-normal returns (skewness, kurtosis). It raises the significance threshold according to the number of trials **[verified]** — [SSRN 2460551](https://papers.ssrn.com/abstract=2460551)
- Bailey, Borwein, López de Prado and Zhu, "The Probability of Backtest Overfitting" (Journal of Computational Finance), estimates PBO through combinatorially symmetric cross-validation (CSCV). An R package `pbo` implements it **[verified]** — [SSRN 2326253](https://papers.ssrn.com/abstract=2326253); [CRAN pbo vignette](https://ftp.fau.de/cran/web/packages/pbo/vignettes/pbo.html)
- Bailey et al. illustrate that, on the dataset in their example, no more than about 45 strategy variations should be tried before the best backtest is likely overfit. This is illustrative, not a universal rule **[verified]** — [eScholarship PDF](https://escholarship.org/content/qt4w1110bb/qt4w1110bb.pdf)
- Purging and embargo (López de Prado, *Advances in Financial Machine Learning*, 2018, ch. 7):
  - Overlapping labels (e.g., 5-day forward returns share 4 days) leak test information into training under ordinary k-fold.
  - Purging drops training samples whose label windows overlap the test set.
  - An embargo adds a gap after each test block.
  - Combinatorial purged CV (CPCV) yields many backtest paths, giving a distribution of performance instead of a single estimate.

  **[verified]** — [Wikipedia: Purged cross-validation](https://en.wikipedia.org/wiki/Purged_cross-validation); [temporalcv docs](https://temporalcv.readthedocs.io/en/latest/api/cv_financial.html)
- Practical caveats for purged CV:
  - Purged k-fold can train on data later than the test period, so walk-forward validation better mimics deployment.
  - Reusing folds for tuning and final scoring overfits; use nested validation or a final held-out period.
  - Global scalers and other preprocessing leak; fit them inside each fold.
  - Suggested embargo is at least the prediction horizon (or 0.5-2% of the sample).

  **[verified]** — [temporalcv docs](https://temporalcv.readthedocs.io/en/latest/api/cv_financial.html); [Interactive Brokers Quant summary](https://www.interactivebrokers.com/campus/ibkr-quant-news/cross-validation-in-finance-purging-embargoing-combination/)
- Reschenhofer et al. (Journal of Forecasting, 2020) reviewed short-term directional forecasting studies and found the economic significance of reported results "questionable" **[verified]** — [vLex abstract](https://law-journals-books.vlex.com/vid/evaluation-of-current-research-855657172)
- **Honest hit rates in practice:**
  - A non-peer-reviewed 14-year OOS directional study on a single stock reports about 53% average accuracy **[verified; low-confidence source]** — [LinkedIn post](https://ch.linkedin.com/in/rahdari)
  - A master's thesis on next-day direction found ML models performed similarly to a naive model **[verified]** — [ISCTE thesis](https://repositorio.iscte-iul.pt/bitstream/10071/27493/1/master_afonso_santos_pinto.pdf)
- Look-ahead bias in published top-journal work: "Man versus Machine Learning Revisited" (RFS 2025) and the "Pockets of Predictability" replication both found future-information leakage that materially changed conclusions **[verified]** — [IDEAS](https://ideas.repec.org/a/oup/rfinst/v38y2025i12p3768-3790..html); [Replication](https://open.icm.edu.pl/items/4d871d48-1837-4e2c-868e-ddaf079545d7)
- A Hugging Face XGBoost model for Indian stocks reports walk-forward OOS results but explicitly ignores transaction costs and slippage. This is typical of public ML claims **[verified]** — [Hugging Face](https://huggingface.co/sbasu2512/return-prediction)

### Inferences
- **Checklist of common inflation sources for the report:**
  1. Look-ahead: using revised macro data, restated fundamentals, index membership known later, or the close price for a decision made before the close.
  2. Survivorship: using today's Nifty 50 constituents historically.
  3. Overlapping-label leakage: 3- or 6-month labels sampled daily, with random k-fold.
  4. Normalisation or feature selection on the full sample.
  5. Hyperparameter search on the test period.
  6. Reporting the best of many runs without DSR or PBO.
  7. Ignoring costs, slippage and impact.
  8. Accuracy on imbalanced up/down data. Markets rise roughly 55-60% of 3-6 month windows, so "always up" already scores above 55%.
- Point 8 is critical at 3-6 month horizons. Directional accuracy must be compared to the base rate of up periods (e.g., the share of positive 3-month Nifty returns). Report balanced accuracy, or skill relative to climatology via the Brier skill score.
- With overlapping 3-6 month labels, the effective sample size is roughly (number of years × 12) / horizon in months. Twenty years of data gives only about 40-80 independent 3-6 month observations per series, so confidence intervals on hit rates are wide: ±11-16 percentage points at 95% for n = 40-80.

### Gaps
- I found no systematic meta-study quantifying how much leakage inflates reported hit rates across ML stock papers.
- Transaction-cost studies (e.g., Novy-Marx and Velikov 2016) were not verified this session.

---

## 5. Evaluation toolkit: proper scoring rules, calibration/PIT, DM, GW, MCS, VaR backtests, walk-forward

### Takeaway
Probabilistic 3-6 month forecasts should be scored with strictly proper scoring rules: CRPS or log score for return and volatility distributions, Brier score for event probabilities. Check calibration with PIT histograms and reliability diagrams. Compare models with Diebold-Mariano (or Clark-West for nested models), Giacomini-White and the Model Confidence Set, all inside a rolling walk-forward design with HAC standard errors for overlapping horizons.

### Cited Findings
- Walk-forward (expanding or rolling origin) validation mimics deployment better than purged k-fold, which can train on future data. Nested validation or a final held-out period prevents overfitting from reusing folds **[verified]** — [temporalcv docs](https://temporalcv.readthedocs.io/en/latest/api/cv_financial.html)
- CPCV produces a distribution of backtest paths and supports PBO estimation **[verified]** — [Wikipedia](https://en.wikipedia.org/wiki/Purged_cross-validation); [SSRN PBO](https://papers.ssrn.com/abstract=2326253)
- The deflated Sharpe ratio adjusts for the number of trials, skewness and kurtosis **[verified]** — [SSRN 2460551](https://papers.ssrn.com/abstract=2460551)
- The standard references below were not fetched this session **[from literature, not verified this session]**:
  - Gneiting and Raftery (2007, JASA) on strictly proper scoring rules, including CRPS and the log score.
  - Diebold and Mariano (1995, JBES) on equal predictive accuracy, with the Harvey-Leybourne-Newbold small-sample correction.
  - Clark and West (2007, J. Econometrics) for nested models. This is the standard test against the historical-mean benchmark in equity premium work.
  - Giacomini and White (2006, Econometrica) on conditional predictive ability, which allows for estimation-window effects.
  - Hansen, Lunde and Nason (2011, Econometrica) on the Model Confidence Set.
  - White (2000) Reality Check and Hansen (2005) SPA for data snooping across many models.
  - Kupiec (1995) unconditional coverage and Christoffersen (1998) conditional coverage for VaR backtests.
  - Diebold, Gunther and Tay (1998) on PIT-based density forecast evaluation.

### Inferences
- **Recommended protocol for a 3-6 month model:**
  1. **Rolling-origin walk-forward**, retraining on a fixed cadence (e.g., monthly), with purging and an embargo at least equal to the label horizon (63 or 126 trading days) between training-label end and test start.
  2. **Final untouched holdout** of 2-3 years, evaluated once.
  3. **Benchmarks:** historical mean or zero for returns; random walk, EWMA, HAR and implied volatility for volatility; climatology (base-rate) probabilities for direction and drawdown events.
  4. **Metrics:**
     - Returns: OOS R² vs historical mean (Campbell-Thompson), rank IC and decile spread for cross-section.
     - Distributions: CRPS and log score.
     - Events: Brier score, Brier skill score, AUC and reliability diagrams.
     - Quantiles: pinball loss and interval coverage (Kupiec/Christoffersen).
     - Calibration: PIT histogram uniformity.
     - Economic value: certainty-equivalent gain, net-of-cost Sharpe, DSR.
  5. **Tests:** Clark-West or Diebold-Mariano with HAC (Newey-West lag of at least horizon − 1) for overlapping forecasts; Giacomini-White for conditional performance; MCS when many variants are compared; PBO via CSCV for the selected configuration.
  6. **Log the number of trials** tried, to feed the DSR.
- Report results per sub-period and per regime (e.g., pre- and post-2020) to expose pockets of predictability rather than a single average.

### Gaps
- None of the classic evaluation-test papers (DM, GW, MCS, Clark-West, Kupiec, Christoffersen, Gneiting-Raftery) were fetched this session. The descriptions are standard textbook content but lack inline URLs; the writer may cite them by bibliographic reference.

---

## 6. Emerging-market and India evidence (Nifty, sector indices)

### Takeaway
Indian evidence mirrors the US. For the Nifty 500 equity risk premium, the historical mean is hard to beat OOS. Industry, size and book-to-market portfolio returns show some OOS predictability, especially with combination forecasts. ML gains appear mainly in cross-sectional stock returns. For volatility, India VIX adds information beyond GARCH.

### Cited Findings
- Sharma, Jain, Biswas and Anshuman (IIM Bangalore WP 596, 2019) studied the Nifty 500 equity risk premium. The historical mean ERP is hard to beat OOS: some predictors work in-sample but generally lose to the historical mean OOS, with a few exceptions under particular window lengths **[verified via search summary]** — [IIMB WP 596](https://repository.iimb.ac.in/bitstream/2074/10142/1/WP_IIMB_596.pdf); [IIMB repository](https://repository.iimb.ac.in/handle/2074/10142)
- Bannigidadmath and Narayan find Indian industry, book-to-market and size portfolio returns predictable in-sample and OOS **[verified via search summary]** — [Deakin](https://dro.deakin.edu.au/articles/report/Are_Indian_stock_returns_predictable_/20821822)
- A Narayan-linked paper reports that a mean-combination forecast gives significant OOS performance in India **[verified via search summary]** — [Deakin WP 2015_07](https://deakin.edu.au/__data/assets/pdf_file/0004/411934/2015_07-7.pdf); [JBF 2015](https://econpapers.repec.org/RePEc:eee:jbfina:v:58:y:2015:i:c:p:506-531)
- Lalwani (Applied Economics 54(16), 2022) studied all listed Indian firms from 1994 to 2019. ML forecasts beat OLS on OOS accuracy, and strategies built on them earned significant returns. This is cross-sectional evidence, not index evidence **[verified via search summary]** — [IDEAS](https://ideas.repec.org/a/taf/applec/v54y2022i16p1814-1828.html)
- Nifty volatility: India VIX-augmented GARCH and GJR-GARCH perform best OOS across horizons, and GARCH slightly beats LSTM **[verified]** — [IIMC WPS 688](https://studentlive.iimcal.ac.in/sites/all/files/pdfs/wps_688.pdf); [Delhi Business Review](https://indianjournals.com/article/dbr-17-2-006); [MDPI](https://mdpi.com/2227-7099/10/5/102)
- A 2025 F1000Research paper finds an India VIX-RSI composite predicts Nifty 50 reversals (monthly, 2011-2025, ARDL design), but reports no formal OOS test **[verified via search summary]** — [F1000Research](https://f1000research.com/articles/15-427/v1)
- Jensen-Kelly-Pedersen's global factor data (93 countries, including emerging markets) show that most factors replicate internationally, which supports using standard factor signals for Indian cross-sectional ranking **[verified]** — [NBER w28432](https://www.nber.org/papers/w28432)

### Inferences
- For Nifty or sector indices at 3-6 months, set expectations near zero OOS R² for level forecasts, with modest gains from combinations. Put model effort into sector or stock ranking and volatility, where the evidence is stronger.
- Indian data quirks raise leakage and survivorship risk: index reconstitutions, corporate-action adjustments, delisted small caps, and revisions to macro data (IIP, GDP). Use point-in-time constituents.

### Gaps
- I found no rigorous peer-reviewed OOS study of Nifty sectoral index (Bank, IT, Pharma, etc.) return predictability at 3-6 month horizons with reported R² or hit rates.
- I did not extract numeric OOS R² or Sharpe values from the Indian papers (Lalwani 2022, IIMB WP 596). The full texts were not fetched.

---

## 7. Concept drift and non-stationarity: decay speed, retraining cadence, online learning

### Takeaway
Predictive relations in returns decay materially: roughly 26% from in-sample to OOS and about 58% after publication for anomalies (McLean-Pontiff). Index-level predictability arrives in short, regime-dependent pockets. Frequent retraining with rolling windows and forecast combination helps, but daily or real-time updating of 3-6 month return models mainly adds noise and turnover. It is better suited to volatility and risk inputs.

### Cited Findings
- McLean-Pontiff decay: in-sample 0.582%/month, pre-publication OOS 0.402% (about 26% lower), post-publication 0.264% (about 58% lower), across 97 predictors **[verified]** — [CFA digest](https://rpc.cfainstitute.org/research/cfa-digest/2016/06/does-academic-research-destroy-stock-return-predictability-digest-summary)
- Rapach-Strauss-Zhou attribute the OOS failure of individual predictors to model uncertainty and parameter instability, and use combination as the remedy **[verified]** — [WashU](https://profiles.wustl.edu/en/publications/out-of-sample-equity-premium-prediction-combination-forecasts-and/)
- Farmer-Schmidt-Timmermann: predictability is local in time, with short pockets between long dry spells. The finding is contested after a leakage bug was found **[verified]** — [EconPapers](https://econpapers.repec.org/RePEc:bla:jfinan:v:78:y:2023:i:3:p:1279-1341); [Replication](https://open.icm.edu.pl/items/4d871d48-1837-4e2c-868e-ddaf079545d7)
- Goyal-Welch-Zafirov 2024: many post-2008 predictors lose even in-sample significance with data extended to 2021, which is direct evidence of decay **[verified]** — [SFI](https://sfi.ch/en/publications/a-comprehensive-2022-look-at-the-empirical-performance-of-equity-premium-prediction)
- In FX, complexity-based timing gains are fragile and rarely significant, so they may not travel across markets or periods **[verified]** — [Fed FEDS 2025-089](https://www.federalreserve.gov/econres/feds/files/2025089pap.pdf)

### Inferences
- **Retraining cadence:**
  - **3-6 month return or ranking models:** retrain monthly or quarterly on expanding or long rolling windows (10+ years where available), with shrinkage.
  - **Daily updates:** limit them to features (prices, volatility, India VIX) feeding a fixed model, not daily re-fitting.
  - **Volatility models (HAR, GARCH):** these can be updated daily.
- **Drift monitoring:**
  - Track rolling OOS R², rank IC and Brier score with CUSUM or Giacomini-Rossi fluctuation-type tests.
  - Set explicit triggers, for example: rolling 24-month IC below zero → down-weight toward the benchmark.
- **Online learning:** with 3-6 month labels, realized outcomes arrive with a 63-126 trading-day lag, so "real-time" learning on the target is impossible. Any online update must respect the label-availability lag (the same logic as the embargo), or it leaks.
- **Half-life:** I found no well-sourced estimate of the half-life of predictive relations. The McLean-Pontiff figures (about 26% loss OOS, about 58% after publication over a typical 5-10 year post-sample window) are the best available anchor.

### Gaps
- I found no rigorous study comparing retraining cadences (daily vs monthly vs quarterly) for 3-6 month equity forecasts.
- I did not verify the Chordia-Subrahmanyam-Tong (2014) anomaly attenuation study or online-learning finance papers this session.
