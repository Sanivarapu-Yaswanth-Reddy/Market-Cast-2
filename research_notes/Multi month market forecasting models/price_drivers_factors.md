# Price Drivers of Stocks, Sectors and Markets: A Catalogue from the Asset-Pricing Literature (for 3/4/6-month forecasting, India focus)

Note on sourcing. Items marked **[V]** were confirmed against a search result or fetched page during this research session (Dec 2026). Items marked **[K]** are standard, heavily cited results stated from the established literature. Their links point to the canonical DOI or NBER page, but those pages were not re-fetched in this session. The report writer should treat [K] effect sizes as the commonly quoted headline numbers from the original paper: they are approximate and sample-specific. Effect sizes are US unless stated otherwise.

---

## 1. Firm-level characteristics (cross-sectional factors): what they are, their size, their horizon, and whether they hold in India and emerging markets

### Takeaway
Some cross-sectional signals have robust out-of-sample and international evidence, including emerging markets and India. These are momentum (12-1, industry, residual), earnings surprises/PEAD and analyst revisions, profitability/quality, investment/asset growth, value, and low-risk (low beta/low IVOL). Their natural horizon is 1-12 months, which matches a 3-6 month target well. Expect post-publication returns about 30-60% below the original paper's figures, and treat the "factor zoo" with multiple-testing discipline: t > 3 (Harvey-Liu-Zhu), or the JKP "13 themes" clustering.

### Cited Findings

**Factor models (benchmarks)**
- Fama-French (1992, JF): size and book-to-market subsume beta in the US cross-section. [K] — [Fama & French 1992](https://doi.org/10.1111/j.1540-6261.1992.tb04398.x)
- Fama-French 3-factor (1993, JFE): market, SMB, HML. [K] — [Fama & French 1993](https://doi.org/10.1016/0304-405X(93)90023-5)
- Carhart (1997, JF) adds momentum (PR1YR/UMD). Its US premium was roughly 0.8%/month in his sample. [K] — [Carhart 1997](https://doi.org/10.1111/j.1540-6261.1997.tb03808.x)
- Fama-French 5-factor (2015, JFE) adds profitability (RMW) and investment (CMA), which makes HML largely redundant in the US 1963-2013 sample. Average monthly premia (2x3 sorts) were approximately SMB 0.29%, HML 0.37%, RMW 0.25%, CMA 0.33%. [K] — [Fama & French 2015](https://doi.org/10.1016/j.jfineco.2014.10.010)
- Hou-Xue-Zhang q-factor model (2015, RFS): market, size, investment (I/A) and profitability (ROE). It explains many anomalies, including much of momentum via ROE. [K] — [Hou, Xue & Zhang 2015](https://doi.org/10.1093/rfs/hhu068)
- Stambaugh-Yuan (2017, RFS) "mispricing factors" are built from clusters of 11 anomalies. [K] — [Stambaugh & Yuan 2017](https://doi.org/10.1093/rfs/hhw107)

**Factor zoo, replication and decay**
- Harvey, Liu & Zhu (2016, RFS) catalogue 300+ factors and argue that a new factor needs t > 3.0 rather than 2.0 because of multiple testing. [K] — [Harvey, Liu & Zhu 2016](https://doi.org/10.1093/rfs/hhv059)
- Hou, Xue & Zhang, "Replicating Anomalies" (RFS 2020, 33(5): 2019-2133). With NYSE breakpoints and value-weighted returns (which mitigate microcaps), 65% of 452 anomalies fail |t| ≥ 1.96, including 96% of the trading-frictions category. At a t-hurdle of 2.78 the failure rate rises to 82%. Replicated anomalies have much smaller magnitudes than originally reported. Microcaps are about 3% of market equity. [V] — [NBER w23394](https://nber.org/papers/w23394); [RePEc](https://econpapers.repec.org/RePEc:oup:rfinst:v:33:y:2020:i:5:p:2019-2133.)
- Jensen, Kelly & Pedersen, "Is There a Replication Crisis in Finance?" (JF 2023, 78(5): 2465-2518). Using a Bayesian model that accounts for publication bias and multiple testing, they find most factors replicate, cluster into 13 themes, and work out of sample in a new 93-country dataset with 153 factors. The preliminary draft reports a 63.9% replication rate after excluding factors with insignificant raw returns, compared with 35% in Hou et al.; the published number may differ. Data and code are public (jkpfactors.com; bkelly-lab/jkp-data), and they include India. [V] — [NBER w28432](https://www.nber.org/papers/w28432); [CBS publisher version](https://research-api.cbs.dk/ws/portalfiles/portal/95651880/theis_ingerslev_jensen_et_al_is_there_a_replication_crisis_in_finance_publishersversion.pdf); [GitHub](https://github.com/bkelly-lab/ReplicationCrisis)
- McLean & Pontiff (JF 2016), 97 predictors: portfolio returns are 26% lower out of sample (an upper bound on data mining) and 58% lower post-publication, so about 32% is attributed to publication-informed trading. [V] — [McLean & Pontiff PDF](https://Www.Gwern.net/doc/economics/2016-mclean.pdf)
- Jacobs & Müller, 241 anomalies in 39 markets: the US is the only country with a reliable post-publication decline (about 62% equal-weighted), partly a time trend. Anomalies decay less outside the US, which is relevant for India. [V] — [Jacobs & Müller](https://www.wiwi.hu-berlin.de/en/Professorships/bwl/finance/seminars/papers-fin-acc-res-seminars/17s/jacobs.pdf)
- Chen & Zimmermann (2022, Critical Finance Review), "Open Source Cross-Sectional Asset Pricing": they reproduce about 200 predictors and nearly all clearly significant original results replicate. [K] — [Chen & Zimmermann](https://doi.org/10.1561/104.00000112)

**Momentum family (core horizon: 3-12 months, best match for a 3-6 month target)**
- Jegadeesh & Titman (1993, JF) form portfolios on 3-12 month past returns and hold 3-12 months. Profits are about 1%/month (6-month/6-month ≈ 0.95%/month), and they partially reverse after 12 months. [K] — [Jegadeesh & Titman 1993](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x)
- Industry momentum (Moskowitz & Grinblatt 1999, JF) accounts for a large part of individual-stock momentum and is strongest at a 1-6 month holding horizon. [K] — [Moskowitz & Grinblatt 1999](https://doi.org/10.1111/0022-1082.00146)
- Residual/idiosyncratic momentum (Blitz, Huij & Martens 2011, JEF) ranks stocks on FF-3 residual returns. It roughly halves volatility and doubles the risk-adjusted return compared with total-return momentum, and is less crash-prone. [K] — [Blitz, Huij & Martens 2011](https://doi.org/10.1016/j.jempfin.2011.01.003)
- Intermediate momentum (Novy-Marx 2012, JFE): returns from months t-12 to t-7 predict better than t-6 to t-2. [K] — [Novy-Marx 2012](https://doi.org/10.1016/j.jfineco.2011.05.003)
- 52-week-high momentum (George & Hwang 2004, JF): nearness to the 52-week high predicts returns and does not reverse long-run. [K] — [George & Hwang 2004](https://doi.org/10.1111/j.1540-6261.2004.00695.x)
- Momentum crashes (Daniel & Moskowitz 2016, JFE): crashes occur in "panic states" after bear markets with high volatility, when the market rebounds. Dynamically scaled momentum roughly doubles the Sharpe ratio. [K] — [Daniel & Moskowitz 2016](https://doi.org/10.1016/j.jfineco.2015.12.002). Barroso & Santa-Clara (2015, JFE): volatility-scaled momentum raises the Sharpe ratio from about 0.53 to about 0.97. [K] — [Barroso & Santa-Clara 2015](https://doi.org/10.1016/j.jfineco.2014.11.010)
- Market states (Cooper, Gutierrez & Hameed 2004, JF): momentum pays only after UP markets (about 0.93%/month after up-states, negative after down-states). [K] — [Cooper, Gutierrez & Hameed 2004](https://doi.org/10.1111/j.1540-6261.2004.00665.x)
- Customer-supplier momentum (Cohen & Frazzini 2008, JF): customer returns predict supplier returns. A long-short portfolio earns about 1.5%/month. [K] — [Cohen & Frazzini 2008](https://doi.org/10.1111/j.1540-6261.2008.01379.x)
- International: "Value and Momentum Everywhere" (Asness, Moskowitz & Pedersen 2013, JF) finds value and momentum premia across 8 markets/asset classes, with value and momentum negatively correlated. [K] — [AMP 2013](https://doi.org/10.1111/jofi.12021). Momentum is weak in Japan (Fama & French 2012, JFE) [K] — [Fama & French 2012](https://doi.org/10.1016/j.jfineco.2012.05.011), and weaker in collectivist/Asian cultures (Chui, Titman & Wei 2010, JF) [K] — [Chui, Titman & Wei 2010](https://doi.org/10.1111/j.1540-6261.2009.01532.x).
- Emerging markets: Rouwenhorst (1999, JF) finds momentum, value and size premia in 20 emerging markets, India included. [K] — [Rouwenhorst 1999](https://doi.org/10.1111/0022-1082.00149). Hanauer & Lauterbach (2019, EMR) find value, momentum and profitability work in EM cross-sections. [K] — [Hanauer & Lauterbach 2019](https://doi.org/10.1016/j.ememar.2018.11.003)

**Earnings information (horizon: days to about 3 months, sometimes to 6 months)**
- PEAD (Ball & Brown 1968; Bernard & Thomas 1989, JAR): extreme-SUE decile spreads of about 4% over the 60 trading days after the announcement, concentrated around the next earnings announcements. [K] — [Bernard & Thomas 1989](https://doi.org/10.2307/2491062)
- Earnings momentum and analyst revisions (Chan, Jegadeesh & Lakonishok 1996, JF): past earnings surprises and analyst forecast revisions predict returns over 6-12 months, separately from price momentum. [K] — [Chan, Jegadeesh & Lakonishok 1996](https://doi.org/10.1111/j.1540-6261.1996.tb05222.x)
- Aggregate earnings surprises are negatively or not related to market returns (Kothari, Lewellen & Warner 2006, JFE), so firm-level PEAD does not aggregate to the index. [K] — [KLW 2006](https://doi.org/10.1016/j.jfineco.2005.02.001)

**Quality, profitability and investment (horizon: 3-12+ months, slow-moving)**
- Gross profitability (Novy-Marx 2013, JFE): as strong as value, negatively correlated with value. [K] — [Novy-Marx 2013](https://doi.org/10.1016/j.jfineco.2013.01.003)
- Quality minus Junk (Asness, Frazzini & Pedersen 2019, RAS): profitability, growth, safety and payout. QMJ earns significant risk-adjusted returns in the US and 24 countries. [K] — [AFP 2019](https://doi.org/10.1007/s11142-018-9470-2)
- Asset growth (Cooper, Gulen & Schill 2008, JF): high asset growth predicts low returns. [K] — [CGS 2008](https://doi.org/10.1111/j.1540-6261.2008.01370.x)
- Accruals (Sloan 1996, TAR): low-accrual minus high-accrual earns about 10% per year historically, and the effect has decayed since publication. [K] — [Sloan 1996](https://www.jstor.org/stable/248290)
- Issuance: SEO and IPO firms underperform for 3-5 years (Loughran & Ritter 1995, JF). [K] — [Loughran & Ritter 1995](https://doi.org/10.1111/j.1540-6261.1995.tb05166.x)

**Value and size**
- Value (HML/B/M, E/P, CF/P) is a slow signal that matters most at multi-year horizons. It has been weak in the US since about 2007. [K] — [Fama & French 2015](https://doi.org/10.1016/j.jfineco.2014.10.010)
- Size is weak unconditionally after 1980 but revives once you control for "junk" (Asness et al. 2018, JFE). [K] — [Asness et al. 2018](https://doi.org/10.1016/j.jfineco.2018.06.004)

**Risk-based anomalies**
- Low beta / Betting Against Beta (Frazzini & Pedersen 2014, JFE): US BAB earns about 0.7%/month with a Sharpe ratio of about 0.78, and the effect is present in 19 international equity markets. [K] — [Frazzini & Pedersen 2014](https://doi.org/10.1016/j.jfineco.2013.10.005)
- Idiosyncratic volatility (Ang, Hodrick, Xing & Zhang 2006, JF): the highest IVOL quintile underperforms the lowest by about 1.06%/month. The effect is also present internationally (AHXZ 2009, JFE). [K] — [AHXZ 2006](https://doi.org/10.1111/j.1540-6261.2006.00836.x)
- MAX / lottery stocks (Bali, Cakici & Whitelaw 2011, JFE): high maximum daily return in the past month predicts low returns. [K] — [BCW 2011](https://doi.org/10.1016/j.jfineco.2010.08.014)

**Liquidity**
- Amihud (2002, JFM) illiquidity ratio |r|/volume: illiquid stocks earn higher returns, and market-level illiquidity predicts market excess returns. [K] — [Amihud 2002](https://doi.org/10.1016/S1386-4181(01)00024-6)
- Pastor & Stambaugh (2003, JPE): high-liquidity-beta stocks earn about 7.5% per year more. [K] — [Pastor & Stambaugh 2003](https://doi.org/10.1086/374184)
- Hou-Xue-Zhang (2020) find 96% of trading-friction anomalies fail once microcaps are mitigated. [V] — [NBER w23394](https://nber.org/papers/w23394)

**Short-term reversal (horizon: 1 week to 1 month)**
- Last month's return reverses next month (Jegadeesh 1990, JF; Lehmann 1990, QJE). This is why momentum skips month t-1. For 3-6 month forecasts, use 1-month return as a negative-sign feature. Long-term (3-5 year) reversal is documented by De Bondt & Thaler (1985, JF). [K] — [Jegadeesh 1990](https://doi.org/10.1111/j.1540-6261.1990.tb05110.x); [De Bondt & Thaler 1985](https://doi.org/10.1111/j.1540-6261.1985.tb05004.x)

**Payout and insiders**
- Buybacks (Ikenberry, Lakonishok & Vermaelen 1995, JFE): about 12% 4-year abnormal return after open-market repurchase announcements. [K] — [ILV 1995](https://doi.org/10.1016/0304-405X(95)00826-Z)
- Dividend initiations and omissions (Michaely, Thaler & Womack 1995, JF): positive or negative announcement returns followed by same-direction drift over about a year. [K] — [MTW 1995](https://doi.org/10.1111/j.1540-6261.1995.tb05174.x)
- Insider trading (Cohen, Malloy & Pomorski 2012, JF): "opportunistic" (non-routine) insider trades predict about 82 bp/month value-weighted abnormal returns, while routine trades carry no information. [K] — [CMP 2012](https://doi.org/10.1111/j.1540-6261.2012.01740.x)

**Promoter pledging (India-specific; see also Section 5)**
- Chauhan, Mishra & Spahr (2021, Financial Management), 1,452 Indian firms: heavy pledging raises stock volatility, lowers firm value and impedes long-term performance. [V] — [RePEc](https://econpapers.repec.org/RePEc:bla:finmgt:v:50:y:2021:i:1:p:261-280)
- Kalia (2024, JAMR), 257 BSE-500 firms over 2011-2020: pledging predicts higher future crash risk and weaker financial performance. [V] — [IDEAS](https://ideas.repec.org/a/eme/jamrpp/jamr-01-2023-0003.html)
- Bang, Sonti & Thirumalai (ISB): univariate pledge announcements draw negative reactions, but multivariate analysis gives positive average reactions. The negative reaction depends on promoter characteristics and the stated reason. [V] — [ISB](https://www.isb.edu/faculty-and-research/research-directory/market-reaction-to-share-pledges-evidence-from-india)
- Memphis faculty paper "Stock pledging and firm risk: Evidence from India". [V] — [Memphis](https://digitalcommons.memphis.edu/facpubs/11664)

**Machine-learning combinations of characteristics**
- Gu, Kelly & Xiu (2020, RFS): neural nets and trees over about 94 characteristics plus macro variables. Monthly stock-level OOS R² is about 0.4%. Value-weighted long-short neural-net portfolios reach Sharpe ratios above 1. The dominant predictors are momentum, liquidity and volatility, followed by valuation. [K] — [Gu, Kelly & Xiu 2020](https://doi.org/10.1093/rfs/hhaa009)
- Leippold, Wang & Zhou (2022, JFE) show the same approach works in China, with retail-driven, liquidity-related signals dominating. This is a useful analogue for India's retail-heavy market. [K] — [Leippold, Wang & Zhou 2022](https://doi.org/10.1016/j.jfineco.2021.08.017)

### Inferences
- For 3-6 month horizons, the highest-value firm-level features are: 12-1 and 6-1 momentum (total, residual and industry), 52-week-high proximity, SUE/PEAD and analyst-revision proxies, profitability/quality, asset growth/issuance, low beta/IVOL/MAX, Amihud illiquidity, and 1-month reversal as a negative feature. Value is better as a slow conditioning variable.
- Momentum should be state-conditioned on market trend, volatility and post-bear rebounds, because its crash risk is concentrated in exactly the regimes a 3-6 month model must survive.
- Expect realised premia about 30-60% below published magnitudes. Outside the US, decay appears weaker (Jacobs-Müller), which helps India.
- Since only daily price and volume data are available in the stated design, fundamental factors (profitability, accruals, investment, SUE) need quarterly filings aligned point-in-time, with Indian quarterly results lagging up to about 45-60 days. Otherwise only price- and volume-based factors (momentum, reversal, volatility, beta, MAX, Amihud, 52-week high) are directly computable.

### Gaps
- Exact published JKP replication percentage (the published JF version may differ from the 63.9% in the preliminary draft).
- India-specific post-publication decay estimates: none found.
- India-specific insider-trading (SEBI PIT disclosure) return studies were not located in this session.

---

## 2. Macro and market-wide drivers: rates, inflation, credit, oil, FX, global spillovers, monetary policy, valuation, sentiment, VIX, flows

### Takeaway
Market-level returns are hard to predict out of sample. Goyal-Welch-Zafirov (RFS 2024) show that most of 46 published predictors fail OOS against the historical mean. Modest but economically meaningful predictability exists at 1-6 month horizons from:
- the variance risk premium (peaks at about a quarterly horizon)
- time-series momentum and trend
- combination or shrinkage forecasts
- oil shocks
- lagged US/global returns for non-US markets
- credit/term spreads in recessions
- flows, given "inelastic markets"

Valuation ratios (CAPE, D/P, E/P) mostly work at multi-year horizons. For India, global risk appetite (VIX, the US dollar, Fed policy) and foreign flows are leading drivers, and domestic SIP/DII flows have become a structural offset since about 2020.

### Cited Findings

**General out-of-sample predictability of the market**
- Goyal, Welch & Zafirov, "A Comprehensive 2022 Look at the Empirical Performance of Equity Premium Prediction" (RFS 2024, 37(11): 3490-3557). They re-test 29 newer variables plus the original 17. More than one-third of the new variables are insignificant even in-sample, about half of the remainder perform poorly OOS, and only a handful work both in- and out-of-sample. [V] — [SFI](https://www.sfi.ch/en/publications/a-comprehensive-2022-look-at-the-empirical-performance-of-equity-premium-prediction); [RePEc](https://econpapers.repec.org/RePEc:oup:rfinst:v:37:y:2024:i:11:p:3490-3557.)
- Hollstein et al. (2024): international market excess returns are largely unpredictable OOS with standard variables and techniques. [V] (reported in the same search) — [IJF 2024 PDF](https://publikationen.sulb.uni-saarland.de/bitstream/20.500.11880/39549/1/1-s2.0-S0169207024000414-main.pdf)
- Campbell & Thompson (2008, RFS): imposing sign and slope restrictions makes many predictors beat the historical mean OOS. Monthly OOS R² is typically only about 0.5-1%, but that is economically meaningful for a mean-variance investor. [K] — [Campbell & Thompson 2008](https://doi.org/10.1093/rfs/hhm055)
- Rapach, Strauss & Zhou (2010, RFS): forecast combinations, such as the mean of univariate forecasts, deliver consistent positive OOS R², larger at quarterly frequency and linked to the business cycle. [K] — [RSZ 2010](https://doi.org/10.1093/rfs/hhp063)
- Kelly & Pruitt (2013, JF): a partial-least-squares aggregate of cross-sectional valuation ratios gives annual OOS R² of about 13%. [K] — [Kelly & Pruitt 2013](https://doi.org/10.1111/jofi.12060)
- Kelly, Malamud & Zhou (2024, JF), "The Virtue of Complexity in Return Prediction": high-parameter models of standard predictors improve market-timing Sharpe ratios despite low R². [K] — [KMZ 2024](https://doi.org/10.1111/jofi.13298)

**Valuation (CAPE, dividend yield, earnings yield)**
- Campbell & Shiller (1988) and Cochrane (2008, RFS): the dividend-price ratio predicts returns, not dividend growth, and its R² rises with horizon (low at 1-6 months, substantial at 5-10 years). [K] — [Cochrane 2008](https://doi.org/10.1093/rfs/hhm046)
- Goyal-Welch (2008 original) find D/P, E/P and B/M fail OOS at the annual horizon in the post-1970s sample. [K] — [Goyal & Welch 2008](https://doi.org/10.1093/rfs/hhm014)

**Rates, term and default spreads, inflation, credit**
- Fama & French (1989, JFE): the term spread tracks short-term business conditions and the default spread tracks long-term conditions, and both forecast stock and bond returns. [K] — [Fama & French 1989](https://doi.org/10.1016/0304-405X(89)90095-0)
- Gilchrist & Zakrajšek (2012, AER): the excess bond premium (the credit spread net of default risk) predicts economic activity and equity weakness. [K] — [GZ 2012](https://doi.org/10.1257/aer.102.4.1692)
- Monetary policy surprises (Bernanke & Kuttner 2005, JF): a surprise 25 bp Fed-funds cut raises US stocks by about 1%. [K] — [Bernanke & Kuttner 2005](https://doi.org/10.1111/j.1540-6261.2005.00747.x)
- Pre-FOMC drift (Lucca & Moench 2015, JF): about 49 bp excess return in the 24 hours before scheduled FOMC announcements. [K] — [Lucca & Moench 2015](https://doi.org/10.1111/jofi.12196). Stock returns over the FOMC cycle (Cieslak, Morse & Vissing-Jorgensen 2019, JF): the equity premium is earned in even weeks of the FOMC cycle. [K] — [CMVJ 2019](https://doi.org/10.1111/jofi.12818)

**Variance risk premium and volatility**
- Bollerslev, Tauchen & Zhou (2009, RFS): the variance risk premium (implied minus realised variance) predicts market returns, with R² peaking at about a quarterly horizon. This is directly relevant to 3-month forecasts. [K] — [BTZ 2009](https://doi.org/10.1093/rfs/hhp008)
- Martin (2017, QJE): SVIX gives a lower bound on the expected market return. [K] — [Martin 2017](https://doi.org/10.1093/qje/qjw034)
- India VIX: it has a strong negative contemporaneous relation with Nifty returns that is asymmetric (larger reactions to negative shocks). Directional predictive evidence is mixed. Thenmozhi & Chandra (NSE WP 2013): India VIX changes are inversely related to Nifty, more strongly in sharp moves. [V] — [NSE WP9](https://nsearchives.nseindia.com/research/content/res_WorkingPaper9.pdf). An RBI publication notes that India VIX above 20 does not necessarily mean negative near-term returns. [V] — [RBI](https://rbi.org.in/Scripts/PublicationsView.aspx?id=21337). A 2026 preprint finds a VIX-RSI composite acts as a contrarian monthly predictor (β = −0.061, p < 0.05; 2011-May 2025); it is a v1 preprint and not yet clearly peer-reviewed. [V] — [F1000Research](https://f1000research.com/articles/15-427/v1). Practitioner data: average Nifty-India VIX correlation about −0.41 since 2008. [V] — [Motilal Oswal](https://www.motilaloswalmf.com/motilal-oswal-edge/articles/a-study-on-india-volatility-index-vix)

**Oil and commodities**
- Driesprong, Jacobsen & Maat (2008, JFE): oil price changes predict stock returns negatively at a monthly lag across developed and emerging markets, consistent with gradual information diffusion. India is a large net oil importer. [K] — [DJM 2008](https://doi.org/10.1016/j.jfineco.2007.07.008)
- Hong, Torous & Valkanov (2007, JFE), "Do industries lead stock markets?": returns of industries such as commercial real estate, petroleum and metals lead the market by up to two months. [K] — [HTV 2007](https://doi.org/10.1016/j.jfineco.2005.09.010)

**Global spillovers and the global financial cycle**
- Rapach, Strauss & Zhou (2013, JF): lagged US returns significantly predict returns in many non-US markets at a monthly horizon, consistent with gradual diffusion. [K] — [RSZ 2013](https://doi.org/10.1111/jofi.12041)
- Rey (2013 Jackson Hole) and Miranda-Agrippino & Rey (2020, REStud): a global financial cycle driven by US monetary policy and VIX co-moves risky-asset prices and capital flows worldwide, especially for EMs. [K] — [Miranda-Agrippino & Rey 2020](https://doi.org/10.1093/restud/rdaa019)
- Bekaert & Harvey (2000, JF): equity market liberalisation lowers the cost of capital and raises correlation with world markets in EMs. [K] — [Bekaert & Harvey 2000](https://doi.org/10.1111/0022-1082.00215)

**Flows (foreign and domestic) and inelastic markets**
- Gabaix & Koijen, "In Search of the Origins of Financial Fluctuations: The Inelastic Markets Hypothesis" (NBER 2021): $1 of flow into equities raises aggregate market value by about $5, so flows have large, persistent price effects. This supports using FPI, DII and SIP flows as features. [K] — [NBER w28967](https://www.nber.org/papers/w28967)
- Griffin, Nardari & Stulz (2004, RFS): daily cross-border flows into emerging markets respond positively to lagged local and US returns, a positive-feedback "push and pull" pattern. [K] — [GNS 2004](https://doi.org/10.1093/rfs/hhg039)
- India: Ghosh & Herwadkar (RBI) find portfolio flows Granger-cause equity prices and exchange rates in the decade before the GFC. [V] — [RBI](https://rbi.org.in/Scripts/bs_viewcontent.aspx?Id=2254)
- Evidence on the direction of causality is sample-dependent. Prabheesh et al. (Asian Economics Letters 2020) find FPI flows cause returns during COVID-19 but not before. Later work finds bidirectional causality early in the pandemic and FPI → returns after the peak. Mukherjee et al. (2002) find returns → FPI flows. [V] — [AEL](https://a-e-l.scholasticahq.com/article/17658-dynamics-of-foreign-portfolio-investment-and-stock-market-returns-during-the-covid-19-pandemic-evidence-from-india); [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9797219/)
- RBI bulletin, "Global Liquidity and Foreign Portfolio Flows to India". [V] — [RBI](https://rbi.org.in/Scripts/bs_viewcontent.aspx?Id=3519)
- Domestic flows (media and broker data, not peer-reviewed):
  - CY2025 DII net buying was about ₹6 trillion, a record since BSE data began in 2007, offsetting about $23.3bn of FPI outflows. [V] — [Business Standard](https://www.business-standard.com/markets/news/rs-6-trillion-counting-diis-pump-record-money-in-indian-stocks-in-2025-125101500254_1.html)
  - Monthly SIP flows hit about ₹28,464 crore in July 2025. [V] — [Business Standard](https://www.business-standard.com/amp/markets/news/dii-buying-streak-25-months-mutual-funds-sip-flows-fpi-selling-125090100228_1.html)
  - MOFSL ownership analysis (July 2026): about $166bn of DII buying against about $58bn of FII selling over the same period. [V] — [Business Today](https://www.businesstoday.in/markets/stocks/story/record-dii-inflows-offset-58-billion-fii-selloff-top-sectors-revealed-546450-2026-07-31)
  - Before the SIP era (2004-Apr 2014), FPI selling coincided with a median 7% MSCI India decline. [V] — [Business Standard 2017](https://www.business-standard.com/article/markets/surge-in-domestic-inflows-acts-as-cushion-for-indian-equities-117051001513_1.html)
  - ICICI Securities notes that DII buying was largely matched by promoter, individual and some foreign selling. [V] — [Business Standard](https://www.business-standard.com/markets/news/domestic-institutional-investors-record-rs-7-1-trillion-inflows-offset-fpi-selling-125082500284_1.html)

**Sentiment**
- Baker & Wurgler (2006, JF): when beginning-of-period sentiment is high, subsequent returns are relatively low for small, young, volatile, unprofitable, non-dividend and extreme-growth stocks, and the reverse holds when sentiment is low. This is a cross-sectional conditioning variable at roughly a 12-month horizon. [K] — [Baker & Wurgler 2006](https://doi.org/10.1111/j.1540-6261.2006.00885.x). The global version is Baker, Wurgler & Yuan (2012, JFE). [K] — [BWY 2012](https://doi.org/10.1016/j.jfineco.2011.11.002)
- Huang, Jiang, Tu & Zhou (2015, RFS): a PLS-aligned sentiment index predicts aggregate market returns in- and out-of-sample (monthly R² about 1-2%). [K] — [HJTZ 2015](https://doi.org/10.1093/rfs/hhu080)
- Stambaugh, Yu & Yuan (2012, JFE): anomaly short legs are more profitable following high sentiment. [K] — [SYY 2012](https://doi.org/10.1016/j.jfineco.2011.12.001)

**Earnings cycle**
- Aggregate earnings surprises do not positively predict index returns (Kothari, Lewellen & Warner 2006). [K] — [KLW 2006](https://doi.org/10.1016/j.jfineco.2005.02.001)

### Inferences
- For a 3-6 month Nifty or sector forecast, candidate market-level features with literature support at that horizon are:
  - implied-minus-realised variance (India VIX² minus realised Nifty variance)
  - 12-month and 6-month trend (TSMOM)
  - lagged S&P 500 / MSCI EM returns
  - oil (Brent in INR) changes
  - USD/INR changes and DXY
  - US 10y yield and Fed-path changes
  - India term spread (10y G-sec minus 91-day T-bill) and credit spreads (AAA corporate minus G-sec)
  - net FPI flows (rolling 1-3 month) and DII/SIP flows
  - aggregate valuation (Nifty P/E, earnings yield minus 10y yield), as a slow regime variable only
- Use combination or shrinkage forecasts rather than unrestricted kitchen-sink regressions. Goyal-Welch-Zafirov shows kitchen-sink and single-variable OLS mostly fail OOS.

### Gaps
- No peer-reviewed study was found that quantifies SIP/DII flow price impact in India with an inelastic-markets-style elasticity.
- No verified India-specific evidence on CAPE or Nifty P/E predictive R² at 3-6 month horizons was found in this session (practitioner material exists but was not verified).
- No verified study on USD/INR as a predictor of Nifty returns at multi-month horizons.
- RBI policy-surprise event studies for Indian equities were not located in this session.

---

## 3. How sector and market indices move as functions of their constituents

### Takeaway
Index return is the free-float-cap-weighted sum of constituent returns, so a handful of heavyweights (HDFC Bank, ICICI Bank, Reliance and so on; the top 10 are about 53-60% of the Nifty 50) dominate index moves. A bottom-up forecast must aggregate stock forecasts with point-in-time free-float weights and model correlated common-factor exposure (financials are the largest sector). Industry lead-lag and sector-rotation evidence supports modest cross-industry predictability at 1-2 month lags.

### Cited Findings
- The Nifty 50 is weighted by free-float market cap, so promoter-held shares are excluded; for example, about 50% of Reliance capital is not free-float, which reduces its weight. [V] — [Bajaj Finserv](https://bajajfinserv.in/nifty-weightage); [NSE methodology PDF](https://archives.nseindia.com/content/indices/ind_nifty50.pdf)
- Concentration: NSE factsheet (30 Sep 2025) lists HDFC Bank at about 12.87% and ICICI Bank at about 8.52%. NSE weights as of 31 Aug 2026 are HDFC Bank 9.85%, ICICI Bank 9.45%, Reliance 7.83%, with the top 10 at 52.87%. In 2020, the top 10 were more than 62% of the index. Figures differ by date and provider. [V] — [IndMoney](https://www.indmoney.com/blog/mutual-funds/nifty-50-weightage-where-100-rupees-go); [Business Standard 2020](https://www.business-standard.com/amp/article/markets/nifty-dominance-by-top-stocks-at-a-record-four-sectors-grab-lion-s-share-120070901323_1.html); [NSE Top10 factsheet](https://www.niftyindices.com/Factsheet/Factsheet_NiftyTop10EqualWeight.pdf)
- Industry interdependence and lead-lag: Rapach, Strauss, Tu & Zhou, "Industry Interdependencies and Cross-Industry Return Predictability" (JFQA 2019). Lagged returns of economically linked industries forecast other industries, and an industry-rotation portfolio built on this is economically valuable, consistent with gradual information diffusion. [V] — [NBER-related PDF](https://publikationen.ub.uni-frankfurt.de/files/70110/SSRN-id2692892.pdf)
- Industry momentum (Moskowitz & Grinblatt 1999) is a 1-6 month sector-level effect. [K] — [M&G 1999](https://doi.org/10.1111/0022-1082.00146)
- Industries lead the market by up to two months (Hong, Torous & Valkanov 2007). [K] — [HTV 2007](https://doi.org/10.1016/j.jfineco.2005.09.010)
- Business-cycle sensitivity: the term and default spreads track business conditions (Fama-French 1989). Cyclical sectors (banks, autos, metals, capital goods) have higher sensitivity to these spreads than defensives (FMCG, pharma, IT); IT is additionally exposed to USD/INR and US demand. [K] for the spreads — [Fama & French 1989](https://doi.org/10.1016/0304-405X(89)90095-0); the sector mapping is an inference (see below).
- Index-level time-series momentum: Moskowitz, Ooi & Pedersen (2012, JFE) find that a security's own past 12-month return predicts its future returns across 58 futures including equity indices, with partial reversal at longer horizons. [V] — [TSMOM paper references](https://www.nber.org/system/files/working_papers/w25633/w25633.pdf); [K] [MOP 2012](https://doi.org/10.1016/j.jfineco.2011.11.003)

### Inferences
- Bottom-up approach: forecast_index(t+h) ≈ Σ w_i,t × forecast_i(t+h). Errors concentrate in the top 10 names, so the heavyweights deserve the most modelling effort.
- Top-down approach: a common market-factor forecast plus sector betas. Combining the two (hierarchical reconciliation) is natural.
- Weight drift, quarterly free-float revisions and semi-annual index rebalancing (Mar/Sep) change the weights; use point-in-time weights to avoid look-ahead bias.
- Expected sector sensitivities (inference, not verified in this session): banks and financials to rates, credit and FPI flows; IT to USD/INR and US growth; oil and gas, paints and aviation to crude; FMCG and autos (two-wheelers, tractors) to monsoon and rural demand; metals to China and global commodities.

### Gaps
- No peer-reviewed India study quantifying sector rotation over the Indian business cycle, or industry lead-lag on NSE sectoral indices, was found in this session.

---

## 4. Behavioural and microstructure effects relevant at multi-month horizons

### Takeaway
Underreaction (momentum, PEAD, slow diffusion across linked firms and industries) dominates at 1-12 months and overreaction at 3-5 years. Attention spikes cause short-lived price pressure that reverses within a year. Flow-driven price pressure, including fund flows, index inclusion and ETF/passive flows, can last weeks to months. Calendar effects are mostly weak after costs. India's retail boom and F&O activity make sentiment and attention effects plausibly stronger there.

### Cited Findings
- Theory:
  - Barberis, Shleifer & Vishny (1998, JFE): conservatism, which produces underreaction, and representativeness, which produces overreaction. [K] — [BSV 1998](https://doi.org/10.1016/S0304-405X(98)00027-0)
  - Daniel, Hirshleifer & Subrahmanyam (1998, JF): investor overconfidence. [K] — [DHS 1998](https://doi.org/10.1111/0022-1082.00077)
  - Hong & Stein (1999, JF): gradual information diffusion. [K] — [Hong & Stein 1999](https://doi.org/10.1111/0022-1082.00184)
- Long-run overreaction: 3-5 year losers beat winners (De Bondt & Thaler 1985). [K] — [DBT 1985](https://doi.org/10.1111/j.1540-6261.1985.tb05004.x)
- Attention:
  - Da, Engelberg & Gao (2011, JF): an increase in Google search volume predicts higher prices over the next 2 weeks and an eventual reversal within the year. [K] — [DEG 2011](https://doi.org/10.1111/j.1540-6261.2011.01679.x)
  - Barber & Odean (2008, RFS): retail investors are net buyers of attention-grabbing stocks. [K] — [Barber & Odean 2008](https://doi.org/10.1093/rfs/hhm079)
  - Media pessimism predicts short-term downward pressure followed by reversal (Tetlock 2007, JF). [K] — [Tetlock 2007](https://doi.org/10.1111/j.1540-6261.2007.01232.x)
- Flow-driven price pressure:
  - Mutual-fund fire sales depress prices, which recover over months (Coval & Stafford 2007, JFE). [K] — [Coval & Stafford 2007](https://doi.org/10.1016/j.jfineco.2006.09.007)
  - Flow-induced trading predicts returns and reversals (Lou 2012, RFS). [K] — [Lou 2012](https://doi.org/10.1093/rfs/hhs103)
- Index inclusion: S&P 500 inclusion produces about a 3% abnormal return with demand-curve effects (Shleifer 1986, JF). The effect has shrunk in recent decades. [K] — [Shleifer 1986](https://doi.org/10.1111/j.1540-6261.1986.tb04518.x)
- Calendar: "Sell in May" seasonality is found in 36 of 37 markets (Bouman & Jacobsen 2002, AER). [K] — [Bouman & Jacobsen 2002](https://doi.org/10.1257/000282802762024683). Same-calendar-month return seasonality is documented by Heston & Sadka (2008, JFE). [K] — [Heston & Sadka 2008](https://doi.org/10.1016/j.jfineco.2007.02.003)
- Momentum is weaker in collectivist and Asian markets (Chui, Titman & Wei 2010). This possibly relates to herding and overconfidence differences, which matters for India. [K] — [CTW 2010](https://doi.org/10.1111/j.1540-6261.2009.01532.x)
- Retail-dominated EM analogue: in China, ML return predictability is concentrated in small, retail-traded stocks and short horizons (Leippold, Wang & Zhou 2022). [K] — [LWZ 2022](https://doi.org/10.1016/j.jfineco.2021.08.017)
- Momentum and reversal coexist in India: in a 2000-2020 study of 12 anomalies, size, B/M, the coexistence of momentum and reversal, and asset growth predict at 1 month, and momentum/reversal persists at longer holding periods. [V] — [OMEE](https://journals.vu.lt/omee/article/view/24727/27133)

### Inferences
- For 3-6 month targets, include:
  - attention and volume shocks (abnormal turnover, extreme daily moves, MAX) as negative long-horizon features
  - delivery-percentage or volume features for retail participation
  - index-event dummies (Nifty and sectoral rebalancing announcements and effective dates)
  - month-of-year and pre-holiday seasonality as weak priors only
- F&O expiry effects are mainly intra-week to intra-month and are unlikely to matter at 3-6 months except through volatility regimes. Monthly Nifty expiry moved to Tuesday under 2025 SEBI/NSE changes (not verified in this session).

### Gaps
- Peer-reviewed India studies on Nifty index inclusion and exclusion effects, F&O expiry-day effects, and retail herding were not located or verified in this session.
- SEBI's 2024 F&O study (widely reported as finding about 93% of individual F&O traders lost money over FY22-FY24) was not verified in this session; check sebi.gov.in research.

---

## 5. India-specific evidence: factor premia, FPI flows, pledging, monsoon, elections, Budget

### Takeaway
Classic factors exist in India, often with large magnitudes:
- IIMA data: momentum about 21-22% per year, value about 15% per year, market premium about 11.5% per year (1993-2013).
- Low volatility is documented. Size and short-run momentum persist after conditional models.
- FPI flows Granger-cause prices in several samples, especially in stress periods.
- Promoter pledging predicts higher volatility and crash risk.
- Monsoon effects are weak at the index level and appear mainly through forecast-announcement events and sectors. Peer-reviewed evidence on elections and the Budget at multi-month horizons is thin.

### Cited Findings
- Agarwalla, Jacob & Varma, "Four Factor Model in Indian Equities Market" (IIMA WP 2013-09-05). They build SMB, HML and WML from CMIE Prowess data, with broader coverage, illiquid stocks excluded, and a survivorship-bias correction. Reported average annual returns are momentum about 21.9% (one version reports 21.2%), value about 15.3% and market premium about 11.5%, over a sample running roughly Oct 1993 to Dec 2013 (versions differ). The data library is updated monthly; a "New Series" started in Dec 2021, and the legacy series ends in 2019. [V] — [IIMA publication page](https://www.iima.ac.in/publication/four-factor-model-indian-equities-market); [WP PDF](https://web.iima.ac.in/~iffm/legacy/four-factors-India-90s-onwards-IIM-WP-Version-original-Sep13.pdf); [IDEAS](https://ideas.repec.org/p/iim/iimawp/12130.html); [Data library](https://faculty.iima.ac.in/~iffm/Indian-Fama-French-Momentum/)
- Low-volatility anomaly in India:
  - Capitaline data 2001-2015: low-volatility stocks earn higher risk-adjusted returns, and the effect is not driven only by small or illiquid stocks. [V] — [Applied Finance Letters](https://ojs.aut.ac.nz/applied-finance-letters/article/download/32/31)
  - NSE 2001-2016: low-risk portfolios tilt toward growth and winner stocks. [V] — [Applied Finance Letters](https://ojs.aut.ac.nz/applied-finance-letters/article/download/65/63)
- Multi-factor tests in India: all tested factor anomalies remain significant. FF-3 explains most alpha, but no model fully explains it. [V] — [Sage (Indian Economic Journal)](https://journals.sagepub.com/doi/full/10.1177/0019466220951978)
- Conditional five-factor models capture book-to-market, liquidity and medium-term momentum, while size, market leverage and short-run momentum effects persist. [V] — [JIBR](https://dx.doi.org/10.1108/JIBR-12-2012-0126)
- Profitability-size combinations offer risk-adjusted diversification (2001-2019). [V] — [CJFA](https://apcz.umk.pl/CJFA/article/download/65815/44768/216316)
- Shanbhag & Quddus (2025): market, dividend yield and momentum have strong residual pricing power and in-sample predictability. [V] — (reported via the same search; see [Nottingham thesis listing](https://eprints.nottingham.ac.uk/66413) for related EM-India anomaly work)
- FPI flows: see Section 2 (Ghosh & Herwadkar; Prabheesh et al.; the RBI global liquidity bulletin). [V] — [RBI](https://rbi.org.in/Scripts/bs_viewcontent.aspx?Id=2254)
- Promoter pledging: see Section 1 (Chauhan, Mishra & Spahr 2021; Kalia 2024; Bang et al.).
  - Ganguly, Mishra & Parikh (2026, American Business Review), NSE 2009-2019: higher pledging reduces investment, and politically connected promoters take riskier projects. [V] — [ABR](https://digitalcommons.newhaven.edu/americanbusinessreview/vol29/iss1/11)
  - ISB white paper (Bang, Ray, Bhatia & Ramachandran 2021) argues that not all pledges are bad: their use matters. [V] — [ISB](https://www.isb.edu/faculty-and-research/research-directory/share-pledging-and-its-consequences-a-study-of-indian-firms-white-paper)
- Monsoon:
  - The IMD long-range monsoon forecast announcement produces statistically significant post-announcement CAARs for CNX 500 stocks (IIMB Management Review, Sep 2021). [V] — [DOAJ](https://doaj.org/article/46a8a39d6aca4951a19c491bd911401a)
  - Business Standard data analysis: correlation of −0.34 between the IMD April forecast and calendar-year Sensex returns. The five wettest years averaged 8.98% returns versus 25.7% in the five driest. This is descriptive, not causal. [V] — [BS 2019](https://www.business-standard.com/article/markets/stock-market-doesn-t-always-move-in-sync-with-the-monsoons-reveals-data-119041500695_1.html); [BS 2025](https://www.business-standard.com/amp/markets/stock-market-news/market-returns-rarely-move-in-lockstep-with-monsoon-rain-shows-data-125052701653_1.html)
  - A 2026 sectoral dataset study (agrochemicals, irrigation, FMCG, autos, tourism) finds inconsistent, limited, nonlinear and state-dependent monsoon effects. [V] — [Mendeley Data](https://data.mendeley.com/datasets/tkt4zj38xt/1)
- Retail and DII structural shift: see Section 2 flow citations. [V]

### Inferences
- The IIMA factor library (SMB, HML, WML and, in the new series, likely additional factors) is the natural India benchmark for factor features and for evaluating a stock model's alpha.
- Momentum appears economically larger in India than in the US in the IIMA sample. However, conditional and liquidity-screened results and the Asian-momentum literature suggest it is regime-dependent, and transaction costs in small caps are high.
- Pledge percentage and pledge-change features from quarterly shareholding filings are India-specific candidate risk and crash-risk features, more useful for downside and volatility forecasting than for mean returns.
- Monsoon, election and Budget variables are best treated as event dummies or sector-specific conditioning variables, not index-level return predictors.

### Gaps
- Peer-reviewed event studies of Indian general elections and Union Budget days on 3-6 month forward returns were not found in this session.
- Contents of the IIMA "New Series" (whether RMW/CMA-style factors are included) could not be confirmed: the web.iima.ac.in host was unreachable during the fetch.
- No India-specific ML cross-sectional return-prediction paper was verified in this session.
- Effects of RBI policy surprises on Indian equities were not verified.

---

## 6. Which factors have documented out-of-sample predictive power at 3-6 month horizons, and how large

### Takeaway
Stock-level (cross-sectional) predictability is far more reliable than market-level (time-series) predictability. At 3-6 months:
- Momentum variants, earnings-momentum/PEAD and analyst revisions, profitability/quality, low-risk and investment survive replication and international OOS tests. Their decay is about 30-60% after publication, and they persist in 93-country JKP data.
- For the index, OOS R² is small (roughly 0.5-2% monthly, a few percent quarterly) and comes mainly from the variance risk premium, trend/TSMOM, forecast combinations, lagged US returns, oil and flows.
- A practical model should therefore target relative (cross-sectional) returns for stocks and use regime and risk-conditioning for the index, not expect high index R².

### Cited Findings
- Cross-sectional OOS robustness: JKP 2023 (93 countries, 153 factors, 13 themes; most replicate OOS) [V] — [NBER w28432](https://www.nber.org/papers/w28432). McLean-Pontiff 2016 (−26% OOS, −58% post-publication) [V] — [PDF](https://Www.Gwern.net/doc/economics/2016-mclean.pdf). Hou-Xue-Zhang 2020 (65% fail value-weighted, mostly microcap/friction anomalies) [V] — [NBER w23394](https://nber.org/papers/w23394).
- Market-level OOS: Goyal-Welch-Zafirov 2024 find only a handful of 46 predictors work both in- and out-of-sample. [V] — [SFI](https://www.sfi.ch/en/publications/a-comprehensive-2022-look-at-the-empirical-performance-of-equity-premium-prediction)
- Horizon-specific market predictors:
  - VRP predictability peaks at about 3 months (BTZ 2009). [K] — [BTZ](https://doi.org/10.1093/rfs/hhp008)
  - TSMOM uses a 12-month lookback with persistence of up to about 12 months (MOP 2012). [K] — [MOP 2012](https://doi.org/10.1016/j.jfineco.2011.11.003)
  - Forecast combinations give positive OOS R² (RSZ 2010). [K] — [RSZ 2010](https://doi.org/10.1093/rfs/hhp063)
  - Lagged US returns predict non-US markets (RSZ 2013). [K] — [RSZ 2013](https://doi.org/10.1111/jofi.12041)
  - Oil changes predict monthly returns negatively (DJM 2008). [K] — [DJM 2008](https://doi.org/10.1016/j.jfineco.2007.07.008)
- Stock-level horizon map (original-paper magnitudes, US):
  - momentum about 1%/month over 3-12 month holding periods (JT 1993)
  - PEAD about 4% over 60 trading days (BT 1989)
  - IVOL quintile spread about 1%/month (AHXZ 2006)
  - BAB about 0.7%/month (FP 2014)
  - Cohen-Frazzini customer momentum about 1.5%/month
  - opportunistic insider trades about 0.8%/month (CMP 2012)
  
  Citations are in Section 1 [K].
- ML aggregation: Gu-Kelly-Xiu 2020 find monthly stock-level OOS R² of about 0.4%, which is economically large, with long-short Sharpe ratios above 1. [K] — [GKX 2020](https://doi.org/10.1093/rfs/hhaa009)
- India: IIMA factor premia (momentum about 21-22% per year, value about 15% per year, 1993-2013) are in-sample historical averages, not OOS forecasts. [V] — [IIMA](https://www.iima.ac.in/publication/four-factor-model-indian-equities-market)
- India VIX has strong contemporaneous but mixed directional predictive evidence. [V] — [NSE WP9](https://nsearchives.nseindia.com/research/content/res_WorkingPaper9.pdf)

### Inferences
Summary horizon table, synthesised from the findings above:

| Driver | Natural horizon | Fit for a 3-6 month target | India/EM evidence |
|---|---|---|---|
| 12-1 / 6-1 momentum, residual, 52-week high | 3-12 months | High (core) | Yes (IIMA WML large; regime-dependent) |
| Industry/sector momentum, lead-lag | 1-6 months | High | Limited India evidence |
| PEAD / SUE / analyst revisions | 1-6 months | High (needs earnings data) | Gap for India |
| Profitability/quality, asset growth, issuance | 6-36 months | Medium | Some evidence |
| Value (B/M, E/P) | 1-5 years | Low-medium (conditioning) | Yes (IIMA HML) |
| Low beta / low IVOL / MAX | 1-12 months | Medium-high | Yes (low-vol in India) |
| Amihud illiquidity | 1-12 months | Medium (cost-limited) | Yes (conditional models) |
| 1-month reversal | about 1 month | Negative-sign control | Yes (coexists with momentum) |
| Promoter pledge | Months, crash risk | Risk/downside feature | Yes (India-specific) |
| VRP (India VIX² minus realised) | about 3 months | High for the index | India evidence mixed or untested |
| TSMOM / trend of the index | 1-12 months | High for the index | Globally yes |
| Lagged US/global returns | 1 month | Medium | EM yes |
| Oil (in INR) | 1-2 months | Medium | EM yes |
| FPI/DII flows | Days to months | Medium-high | Yes (sample-dependent causality) |
| Term/credit spreads | Business cycle | Medium (regime) | Gap for India |
| CAPE / D/P / earnings yield | Multi-year | Low at 3-6 months | Gap |
| Sentiment (BW) | 6-12 months, cross-sectional | Medium (conditioning) | Gap for India |
| Monsoon/elections/Budget | Event windows | Low (sector/event dummies) | Weak/limited |

Practical implications:
- Expect realistic 3-6 month stock-level rank ICs in the low single digits (roughly 0.02-0.06). This is an inference from monthly R² levels in GKX and is not a reported statistic.
- Evaluate the model against the historical mean and a naive momentum baseline. Use walk-forward OOS testing with point-in-time data.

### Gaps
- No study was found reporting OOS R² specifically at 3-, 4- and 6-month horizons for Nifty or Sensex.
- No verified India out-of-sample decay estimates for factor premia after IIMA publication (2013) were found.
- The exact published JKP replication rate and the exact Rapach-Strauss-Zhou quarterly OOS R² values were not verified in this session.
