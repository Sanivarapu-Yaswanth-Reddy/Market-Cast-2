# Forecast the Range, Not the Direction

At 63, 84 and 126 trading sessions, both the research literature and MarketCast's own experiments say the same thing. **The forecastable part of an Indian stock's, sector's or index's future is the shape of its distribution**: volatility, dispersion, co-movement and tail risk. On top of that sits a thin cross-sectional ranking signal from slow firm characteristics such as momentum, quality, low risk and earnings revisions. **The level of next quarter's index is close to unpredictable.** Honest out-of-sample R² for market returns is about 0-1% a month and 1-4% a quarter even for the best combination models, and most published predictors fail out of sample ([Goyal, Welch & Zafirov 2024](https://econpapers.repec.org/RePEc:oup:rfinst:v:37:y:2024:i:11:p:3490-3557.); [Rapach, Strauss & Zhou 2010](https://ideas.repec.org/a/oup/rfinst/v23y2010i2p821-862.html)). Volatility, by contrast, is the most forecastable quantity in finance.

The viable design is therefore not a new network. It is a disciplined extension of MarketCast's existing p5-hybrid, which this report calls **MarketCast-Q**. It has six parts:

- a frozen sector-fabric trunk with a multi-resolution temporal encoder;
- **direct, factor-decomposed horizon heads** at 63/84/126 sessions (market tide, sector currents, stock-specific residual);
- an **estimated, regime-asymmetric factor copula** coupled across horizons by Brownian covariance, so paths at 63, 84 and 126 are nested and price fans are coherent;
- an ensemble with the cheap LightGBM and TFT quantile models;
- adaptive conformal calibration;
- a nightly end-of-day loop that updates conditioning information daily and parameters only monthly or quarterly.

Realistic targets are a 1-3% CRPS gain over EWMA at 63 sessions, less at 84, roughly zero at 126, and 20-50% QLIKE gains on volatility. Expect calibrated 80% bands, cross-sectional rank ICs of a few hundredths, and directional calls that are essentially base rates. The highest-value next steps cost almost nothing:

1. Close the pending D-40 gate.
2. Add the 84-session horizon under a pre-registered gate.
3. Train the long heads alone on cached trunk embeddings with de-overlapped targets, and replace the learned copula common share (which collapses from 0.32 to 0.13 in training) with an estimated one.
4. Build the nightly ledger.
5. Only then spend effort on free point-in-time data: delisting returns, dividends, results dates, pledges and daily flows.

## Prices move on slow characteristics, global risk appetite and a concentrated handful of heavyweights

### Stock-level drivers with 3-12 month horizons survive replication, at a discount

The asset-pricing literature has catalogued hundreds of firm characteristics, and most do not survive scrutiny. Harvey, Liu and Zhu counted 300+ factors and argued a new one needs **t > 3.0** rather than 2.0 ([Harvey, Liu & Zhu 2016](https://doi.org/10.1093/rfs/hhv059)). Hou, Xue and Zhang found that **65% of 452 anomalies fail |t| ≥ 1.96** once microcaps are neutralised with NYSE breakpoints and value weighting. That includes 96% of trading-friction anomalies ([NBER w23394](https://nber.org/papers/w23394)).

The picture is not nihilistic. Jensen, Kelly and Pedersen's Bayesian treatment finds that most factors replicate. They cluster them into **13 themes** and show they work out of sample across **93 countries and 153 factors**, India included ([NBER w28432](https://www.nber.org/papers/w28432)). The price of publication is real but bounded. McLean and Pontiff's 97 predictors earn **26% less out of sample and 58% less after publication** ([McLean & Pontiff](https://Www.Gwern.net/doc/economics/2016-mclean.pdf)). Jacobs and Müller, covering 241 anomalies in 39 markets, find the US is the only country with a reliable post-publication decline. That matters for India, where decay should be slower ([Jacobs & Müller](https://www.wiwi.hu-berlin.de/en/Professorships/bwl/finance/seminars/papers-fin-acc-res-seminars/17s/jacobs.pdf)).

The survivors cluster precisely at the horizon MarketCast cares about. The momentum family is the core.

- **Classic momentum.** Jegadeesh and Titman's 3-12 month formation and holding periods earned about **1% a month** (6/6 ≈ 0.95%), partially reversing after a year ([Jegadeesh & Titman 1993](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x)).
- **Industry momentum.** It explains much of stock momentum and is strongest at 1-6 months ([Moskowitz & Grinblatt 1999](https://doi.org/10.1111/0022-1082.00146)).
- **Residual momentum.** Ranking on factor-model residuals roughly halves volatility and doubles risk-adjusted return ([Blitz, Huij & Martens 2011](https://doi.org/10.1016/j.jempfin.2011.01.003)).
- **52-week high.** Nearness to the 52-week high predicts without long-run reversal ([George & Hwang 2004](https://doi.org/10.1111/j.1540-6261.2004.00695.x)).

Momentum is also the factor most likely to blow up a 3-6 month forecast. Its crashes cluster in high-volatility "panic states" after bear markets, when the market rebounds ([Daniel & Moskowitz 2016](https://doi.org/10.1016/j.jfineco.2015.12.002)). Volatility scaling lifts its Sharpe ratio from about **0.53 to 0.97** ([Barroso & Santa-Clara 2015](https://doi.org/10.1016/j.jfineco.2014.11.010)). It pays only after up-markets ([Cooper, Gutierrez & Hameed 2004](https://doi.org/10.1111/j.1540-6261.2004.00665.x)). A quarter-horizon model must therefore condition momentum on market state and volatility rather than use it raw.

The earnings and quality families come next.

- **Post-earnings drift and revisions.** Extreme-surprise deciles drift about **4% over the 60 trading days** after an announcement, roughly one quarter ([Bernard & Thomas 1989](https://doi.org/10.2307/2491062)). Earnings surprises and analyst revisions predict returns over 6-12 months independently of price momentum ([Chan, Jegadeesh & Lakonishok 1996](https://doi.org/10.1111/j.1540-6261.1996.tb05222.x)).
- **Profitability and investment.** Gross profitability is about as strong as value and negatively correlated with it ([Novy-Marx 2013](https://doi.org/10.1016/j.jfineco.2013.01.003)). High asset growth predicts low returns ([Cooper, Gulen & Schill 2008](https://doi.org/10.1111/j.1540-6261.2008.01370.x)). Equity issuers underperform for 3-5 years ([Loughran & Ritter 1995](https://doi.org/10.1111/j.1540-6261.1995.tb05166.x)).
- **Low-risk anomalies.** Betting-against-beta earns about **0.7% a month** in the US and appears in 19 other markets ([Frazzini & Pedersen 2014](https://doi.org/10.1016/j.jfineco.2013.10.005)). The top idiosyncratic-volatility quintile underperforms the bottom by about **1.06% a month** ([Ang et al. 2006](https://doi.org/10.1111/j.1540-6261.2006.00836.x)). Lottery-like stocks with a high maximum daily return underperform ([Bali, Cakici & Whitelaw 2011](https://doi.org/10.1016/j.jfineco.2010.08.014)).
- **Liquidity and reversal.** The Amihud illiquidity ratio carries a premium ([Amihud 2002](https://doi.org/10.1016/S1386-4181(01)00024-6)). Last month's return reverses next month, so 1-month return belongs in a quarter-horizon model as a negative-sign control ([Jegadeesh 1990](https://doi.org/10.1111/j.1540-6261.1990.tb05110.x)).
- **Value.** It is a multi-year signal, weak at 3-6 months and weak in the US since about 2007. It is useful mainly as slow conditioning ([Fama & French 2015](https://doi.org/10.1016/j.jfineco.2014.10.010)).

When machine learning combines everything, the dominant predictors are momentum, liquidity and volatility, followed by valuation. The best neural network reaches a monthly stock-level out-of-sample R² of only about **0.4%** ([Gu, Kelly & Xiu 2020](https://doi.org/10.1093/rfs/hhaa009)).

India's evidence is louder but noisier. The IIMA four-factor library, built from CMIE Prowess with survivorship correction, reports average annual premia of about **21.9% for momentum, 15.3% for value and 11.5% for the market** over roughly 1993-2013 ([Agarwalla, Jacob & Varma, IIMA](https://www.iima.ac.in/publication/four-factor-model-indian-equities-market)). These are in-sample historical averages, not forecasts. Low-volatility stocks earn higher risk-adjusted returns on Indian data from 2001-2015 ([Applied Finance Letters](https://ojs.aut.ac.nz/applied-finance-letters/article/download/32/31)). Conditional five-factor models absorb book-to-market, liquidity and medium-term momentum, while size and short-run momentum persist ([JIBR](https://dx.doi.org/10.1108/JIBR-12-2012-0126)). Momentum is weaker in collectivist and Asian cultures ([Chui, Titman & Wei 2010](https://doi.org/10.1111/j.1540-6261.2009.01532.x)), a warning that India's large historical momentum premium may be regime-bound.

India adds one distinctive risk characteristic: **promoter pledging**. Across 1,452 firms, heavy pledging raises volatility and lowers value ([Chauhan, Mishra & Spahr 2021](https://econpapers.repec.org/RePEc:bla:finmgt:v:50:y:2021:i:1:p:261-280)). Among BSE-500 firms over 2011-2020, it predicts higher future crash risk ([Kalia 2024](https://ideas.repec.org/a/eme/jamrpp/jamr-01-2023-0003.html)). This makes pledges a downside and volatility feature more than a mean-return feature. The constraint for MarketCast is blunt. With only daily bhavcopies, delivery, F&O and macro on disk, **only the price- and volume-based members of this list can be computed today**: momentum variants, reversal, beta, IVOL, MAX, Amihud, 52-week high and delivery share. Earnings surprise, profitability, investment, pledges and ownership all require filings that are not yet ingested ([MarketCast data contract](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/02_DATA_CONTRACT.md)).

### The index is a nearly unpredictable sum whose drivers show up mainly in risk

Market-level predictability is the graveyard of forecasting ambitions. Goyal, Welch and Zafirov re-tested the 17 original Welch-Goyal predictors plus 29 newer ones through end-2021. More than a third of the new variables lose significance even in-sample, about half of the rest fail out of sample, and only a handful work in both ([SFI abstract](https://sfi.ch/en/publications/a-comprehensive-2022-look-at-the-empirical-performance-of-equity-premium-prediction)). International market excess returns are likewise largely unpredictable out of sample with standard tools ([Hollstein et al. 2024](https://publikationen.sulb.uni-saarland.de/bitstream/20.500.11880/39549/1/1-s2.0-S0169207024000414-main.pdf)).

The rescues are modest and structural. Requiring the right coefficient sign and a non-negative equity premium makes many predictors beat the historical mean, with monthly out-of-sample R² of about 0.5-1%. That is economically meaningful for a mean-variance investor ([Campbell & Thompson 2008](https://nber.org/papers/w11468)). An equal-weighted combination of univariate forecasts beats the historical mean consistently and tracks the business cycle ([Rapach, Strauss & Zhou 2010](https://profiles.wustl.edu/en/publications/out-of-sample-equity-premium-prediction-combination-forecasts-and/)). Its recalled headline is a quarterly R² of about 3.6%.

The most horizon-relevant predictor is the **variance risk premium**, implied minus realised variance. Its predictive R² for market returns peaks at about a quarter ([Bollerslev, Tauchen & Zhou 2009](https://doi.org/10.1093/rfs/hhp008)). That puts India VIX² minus realised Nifty variance at the top of MarketCast's market-level feature list. Other drivers with support at 1-6 months are:

- time-series momentum, a 12-month lookback that persists up to a year across 58 futures including equity indices ([Moskowitz, Ooi & Pedersen 2012](https://doi.org/10.1016/j.jfineco.2011.11.003));
- oil price changes, which predict returns negatively at a monthly lag in developed and emerging markets ([Driesprong, Jacobsen & Maat 2008](https://doi.org/10.1016/j.jfineco.2007.07.008));
- lagged US returns, which predict non-US markets but not the reverse, most strongly in recessions ([Rapach, Strauss & Zhou 2013](https://econpapers.repec.org/RePEc:bla:jfinan:v:68:y:2013:i:4:p:1633-1662));
- industry returns, which lead the market by up to two months ([Hong, Torous & Valkanov 2007](https://doi.org/10.1016/j.jfineco.2005.09.010)).

Valuation ratios such as dividend yield, CAPE and earnings yield matter at multi-year horizons. Their R² rises with horizon partly because of persistence and overlap ([Cochrane 2008](https://doi.org/10.1093/rfs/hhm046)), so they belong in a 3-6 month model only as slow regime variables.

Above India sits a **global financial cycle**. US monetary policy and the VIX co-move risky-asset prices and capital flows worldwide, especially into emerging markets ([Miranda-Agrippino & Rey 2020](https://doi.org/10.1093/restud/rdaa019)). Flows matter because markets are inelastic: **$1 of flow into equities raises aggregate value by about $5** ([Gabaix & Koijen, NBER w28967](https://www.nber.org/papers/w28967)).

India's flow story has changed, though. RBI work found portfolio flows Granger-caused Indian equity prices in the decade before the global financial crisis ([Ghosh & Herwadkar, RBI](https://rbi.org.in/Scripts/bs_viewcontent.aspx?Id=2254)). Later analyses find FPI influence declining since 2015, and the monthly FPI-return relation vanishing once flows are lagged a month in 2021-2026 data ([SSRN 6961603](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6961603)). The reason is a domestic counterweight. DIIs bought a record **₹6 trillion in CY2025**, offsetting about $23.3bn of FPI outflows ([Business Standard](https://www.business-standard.com/markets/news/rs-6-trillion-counting-diis-pump-record-money-in-indian-stocks-in-2025-125101500254_1.html)). Monthly SIP inflows reached about **₹28,464 crore** in July 2025 ([Business Standard](https://www.business-standard.com/amp/markets/news/dii-buying-streak-25-months-mutual-funds-sip-flows-fpi-selling-125090100228_1.html)). Flows are therefore a regime and absorption feature (FPI minus DII), not a clean leading signal.

India VIX behaves as theory predicts for a risk gauge and poorly as a direction oracle. Its average correlation with Nifty is about **−0.41** since 2008 ([Motilal Oswal](https://www.motilaloswalmf.com/motilal-oswal-edge/articles/a-study-on-india-volatility-index-vix)). Its changes are inversely related to Nifty, more strongly in sharp moves ([NSE WP9](https://nsearchives.nseindia.com/research/content/res_WorkingPaper9.pdf)). The RBI notes that a VIX above 20 does not by itself imply negative near-term returns ([RBI](https://rbi.org.in/Scripts/PublicationsView.aspx?id=21337)).

The Indian equity-premium evidence matches the US. On the Nifty 500, the historical-mean premium is hard to beat out of sample ([IIMB WP 596](https://repository.iimb.ac.in/bitstream/2074/10142/1/WP_IIMB_596.pdf)). Mean-combination forecasts do show significant out-of-sample performance in Indian data ([Narayan-linked JBF 2015](https://econpapers.repec.org/RePEc:eee:jbfina:v:58:y:2015:i:c:p:506-531)). Sentiment enters as a cross-sectional conditioner. High sentiment predicts low subsequent returns for small, young, volatile and unprofitable stocks ([Baker & Wurgler 2006](https://doi.org/10.1111/j.1540-6261.2006.00885.x)). Indian monsoon, election and Budget effects are weak, non-linear and event-bound rather than index-level predictors ([Mendeley Data 2026](https://data.mendeley.com/datasets/tkt4zj38xt/1); [IIMB Management Review](https://doaj.org/article/46a8a39d6aca4951a19c491bd911401a)).

### Sectors and indices are weighted sums of constituents tied by supply chains, owners and groups

Mechanically, an index return is the free-float-cap-weighted sum of constituent returns. The Nifty 50 excludes promoter-held shares from weights ([NSE methodology](https://archives.nseindia.com/content/indices/ind_nifty50.pdf)), and its concentration is extreme. As of 31 August 2026, HDFC Bank weighed 9.85%, ICICI Bank 9.45% and Reliance 7.83%, with the **top ten at 52.87%**. In 2020 the top ten were above 62% ([IndMoney](https://www.indmoney.com/blog/mutual-funds/nifty-50-weightage-where-100-rupees-go); [Business Standard 2020](https://www.business-standard.com/amp/article/markets/nifty-dominance-by-top-stocks-at-a-record-four-sectors-grab-lion-s-share-120070901323_1.html)).

Gabaix's granular hypothesis explains why this matters. With fat-tailed firm sizes, the idiosyncratic shocks of the top 100 US firms explain about **one third of output fluctuations** because the 1/√N diversification argument fails ([Gabaix 2011, NBER w15286](https://nber.org/papers/w15286)). Later estimates reach about half of annual GDP fluctuations, and over 40% in Europe ([Statistics Canada](https://www150.statcan.gc.ca/n1/pub/11f0019m/11f0019m2016384-eng.htm); [VoxEU](https://cepr.org/voxeu/columns/microeconomic-shocks-drive-aggregate-fluctuations-europe)). For a concentrated index like the Nifty, a sector or index forecast is largely a forecast of its heavyweights plus a common factor. Many sector indices are dominated by two or three names.

Beyond weights, constituents are wired together. Theory says shocks propagate downstream along input-output links. Aggregate volatility becomes non-diversifiable when a few "hub" suppliers dominate, and IO sparsity alone is irrelevant ([Acemoglu et al. 2012](https://www.econometricsociety.org/publications/econometrica/2012/09/01/network-origins-aggregate-fluctuations)). Natural experiments quantify the cascade. A disaster that cuts a supplier's sales growth by about 5 percentage points cuts its customers' sales growth by about **2 points and their stock returns by about 1 point**. The effect is strongest when inputs are specific, and losses spill horizontally to the customer's other suppliers ([Barrot & Sauvagnat 2016](https://cepr.org/voxeu/columns/input-specificity-and-propagation-idiosyncratic-shocks-production-networks)).

The return-predictability version of this wiring is among the best-documented cross-sectional effects. All of it is measured at about a one-month holding period.

| Link type | Headline effect | Caveat |
|---|---|---|
| Customer momentum | Suppliers sorted on major customers' prior-month returns earn about **1.55% a month** ([Cohen & Frazzini 2008](https://ideas.repec.org/a/bla/jfinan/v63y2008i4p1977-2011.html)) | Value-weighted versions are insignificant in a 2023 replication that attributes much of the effect to big-to-small lead-lag ([arXiv 2301.11394](https://ar5iv.labs.arxiv.org/html/2301.11394)) |
| Input-output related industries | Returns cross-predict, weakening as more investors follow them ([Menzly & Ozbas 2010](https://ideas.repec.org/a/bla/jfinan/v65y2010i4p1555-1580.html)) | Holds across 22 developed markets, where US IO tables serve as a proxy ([Rosenfeld](https://international.vlex.com/vid/the-crosspredictability-of-industry-1049447312)) |
| Big-to-small lead | Large firms lead small firms within industries, mostly on bad news ([Hou 2007](https://ideas.repec.org/a/oup/rfinst/v20y2007i4p1113-1138.html)) | Partly spurious, because leaders have segments in other industries ([Cen et al. 2013](https://ideas.repec.org/a/inm/ormnsc/v59y2013i11p2566-2585.html)) |
| Pseudo-conglomerates | Portfolios of easy single-segment firms predict complex conglomerates ([Cohen & Lou 2012](https://ideas.repec.org/a/eee/jfinec/v104y2012i2p383-400.html)) | |
| Shared analyst coverage | Earns **1.68% a month (t = 9.67)** and subsumes industry, customer, supplier, segment and technology momentum ([Ali & Hirshleifer 2020](https://www.nber.org/papers/w25201)) | |
| Patent-space neighbours | **117 bp a month** equal-weighted and 69 bp value-weighted ([Lee et al. 2019](https://ideas.repec.org/a/eee/jfinec/v132y2019i3p76-96.html)) | |
| Common active fund ownership | Predicts future return covariance; a related reversal strategy earns more than **9% a year** ([Antón & Polk 2014](https://personal.lse.ac.uk/polk/research/ConnectedStocks.pdf)) | |
| Economically linked industries | Lagged returns forecast other industries well enough to support a profitable rotation portfolio ([Rapach, Strauss, Tu & Zhou 2019](https://publikationen.ub.uni-frankfurt.de/files/70110/SSRN-id2692892.pdf)) | |

India adds the business group as a distinct edge with a split personality. In normal times, group affiliation is associated with **lower** price synchronicity ([Mishra & Dhole 2015](https://ideas.repec.org/a/mes/emfitr/v51y2015i5p893-903.html)). In a group-specific crisis it becomes a contagion channel. After the January 2023 Hindenburg report, Adani group stocks fell up to 20% in a day and global funds withdrew a net **USD 784m in two sessions**. Fears spread to the group's lenders and holders, banks and LIC ([Al Jazeera](https://www.aljazeera.com/economy/2023/1/25/hindenburg-shorts-indias-adani-citing-debt-accounting-concerns); [BNN Bloomberg](https://www.bnnbloomberg.ca/adani-turns-to-bane-from-boon-for-india-s-swelling-stock-market-1.1877006)). A group edge should therefore be weak in calm regimes and strong in stress. It should also extend to lenders.

MarketCast's own evidence agrees with the literature's caution. The D-38 evidence check found that industry explains a **median 26%** of a stock's daily variance (IQR 16-38%). Of 46 curated global-to-sector edges, only US_EQ→IT (t_excess +3.5) and VIX_IN→Financials (−2.6) are clearly supported, and **39 show no exposure beyond the market**. The strongest partial sector-to-sector lead-lag is 0.06, so there is **no stable economic sector lag** in Indian data ([MarketCast decisions log](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)).

Put together, the economic-link alphas are one-month diffusion effects that decay. At 63-126 sessions they should enter as lagged neighbour features and as structure for pooling and risk, not as the thesis of the model. Effects are stronger in small, neglected stocks, so Indian mid and small caps should benefit more than Nifty 50 names.

### Global spillovers and connectedness shift with the regime

The US-to-India channel runs one way. NSE research finds one-way Granger causality from NASDAQ and the S&P 500 to Nifty. Volatility spillover into Nifty overnight returns is significant only from NASDAQ ([NSE Paper 39](https://nsearchives.nseindia.com/content/research/Paper39.pdf)), and daily Nifty-S&P correlations are a modest **0.19-0.26** ([Camilleri](https://www.um.edu.mt/library/oar/bitstream/123456789/19017/1/Article%20-%20Published%20Version%20-%20Unformatted%20Resp%20of%20Ind.pdf)). At daily frequency this lead is priced by the next open. At three to six months, what remains is the slow channel: the US business cycle, global risk appetite, the dollar, crude and FPI flows.

Connectedness itself is a state variable. Diebold-Yilmaz spillover indices measure the share of forecast-error variance coming from other assets. Their generalised version gives directional to, from and net roles that do not depend on variable ordering ([Diebold & Yilmaz 2012](https://econpapers.repec.org/RePEc:eee:intfor:v:28:y:2012:i:1:p:57-66)). Across 10 BSE sector indices, total volatility spillover reached **69% during COVID-19**, with FMCG the largest net receiver ([Calcutta Univ.](https://www.caluniv.ac.in/dj/BS-Journal/V-44-I/KP.pdf)). Across 19 NSE sectors in 2019-2022, infrastructure, commodities, oil and gas, financial services, private banks, energy and PSE were the main transmitters ([UWE](https://uwe-repository.worktribe.com/index.php/OutputFile/12798967)). Time-varying-parameter VAR connectedness over 2007-2023 "varies significantly" ([Taylor & Francis 2024](https://informahealthcare.com/doi/full/10.1080/10293523.2024.2344939)).

Dependence is also asymmetric. Correlations rise in bear markets but not bull markets, and the negative tail departs from normality while the positive tail does not ([Longin & Solnik 2001](https://econpapers.repec.org/RePEc:bla:jfinan:v:56:y:2001:i:2:p:649-676)). Network asymmetry among financial institutions rose before 2007-09, which suggests that connectedness can carry tentative early-warning information ([Billio et al. 2012](https://www.nber.org/papers/w16223)).

For a scenario engine, three consequences follow. Cross-sectional correlation must be forecast as a function of the regime, not held fixed. Down-market dependence must be stronger than up-market dependence. And when connectedness is high, idiosyncratic graph signals matter less because the common factor dominates.

| Driver | Level | Natural horizon | Fit at 63-126 sessions | Evidence for India | On disk in MarketCast today |
|---|---|---|---|---|---|
| 12-1, 6-1, residual momentum; 52-week high | Stock | 3-12 months | Core, state-conditioned | IIMA WML large, regime-dependent | Yes (price) |
| Industry momentum, linked-industry returns | Sector | 1-6 months | High, as features | Limited | Yes (price + sector map) |
| PEAD, SUE, analyst revisions | Stock, sector | 1-6 months | High | Gap | No (results dates G5, consensus G8 paid) |
| Profitability, asset growth, issuance | Stock | 6-36 months | Medium | Some | No (fundamentals) |
| Low beta, IVOL, MAX, Amihud | Stock | 1-12 months | Medium-high; strongest for volatility | Low-vol documented | Yes (price, volume) |
| 1-month reversal | Stock | ~1 month | Negative control | Coexists with momentum | Yes |
| Promoter pledge | Stock | Months, crash risk | Downside and volatility feature | Yes (India-specific) | No (G4) |
| Variance risk premium | Market | ~3 months | High for index risk and drift | Untested | Partly (India VIX from 2012, realised variance) |
| Index time-series momentum | Market, sector | 1-12 months | High | Global | Yes |
| Lagged US returns, oil, USD/INR, US yields | Market, sector | 1-2 months | Medium | US→Nifty causality | Yes (FRED, latest-revised) |
| FPI/DII/SIP flows | Market | Days-months | Regime feature | Declining FPI effect after 2015 | Monthly NSDL only (daily G6 missing) |
| Connectedness, dispersion, realised co-movement | Market | Regime | High for dependence | Spikes in crises | Computable |
| Valuation (P/E, earnings yield minus 10y) | Market | Multi-year | Low; conditioning only | Gap | No |
| Group, supplier, common-owner links | Stock | 1 month (alpha); crisis (contagion) | Features, risk structure | Adani contagion | No (C6 research: not on disk) |

## Direct, shrunk and combined models beat elaborate sequence models at financial horizons

### Classical models still define the benchmark, especially for risk

The econometric toolkit is old but not obsolete.

- **VAR/BVAR** models give linear joint dynamics, made feasible at scale by Minnesota-style shrinkage.
- **Dynamic factor models** compress large panels into a few forecastable factors.
- **GARCH and DCC** give conditional variances and dynamic correlations ([Engle 2002](https://www.tandfonline.com/doi/abs/10.1198/073500102288618487)).
- **State-space models** handle missing and mixed-frequency data with exact likelihood.
- **Markov switching** gives regime-dependent means and variances ([Hamilton 1989](https://www.jstor.org/stable/1912559)).

The headline lesson concerns multi-step strategy. Across 171 US monthly macro series, iterated AR forecasts typically beat direct ones, and the advantage grows with horizon when lag selection is flexible. Iterated forecasts are efficient if the model is correct, while direct forecasts are robust to misspecification ([Marcellino, Stock & Watson 2006](https://scholar.harvard.edu/sites/scholar.harvard.edu/files/stock/files/comparisondirectiteratedmultisteparmethods.pdf)). In factor-augmented VARs, iteration wins when estimation error dominates (small samples, long horizons), and direct wins under dynamic misspecification ([CEPR DP7139](https://cepr.org/publications/dp7139)).

A nonlinear deep model of noisy daily returns is certainly misspecified. MarketCast's own history confirms the direct route for its main engine. The per-stock TFT benchmark, which "learns h20 quantiles directly instead of compounding daily paths", beat LightGBM by **7.4% CRPS at h20 (p 0.001)** and the compounding p4-gen4 by 4.5% (p 0.054). That is what motivated the hybrid's direct heads ([MarketCast progress log](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)). The iterated lesson still applies in a different place: a small, well-specified linear model on monthly aggregates is the right complementary baseline.

Volatility is where classical models are strongest and where forecasts are genuinely good.

- A HAR model with implied variance at three maturities reaches an in-sample adjusted R² of **0.859** for next-month realised variance, against 0.635 for monthly implied variance alone ([AEA 2018](https://aeaweb.org/conference/2018/preliminary/paper/eiKFaF6T)).
- The best realised-volatility model depends on horizon: Markov-switching HAR at short horizons, ARFIMA at a month ([Fed FEDS 2025-061](https://www.federalreserve.gov/econres/feds/files/2025061r1pap.pdf)).
- For Nifty, GARCH and GJR-GARCH augmented with India VIX perform best out of sample across horizons ([IIM Calcutta WPS 688](https://studentlive.iimcal.ac.in/sites/all/files/pdfs/wps_688.pdf); [Delhi Business Review](https://indianjournals.com/article/dbr-17-2-006)).
- GARCH slightly beats LSTM for Nifty 50 volatility ([MDPI Economies 2022](https://mdpi.com/2227-7099/10/5/102)).
- Time-series foundation models needed fine-tuning even to compete with HAR ([arXiv 2607.05291](https://arxiv.org/html/2607.05291v1)).

At 3-6 months, implied volatility's edge over historical volatility fades. In FX, implied-volatility gains of 17-42% at one day to one month disappear at longer horizons ([Essex/zbw](https://zbw.eu/econis-archiv/bitstream/11159/653597/1/1884942792_0.pdf)). Long-run mean anchors take over as volatility mean-reverts.

### Deep sequence models show no reliable champion, and none on returns

On the standard long-horizon benchmarks, sophistication buys little. DLinear, a decomposition plus one linear layer, showed that much of the Transformer progress was illusory ([Zeng et al. 2023](https://arxiv.org/abs/2205.13504)). A 2026 study trained more than 3,500 networks across 14 datasets. Once tuning was equalised, DLinear, PatchTST, iTransformer, TimeMixer, TimeXer and iPatch were statistically indistinguishable (**Friedman p = 0.95**). Dropping a single horizon changed the winner. On the one financial dataset, exchange rates, the models clustered at MAE 0.56-0.59 ([arXiv 2502.14045](https://arxiv.org/html/2502.14045v1)).

The architectures differ mainly in how they treat cross-variable dependence. PatchTST is channel-independent by design. iTransformer attends across variates. S-Mamba mixes variates through bidirectional state-space scans, but variable ordering materially changes results ([MambaTS](https://arxiv.org/pdf/2405.16440)). The Temporal Fusion Transformer and TiDE natively separate static, past-observed and known-future covariates and emit multi-horizon quantiles ([TFT](https://arxiv.org/abs/1912.09363); [TiDE](https://arxiv.org/abs/2304.08424)). That matches MarketCast's need for calendar and event inputs.

On actual equity returns, the deep models fail. Five mega-cap US stocks were forecast at a 20-day horizon over ten rolling origins. Trained-from-scratch N-BEATS, N-HiTS, PatchTST, iTransformer and KAN, plus zero-shot foundation models, achieved skill over a random walk of about **10⁻³**. Diebold-Mariano rejected equal accuracy for only two model-task pairs ([Noguer i Alonso & Franklin 2026](https://arxiv.org/html/2606.27100)).

The largest finance test of time-series foundation models covered daily returns in 94 countries. Zero-shot Chronos-Large posted out-of-sample R² of **−46.86% to −1.37%** depending on context length. Fine-tuning did not close the gap, and TimesFM 2 lost money long-short. Only finance-native pretraining on about 1.7 billion return-and-characteristic observations made a small TimesFM competitive, at a gross Sharpe of 7.62 against CatBoost's 6.39. **Every strategy had negative net Sharpe at 40 bp costs** ([Rahimikia, Ni & Wang](https://arxiv.org/html/2511.18578)). A preregistered intraday study found that **0 of 160** model, representation, horizon and market cells beat a no-change forecast ([Upadhyay 2026](https://arxiv.org/abs/2611.12141)). It also showed that a RankIC of +0.35 from a trivial rule was about 95% reproduced by a sign-randomised null, a warning about rank metrics.

Chronos-2 leads general benchmarks, with a 90.7% fev-bench win rate. Its group attention handles multivariate targets and known-future covariates ([Chronos-2](https://arxiv.org/html/2510.15821v1)). It has no finance validation, and its pretraining corpus may overlap any backtest window.

### Forecasting competitions reward simplicity, combination and calibration

M6 is the closest public analogue to MarketCast's task. It forecast 100 assets' 4-week relative-performance quintiles over a live year, with investment decisions attached. **Only 23.3% of teams beat the forecasting benchmark, 28.8% beat the investment benchmark, and 6.7% beat both** ([Makridakis et al. 2025](https://ideas.repec.org/a/eee/intfor/v41y2025i4p1315-1354.html)). Just **1.8%** beat the benchmark in all twelve months ([IJF](https://www.sciencedirect.com/science/article/abs/pii/S0169207024001341)). Most participants were measurably overconfident ([IJF](https://www.sciencedirect.com/science/article/abs/pii/S016920702400102X)), and simple ML beat complex deep learning ([IJF](https://www.sciencedirect.com/science/article/abs/pii/S0169207024001365)). Earlier, a hybrid of exponential smoothing and an RNN won M4 ([M4 results](https://www.sciencedirect.com/science/article/pii/S0169207019301128)), and LightGBM global models dominated M5 ([M5 results](https://www.sciencedirect.com/science/article/pii/S0169207021001874)).

The consistent message is fourfold:

- forecast distributions and ranks, not points;
- combine models;
- calibrate aggressively against overconfidence;
- let a separate risk model translate forecasts into decisions.

### Overlapping targets shrink the sample to a few dozen quarters

Every multi-month design meets the same arithmetic. Labels sampled daily at a 63-session horizon share 62 of 63 days with their neighbours. The effective sample is roughly years × 12 divided by the horizon in months, so 20 years yields only **40-80 independent 3-6 month observations per series**. A hit rate measured on that many observations carries a 95% binomial interval of about **±11-16 percentage points**. That is why purging overlapping labels and embargoing after each test block are standard defences, not refinements ([Purged cross-validation](https://en.wikipedia.org/wiki/Purged_cross-validation)).

MarketCast's training decision dates run 2008-2025. That leaves about 70 non-overlapping 63-session windows per stock, about 53 at 84 sessions and about 35 at 126, all strongly cross-correlated. The hybrid's overfitting diagnosis names this constraint directly: "overlapping 63-day windows give few independent quarters (~44 in 2008-2018)" ([MarketCast progress log](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)). Long-horizon research has also been embarrassed by leakage. The "Pockets of Predictability" result was materially altered after a replication found future information leaking into the classification ([replication](https://open.icm.edu.pl/items/4d871d48-1837-4e2c-868e-ddaf079545d7)). A random-forest analyst-forecast alpha disappeared once look-ahead bias was removed ([Zhang, Zhu & Linnainmaa 2025](https://ideas.repec.org/a/oup/rfinst/v38y2025i12p3768-3790..html)).

At this horizon the binding constraint is the data budget, not model capacity. The literature's answer is low-variance estimators, direct targets, shrinkage, combination and strict purging.

| Family | What it contributes | Evidence on financial targets | Role in a 63-126 session Indian model |
|---|---|---|---|
| Historical mean / EWMA random walk | Zero-drift, volatility-scaled benchmark | Hard to beat for index level (GWZ 2024; IIMB WP 596) | Mandatory benchmark (B0) and shrinkage target |
| Sign-restricted and combination regressions | Small, stable market drift | Monthly R² 0.5-1%, quarterly ~3.6% | The market head itself |
| HAR, GARCH/GJR + India VIX, DCC | Volatility and correlation | Best out of sample for Nifty volatility | Variance anchor, B2, B3 |
| BVAR / factor VAR on monthly aggregates | Efficient iterated forecasts | Wins in small samples (MSW 2006) | Complementary baseline for market and sector factors |
| Gradient-boosted trees | Nonlinear characteristic interactions | Strongest hurdle in daily returns; M5 winner | Ensemble member (B5-long) |
| TFT / TiDE | Covariate-aware direct quantiles | MarketCast B6 beat compounding at h20 | Ensemble member (B6-long) |
| PatchTST, iTransformer, Mamba, N-HiTS | Temporal encoders | ~10⁻³ skill over random walk on stocks | Encoder ideas only (patching, normalisation) |
| Zero-shot TSFMs | General priors | Strongly negative R² on returns | Optional macro-covariate nowcasts only |

## Three architecture families have earned a place; most stock GNN claims have not

### Machine-learning asset pricing is the only deep family with long out-of-sample records at monthly horizons

Gu, Kelly and Xiu compared linear models, trees and networks of one to five layers. They used about 30,000 US stocks over 1957-2016, with 94 characteristics interacted with 8 macro variables. The best network reached a monthly out-of-sample R² of about **0.40%**, and **shallow networks beat deep ones**. A value-weighted long-short decile strategy earned an annualised out-of-sample Sharpe of **1.35** ([SSRN 3159577](https://papers.ssrn.com/abstract=3159577)). Network timing of the S&P 500 earned 0.77 against 0.51 for buy-and-hold ([NBER w25398](https://nber.org/papers/w25398)). A REIT replication again found shallow beating deep ([CRERC WP 2024-02](https://www.landecon.cam.ac.uk/sites/default/files/2024-08/CRERC_2024-02%20WP.pdf)). On all listed Indian firms over 1994-2019, ML forecasts beat OLS out of sample and supported significant strategy returns. That is cross-sectional evidence, not index evidence ([Lalwani 2022](https://ideas.repec.org/a/taf/applec/v54y2022i16p1814-1828.html)).

The frontier of this family adds structure rather than depth.

- **Conditional autoencoders** make factor loadings neural functions of characteristics ([Gu, Kelly & Xiu 2021](https://papers.ssrn.com/abstract=3335536)).
- **Adversarial SDF estimation** under no-arbitrage moment conditions, with an LSTM macro-state summary, reports out-of-sample Sharpe ratios of **2.1-2.6** ([Chen, Pelger & Zhu](https://arxiv.org/pdf/1904.00745v4)).
- **The Artificial Intelligence Asset Pricing Model** embeds a transformer in the SDF so that cross-asset attention shares conditional pricing information across stocks. It reports large reductions in pricing errors ([Kelly, Kuznetsov, Malamud & Xu, NBER w33351](https://www.nber.org/papers/w33351)).

The AIPM matters for MarketCast because cross-asset attention is a learned relational graph. It is the only relational architecture with serious out-of-sample evidence at monthly frequency.

One controversy deserves a flag. Highly over-parameterised timing models can earn positive Sharpe ratios with negative R² ([Kelly, Malamud & Zhou 2024](https://economics.yale.edu/sites/default/files/2024-01/The%20Journal%20of%20Finance%20-%202023%20-%20KELLY%20-%20The%20Virtue%20of%20Complexity%20in%20Return%20Prediction%20%281%29.pdf)). Critics show that the effect reduces to volatility-timed momentum ([NBER conference paper](https://conference.nber.org/conf_papers/f221481/f221481.pdf)), and that FX gains are fragile ([Fed FEDS 2025-089](https://www.federalreserve.gov/econres/feds/files/2025089pap.pdf)). For MarketCast the honest reading is that economic value and R² can disagree. Report both, and treat any implicit volatility timing as the likely source of gains.

### Relational stock GNNs are daily-horizon models with fragile gains

The graph-stock literature is large and almost entirely next-day. It includes RSR, HATS, STHGCN, HIST, THGNN, MASTER, StockMixer and their successors. RSR introduced temporal graph convolution over industry and Wikidata relations on the NASDAQ/NYSE 2013-2017 data that became the default benchmark ([Feng et al.](https://arxiv.org/abs/1809.09441)). FinGAT is a rare weekly-horizon model. Its hierarchy, in which stocks attend within sectors and sectors attend to each other, maps onto sector outputs ([Hsu et al.](https://arxiv.org/abs/2106.10159)). HIST separates predefined concepts, mined hidden concepts and individual information ([Xu et al.](https://arxiv.org/abs/2110.13716)). THGNN builds daily graphs from rolling correlations with signed edges ([Xiang et al.](https://arxiv.org/abs/2305.08740)). MASTER alternates intra-stock and inter-stock attention and adds **market-status gating**, which rescales stock features by index-level state ([Li et al.](https://arxiv.org/pdf/2312.15235)). That is a cheap regime conditioner worth copying.

Reproducibility is poor. MASTER's original experiments ran in a confidential codebase, and the public Qlib version uses different data and spans, so its numbers will not match ([SJTU-DMTai/MASTER](https://github.com/SJTU-DMTai/MASTER)). A reproduction used the original loss-threshold stopping rule of training loss ≤ 0.95 ([arXiv 2609.08106](https://arxiv.org/pdf/2609.08106)). One of the few papers testing 1, 5, 10 and 21-day horizons found that **no graph model except its own beat a standalone LSTM across all horizons and tasks**. Its own claimed direction accuracies of about 0.70-0.75 are implausible ([NGAT](https://arxiv.org/html/2507.02018v1)). For India, an AAAI 2026 paper had to curate its own relational dataset because none existed publicly ([AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/42266/46227)).

MarketCast's ablations show where its graph actually pays. Removing the sector web cost volatility skill: QLIKE worsened by **2.4% at h1 (p < 0.001)** and 5.6% at h20. A flat model drifted to the same excess co-movement, so "the web is not the cause" of the dependence problem ([MarketCast progress log](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)). At three to six months, the graph's job is pooling and shrinkage across related firms, risk propagation and coherent aggregation, not price-pattern message passing.

### Weather-style probabilistic graph networks supply the generative template, with a finance-specific flaw

DeepMind's weather models are the most rigorously validated probabilistic graph forecasters in existence. GraphCast is a deterministic encode-process-decode network with 16 message-passing layers, rolled out autoregressively ([Lam et al.](https://arxiv.org/abs/2212.12794)). GenCast is a conditional diffusion model trained on 40 years of ERA5. It beats ECMWF's ensemble on more than **96% of 1,320 targets** (97.4% in v2) ([GenCast](https://arxiv.org/abs/2312.15796)). FGN, behind WeatherNext 2, is the one MarketCast copied. It trains on **fair CRPS of marginals only**, injects a low-dimensional global noise vector through conditional normalisation so that every location shares a perturbation, and handles epistemic uncertainty with an ensemble of independently trained models ([FGN](https://arxiv.org/html/2506.10772v1)). Google reports WeatherNext 2 beats its predecessor on 99.9% of variables ([Google](https://blog.google/technology/google-deepmind/weathernext-2/?linkId=27987866)).

The mapping to markets is natural. Grid points become stocks, mesh nodes become industries, sectors and the market, and the shared noise becomes a latent factor shock.

But MarketCast's history shows why the transfer is imperfect. Pure FGN simulated a cross-stock correlation of **0.999 against a realised 0.175**. Successive fixes brought it to 0.48-0.61, then about 0.40, and finally 0.385 against a realised 0.26 ([decisions log](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md); [p5 summary](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/runs/p5-hybrid-F4-s0/summary.json)). The diagnosed cause is that shared CondLN noise reaches every stock's scale, ρ, loadings and correction.

Weather has physics and a high signal-to-noise ratio, so the marginal CRPS alone pins down how much shared perturbation is plausible. Equity returns have a tiny signal and a dependence structure that shifts by regime. Marginal CRPS barely penalises a wrong common share, and the energy score is weak at detecting misspecified correlation. That is why the **variogram score** was invented ([Scheuerer & Hamill 2015](https://doi.org/10.1175/MWR-D-14-00269.1)). MarketCast sees exactly this split: its variogram score is **11.1% worse than B0 at h20 (Holm p < 0.0001)**, while its energy score is 1.6-2.4% better ([progress log](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)).

### Factor-structured generators beat free-form generative models when data are scarce

General time-series diffusion models are validated on electricity, traffic and solar with CRPS-sum, not on equity cross-sections at multi-month horizons. These include TimeGrad, which uses autoregressive DDPM sampling ([Rasul et al.](https://arxiv.org/abs/2101.12072)), CSDI ([Tashiro et al.](https://arxiv.org/abs/2107.03502)) and TSDiff ([Kollovieh et al.](https://arxiv.org/abs/2307.11494)). Finance generators such as Quant GANs ([Wiese et al.](https://arxiv.org/abs/1907.06673)) and recent score-based market simulators test stylized-fact realism (fat tails, volatility clustering, leverage) rather than forecast skill ([arXiv 2507.19003](https://arxiv.org/abs/2507.19003v1)). FactorVAE makes dynamic factors the latent variables and distils a history-only prior from a future-seeing posterior ([Duan et al.](https://ojs.aaai.org/index.php/AAAI/article/view/20369)). Diffusion Factor Models exploit low-dimensional factor structure by decomposing the score ([arXiv 2504.06566](https://arxiv.org/abs/2504.06566v4)).

No paper in the research evaluated a cross-sectional equity scenario generator with CRPS, energy and variogram scores at multi-month horizons. **MarketCast would be working at a genuine frontier.** With 500 stocks and a few dozen independent quarters, the lesson is that dependence should come from a small number of factors whose parameters are estimated from data with shrinkage. Training a free-form generator to discover it from marginal losses does not work at this sample size.

### Language models belong in feature extraction, not in the forecast

LLM-scored headlines predict next-day returns, more strongly for small stocks and negative news ([Lopez-Lira & Tang](https://arxiv.org/abs/2304.07619)). The profits decline as LLM adoption rises ([v6](https://arxiv.org/html/2304.07619v6)). RavenPack sentiment is priced within **5 to 120 seconds** ([Fed IFDP 1233](https://www.federalreserve.gov/econres/ifdp/files/ifdp1233.pdf)). Long-window sentiment persistence predicts **reversals** ([Economics Letters 2025](https://www.sciencedirect.com/science/article/abs/pii/S0165176525006408)). Memorisation "substantially amplifies the apparent predictive power" of LLM forecasts of widely reported variables ([Gao, Jiang & Yan](https://arxiv.org/html/2512.23847v1)). Ablating the LLM from Time-LLM-style forecasters matched or improved results, and randomly re-initialising its weights changed nothing ([Tan et al., NeurIPS 2024](https://arxiv.org/abs/2406.16964)). Indian aggregate news sentiment relates only to short-term Nifty moves, mostly in uncertain periods ([Chari et al. 2023](https://www.mdpi.com/1911-8074/16/8/376)).

MarketCast's rule that "No LLM ever produces or edits a forecast number" is not just a governance choice; the evidence supports it ([START_HERE](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/00_START_HERE.md)). The defensible multi-month use of LLMs is extraction: guidance changes, capex and order announcements, governance flags, and supplier or group relations from filings. Each should be timestamped, produced by models with cutoffs before each fold, and admitted only by ablation.

### Regime adaptation works best as conditioning plus calibration, not frequent retraining

Three adaptation families exist: routing over latent patterns (TRA), market-state gating (MASTER, and the macro LSTM in Chen-Pelger-Zhu), and meta-learned incremental retraining. DoubleAdapt is an example of the last ([arXiv 2306.09862](https://arxiv.org/abs/2306.09862)). It is criticised for missing predictable drifts because it adapts only to the latest data ([MetaDA](https://arxiv.org/pdf/2401.03865)). All the evidence is daily A-share backtests.

At 63-126 sessions the label arrives months late, so online parameter learning is impossible without leakage. The tools that fit are slow state variables as conditioning inputs, ensemble disagreement as an epistemic signal, and **adaptive conformal calibration lagged by the horizon**. MarketCast already runs the last of these.

| Architecture | Evidence at monthly+ horizons | Verdict for MarketCast-Q |
|---|---|---|
| Shallow ML on rank-normalised characteristics (GKX) | Decades of out-of-sample data; R² ~0.4%/month; Sharpe 1.35 VW | Adopt: stock-residual head inputs and LightGBM member |
| Cross-asset attention (AIPM, MASTER) | AIPM monthly out-of-sample; MASTER daily | Adopt as light, gated cross-sectional mixing on the existing trunk |
| Encode-process-decode sector fabric (GraphCast/FGN analogue) | Weather-proven; MarketCast shows volatility gains | Keep the trunk; stop learning dependence through shared noise at long horizons |
| Diffusion or GAN scenario generators | Stylized facts only | Defer; no proper-score evidence |
| Factor-copula / factor-structured generator | Data-efficient; matches market structure | Adopt as the long-horizon joint layer |
| Zero-shot TSFMs, LLM forecasters | Negative on returns | Reject as forecasters; optional extraction or macro nowcast only |
| Meta-learning online adapters | Daily A-share only | Reject; use conditioning plus ACI |

## MarketCast already owns most of the machine, but its long-horizon edge is unproven

MarketCast was specified as a probabilistic scenario engine. Every evening it draws 64-1,000 coherent paths for about 500 NSE stocks and reads out return quantiles, volatility, Nifty trend odds and affected sectors, "never buy or sell calls" ([START_HERE](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/00_START_HERE.md)). Decision D-37 extended its horizons to 1, 5, 20, 63, 126 and 252 sessions. **Only 20 and 63 are "primary"** (validated, gated, selected on). 126 and 252 are an "outlook" tier that is always labelled low confidence ([decisions log](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)). **No 84-session horizon exists**: `horizons.py` hard-codes `SHORT = (1, 5, 20)` and `LONG = (63, 126, 252)` ([horizons.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/horizons.py)).

The production candidate is **p5-hybrid**, with 17,349,803 parameters. Its trunk is a 4-layer temporal Transformer over 60 days of 53 feature channels. On top sits an 8-layer processor over a sector fabric:

- stock → 27 industries → 23 sectors → 13 macro sectors → market;
- 16 global nodes;
- top-10 shrunk-correlation peers per stock.

Up, down, across and global edge attentions carry a traded-value significance prior ([fabric.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/graph/fabric.py); [p5_hybrid.yaml](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/configs/model/p5_hybrid.yaml)). A daily FGN generator produces 20-step paths. On a noise-free pass, `HorizonHeads` emit per horizon:

- 11 monotone quantiles;
- a log-variance s_h = 2 ln σ̂ + ln h + δ_h;
- loadings on 8 factors with a common share ρ_h, sampled as g_i = √(1−ρ_i)u_i + √ρ_i f_i and mapped through each stock's quantile function.

Untrained, the heads reduce to an EWMA random walk with equicorrelation 0.3 ([horizon_heads.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/model/horizon_heads.py)). A 27-number long-memory input (12 blocks of 21 sessions, plus 252-session momentum, drawdown and traded share) feeds the stock states ([long_horizon.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/targets/long_horizon.py)).

The results on fold F4 (validation year 2019) are honest and mixed ([compare report](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/compare_p5-hybrid_F4_val.md); [progress log](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md); [calibration report](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/calibration_p5-hybrid-F4-s0_F4_val.md)):

| Measure | h20 | h63 | h126 | Reading |
|---|---|---|---|---|
| Return CRPS vs B0 (EWMA) | −4.06% (p 1.8e-05) | **−0.8% (n.s.)** | **+5.5% (worse)** | Quarter is the only long horizon with any return edge |
| Return CRPS vs B2 (GJR-GARCH) | — | −1.2% | +3.8% (worse) | |
| QLIKE vs B0 | −48% | long horizons −38% to −52% vs B0/B2 | (h252 +14.8% worse than B2) | Volatility is the real skill; edge is cross-sectional, not level |
| Raw / ACI 80% coverage | 0.768 / 0.768 | 0.784 / 0.783 | **0.703 / 0.808** | ACI rescues 126 |
| Volatility level bias (log realised/forecast, B0) | +0.01 | +0.04 | +0.32 | 2019 windows ran into the 2020 crash |

Four pathologies stand out.

1. **Overfitting.** The hybrid's validation metric peaks at **step 1,000**. The train/validation gap widens from 0.034 to 0.138 by step 5,000, and the decline sits in the long joint parts: basket_h63 rises 54%, pinball_h63 rises 10%, and the h63 common share collapses from 0.32 to 0.13.
2. **Excess co-movement.** Simulated co-movement is 0.385 against a realised 0.26, and the realised figure is itself unstable: 0.17 as a mean of per-date estimates, and 0.44 on twelve other dates.
3. **A broken trend head.** Its cross-entropy is 1.14-1.31, above ln 3 = 1.099. A constant prior scores 1.048-1.104.
4. **Thin evidence.** Everything rests on one fold and one seed. About a dozen configurations were judged on the same 2019 year, and Holm correction moves a headline p from 0.0035 to 0.035. The pooled F5-F7 runs that decide the pre-registered D-40 gate are still pending ([audit](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/workforce_audit_2026-12-02.md)).

The data and infrastructure constraints are equally concrete ([raw inventory](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/P0_raw_inventory.md); [README_DATA](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/README_DATA.md); [environment](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/P0_environment.md)):

- **Data coverage.** Data run to **2026-11-13**: NSE cash, delivery and F&O bhavcopies, index closes from 2012, 40 FRED series in their latest-revised form, IIMA factors and monthly NSDL flows.
- **Missing data.** Index-membership history, dividends, shareholding and pledges, results dates, daily flows, consensus, macro vintages and news are all absent (gaps G1-G14). The sector map applies a 2026 snapshot to all history.
- **Survivorship.** Stocks that exit inside a long window are not scored, which biases long outcomes toward survivors.
- **Compute and budget.** The owner's ceiling is **US$290 in total**. Cloud runs cost about US$4-12 each on an L4 or flex T4, and us-central1 L4 capacity is the practical blocker. The local GPU has 8 GB of VRAM. Full-year CPU scoring of the graph model proved infeasible. Git is not installed, so every run logs `nogit`.
- **Operations.** The `live/` package is an empty docstring.

| Requirement for a 63/84/126-session daily-fed model | What exists | Gap |
|---|---|---|
| Horizons 63, 84, 126 | 63 (primary), 126 (outlook) direct heads | 84 absent; tier and gate decisions needed |
| Proven skill | Single-fold CRPS −0.8% at 63 (n.s.) | Pooled F5-F7 gate, confirmation on F4-F7 test years |
| Stable joint dependence | Learned copula ρ collapses; variogram 11% worse | Estimated, regime-aware dependence |
| Slow drivers | Price, volume, F&O, macro | Fundamentals, dividends, flows, pledges, events |
| Honest long outcomes | Exits dropped | Delisting returns (G15) |
| Calibration under drift | ACI lagged by h | Faster scale adaptation and partial-path monitoring |
| Daily operation | Plan P6.1 only | Pipeline, ledger, live scoring |
| Budget fit | US$4-12 per fold-run | Heads-only training on cached embeddings |

## MarketCast-Q decomposes each quarter into a tide, currents and swimmers

### The design stance

MarketCast-Q is not a replacement for p5-hybrid. It reorganises what the hybrid already computes around three findings from the evidence above:

- at 63-126 sessions, dependence and spread carry most of the forecastable information;
- the small number of independent quarters punishes anything learned that could instead be estimated;
- the index is a weighted sum of a common factor, sector factors and a few non-diversifiable heavyweights.

The engine therefore thinks of every stock's next quarter as the sum of three moving parts:

- **The tide.** The broad market factor is forecast by a deliberately tiny, shrunk model.
- **The currents.** Each sector's excess return over the market is forecast from the sector nodes of the existing fabric.
- **The swimmers.** Each stock's own residual is forecast from its characteristics and its trunk embedding.

Factor loadings tie the three together. They are estimated from data like a risk model's, not learned by gradient descent. Each stock's marginal distribution is still produced and scored directly, so the D-40 gates stay valid. The joint distribution is assembled from the same decomposition, so the common share of a stock's variance becomes a derived quantity rather than a free parameter that can collapse.

Each forecast is a set of paths that run from tomorrow to session 126. They pass exactly through calibrated distributions at 20, 63, 84 and 126 sessions. Every sector and index readout is a weighted sum of the same paths.

```
            daily EOD inputs (PIT, available_at <= 15:30 IST)
   stock panel (53+ ch) | sector state | market state | global (t-1 aligned) | calendar
          |                    |              |                 |                 |
  [daily 60-session Transformer] [weekly 52-patch] [monthly 36-patch]   market-state gate (MASTER-style)
          \__________________ fused stock state __________________/
                                   |
      sector-fabric processor (stock<->industry<->sector<->macro<->market, corr, group,
      co-holding, IO, estimated-global edges; noise-free pass)
          |                       |                          |
   STOCK residual heads     SECTOR excess heads        MARKET head (tiny, outside net:
   (quantiles, log RV)      (quantiles, log RV)        shrunk quantile combination + HAR-IV)
          \______________ total marginal per stock: Q_i,h for h in {20,63,84,126} ______/
                                   |
   estimated betas, sector correlation (up/down regimes), stress mixing scalar
   Brownian cross-horizon latents  ->  factor t-copula  ->  x_i,h = Q_i,h(u_i,h)
                                   |
   ECC with 20-step FGN rollout | Brownian bridge between anchors | ensemble (LightGBM, TFT) | ACI
                                   |
   M paths -> price fans, VaR/ES, P(DD), trend odds, sectors, Nifty-like bottom-up index
```

### Inputs and the point-in-time data layer

Every input lives in one bitemporal record with these fields: `company_id` (ISIN[:9], never ticker), `variable`, `period_ref`, `value`, `event_time`, `published_at` (IST), `ingested_at`, `source`, `vintage_id` and `is_revision`. A feature for decision date t may use only records with `published_at ≤ 15:30 IST` on t. This is the project's existing D-11 cutoff ([START_HERE](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/00_START_HERE.md)).

Information published after the close, such as provisional FII/DII flows, participant-wise open interest and NSDL files, therefore enters the next session's features. Moving the cutoff would require owner approval, and losing one day of freshness costs nothing measurable at 63-126 sessions. US data from session t close after India's session t ends, so they are aligned to Indian t+1. Every stale input carries an explicit "age of data" channel and a missingness flag, because quarterly shareholding can be up to about 110 days old when observed ([SEBI LODR timings](https://www.caclubindia.com/articles/quarterly-annually-half-yearly-compliances-under-sebi-lodr-52055.asp)).

Revised macro data is the main leak at this horizon. Revisions change Indian GDP nowcast accuracy materially between first and final releases ([KCL/OBES](https://kclpure.kcl.ac.uk/ws/files/101028693/India_21_07_17.pdf)). IIP is published as a quick estimate and later revised ([PIB](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2122427&reg=48&lang=2)). MarketCast's FRED series are "latest revised numbers, not first releases" ([README_DATA](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/README_DATA.md)).

In version 1, macro information should therefore enter only through **market-priced series that never revise**: yields, FX, crude, credit spreads, equity indices and India VIX. Release dates should enter as calendar covariates: CPI on the 12th at 4 pm and IIP on the 28th at 4 pm ([MOSPI calendar](https://www.mospi.gov.in/uploads/documents/documents/1764846470856-ARC%20updated%20till%20November%202025.pdf)). Revised real-activity series should wait until MarketCast has archived its own vintages. If a nowcast layer is added later, it should follow the RBI's dynamic factor approach and emit a daily latent activity factor with uncertainty, rather than feeding raw sparse series ([RBI WPS 03/2020](https://rbidocs.rbi.org.in/rdocs/Publications/PDFs/WPSN320202AC73A5810774AF581F011FE6C42222F.PDF)).

| Feature family | Representative inputs | Source and cadence | Status | Expected role at 63-126 sessions |
|---|---|---|---|---|
| Stock price path and risk | 12-1, 6-1 and sector-residual momentum; 52-week-high gap; 1-month reversal; β; IVOL; MAX; HAR realised-vol components (5/21/63); downside semivariance; Amihud; turnover; delivery %; F&O basis and OI | NSE bhavcopies, daily | On disk (53 channels) | Residual quantiles (weak), volatility (strong) |
| Long memory | 36 monthly patches of return, vol and drawdown (replacing the 27-number block summary) | Derived | Partly on disk | Momentum and reversal at the right horizon |
| Sector state | Sector momentum, dispersion, breadth, sector RV and average correlation, linked-industry lagged returns | Derived from panel + sector map | Computable | Sector currents, industry momentum |
| Market state | VRP (India VIX² minus 21-day RV), VIX level/change/percentile, Nifty TSMOM 12-1 and 6-1, cross-sectional dispersion, average pairwise correlation, sector Diebold-Yilmaz connectedness, drawdown from peak | Derived; VIX from 2012-07 | Computable | Tide drift (small), tide variance, copula regime |
| Global, t-1 aligned | S&P 500 and Nasdaq 1/3-month returns, US 2y/10y and changes, DXY, USD/INR, Brent in INR, CBOE VIX, credit spreads, Asia equities, metals and agri indices | FRED, daily | On disk | Tide, estimated sector exposures |
| Flows and positioning | NSDL FPI (monthly now), daily FII/DII provisional, FPI-minus-DII absorption, AMFI SIP, NSDL fortnightly sector FPI, FII index-futures long/short ratio, monthly-expiry PCR with a post-2024 break dummy | NSE, NSDL, AMFI | Monthly on disk; rest free to add (G6) | Regime and crowding, not direction |
| Corporate disclosures | Results dates and days-to-results; earnings-announcement-window abnormal return as a PEAD proxy without consensus; QoQ promoter, FII and DII holding change; promoter pledge % and change; bulk/block deals with buyer type; insider trades; dividends and corporate actions; index inclusions | NSE/BSE filings and XBRL, event-timed | Free to add with owner OK (G1, G2, G4, G5, G15) | PEAD, crash risk, free-float weights, group edges |
| Known-future calendar | Sessions to the next RBI MPC, Union Budget, results season, Nifty rebalancing (Mar/Sep), monthly expiry regime, monsoon months; break flags for T+1 (2023-01-27) and SEBI F&O (2024-11-20) | Calendars | Free | Decoder covariates for horizon heads |
| Text (later) | LLM-extracted guidance changes, capex/order wins, regulatory actions, governance flags; 20-60 day tone, tone dispersion, news volume | Exchange filings first, press later | Not built | Slow fundamentals nowcast; extraction only |
| Paid (optional) | As-reported fundamentals history, consensus revisions | Prowess, I/B/E/S-class | Default "no paid data" | Profitability, revisions |

Two practical points make this table cheaper than it looks. First, the **earnings-announcement-window abnormal return** is computable from prices once results dates are known. It is a recognised stand-in for an earnings surprise, so PEAD becomes partly accessible without paid consensus data. Second, the shareholding filings that give promoter pledges also give **promoter-held shares**, which yields free-float weights for index aggregation (G4) at no extra cost.

### The interdependency graph

The existing four-level fabric stays as the backbone. Industry membership alone explains a median 26% of daily variance, and removing the web costs volatility skill. What changes is how edges are chosen, weighted and admitted. The guiding rule comes from both the literature and D-38: **prefer economically grounded, slowly changing edges for structure, use statistical edges as a refreshed overlay, and replace curated guesses with estimates.**

| Edge type | Literature support | Indian data source | Status | Weighting rule in MarketCast-Q |
|---|---|---|---|---|
| Stock ↔ industry ↔ sector ↔ macro sector ↔ market | Industry momentum; FinGAT/HIST hierarchies | Sector map (snapshot; G3 history missing) | Built | Existing significance prior (traded-value share) |
| Long-window correlation peers | THGNN, MTGNN; noisy and regime-dependent | 104-week weekly-return correlation, shrunk to sector-pair mean | Built at 120-day daily | Separate long-horizon peer set refreshed monthly; positive and negative edge types |
| Estimated global → sector exposure | Rapach-Strauss-Zhou US lead; D-38 finds only 2 of 46 curated edges supported | Rolling shrunk regression of sector excess returns on t-1 global returns | Curated, unreviewed | Replace `edges_global.yaml` with edges whose shrunk t exceeds a pre-set bar, refreshed quarterly |
| Promoter-group hypernode | Lower synchronicity in calm; Adani contagion | Promoter entities in shareholding filings | Not built | One hypernode per group; per-edge down-gate (D-38 machinery) scaled by group drawdown and pledge share |
| Group → lender | Adani spillover to banks and LIC | Disclosed exposures (sparse) | Not built | Stress-only edge, zero weight in calm regimes |
| Mutual-fund co-holding | Antón-Polk; proxy for Ali-Hirshleifer co-coverage | AMFI monthly scheme portfolios | Not built | Cosine similarity of holder vectors, top-k, refreshed monthly with the disclosure lag |
| Input-output sector → sector, directed downstream | Acemoglu et al.; Menzly-Ozbas; Barrot-Sauvagnat | MoSPI supply-use tables (US IO as fallback, per Rosenfeld) | Not built | Static Leontief weights; upstream sectors' lagged 1- and 3-month returns as features |
| Heavyweight granular node | Gabaix granular residual | Top-10 constituents' idiosyncratic returns | Not built | Feeds the market node; captures non-diversifiable heavyweight shocks |
| Supplier → customer (top 100) | Cohen-Frazzini (weak when value-weighted) | Annual reports; "likely unobtainable for most names" | Not built | Lowest priority |

Two structural refinements matter more than any single edge.

First, **attention biases become regime-specific**. Each relation type gets separate learned biases for down-market and up-market states, defined by the sign of the trailing 21-session market return and a VIX tercile. That is the graph-level expression of Longin-Solnik asymmetry.

Second, the D-38 edge features (`N_EDGE_FEAT = 9`, currently off) are switched on only for quantified traits: revenue or purchase share where known, holder-vector similarity, promoter-holding gap, pledge level and dividend consistency. That matches the owner's "quantified traits only" rule ([future directions](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/10_FUTURE_DIRECTIONS.md)).

Admission is strict and the same for every edge type. An edge type stays only if it improves **QLIKE and the variogram score** on identical cells, held-in and held-out, without worsening CRPS. Median-return gains from edges are not expected and should not be the criterion. The literature's linked-firm alphas are one-month effects, and MarketCast found no stable sector lead-lag. Lead-lag edges remain at the bottom of the list.

### The temporal encoder

The current encoder sees 60 daily sessions plus a 27-number summary. That suits volatility clustering and reversal, but it is myopic for 63-126 session outcomes, which depend on 3-12 month momentum, 52-week position and slow volatility regimes. MarketCast-Q keeps the 60-session daily Transformer unchanged as the fine stream and adds two coarse streams.

- **Weekly stream.** 52 weekly patches of 5 sessions each.
- **Monthly stream.** 36 monthly patches of 21 sessions each. It replaces the hand-built 12-block summary.

Each patch is embedded from σ-scaled returns, log realised variance, drawdown, turnover and delivery share. The coarse streams follow the PatchTST recipe: channel-independent patch tokens and a model shared across all stocks, so that every stock-date trains the same temporal weights. Inputs are normalised per instance. MarketCast already does this implicitly by scaling returns with σ̂ and clipping inputs but never targets. Each coarse stream is a 2-layer, 4-head Transformer at d = 128. Together they add roughly 1-2 million parameters, which keeps the model inside the "5-15 M" plan and the 8 GB local card ([START_HERE](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/00_START_HERE.md); [environment](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/P0_environment.md)).

The three streams fuse through a gated residual layer in the style of TFT variable selection. A **market-state gate** copied from MASTER then rescales the fused stock state before the processor. It takes a vector of about a dozen market-state features (VRP, VIX percentile, TSMOM, dispersion, average correlation, connectedness, drawdown, FPI-minus-DII absorption) and outputs sigmoid gates per channel. This gives the processor a cheap, interpretable regime conditioner without hard regime labels, which would be a look-ahead trap if identified in-sample.

**Known-future covariates** do not enter the encoder. They go straight into the horizon heads as a per-horizon summary of what is scheduled inside the window: the number of expected results announcements, MPC meetings, Budget presence and index rebalance dates. This is the TFT and TiDE decoder pattern.

### Horizon heads for 63, 84 and 126 sessions

All heads are direct: they predict the distribution of the h-session outcome from one noise-free pass, with no compounding of daily steps. The targets are the existing ones: Z_{i,t,h} = L_{i,t,h}/(σ̂_{i,t}√h) for returns, and the h-window realised variance (overnight² plus Garman-Klass) for volatility ([long_horizon.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/targets/long_horizon.py)). Instead of four independent heads, each component is **one head conditioned on a horizon embedding** built from √h, ln h and the window's calendar summary. The 84-session forecast therefore borrows strength from 63 and 126 and is essentially an interpolation with its own calibration. Variance increments are parameterised through softplus so that forecast total variance is non-decreasing in h.

**The market head (the tide)** sits outside the neural network on purpose. Its target is the σ-scaled log return of the MC500 market factor, weighted by free float when G4 lands and by the 60-day median traded-value share until then. Its median and quantile shifts come from an equal-weighted combination of univariate quantile regressions in the Rapach-Strauss-Zhou style. The candidate predictors are VRP, Nifty TSMOM, lagged US returns, Brent in INR, USD/INR, the US 10-year change, a term spread from the FRED India rates, FPI flows, dispersion, connectedness and drawdown. Each coefficient is sign-restricted in the Campbell-Thompson style and zeroed when its sign is wrong. The combined quantiles are then shrunk toward the B0 EWMA quantiles with a weight w_h chosen on pooled validation. Expect w_h to be small.

The tide's variance part is a HAR-IV-style regression of log realised variance on 5/21/63-session RV, India VIX² and a long-run mean anchor. The anchor is what should shrink the +0.32 level bias observed at 126 sessions. With roughly fifty parameters per horizon, the market head respects the fact that MarketCast has perhaps 44-70 independent quarters. It is directly testable against the historical mean with Clark-West-style tests.

**The sector heads (the currents)** read the 23 sector nodes of the processor. They output quantiles of each sector's σ-scaled excess return over the market, plus its log realised variance. Sector medians are constrained to a traded-value-weighted sum of approximately zero, so the currents carry relative information and the tide alone carries market drift. Inputs that matter here are industry momentum, linked-industry lagged returns, estimated global exposures, sector dispersion and, later, sector FPI flows.

**The stock residual heads (the swimmers)** read each stock's fused state. They output quantiles and log variance of the residual after the tide and current. Characteristic inputs are rank-normalised cross-sectionally each date, as in Gu-Kelly-Xiu. The residual median passes through a **bounded shrink factor λ_h ∈ [0, 1] initialised at zero**, in the spirit of "UNTRAINED = THE BASELINE". It is cross-sectionally demeaned, so a stock can only be forecast to beat its sector, never to lift the market.

**Each stock's total marginal**, the object scored by D-40, is assembled as follows.

- **Location.** β̂_i μ_M + γ̂_i μ_S + λ_h μ_ε.
- **Variance.** β̂_i² σ_M² + γ̂_i² σ_S² + σ_ε², expressed in the existing log-variance form s_h = 2 ln σ̂ + ln h + δ_h.
- **Shape.** A learned skew and Tukey-h tail parameter per horizon, conditioned on the regime gate.

The output is the existing 11-quantile monotone grid (0.01-0.99), plus a small, L2-penalised direct correction to absorb what the decomposition misses. Loadings β̂_i come from 104 weeks of weekly returns, shrunk toward the sector average in proportion to their standard error and refreshed weekly. Loadings γ̂_i on the own sector are estimated the same way. Neither is learned by gradient descent. They behave like a risk model's exposures, which is precisely the role the M6 organisers credit with turning forecasts into decisions ([Makridakis et al.](https://ideas.repec.org/a/eee/intfor/v41y2025i4p1315-1354.html)).

**The volatility readout** is the same decomposition evaluated on variances, with QLIKE as its loss. **Trend and drawdown odds are not heads at all.** The learned trend head, which is worse than a constant prior, is retired. Up, sideways and down odds come from paths using the existing ±0.5σ_{t,h} rule, and drawdown probabilities come from bridged paths. This is the project's own pending proposal ([future directions](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/10_FUTURE_DIRECTIONS.md)).

### The generative scenario layer and joint dependence

The scenario layer turns calibrated marginals into coherent multi-horizon paths. It does so without asking the network to learn dependence it cannot see often enough. For each path m it draws a small set of latent Gaussian processes:

- one for the tide;
- one for each of the 23 sector currents;
- one for each stock's residual.

**Cross-horizon coupling.** Each latent is sampled on the horizon grid {20, 63, 84, 126} with Brownian covariance, corr(W_h, W_h′) = √(min(h,h′)/max(h,h′)). That gives about 0.87 between 63 and 84, 0.71 between 63 and 126, and 0.82 between 84 and 126. A path that is in its 10th percentile at 63 sessions therefore tends to stay weak at 84 and 126, as real price paths do, rather than being redrawn independently at each horizon.

**Sector co-movement.** Sector latents use a sector correlation matrix estimated from trailing sector excess returns with Ledoit-Wolf-style shrinkage. Two versions are kept: a down-state matrix estimated on weeks when the market fell, and an up-state matrix. The matrix applied in a path is chosen by the sign and depth of that path's tide draw. A deep-red tide scenario therefore comes with tighter sector co-movement, which is Longin-Solnik asymmetry built in.

**Joint tails.** A shared stress scalar per path, drawn from a chi-square mixing distribution, multiplies all latents. That converts the Gaussian factor copula into a factor t-copula with joint tail dependence. It leaves every marginal untouched, because the marginals are imposed afterwards by quantile mapping.

**From latents to stock draws.** For stock i at horizon h, the composite latent is (β̂_i σ_M W_M + γ̂_i σ_S W_S + σ_ε W_ε) normalised to unit variance. It is mapped to a uniform, then through the stock's own calibrated quantile function: x_i,h = Q_i,h(u_i,h). The **common share of each stock's variance is therefore (β̂²σ_M² + γ̂²σ_S²)/σ_i²**. It is computed from estimated loadings and forecast factor variances, so the training dynamics that drove the hybrid's h63 common share from 0.32 to 0.13 no longer exist.

**Tide consistency.** The tide itself is drawn as M_m,h = Q_M,h(Φ(W_M)) from the market head. The same W_M that sets the tide's percentile pulls every stock toward its own lower or upper quantiles, in proportion to its systematic share.

**Joining the short and long horizons.** For horizons up to 20 sessions, the existing FGN daily rollout continues to provide paths. Ensemble copula coupling already couples direct marginals to rollout ranks at h ≤ 20 ([horizon_heads.py](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/src/marketcast/model/horizon_heads.py)). MarketCast-Q joins the two regimes by setting each path's 20-session latent from the rollout rank and drawing the 63, 84 and 126 latents as Brownian increments conditional on it. Every path is then one continuous story from session 1 to session 126.

**Daily values inside each window** come from a Brownian bridge in σ-scaled log space between the anchors. Time is stretched by the forecast variance term structure, so a high-volatility first month gets more of the path's wiggle. Intra-window drawdown probabilities and **price fans** follow directly: price_{t+k} = close_t × exp(σ̂ √k · Z_k) at the median, 10-90% and 5% tails. The existing path monitor (no more than 0.1% of paths with a cumulative move above 60% in 20 days) gets horizon-scaled analogues ([architecture](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/04_MODEL_ARCHITECTURE.md)).

**Sector and index readouts are bottom-up.** A sector path is the weighted sum of its constituents' simple returns on the same path. A Nifty-like index is the free-float-weighted sum of its current constituents. MarketCast's reports describe both as "most-affected sectors" and "market trend". Because heavyweights' residual shocks do not diversify away, the bottom-up index distribution is slightly wider than the tide. That gap is the granular residual Gabaix describes, and it is reported as a diagnostic rather than reconciled away.

**Epistemic uncertainty and calibration.** Three sources are combined by quantile averaging (Vincentization): five cheap seed and subsample-offset replicas of the heads, the LightGBM-long quantile model (B5), and the TFT-long model (B6). Their weights come from pooled-validation CRPS, shrunk halfway toward equal weights. Their disagreement is logged and added as variance inflation, mirroring FGN's use of an ensemble for epistemic spread. Adaptive conformal inference, lagged by h, then corrects coverage per horizon, separately for calm and stressed slices. At 126 sessions it lifts 80% coverage from a raw 0.70 to about 0.81 ([calibration report](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/calibration_p5-hybrid-F4-s0_F4_val.md)).

**Product outputs.** All readouts come from the same M paths: quantiles, VaR/ES at 95/99, P(drawdown ≥ 5%/10%), trend odds, sectors most exposed and swing calls. Swing calls are issued only when p ≥ 0.5 and at least 20 similar past calls hit 45% or better. The explanation layer may only restate JSON numbers ([product spec](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/01_PRODUCT_SPEC.md)).

### The daily and real-time update loop

Being "fed daily" at a 3-6 month horizon means that **the conditioning information moves every day while the parameters move rarely**. Realised labels for a 126-session forecast arrive half a year late, so daily refitting on them is impossible without leakage. With heavily overlapping labels, each extra day of refitting adds almost no new information and mainly adds noise and forecast turnover. The real-time nowcasting literature reaches the same split: update the conditioning layer as data arrive, and handle revisions and vintages explicitly ([Bank of England](https://www.bankofengland.co.uk/-/media/boe/files/working-paper/2018/uncertain-kingdom-nowcasting-gdp-and-its-revisions.pdf)). Tomorrow's forecast differs from today's because σ̂, the regime gate, the market state and the latest filings changed. The model did not relearn the world overnight. The schedule below implements the existing P6.1 plan ([build plan](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/06_BUILD_PLAN.md)).

| When (IST) | Step | Detail |
|---|---|---|
| 15:30 | Cutoff | Close prices define day t. Anything published later is stamped for t+1 features |
| ~17:00-19:00 | Publications land | Bhavcopies, delivery, F&O, provisional FII/DII, participant OI, bulk/block deals, filings; NSDL with T+1 dating |
| 20:30 | Pipeline starts | Download, validate, PIT-stamp with sha256, rebuild today's rows; never edit raw |
| ~21:00 | Features | Update daily, weekly and monthly patches, market-state vector, sector state; t-1 US data |
| ~21:15 | Forward pass | One noise-free trunk pass for one date, then heads, betas and copula sampling (1,000 paths × 500 stocks × 4 anchors: seconds), plus 64-scenario FGN rollout for h ≤ 20 |
| ~22:00 | Calibrate and read out | ACI update from forecasts whose outcomes matured today (lag h); price fans, sectors, index; partial-path monitor |
| before 09:15 next day | Freeze | Ledger row with input hashes, model version and forecast file hash |
| Weekly (Friday) | Slow estimates | Re-estimate betas, sector up/down correlation matrices and long-window correlation peers |
| Monthly | Small refits | Market head, LightGBM-long, co-holding edges after AMFI release, global-exposure screen |
| Quarterly | Head refit | Heads-only refit on cached embeddings (the planned S5 rolling refit); pledge and shareholding edges after the 21-day filing lag |
| Annually | Trunk refit | New fold appended; vault touched once per model version |
| Event days | Provisional re-conditioning | RBI MPC, Union Budget, heavyweight results: optional post-event rerun, flagged provisional, never scored |

This loop has two features that matter for a long-horizon product.

**Partial-path monitoring.** Every forecast is a full path distribution, so on any later day d < h the realised cumulative return to d can be located inside that forecast's bridged distribution at d. That gives a PIT value months before the 126-session outcome arrives. It is not a proper score for the final target, but it is an early alarm that the fan is drifting away from reality. It answers a real gap: the G6 live criterion ("≥ 3 months of live forecasts") would otherwise cover at most one 63-session outcome window and no 126-session ones.

**A pre-registered fallback.** If the rolling 12-month CRPS skill over B0 at a matured horizon turns negative, the shrink weights on the market head and the residual median move automatically toward zero. The product then degrades gracefully into a calibrated EWMA-plus-copula engine instead of quietly overfitting a dead regime.

Compute is not the problem it was for full-year scoring. A 32-scenario rollout took 261 s on a shared CPU ([progress log](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)). A single nightly date needs one noise-free trunk pass, cheap copula sampling and a short rollout, which fits comfortably on the local GPU or CPU before 09:15. Intraday tick data adds cost without value at this horizon ([NSE pricing](https://nsearchives.nseindia.com//web/mediaattachment/2026-03/NSE_Pricing_file_-_Domestic_clients_20260309171343.pdf)). End-of-day batch is the right latency.

### Training losses and schedule

Training is staged to spend learning capacity only where data are abundant.

- **Stage 0: cache embeddings.** Cache the trunk's per-date stock and sector embeddings for each fold. Each fold's trunk is trained only on that fold's training years, which avoids the F1-F3 leak noted for the p4-gen4 initialisation. MC500 at d = 256 in fp16 is about 1.4 GB per fold.
- **Stage 1: closed-form estimates.** Estimate loadings, sector correlation matrices and stress-mixing parameters.
- **Stage 2: market head.** Fit it with closed-form quantile regressions.
- **Stage 3: neural heads.** Train the sector and stock residual heads on the cached embeddings, on the local 8 GB GPU or even CPU. This costs essentially nothing and allows many seeds.
- **Stage 4: ensemble and calibration.** Fit ensemble weights and conformal parameters on validation.
- **Stage 5 (optional): joint fine-tune.** Fine-tune trunk and heads together at low learning rate, using the existing `freeze_short_steps` warm start.

Two sampling rules attack the overfitting signature directly:

- **Training anchors are subsampled every 21 sessions, with a random offset each epoch.** Each mini-batch then holds nearly non-overlapping windows while every date is still eventually seen. This is the "subsampled targets every 21 rows" test proposed in ladder B1.
- **Early stopping uses the pre-registered pooled validation years, never a single year.**

| Loss term | Target | Weight | Purpose |
|---|---|---|---|
| Pinball over 11 quantiles (≈ CRPS) | Total Z_{i,h} | LOSS_WEIGHT[h]/√(h/20) × √(turnover) capped at 5. Existing 63 → 1.0 and 126 → 0.5; **84 → 0.75 proposed** (owner decision) | The gated marginal |
| Market-relative CRPS | Stock residual | 0.5 | Cross-sectional ranking information (D-31 lineage) |
| QLIKE | Stock, sector and market log RV per horizon | 1.0 | The main skill source |
| Sector pinball | Sector excess Z | 0.5 | Currents |
| Basket energy score | 8 random 32-stock baskets + 23-sector vector, sampled through the copula | 0.25 | Disciplines marginal scales so that sampled aggregates are right |
| Variogram score (p = 0.5) | Stock cross-section | 0.1, plus a hard monitor | Directly penalises wrong dependence |
| Median shrinkage | Residual medians | L2 toward 0, tuned on validation | Campbell-Thompson-style restraint |
| Cross-horizon smoothness | δ_h and quantile parameters along √h | Small L2 on second differences | Makes 84 an honest interpolation |
| Tail regulariser | Tukey-h per horizon | Prior at 0.12 (D-34) | Fat tails without explosions |

Dependence parameters do not appear in any gradient. They are estimated, and the energy and variogram scores act on them only through monitoring and pre-registered re-estimation choices, such as window length and shrinkage intensity.

### Evaluation protocol

MarketCast's harness is already stricter than most of the literature: walk-forward folds, purge and embargo, a sealed 2026 vault, 231 held-out companies excluded from every fit, Holm-adjusted DM tests and a pre-registered gate. MarketCast-Q extends it rather than replacing it.

**Folds and holdouts.** The decision data for 63 remain the pooled F5-F7 validation years (2020-2022) under D-40, with confirmation on pooled F4-F7 test years ([decisions log](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md)). For 84, the D-37 rule for h > 63 applies: a target (t, h) is usable only if t + h ≤ next split start − E, and the long test year is the validation year + 2.

**A new D-41 gate, written before any 84-session result is seen.** It would treat 84 as a provisional primary horizon with three tests:

- QLIKE below B2;
- raw or ACI 80% coverage within 0.76-0.84;
- return CRPS below B0 and B2 with Holm-adjusted p < 0.05, reported but not gating until it has passed once on confirmation data.

126 stays outlook: reported with raw and ACI coverage, never selected on. Changing a tier or gate needs the owner's explicit approval under the escalation rules ([START_HERE](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/00_START_HERE.md)).

**Statistics.** Score differences are averaged across the cross-section per date before testing. Diebold-Mariano tests use HAC standard errors with lag at least h−1, and Holm adjusts across horizons and baselines. The market head is tested against B0 with a nested-model test of the Clark-West type. Variants are compared with a model confidence set. VaR (Kupiec, Christoffersen) and trend Brier scores use non-overlapping every-h-th-date subsamples or monthly block bootstrap, because overlapping labels shrink the effective sample to about 1/h of the row count ([evaluation harness](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/05_EVALUATION_HARNESS.md)). Every result reports its effective n.

**Slices.** Every headline is reported:

- in calm versus stressed regimes;
- for held-in versus held-out companies, and large, mid and small caps;
- before versus after T+1 (2023-01-27) and the SEBI F&O changes (2024-11-20);
- for the 2020 crash;
- for the January-March 2023 Adani window, the natural test of group edges.

Each result also carries the survivorship `exit_share` until delisting returns are ingested.

**Baselines.** The baseline set grows to include the missing B3 DCC-GARCH, which the original G4 requires. It also adds a B4 factor model built from IIMA factors plus sector factors. B4 is the decisive ablation: it is MarketCast-Q's decomposition with no neural network, so it shows whether the trunk adds anything at long horizons. A B7 historical-mean-plus-momentum quantile model and a HAR-IV volatility benchmark complete the set.

**Selection bias and economic value.** A trial ledger counts every configuration tried, feeding deflated-Sharpe and probability-of-backtest-overfitting checks ([Bailey & López de Prado](https://papers.ssrn.com/abstract=2460551); [PBO](https://papers.ssrn.com/abstract=2326253)). Economic value is judged by the original criterion 4: a risk-targeted portfolio with lower drawdowns after costs. Rank ICs are always shown next to a sign-randomised null, because a trivial rule can produce an impressive RankIC ([Upadhyay](https://arxiv.org/abs/2611.12141)).

**The vault.** Its limits at long horizons should be stated plainly. With data to November 2026, 126-session outcomes exist only for decision dates up to about May 2026, which is less than one independent half-year. The vault can confirm 63-session calibration and volatility skill. At 126 it can offer at best a weak coverage check.

### Realistic accuracy expectations

The numbers below are targets an honest version of MarketCast-Q could reach. They are not promises. They come from the literature's ceilings and MarketCast's own F4 results, and any result far above them should be treated as a leak until proven otherwise.

| Quantity | 63 sessions | 84 sessions | 126 sessions | Basis |
|---|---|---|---|---|
| Per-stock return CRPS vs B0 | −1% to −3% | −0.5% to −2% | 0% to −1% (today +5.5%) | Hybrid −0.8% n.s. at 63; monthly stock R² ~0.4% (GKX) |
| Market-factor return CRPS vs B0 | 0% to −2% | 0% to −1.5% | ≈ 0% | GWZ 2024; quarterly combination R² ~3.6% (RSZ 2010); Nifty 500 ERP hard to beat (IIMB) |
| Market return out-of-sample R² (non-overlapping) | 1-4% at best | similar or lower | ≈ 0 | Above 10% signals a leak |
| Cross-sectional rank IC of residual medians | ~0.02-0.06 | ~0.02-0.05 | ~0.01-0.04 | Inferred from GKX monthly R²; not a published statistic |
| Volatility QLIKE vs B0 | −20% to −45% | −20% to −40% | −15% to −35%, with level-bias risk | Long-horizon QLIKE −38% to −52% vs B0/B2 today; level bias +0.32 at 126 |
| 80% band coverage | 0.76-0.84, raw or ACI | 0.76-0.84 with ACI | 0.76-0.84 with ACI only (raw ~0.70) | Calibration report |
| Directional hit rate (up/side/down) | ≈ base rate; at most a few points of Brier skill | same | same | Markets rise in about 55-60% of 3-6 month windows; 95% CI ±11-16 pp |
| P(drawdown ≥ 10%) | Positive but small Brier skill, from volatility conditioning | same | same | Volatility predictability |
| Joint (energy, variogram) | Energy ≤ B0; variogram within a few % of B0 | same | reported only | Variogram 11.1% worse than B0 at h20 today |

**The headline is unglamorous and robust.** MarketCast-Q should deliver calibrated quarter-to-half-year ranges, materially better volatility and risk forecasts than EWMA or GARCH, coherent sector and index scenarios, and a faint, cost-sensitive ranking tilt. That last element is consistent with the spec's honest expectation of "little skill in the median; value in spread, skew, tails" ([product spec](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/dev_plan/01_PRODUCT_SPEC.md)). It should not be expected to call the direction of the Nifty three or six months out. Under SEBI rules it must not publish stock-specific views until the owner has legal advice.

## A ten-step build path fits inside the remaining budget

The order below front-loads steps that are cheap, decide whether the project has a long-horizon edge at all, or remove known failure modes. Data acquisition and trunk retraining come later because they are expensive and need owner approval. Cloud costs use the logged rates of about US$4-12 per fold-run, or US$0.73 an hour on flex T4 ([progress log](file:///C:/Users/PC/OneDrive/Desktop/Market%20Cast/reports/progress_log.md)).

| # | Step | What changes | Approx. cost | Exit criterion |
|---|---|---|---|---|
| 1 | Close D-40 and fix hygiene | Finish pooled F5-F7 hybrid runs; install git; extend data past 2026-11-13; reproducible job bundles | ~US$22 (three flex-T4 runs, already planned) | A G1-G4 gate report at 20/63 exists |
| 2 | Add the 84-session horizon | `horizons.py`, purge limits, long-test layout, loss weight, B0/B1/B2 at 84; pre-register D-41 before any result | US$0 (CPU) | Owner-approved tier and gate written into the decisions log |
| 3 | Complete baselines | B3 DCC, B4 IIMA-plus-sector factor model, B7 momentum quantile, HAR-IV, market head as a stand-alone baseline | US$0 (CPU) | Long scorecard at 63/84/126 on pooled folds |
| 4 | Build MarketCast-Q heads | Cache embeddings; tide/current/swimmer heads; estimated betas and up/down sector correlations; Brownian cross-horizon t-copula; 21-session anchor subsampling; retire the trend head | US$0-16 (local GPU; cloud only to cache embeddings if needed) | No validation decay after step 1,000; basket_h63 stable; variogram within 3% of B0 at 20/63 |
| 5 | Ensemble and calibration | Vincentized hybrid + LightGBM-long + TFT-long; ACI per horizon and slice; variance inflation from disagreement | US$0 | 80% coverage within 0.76-0.84 at 63/84 (ACI) |
| 6 | Nightly loop | `live/` pipeline, ledger, live scoring, partial-path monitor, pre-registered fallback | US$0 | 20 consecutive sessions frozen before 09:15; G6 clock starts (first 63-session outcomes mature about March 2027) |
| 7 | Free point-in-time data | Delisting and exit returns (G15), dividends (G2), results dates (G5) and announcement-window returns, shareholding and pledges (G4) with free-float weights, daily FII/DII (G6), participant OI, AMFI holdings, bulk/block deals; each download owner-approved | US$0 data; engineering time | Each feature family kept only if it wins its ablation, held-in and held-out |
| 8 | Graph upgrades | Group hypernodes with stress gates, co-holding edges, IO sector edges, estimated global exposures replacing curated ones, granular heavyweight node, regime-specific edge biases | ~US$30-50 (one trunk retrain × 4 fast folds) | QLIKE and variogram improve on identical cells |
| 9 | Multi-resolution encoder | Weekly and monthly patch streams, market-state gate, known-future calendar covariates; trained in the same retrain as step 8 | Included in step 8 | CRPS at 63/84 at least matches step 4; no loss at 1-20 |
| 10 | Text extraction and the vault | PIT-frozen LLM extraction of events and guidance into features (no LLM touches numbers); one-shot vault evaluation per model version | Small API cost if any (owner approval) | Vault report published internally, once |

The total cloud spend for steps 1-9 is roughly **US$60-120**. That leaves a margin inside the US$290 ceiling for a second seed on the final configuration. Steps 2 to 6 are nearly free, because heads-only training on cached embeddings moves the expensive part of the work off the cloud. That reorganisation is the single most important budget decision.

Steps 7 and 8 are where any genuine drift skill would have to come from. The literature's 3-6 month predictors include earnings drift, pledges, revisions, ownership and free-float-weighted aggregation, and they all live in filings, not prices. If MarketCast ever earns a significant 84- or 126-session return edge, it will probably be because of step 7, not step 9.

## Conclusion

The research reframes the problem. Forecasting the Indian market three to six months ahead is mostly not a prediction problem. It is a problem of **estimating dependence and maintaining calibration** in a market whose independent history contains only a few dozen quarters. Seen that way, MarketCast's two chronic failures, excess simulated co-movement and the collapse of the long-horizon common share, are the same mistake. A network was asked to learn from marginal losses a quantity that a risk model estimates directly, and that the variogram score exposes when it is wrong. Moving dependence out of the gradient, into estimated loadings, regime-specific sector correlations and a Brownian cross-horizon copula, fixes both and costs almost nothing. It also makes the 84-session horizon cheap: an interpolation with its own calibration, not a new model.

The second implication concerns where effort should go. The 17-million-parameter trunk has earned its keep on volatility, and that is the product's real value at long horizons. More architecture will not unlock return skill at 63-126 sessions. The free, point-in-time corporate filings that the project has not yet ingested might: results dates, pledges, dividends, delistings and ownership. Daily feeding keeps the fan honest by moving its conditioning every evening. The decisive work is slower: an honest ledger, a pre-registered gate for 84, and enough patience to let the first quarter-ahead forecasts mature before claiming anything about them.
