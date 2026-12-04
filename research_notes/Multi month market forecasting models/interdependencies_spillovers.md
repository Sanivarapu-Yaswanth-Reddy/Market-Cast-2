# Interdependencies Between Stocks, Sectors and the Market: Spillovers, Lead-Lag and Network Propagation

Scope note: research run 2026-12-02, about 20 tool calls (web search only, no full-text PDF reads). Headline numbers come from abstracts, author summaries and repository records. Where a number could not be verified in this session it is listed under Gaps, not stated as fact. Horizon note: almost all of the classic economic-link anomalies are measured with **1-month holding periods**. Evidence at 3-6 months is thin and has to be inferred (see Inferences).

## 1. Economic-link return predictability (customer-supplier, industry lead-lag, conglomerates, analyst coverage, technology, common ownership, business groups)

### Takeaway
Linked-firm return predictability is among the best-documented cross-sectional effects, with long-short alphas of about 0.7-1.7% per month. Ali & Hirshleifer (2020) show that shared analyst coverage largely subsumes the industry, customer, supplier, segment and technology versions, which makes analyst co-coverage the single most efficient edge set to build. Two caveats: the effects are short-horizon (one month), and recent replications find customer momentum much weaker when portfolios are value-weighted.

### Cited Findings
- **Cohen & Frazzini (2008, JF 63(4):1977-2011), "Economic Links and Predictable Returns":** buying or selling suppliers on their major customers' prior-month returns ("customer momentum") earns a long-short alpha of more than 150 bp per month, about 1.55% per month. The result holds after controlling for the 3-factor model, liquidity, own momentum, industry momentum, within-industry lead-lag and cross-industry momentum. The proposed mechanism is investor limited attention. — [AQR summary](https://www.aqr.com/insights/research/journal-article/economic-links-and-predictable-returns); [RePEc](https://ideas.repec.org/a/bla/jfinan/v63y2008i4p1977-2011.html)
- **Replication challenge:** a 2023 arXiv paper finds that value-weighted customer-momentum long-short returns are not significantly different from zero. It attributes much of the effect to the big-to-small-stock lead-lag, and calls the evidence for limited attention "mixed". — [arXiv 2301.11394](https://ar5iv.labs.arxiv.org/html/2301.11394)
- **Menzly & Ozbas (2010, JF 65(4):1555-1580):** stocks in economically related supplier and customer *industries* (defined by input-output links) cross-predict each other's returns. The cross-predictability weakens as the number of investors following those industries rises, which fits a market-segmentation, slow-diffusion explanation. — [RePEc](https://ideas.repec.org/a/bla/jfinan/v65y2010i4p1555-1580.html)
- **International extension:** in Rosenfeld's study of 22 developed markets, customer-industry returns lead supplier-industry returns, and US input-output accounts can stand in for industry links in other countries. Wang & Zhang (2023) find that cross-predictability falls with a country's financial sophistication and size. — [vLex summary](https://international.vlex.com/vid/the-crosspredictability-of-industry-1049447312); [RePEc RIBAF 2020](https://ideas.repec.org/a/eee/riibaf/v54y2020ics0275531920302129.html)
- **Hou (2007, RFS 20(4):1113-1138):** the lead-lag from big to small firms is mainly an *intra-industry* effect. It is driven by sluggish adjustment to *negative* news and is stronger in small, less competitive and neglected industries. — [RePEc](https://ideas.repec.org/a/oup/rfinst/v20y2007i4p1113-1138.html)
- **Cen et al. (2013, Management Science):** challenge part of the intra-industry story. Industry leaders often have segments in other industries while small firms are pure plays, so some of the "diffusion" may be spurious. — [RePEc](https://ideas.repec.org/a/inm/ormnsc/v59y2013i11p2566-2585.html)
- **Cohen & Lou (2012, JFE 104(2):383-400), "Complicated Firms":** a pseudo-conglomerate portfolio built from easy-to-analyse single-segment firms predicts the later returns of complex multi-segment conglomerates. — [RePEc](https://ideas.repec.org/a/eee/jfinec/v104y2012i2p383-400.html); [FMG WP](https://www.fmg.ac.uk/sites/default/files/publications/DP683.pdf)
- **Ali & Hirshleifer (2020, JFE 136(3):649-675), "Shared Analyst Coverage":** a connected-firm momentum factor, with links defined by shared sell-side coverage, earns a monthly alpha of **1.68% (t = 9.67)**. After controlling for it, the alphas of industry, geographic, customer, customer/supplier-industry, single-to-multi-segment and technology momentum factors become insignificant or negative. Effects are stronger for complex and indirect links. — [NBER w25201](https://www.nber.org/papers/w25201); [RePEc](https://econpapers.repec.org/RePEc:eee:jfinec:v:136:y:2020:i:3:p:649-675)
- **Lee, Sun, Wang & Zhang (2019, JFE 132(3):76-96), "Technological Links":** returns of firms that are close in patent space predict the focal firm's returns. The equal-weighted decile long-short earns **117 bp per month (t = 5.47), about 14% a year**. The value-weighted version earns **69 bp per month (t = 3.19)**. The effect is distinct from industry momentum and stronger where attention is low and arbitrage is hard. — [RePEc](https://ideas.repec.org/a/eee/jfinec/v132y2019i3p76-96.html); [Alpha Architect](https://alphaarchitect.com/2019/09/technological-links-and-predictable-returns/)
- **Antón & Polk (2014, JF 69(3):1099-1127), "Connected Stocks":** common active mutual-fund ownership predicts higher future return covariance after controlling for industry, size, B/M, momentum and common analyst coverage. The 2003 fund-scandal natural experiment points to causality. Buying connected stocks whose partners have recently fallen, and selling those whose partners have recently risen, earns **more than 9% a year**. — [LSE PDF](https://personal.lse.ac.uk/polk/research/ConnectedStocks.pdf); [RePEc](https://econpapers.repec.org/RePEc:bla:jfinan:v:69:y:2014:i:3:p:1099-1127)
- **Business groups (India):** Mishra & Dhole (2015, Emerging Markets Finance & Trade) find that Indian stock-price synchronicity is *negatively* associated with business-group affiliation. — [RePEc](https://ideas.repec.org/a/mes/emfitr/v51y2015i5p893-903.html)
- An IIMB dissertation reports that Indian group-affiliated firms carry less systematic risk and are valued more than comparable standalone firms. — [IIMB abstract](https://repository.iimb.ac.in/bitstream/123456789/5996/2/DIS_IIMB_FPM_P14_02_E38571_72_FC_Abstract.pdf)
- **Adani-Hindenburg (Jan 2023) as a group-contagion case:** group stocks fell up to 20% in a day. Global funds pulled a net USD 784m from Indian shares on the first two trading days. Contagion fears hit bank stocks and LIC, the group's lenders and holders. — [Al Jazeera](https://www.aljazeera.com/economy/2023/1/25/hindenburg-shorts-indias-adani-citing-debt-accounting-concerns); [BNN Bloomberg](https://www.bnnbloomberg.ca/adani-turns-to-bane-from-boon-for-india-s-swelling-stock-market-1.1877006)
- Event studies of the 10 listed Adani firms exist; the details were not retrieved. — [Atlantis Press, Ecofluence 2024](https://www.atlantis-press.com/proceedings/ecofluence-24/126012677)

### Inferences
- For a graph model, edge types ranked by evidence are: **analyst co-coverage** (strongest, subsumes most others), then common fund ownership, technology/patent similarity, customer-supplier, input-output industry links, and same-industry big-to-small lead.
- India has limited analyst-coverage and patent data. Practical stand-ins are co-holdings in MF portfolio disclosures (AMFI monthly), promoter-group membership, and sector/IO links.
- These alphas are 1-month signals that decay. In a 3-6 month model they should enter as *features* (lagged neighbour returns over 1, 3 and 6 months), not as the core thesis.
- Effects are stronger in small, neglected and hard-to-arbitrage stocks. Expect larger gains in Indian mid and small caps than in Nifty-50 names.
- Value-weighted effects are about half the equal-weighted ones or smaller, and customer momentum may have decayed after publication.
- Promoter-group links in India look more like a *shared tail-risk/contagion* channel (governance, leverage, pledged shares, common lenders) than a slow-diffusion alpha channel. The group edge should probably be weighted more heavily in stress regimes.

### Gaps
- Holding-period decay curves (alpha at months 2-6) for Cohen-Frazzini, Menzly-Ozbas and Ali-Hirshleifer were not retrieved. A mechanism and magnitude for Cohen-Lou were also not retrieved.
- No peer-reviewed study found that measures return *predictability* (as opposed to contemporaneous comovement) across Indian promoter-group firms.
- No India replication of customer-supplier momentum found. Indian supply-chain disclosure is sparse, since related-party data sit mainly in annual reports.
- Post-2015 decay of these anomalies in US data is suggested only by the arXiv replication; McLean-Pontiff-style post-publication decay figures were not verified.

## 2. Input-output / production-network propagation and sector-to-sector shock transmission

### Takeaway
Theory (Acemoglu et al. 2012) and quasi-experimental evidence (Barrot-Sauvagnat 2016) show that firm and sector shocks spread along supply chains, mostly downstream, and that asymmetric "hub" suppliers make aggregate volatility non-diversifiable. Customer firms lose about 2 percentage points of sales growth and about 1 percentage point in stock returns when a supplier is hit.

### Cited Findings
- **Acemoglu, Carvalho, Ozdaglar & Tahbaz-Salehi (2012, Econometrica 80(5):1977-2016):** shocks to one sector propagate to its immediate downstream customers and cascade on to the rest of the economy. How fast aggregate volatility decays with disaggregation depends on network structure. Large aggregate effects need asymmetry in sectors' roles as suppliers, while the sparsity of the IO matrix is irrelevant. — [Econometric Society](https://www.econometricsociety.org/publications/econometrica/2012/09/01/network-origins-aggregate-fluctuations); [MIT DSpace](https://dspace.mit.edu/handle/1721.1/72578)
- **Barrot & Sauvagnat (2016, QJE 131(3):1543-1592):** a natural disaster cuts a hit supplier's sales growth by about 5 percentage points. Customers' sales growth falls by about 2 percentage points, and customers' stock returns fall by about 1 percentage point. Propagation is strong when inputs are *specific* (differentiated goods, R&D-intensive or patent-heavy suppliers). Losses then spill over horizontally to the customer's *other* suppliers. — [VoxEU column](https://cepr.org/voxeu/columns/input-specificity-and-propagation-idiosyncratic-shocks-production-networks); [RePEc](https://ideas.repec.org/a/oup/qjecon/v131y2016i3p1543-1592..html)
- **Menzly-Ozbas and Rosenfeld:** at the industry level, IO-linked industries' returns cross-predict each other, and US IO tables work as a proxy for other markets (see section 1). — [RePEc](https://ideas.repec.org/a/bla/jfinan/v65y2010i4p1555-1580.html); [vLex](https://international.vlex.com/vid/the-crosspredictability-of-industry-1049447312)

### Inferences
- A sector-level GNN layer with edges weighted by IO coefficients (Leontief inverse or direct requirements) and *directed downstream* is supported by theory. Weighting edges by input specificity is suggested by Barrot-Sauvagnat.
- Second-order (horizontal) spillover through a shared customer means 2-hop message passing is worth including.
- Indian IO tables from MoSPI (latest benchmark 2015-16, with supply-use tables) could seed sector edges; US BEA IO tables are a fallback proxy, per Rosenfeld.

### Gaps
- No India-specific study found that links IO-table structure to sector *return* predictability.
- Whether IO propagation shows up in stock returns at a 3-6 month horizon, as opposed to at the event, was not measured in the sources retrieved.
- The current MoSPI IO table vintage was not verified in this session.

## 3. Volatility and return spillover measures (Diebold-Yilmaz, DCC-GARCH, copulas, tail dependence, crisis correlation)

### Takeaway
Diebold-Yilmaz (DY) connectedness is the standard framework. It measures the share of forecast-error variance coming from other assets, gives directional "net transmitter/receiver" roles, and shows strongly time-varying connectedness. Correlations rise in bear markets but not in bull markets. Indian sector connectedness spikes in crises (BSE sector total volatility spillover about 69% during COVID).

### Cited Findings
- **Diebold & Yilmaz (2009, Economic Journal 119(534):158-171):** a spillover index built from VAR forecast-error variance decomposition shares, applied to 19 global equity markets (some versions say 16). The **DY 2012 follow-up** (IJF 28(1):57-66, "Better to give than to receive") adds *directional* to/from/net spillovers using a generalized VAR that does not depend on variable ordering. — [NBER w13811](https://nber.org/papers/w13811); [RePEc IJF 2012](https://econpapers.repec.org/RePEc:eee:intfor:v:28:y:2012:i:1:p:57-66)
- **Billio, Getmansky, Lo & Pelizzon (2012, JFE 104(3):535-559):** PCA and Granger-causality networks on monthly returns of hedge funds, banks, brokers and insurers. Interconnectedness rose over the 2000s, and banks were the dominant transmitters. Directional asymmetry became highly significant *before* 2007-09, which the authors present as a possible out-of-sample early warning. — [NBER w16223](https://www.nber.org/papers/w16223); [RePEc](https://econpapers.repec.org/RePEc:eee:jfinec:v:104:y:2012:i:3:p:535-559)
- **Longin & Solnik (2001, JF 56(2):649-676):** extreme-value analysis of the 5 largest markets, monthly data 1958-1996. Correlation rises in **bear markets but not bull markets**. The negative tail departs from multivariate normality and the positive tail does not. Correlation depends on the market trend rather than on volatility as such. They warn that conditioning on realized returns biases naive correlation comparisons. — [RePEc](https://econpapers.repec.org/RePEc:bla:jfinan:v:56:y:2001:i:2:p:649-676)
- **India, BSE sectors (COVID):** total volatility spillover across 10 BSE sector indices reached **69%** during COVID-19. FMCG was the largest net *recipient*. — [Calcutta Univ. Business Studies](https://www.caluniv.ac.in/dj/BS-Journal/V-44-I/KP.pdf)
- **India, 19 NSE sectors (Mar 2019-Feb 2022), DY plus Baruník-Křehlík frequency connectedness:** Infra, Commodities, Services, MNC, Oil & Gas, Financial Services, Private Bank, Energy and PSE were the main net transmitters during the pandemic. — [UWE repository](https://uwe-repository.worktribe.com/index.php/OutputFile/12798967)
- **India, 14 sector indices (Jan 2007-Feb 2023), TVP-VAR connectedness:** connectedness varies a lot over time. Nifty, gold and WTI futures hedge sector risk. — [Taylor & Francis 2024](https://informahealthcare.com/doi/full/10.1080/10293523.2024.2344939)
- **India, 16 sectors plus Nifty50 (2017-2021), DY 2012:** mid/small financials were the riskiest (largest transmitter). Pharma was suggested as a diversifier. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9758468/)

### Inferences
- Rolling DY or TVP-VAR total connectedness is a natural *regime feature* for a 3-6 month model: high connectedness means more common-factor dominance, so less benefit from idiosyncratic graph signals and more downside correlation.
- Asymmetric bear-market correlation argues for regime-conditional or asymmetric edge weights (for example, separate adjacency matrices for down and up markets), or for copula-style tail-dependence features.
- In India, cyclicals (financials, energy, infra, PSE) are consistent net transmitters and defensives (FMCG, pharma) are net receivers or diversifiers. This gives a prior for directed sector-graph edges.

### Gaps
- DY 2009's headline global total spillover percentage was not retrieved. From memory it is around 35-40% for returns, but this is unverified and should not be cited.
- Ang & Chen (2002) asymmetric correlation results were not retrieved.
- No source found that tests whether DY connectedness *forecasts* 3-6 month index returns, as opposed to volatility. Billio et al.'s out-of-sample claim is tentative.
- DCC-GARCH and vine-copula studies on Indian sectors were not specifically retrieved.

## 4. Lead-lag: large vs small caps, global markets (US, China) to India, commodities/FX to sectors

### Takeaway
The US leads other markets one way. Lagged US returns predict non-US industrialized markets, especially in recessions, but not the reverse. India's Nifty overnight/opening returns and volatility are driven by the prior US session. Within markets, big firms lead small firms inside industries.

### Cited Findings
- **Rapach, Strauss & Zhou (2013, JF 68(4):1633-1662):** lagged US returns significantly predict returns in many non-US industrialized countries, while lagged non-US returns have little power for US returns. Information frictions explain much of this. Out-of-sample combination forecasts give statistically and economically significant gains over the historical mean, and predictability is "often markedly enhanced" in recessions. Data are monthly, about 11 countries, 1980-2010. — [CFA Digest](https://rpc.cfainstitute.org/research/cfa-digest/2013/11/international-stock-return-predictability-what-is-the-role-of-the-united-states-digest-summary); [RePEc](https://econpapers.repec.org/RePEc:bla:jfinan:v:68:y:2013:i:4:p:1633-1662)
- Erasmus theses replicate the one-way US lead. — [Erasmus thesis (Dai)](https://thesis.eur.nl/pub/50411/Master_Thesis_Dai.pdf)
- **NSE working paper (US to India):** one-way Granger causality runs from NASDAQ and the S&P 500 to Nifty. Volatility spillover into Nifty *overnight* returns is significant only from NASDAQ. — [NSE Paper 39](https://nsearchives.nseindia.com/content/research/Paper39.pdf)
- Camilleri (about 2010) uses about 2,500 daily observations and finds modest Nifty-S&P 500 correlations of about 0.19-0.26. — [Univ. of Malta OAR](https://www.um.edu.mt/library/oar/bitstream/123456789/19017/1/Article%20-%20Published%20Version%20-%20Unformatted%20Resp%20of%20Ind.pdf)
- A practitioner analysis (not peer-reviewed) finds that Nifty has matched S&P 500 moves larger than 1% only about one third of the time since 2005. It also reports a declining five-year rolling beta between Nifty and the S&P 500. — [Groww Digest](https://digest.groww.in/p/what-if-the-indian-markets-were-not)
- **Big-to-small lead-lag (Hou 2007):** mainly intra-industry and stronger for bad news. The arXiv replication of Cohen-Frazzini attributes much of customer momentum to large-to-small lead-lag. — [RePEc](https://ideas.repec.org/a/oup/rfinst/v20y2007i4p1113-1138.html); [arXiv 2301.11394](https://ar5iv.labs.arxiv.org/html/2301.11394)
- **Global factors in Indian sector connectedness:** WTI and gold futures serve as hedges for Indian sector risk in the TVP-VAR study, which shows that commodity-sector links exist. — [Taylor & Francis 2024](https://informahealthcare.com/doi/full/10.1080/10293523.2024.2344939)

### Inferences
- At a daily horizon, the US-to-India lead is mostly priced by the next open (GIFT Nifty). For 3-6 month forecasts, the useful channels are slower: the US business cycle and recession state (where Rapach et al. find predictability strongest), global risk appetite and FPI flows (for example, the USD 784m outflow in the Adani episode), and commodity prices feeding into sector margins.
- Suggested global nodes for the graph: S&P 500/NASDAQ, an MSCI EM or China index, Brent/WTI, gold, USD/INR, US 10-year yield, DXY. Expected directed edges: crude to OMCs, paints, aviation and chemicals; USD/INR to IT services and pharma exporters; metals (LME) to Nifty Metal.

### Gaps
- No rigorous peer-reviewed study retrieved on China-to-India return lead-lag.
- No study retrieved that quantifies commodity/FX-to-Indian-sector *predictive* (lagged) effects at monthly or quarterly horizons, as opposed to contemporaneous betas.
- India-specific large-to-small cap lead-lag evidence was not retrieved.

## 5. Index heavyweights, sector weights and granular origins of aggregate moves

### Takeaway
Gabaix (2011) shows that with fat-tailed firm sizes, idiosyncratic shocks to the largest firms do not diversify away. The top 100 US firms' idiosyncratic shocks explain about one third of output fluctuations, and later estimates run to 40-50%. In a concentrated index like Nifty 50, heavyweight-specific news should drive a large share of index variance.

### Cited Findings
- **Gabaix (2011, Econometrica 79(3)), "The Granular Origins of Aggregate Fluctuations":** idiosyncratic movements of the top 100 US firms explain about **one third** of variation in output and the Solow residual. Under fat-tailed size distributions the 1/√N diversification argument fails. The paper introduces the "granular residual", a sales-weighted sum of top-100 firm idiosyncratic shocks. — [NBER w15286](https://nber.org/papers/w15286); [Econometrica](https://econometricsociety.org/publications/econometrica/2011/05/01/granular-origins-aggregate-fluctuations)
- Follow-ups: about 100 firms generate about 30% of US GDP, and their shocks explain nearly half of annual GDP fluctuations over 1952-2008. In Europe (Orbis data), top-firm idiosyncratic shocks explain more than 40% of real GDP growth variation. — [Statistics Canada](https://www150.statcan.gc.ca/n1/pub/11f0019m/11f0019m2016384-eng.htm); [VoxEU](https://cepr.org/voxeu/columns/microeconomic-shocks-drive-aggregate-fluctuations-europe)
- Acemoglu et al. (2012): asymmetric supplier roles, meaning "hub" sectors, are what make sector shocks aggregate. — [Econometric Society](https://www.econometricsociety.org/publications/econometrica/2012/09/01/network-origins-aggregate-fluctuations)

### Inferences
- Index-level forecasts should be built bottom-up, with stock forecasts times free-float weights, plus an explicit "granular residual" feature from the top-10 Nifty constituents' idiosyncratic returns. Banks/financials plus a few mega-caps (Reliance, HDFC Bank, ICICI, Infosys, TCS) dominate Nifty weight.
- For sector indices, check constituent concentration. Many Nifty sector indices are dominated by 2-3 stocks, so sector forecasts are largely forecasts of those stocks.

### Gaps
- No study found that quantifies the granular share of Nifty/Sensex variance. Index concentration figures were not retrieved in this session.
- Whether granular residuals *predict* (rather than explain) future index returns was not established.

## 6. Methods for learning dependence structure from data (graphical lasso, Granger networks, transfer entropy, learned GNN adjacency, dynamic factor models)

### Takeaway
Granger-causality networks (Billio et al.) and VAR variance-decomposition networks (DY) are the established econometric tools. Recent GNN work increasingly learns or refines adjacency end-to-end and combines several relation types. Rigorous out-of-sample evaluation in GNN papers is uneven, and most target next-day returns, not 3-6 months.

### Cited Findings
- Billio et al. (2012) Granger-causality networks: pairwise Granger tests on monthly returns build a directed network, combined with PCA concentration measures. — [NBER w16223](https://www.nber.org/papers/w16223)
- DY 2012 generalized-VAR connectedness gives directed, weighted, order-invariant networks; TVP-VAR versions give time-varying adjacency. — [RePEc IJF 2012](https://econpapers.repec.org/RePEc:eee:intfor:v:28:y:2012:i:1:p:57-66); [Taylor & Francis 2024](https://informahealthcare.com/doi/full/10.1080/10293523.2024.2344939)
- **S³G (arXiv 2603.24236, 2026):** infers a per-time-slice adjacency and jointly learns denoising, graph evolution and return prediction for next-day returns. — [arXiv](https://arxiv.org/pdf/2603.24236)
- **GAPNet (arXiv 2602.00888, 2026):** a plug-in that refines predefined graphs by learning task-specific topology end-to-end. — [arXiv](https://arxiv.org/html/2602.00888v1)
- **Weekly volatility GNN (arXiv 2605.19278, 2026):** 465 S&P 500 stocks, 2015-2025. Compares GraphSAGE on rolling-correlation, GICS-sector and Granger-causality graphs against HAR and LSTM baselines. Hyperparameters were tuned on 2023 data and tested on 2024-2025. It notes survivorship bias from using current constituents. — [arXiv](https://arxiv.org/html/2605.19278)
- **OmniGNN (arXiv 2510.10775, 2025):** a multi-relational GNN with a global node, robust during COVID. GrifFinNet (arXiv 2510.10387) uses gated multi-relation graph transformers. — [arXiv OmniGNN](https://arxiv.org/html/2510.10775v1); [arXiv GrifFinNet](https://arxiv.org/pdf/2510.10387)
- A firm-characteristic cosine-similarity GAT (Tilburg, 2025) reports significant accuracy gains. — [Tilburg](https://research.tilburguniversity.edu/en/publications/harnessing-firm-similarities-with-graph-neural-networks-for-super/)
- LLM-extracted firm graphs were evaluated for ranking prediction at FinNLP 2025. — [ACL Anthology](https://preview.aclanthology.org/ingest-emnlp/2025.finnlp-2.2.pdf)

### Inferences
- Suggested design: a fixed prior graph (sector/IO, promoter group, MF co-holding, analyst co-coverage where available) plus a learned residual adjacency (GAPNet-style refinement), with sparsity regularization (graphical-lasso-like L1 on the learned precision or adjacency matrix) to limit overfitting.
- Regime-conditional adjacency is supported by Longin-Solnik and time-varying DY connectedness.
- For 3-6 month horizons, a dynamic factor model (market + sector factors) is a strong baseline. Graph signals should be tested as *incremental* to factor structure, since high connectedness largely means "the common factor dominates".

### Gaps
- Transfer entropy and graphical-lasso applications to equity return *forecasting* were not retrieved.
- No GNN paper retrieved with a monthly or quarterly horizon. Most are daily or weekly.
- Out-of-sample economic significance of S³G, GAPNet and OmniGNN (Sharpe after costs) was not verified.

## 7. Stability of dependencies over time and out-of-sample validity

### Takeaway
Dependencies are clearly *not* stable. Connectedness varies strongly over time and jumps in crises, bear-market correlations exceed bull-market ones, and several linked-firm anomalies weaken in value-weighted or later samples. The best out-of-sample evidence is Rapach et al.'s US-lead combination forecasts, which work best in recessions.

### Cited Findings
- Indian sector connectedness "varies significantly" over 2007-2023 and jumps during COVID (total spillover about 69% on BSE sectors). — [Taylor & Francis 2024](https://informahealthcare.com/doi/full/10.1080/10293523.2024.2344939); [Calcutta Univ.](https://www.caluniv.ac.in/dj/BS-Journal/V-44-I/KP.pdf)
- Correlation asymmetry: higher in bear markets, not in bull markets (1958-1996). — [RePEc Longin-Solnik](https://econpapers.repec.org/RePEc:bla:jfinan:v:56:y:2001:i:2:p:649-676)
- Customer momentum is not significant in value-weighted portfolios in later replication. — [arXiv 2301.11394](https://ar5iv.labs.arxiv.org/html/2301.11394)
- Rapach et al.: out-of-sample combination forecasts beat the historical mean, with gains concentrated in recessions. — [CFA Digest](https://rpc.cfainstitute.org/research/cfa-digest/2013/11/international-stock-return-predictability-what-is-the-role-of-the-united-states-digest-summary)
- Billio et al.: network asymmetry rose before the 2007-09 crisis, a suggestive but tentative out-of-sample warning. — [NBER w16223](https://www.nber.org/papers/w16223)
- Practitioner evidence of a declining Nifty-S&P 500 rolling beta, which suggests the US-India link changes over time. — [Groww Digest](https://digest.groww.in/p/what-if-the-indian-markets-were-not)
- The weekly-volatility GNN paper uses a strict temporal split (tune on 2023, test on 2024-25) and flags survivorship bias as a validity threat. — [arXiv 2605.19278](https://arxiv.org/html/2605.19278)

### Inferences
- Re-estimate graph edges on rolling windows, using walk-forward evaluation with point-in-time constituents and link data, to avoid look-ahead bias in supply-chain, group and ownership links.
- Prefer economically grounded edges (IO, ownership, group), which change slowly, over purely statistical correlation edges, which are noisy and regime-dependent. Use correlation edges mainly as a time-varying overlay.
- Expect graph-based gains to be regime-dependent: larger in stress for contagion edges, and larger in calm or dispersed markets for slow-diffusion alpha edges.

### Gaps
- No systematic study retrieved that measures the persistence (for example, year-to-year rank correlation) of estimated stock-level networks.
- Post-publication decay estimates for linked-firm anomalies were not retrieved.

## 8. India-specific evidence on sector and group interdependence

### Takeaway
Indian evidence is mostly descriptive connectedness (DY/TVP-VAR) on sector indices. It shows high, crisis-sensitive spillovers, cyclicals and financials as transmitters, and FMCG/pharma as receivers or diversifiers. US-to-India Granger causality is documented. Group-affiliated firms show *lower* synchronicity in normal times but clear contagion in group-specific crises such as Adani 2023.

### Cited Findings
- BSE 10-sector total volatility spillover reached 69% in COVID; FMCG was the largest net recipient. — [Calcutta Univ.](https://www.caluniv.ac.in/dj/BS-Journal/V-44-I/KP.pdf)
- NSE 19 sectors (2019-22): Infra, Commodities, Services, MNC, Oil & Gas, FinServ, Private Bank, Energy and PSE were the main transmitters. — [UWE](https://uwe-repository.worktribe.com/index.php/OutputFile/12798967)
- 14 sectors (2007-2023): time-varying connectedness; Nifty, gold and WTI futures are effective hedges. — [Taylor & Francis 2024](https://informahealthcare.com/doi/full/10.1080/10293523.2024.2344939)
- 16 sectors plus Nifty50 (2017-21): mid/small financials were the riskiest; pharma was suggested for diversification. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9758468/)
- BSE sector TVP-VAR study (Portsmouth WP 2020). — [Portsmouth WP](https://repec.port.ac.uk/EconFinance/PBSEconFin_2020_04.pdf)
- Unidirectional US-to-Nifty Granger causality; NASDAQ volatility is imported into Nifty overnight returns. — [NSE Paper 39](https://nsearchives.nseindia.com/content/research/Paper39.pdf)
- Group affiliation is negatively associated with synchronicity (Mishra & Dhole 2015). — [RePEc](https://ideas.repec.org/a/mes/emfitr/v51y2015i5p893-903.html)
- Group firms show lower performance (4,056 promoter-owned firms, 2007-2013; Richter & Chakraborty 2023). — [RePEc chapter](https://ideas.repec.org/h/spr/isbchp/978-981-99-5041-6_7.html)
- Adani 2023: same-day group drops up to 20%; spillover to banks and LIC; FPI outflows of USD 784m in 2 days. — [Al Jazeera](https://www.aljazeera.com/economy/2023/1/25/hindenburg-shorts-indias-adani-citing-debt-accounting-concerns); [BNN Bloomberg](https://www.bnnbloomberg.ca/adani-turns-to-bane-from-boon-for-india-s-swelling-stock-market-1.1877006)

### Inferences
- Indian promoter groups (Tata, Adani, Reliance, Birla, Bajaj, Mahindra, etc.) should be a distinct edge type whose weight rises with group-level stress signals, such as pledged-share ratios, negative news or regulatory events. Edges from the group to its *lenders* (PSU and private banks, LIC) should also be modelled.
- Most Indian studies use daily data and volatility spillovers. Few test return predictability at monthly or longer horizons, so the model must validate its own 3-6 month graph value empirically.

### Gaps
- No RBI, IIMA or NSE working paper retrieved that specifically measures group-level return contagion or predictability.
- No India supply-chain-momentum or analyst-co-coverage study found.
- No retrieved Indian study uses IO tables for sector-return propagation.
- MoSPI IO table vintages and RBI Financial Stability Report network analyses (bank-NBFC interconnectedness) were not retrieved in this session and are worth a follow-up.
