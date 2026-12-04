# Daily and Real-Time Data Inputs for 3-6 Month Forecasts of Indian Stocks, Sectors and Nifty

Scope note: 15 web searches (Dec 2026). Where a claim came only from secondary or low-quality sources, it is flagged. Items marked "[practitioner knowledge, not re-verified]" are standard industry facts that were not re-confirmed against a primary source in this session. The report writer should treat them as working assumptions, not citations.

---

## 1. Text and sentiment: news, earnings calls, LLM signals, social/search; horizon of predictability; Indian sources

### Takeaway
Almost all rigorous evidence for news and LLM sentiment shows predictability at seconds-to-days horizons, not 3-6 months. Long-window sentiment persistence tends to *reverse*. For a multi-month model, text is best used as (a) a slowly aggregated regime/uncertainty feature and (b) an event/revision feature at the firm level, not as a direct return signal. Indian evidence is thin and mostly in-sample.

### Cited Findings
- **LLM headline scoring (US):** Lopez-Lira & Tang, "Can ChatGPT Forecast Stock Price Movements?". ChatGPT good/bad/neutral scores on headlines significantly predict *out-of-sample daily* returns and subsume traditional sentiment methods. Predictability is stronger for small stocks and after negative news. GPT-1/2/BERT cannot do it ("an emerging capacity of complex language models"). Timing: the effect shows up on the same trading day for headlines released before 9 a.m. or after 4 p.m. the previous day. Several arXiv versions exist (v1 Apr 2023 to a 2025 revision), and numbers differ between them. — [arXiv 2304.07619](https://arxiv.org/abs/2304.07619v4); [UCLA Anderson version](https://www.anderson.ucla.edu/sites/default/files/document/2024-04/4.19.24%20Alejandro%20Lopez%20Lira%20ChatGPT_V3.pdf)
- **ChatGPT/DeepSeek follow-up** tests the same kind of daily-horizon headline prediction. — [arXiv 2502.10008](https://arxiv.org/html/2502.10008v1)
- **RavenPack speed:** a Federal Reserve IFDP paper finds RavenPack sentiment predicts returns from t+5 to t+120 *seconds* after an article (~1.35 bp). The information is priced almost immediately by algorithmic traders. — [Fed IFDP 1233](https://www.federalreserve.gov/econres/ifdp/files/ifdp1233.pdf)
- **Sentiment persistence (RavenPack, US 2000-2023):** short-term sentiment momentum earns positive abnormal returns, but *long-term persistence predicts reversals*, read as correction of sentiment-driven mispricing. This is directly relevant to 3-6 month horizons: a sign flip at longer windows. — [Economics Letters 2025 (ScienceDirect)](https://www.sciencedirect.com/science/article/abs/pii/S0165176525006408)
- **Earnings-call vs press-release content:** conference-call content shows *no long-run return predictability for larger firms*. Both call and press-release content help predict returns for microcaps. Over a 2-61 day window, the "soft" call-content coefficient is positive and significant on the full sample. — [arXiv 2610.04094](https://arxiv.org/pdf/2610.04094)
- **Earnings calls and analyst beliefs:** a 2025 paper links call content to analyst belief updating. This is the channel through which call text could feed slower-moving estimate revisions. — [arXiv 2511.15214](https://arxiv.org/pdf/2511.15214)
- **Press-release structure for earnings-announcement returns** (event-window prediction). — [arXiv 2509.24254](https://arxiv.org/pdf/2509.24254)
- **Text-based return prediction (SESTM, Ke-Kelly-Xiu):** a supervised sentiment model learned from return-labelled news. — [Ke, Kelly & Xiu, "Predicting Returns with Text Data"](https://www.nottingham.ac.uk/economics/documents/seminar-papers/senior/2020/xiu-18-11-20.pdf)
- **News-based investor disagreement predicts returns** (Review of Accounting Studies 2025). This is a dispersion-type text feature, distinct from mean tone. — [Springer](https://link.springer.com/article/10.1007/s11142-025-09897-1)
- **RavenPack vendor white paper:** conditioning on news sentiment improves post-earnings-announcement-drift strategies. This is vendor material and not peer-reviewed. — [RavenPack white paper](https://s3.amazonaws.com/com.ravenpack.cms/pages/RavenPack-White-Paper-Trading-the-earnings-calendar-Enhancing-RavenPack-Earnings-Intelligence35F1B8D5.pdf)
- **India, aggregate news sentiment:** Chari et al. (JRFM 2023) find aggregate news sentiment relates to *short-term* NIFTY moves, with a stronger effect during economic or political uncertainty and a focus on large-move days. Economy and international news categories had *no significant* influence. — [MDPI JRFM 16(8):376](https://www.mdpi.com/1911-8074/16/8/376)
- **India, PCA sentiment index (Nifty50, Apr 2013-Mar 2023):** the index Granger-causes returns (VAR). This is a small journal and in-sample. — [Srusti Management Review](https://www.srustimanagementreview.ac.in/currentissue/details/NDk4)
- **India, investor sentiment vs Nifty 500 and sectoral indices:** significant positive effect. — [Cogent Economics & Finance 2024](https://www.tandfonline.com/doi/full/10.1080/23322039.2024.2303896)
- **India, social media sentiment and sectoral returns (2011-2022, quantile-on-quantile):** effects are state-dependent. VIX has an asymmetric *negative* relation with sectoral returns across all sectors and conditions. — [N. Am. J. Econ & Finance 2025](https://ideas.repec.org/a/eee/ecofin/v79y2025ics1062940825000968.html)
- **India, daily Economic Times sentiment as an LSTM feature** for price forecasting. Headline accuracy results were not retrieved. — [arXiv 2308.08549](https://arxiv.org/pdf/2308.08549)
- **India, ML on news sentiment (JRFM 2025).** — [MDPI JRFM 18(8):412](https://www.mdpi.com/1911-8074/18/8/412)
- **Caution:** a Dean & Francis paper reporting "sentiment explains 14.4% in India" appears to use illustrative example headlines. Treat it as unreliable. — [Dean & Francis](https://fe.deanfrancis.press/article/view/118)

### Inferences
- Do not expect raw daily tone to forecast 3-6 month returns. Use these instead:
  1. Rolling 20-60-day aggregated tone and its *change*, plus tone dispersion or disagreement at firm, sector and market level.
  2. News-volume / attention shocks.
  3. An uncertainty index from news (EPU-style) as a regime variable.
  4. LLM-extracted *structured facts* (guidance changes, capex announcements, order wins, regulatory actions, management changes) that map into fundamentals and revisions.

  Given the reversal finding, let the model learn the sign at long windows rather than imposing it.
- An LLM-derived signal is most defensible at multi-month horizons when it is used to *nowcast fundamentals*, such as guidance tone feeding expected EPS revisions. At that horizon it is not a sentiment-to-price mapping.
- **Indian sources (practitioner knowledge, not re-verified):**
  - English financial press: Economic Times, Business Standard, Mint, Moneycontrol, Financial Express, Hindu BusinessLine, CNBC-TV18.
  - Wires: PTI, Reuters India.
  - Exchange announcements: NSE/BSE corporate filings, which are the most important timestamped "news" source and are free.
  - Vernacular business press (Hindi: Dainik Bhaskar business, Amar Ujala; Gujarati: Divya Bhaskar; Marathi; Tamil) matters for retail-flow-driven small and mid caps. Multilingual LLMs or IndicBERT-type models would be needed.
  - Earnings-call transcripts are posted by companies on the exchanges under LODR, so they are free, with a lag.
- **Look-ahead risk in LLM signals:** a pretrained LLM's knowledge cutoff leaks future information into backtests. Use models with cutoffs before the test period, or restrict the LLM to extraction tasks only.

### Gaps
- No Indian study found that tests news or LLM sentiment *out-of-sample at 1-6 month horizons*.
- No evidence found on Google Trends or search interest for Indian stocks. No evidence found on Indian Twitter/X, Telegram or YouTube "finfluencer" signals beyond the quantile study above.
- No evidence retrieved on Indian vernacular-news sentiment, or on vendors (RavenPack, Bloomberg, LSEG MarketPsych) covering Indian names and languages.
- Classic US anchors such as Tetlock (2007, JF), on media pessimism with short-horizon reversal, were not re-fetched in this session.

---

## 2. Fundamentals and disclosures: results, estimates/revisions, shareholding, pledges, insider trades, bulk/block deals, corporate actions; SEBI LODR timings

### Takeaway
Indian disclosures are timestamped exchange filings, free from NSE/BSE, with statutory lags:
- Quarterly results: ≤45 days after quarter-end (≤60 days for Q4/annual).
- Shareholding pattern: ≤21 days after quarter-end.
- Pledge/encumbrance and insider filings: within days of the event.
- Bulk/block deals: same day.

Each feature must be keyed to its *filing timestamp*, not the period it describes. Analyst estimate revisions are the best-documented slow signal globally, but Indian consensus data is paid.

### Cited Findings
- **Quarterly results (LODR Reg 33):** within 45 days of quarter-end. Annual and Q4 results within 60 days of FY end. — [CAclubindia LODR compliance summary](https://www.caclubindia.com/articles/quarterly-annually-half-yearly-compliances-under-sebi-lodr-52055.asp); [NSE compliance calendar](https://www.nseindia.com/static/companies-listing/compliance-information-compliance-calendar-main-board)
- **Shareholding pattern (LODR Reg 31(1)(b)):** within 21 days of quarter-end, per secondary summaries. One NSE compliance calendar page shows "30 days", which may be stale. Verify against the current regulation text. — [CAclubindia](https://www.caclubindia.com/articles/quarterly-annually-half-yearly-compliances-under-sebi-lodr-52055.asp); conflicting: [NSE calendar](https://www.nseindia.com/static/companies-listing/compliance-information-compliance-calendar-main-board)
- **Proposed integrated filings:** a SEBI board paper (Oct 2024) proposed an "Integrated Filing (Governance)" within 30 days of quarter-end and an "Integrated Filing (Financial)" within 45 days (60 for Q4). Adoption status was not verified here. — [SEBI board meeting file Oct 2024](https://www.sebi.gov.in/sebi_data/meetingfiles/oct-2024/1728300135040_1.pdf)
- **SAST Reg 31(4) annual encumbrance declaration:** within 7 days of FY end. This is distinct from event-driven pledge disclosures. — [CAclubindia](https://www.caclubindia.com/articles/quarterly-annually-half-yearly-compliances-under-sebi-lodr-52055.asp)
- **Pledge creation and release filings appear as "SAST (Reg 31)" disclosures**, aggregated per company by Trendlyne. — [Trendlyne insider/SAST page example](https://trendlyne.com/equity/insider-trading-sast/all/SBFC/1578900/sbfc-finance-ltd/)
- **PIT Regulations (consolidated text, Apr 2026 version)** are the governing source for insider-trade disclosures. Physical filing under Reg 7(2)(a)/(b) is no longer mandatory, and disclosures are system-driven. — [ICSI PIT regulations Apr 2026](https://www.icsi.edu/media/filer_public/51/e3/51e3675f-2347-41c8-9fb4-61e325a1eb4d/pit_regulations_25april2026_f__.pdf); [SEBI circular 31-Mar-2023 via NSE](https://nsearchives.nseindia.com/web/sites/default/files/inline-files/SEBI_CIRCULAR_31032023.pdf)
- **Insiders may trade via the block-deal window during trading-window closure**, under conditions. — [Vinod Kothari on SEBI FAQs](https://vinodkothari.com/tag/sebi-faqs/)
- **Promoter/acquirer disclosure thresholds** (SAST) are summarised as of Oct 2025. — [Corporate Professionals](https://www.corporateprofessionals.com/articles/decoding-sebi-disclosures-beyond-the-threshold-for-promoters-and-acquirers/)

### Inferences
- **Disclosure timing (practitioner knowledge, not re-verified; check against regulation text):**
  - PIT Reg 7(2): promoters, KMP and designated persons disclose trades above ₹10 lakh in a quarter to the company within 2 trading days, and the company discloses to the exchange within 2 trading days.
  - SAST Reg 31(1)/(2): pledge creation, invocation and release disclosed within 7 working days.
  - Bulk deals (>0.5% of equity): reported by the broker the same day and published by the exchange at end of day.
  - Block deals: executed in a separate window, minimum size about ₹10 crore under SEBI's 2023 revision, and published the same day.
  - Board-meeting intimations for results: at least 2 working days before the meeting under LODR Reg 29.
  - Material events: within 24 hours (30 minutes for board outcomes) under Reg 30.
- **Feature list with point-in-time keys:**
  - Earnings surprise vs consensus. Indian results usually arrive after market close or intraday, so use the filing timestamp.
  - YoY revenue and EBITDA growth, margin change, and an accruals and cash-flow quality proxy.
  - FII and DII shareholding change QoQ. This is available about 21 days after quarter-end, so it is stale by the time it is observed.
  - Promoter holding change and promoter pledge % with its change. Rising pledges are a known Indian distress flag.
  - Insider net buying, using a rolling 3-6 month count or value.
  - Bulk/block deals: identity of the buyer or seller, and whether it is a promoter, MF or FPI.
  - Corporate actions (buybacks, splits, bonus, QIP/OFS supply). Equity supply via OFS/QIP/IPO is a market-level supply-overhang feature.
- **Analyst revisions:** a 1-3 month revision breadth (up minus down) is the most likely slow-moving fundamental signal for 3-6 months. It also helps at the sector level, aggregated from constituents. Indian consensus comes from LSEG I/B/E/S, Bloomberg, FactSet, S&P Capital IQ, or Indian aggregators such as Trendlyne Forecaster. Archive daily snapshots yourself if a vendor lacks history.
- **Restatements:** Indian Q4 numbers and segment reclassifications get restated. Store as-reported values separately from restated ones.

### Gaps
- Exact current deadlines (21 vs 30 days for shareholding; PIT 2-day; SAST pledge 7-working-day; block-deal size minimums) were not confirmed against primary SEBI text in this session.
- No Indian study was retrieved on the return predictability of promoter pledges, insider trades, bulk/block deals, or analyst revisions at 3-6 month horizons.
- Coverage depth of Indian analyst consensus (mid/small caps) was not established.

---

## 3. Flows and positioning: FPI/DII daily flows, MF SIP flows, F&O OI, PCR, India VIX term structure, skew

### Takeaway
Indian evidence that FPI flows *predict* Nifty returns is weak and has declined since about 2015. DIIs, fuelled by SIP inflows, now offset FPI selling. Flows are largely contemporaneous with or chasing returns. Options-based measures (VIX level and changes, PCR) have mixed, mostly dated, short-horizon evidence. Use flows and positioning as regime and crowding features, not as direct return predictors.

### Cited Findings
- **RBI Bulletin analysis (secondary summary only):** weekly FPI flows Jan 2008-Dec 2022, normalised by rolling market cap, with expected vs unexpected flows separated via a 5-variable VAR, on Nifty 50, Midcap and Smallcap. FPI influence on returns has *declined since March 2015*. An earlier RBI study found a positive short-run Sensex response to FII flow shocks that weakened over time. The original bulletin was not verified. — [secondary summary (iTechGuides)](https://www.itechguides.com/fpi-vs-dii-flows-how-each-can-shape-nifty-returns/)
- **Monthly data Mar 2021-Mar 2026:** the FPI-return relation *disappears when flows are lagged one month*. Flows move with the market but do not reliably predict it. This is an SSRN working paper. — [SSRN 6961603 (Thakkar)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6961603)
- **2020-2025 Granger study:** flows-to-returns causality is significant but economically muted, and weaker in the DII-dominant post-2023 period. It notes record 2025 FPI equity outflows of about $18.4 bn (about ₹1.6 lakh crore). This is a low-tier venue. — [Zenodo 18758481](https://zenodo.org/records/18758481); [RS Publication PDF](https://rspublication.com/ijrm/2026/e1/16.pdf)
- **NIFTY Bank daily:** FPI net investment is not significant once DII activity and lagged volatility are controlled. — [Global Research Space summary](https://globalresearchspace.com/space?star=W7221771574)
- **Contrary evidence, 2012-2024 sectoral:** significant positive FPI effect on NIFTY Bank and NIFTY IT, with bidirectional causality. This is a low-tier source. — [Zenodo 19842636](https://zenodo.org/records/19842636)
- **PCR by volume vs open interest:** frequency-domain rolling causality on NSE data 2001-2013 (Economies 2019). It also builds a speculation index from VIX, OI and other inputs. — [Economies 7(1):24](https://doi.org/10.3390/economies7010024)
- **India VIX and Nifty:** returns are negatively related to VIX changes, with a weaker relation after big up-moves. The study covers the effect of weekly options. — [ResearchGate](https://www.researchgate.net/publication/363765989_Effect_of_the_Launch_of_Nifty_Weekly_Options_on_the_Relationship_between_Nifty_and_India_VIX)
- **Conflicting:** a paper finds VIX changes are not a good predictor of Nifty returns. The journal attribution is dubious. — [Tianjin Daxue Xuebao PDF](https://tianjindaxuexuebao.com/dashboard/uploads/10.Z5JCF.pdf)
- **The index PCR behaves as a contrarian indicator** (small Indian study). — [Indian Journal of Finance](https://indianjournalofentrepreneurship.com/index.php/IJF/article/download/72105/56150/119867)
- **Sector returns:** VIX has an asymmetric negative relation with sectoral returns across all sectors and quantiles. — [NAJEF 2025](https://ideas.repec.org/a/eee/ecofin/v79y2025ics1062940825000968.html)

### Inferences
- **Recommended flow features:**
  1. Rolling 20/60-day FPI and DII net equity flows scaled by free-float market cap.
  2. The FPI-minus-DII "absorption" balance.
  3. Monthly AMFI SIP gross inflows and SIP stoppage ratio as a slow-moving domestic-demand anchor.
  4. FPI flows into debt (risk appetite).
  5. Fortnightly NSDL FPI sector-wise AUM changes, the best sector-rotation flow data.
- **Data timing (practitioner knowledge, not re-verified):**
  - NSE/BSE publish provisional FII/FPI and DII cash-market net buy/sell around 5-6 pm IST on the same day (free).
  - NSDL publishes FPI daily investment by asset class with a T+1 reporting date, and sector-wise fortnightly data with a lag of about 2 weeks.
  - AMFI monthly data (including SIP flows) is published around the 8th-10th of the next month.
  - NSE publishes F&O participant-wise OI (FII/DII/Pro/Client) daily after close. This is useful for FII index-futures long/short ratio as a positioning feature.
- **Options features:**
  - India VIX level, 1-month change, and VIX percentile.
  - Near vs next-month ATM IV as the term structure (inverted = stress).
  - 25-delta put-call skew from the Nifty option chain.
  - PCR (OI) on monthly expiries, not weeklies.

  These are regime and conditional-variance inputs. Post-2019 weekly-option dominance and SEBI's 2024-25 F&O curbs (fewer weekly expiries, larger lot sizes) are a **structural break** for OI and PCR features. Model them with a regime dummy or train only on post-break data.
- Because flows chase returns, using contemporaneous flows as features risks reverse causality. Use *lagged* and *unexpected* flow components, following the RBI VAR approach.

### Gaps
- The primary RBI Bulletin article was not retrieved.
- No post-2020 out-of-sample Indian study of VIX, skew or PCR at 1-6 month horizons was found.
- No evidence was found on SIP flows or participant-wise OI as predictors.

---

## 4. Macro nowcasting and high-frequency real-economy data: release calendars and lags

### Takeaway
India has a dense monthly macro calendar. Several items release within days of month-end: auto sales on the 1st, PMIs on the 1st-3rd business day, GST gross collections around the 1st. IIP moved to the 28th (T+28). CPI comes out on the 12th. Quarterly GDP arrives about 2 months after quarter-end. RBI's dynamic factor model shows these indicators can nowcast GDP ahead of release. For equities they mostly matter through earnings expectations and RBI policy, so they help at sector level and in regime detection.

### Cited Findings
- **IIP:** from April 2025, released on the 28th of each month at 4:00 pm, a T+28 lag (previously 42 days, on the 12th). There is a Quick Estimate followed by a Final Estimate, so it is a *revised series*. The Oct-2025 IIP slipped to 1 Dec 2025 to coincide with Q2 GDP. — [PIB press release](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2122427&reg=48&lang=2); [ThePrint](https://theprint.in/economy/mospi-to-release-iip-data-on-28th-of-every-month-timeline-reduced-to-28-days-from-42-days/2593396/); [TeamLease RegTech](https://www.teamleaseregtech.com/updates/article/49890/mospi-notified-regarding-the-index-of-industrial-production-for-octobe/)
- **CPI:** released on the 12th, or the next working day if that is a holiday. Example: the June 2025 CPI came out on 14 Jul 2025. Release time was advanced to 4 pm in Nov 2024. — [MOSPI Advance Release Calendar 2025-26](https://www.mospi.gov.in/uploads/documents/documents/1764846470856-ARC%20updated%20till%20November%202025.pdf); [Business Standard](https://www.business-standard.com/amp/industry/news/mospi-announces-advancing-of-release-time-of-iip-cpi-data-to-4-pm-124110501248_1.html)
- **The MOSPI Advance Release Calendar** is the authoritative schedule for all MOSPI releases (GDP, IIP, CPI, PLFS and others). — [MOSPI ARC 2025-26](https://mospi.gov.in/sites/default/files/ADVANCE_RELEASE_CALENDAR_2025-26.pdf)
- **GST collections:** the government stopped its formal monthly GST press release in mid-2024, after the May 2024 data released on 1 Jun 2024. June 2024 figures were shared informally, and the CGST/SGST/IGST breakdown was dropped. — [Business Today](https://www.businesstoday.in/latest/economy/story/eyebrows-raised-after-centre-stops-release-of-monthly-gst-data-435599-2024-07-03); [Business Standard editorial](https://www.business-standard.com/opinion/editorial/information-asymmetry-124070700555_1.html)
- **GST data later reappears:** monthly gross and net GST tables appear in PIB factsheets in 2025 (e.g. collections as on 31/10/2025, Oct-24 vs Oct-25). State GST portals also host GSTN "Gross and Net GST revenue collections" monthly files (e.g. Sep 2025). GSTN-sourced newsletters include e-way bill statistics. The resumption date and current cadence are unclear. — [PIB factsheet](https://www.pib.gov.in/FactsheetDetails.aspx?id=150446); [MahaGST GSTN advisory Sep 2025](https://www.mahagst.gov.in/public/uploads/gstnadvisory/1768890142_374%20Gross%20and%20Net%20GST%20revenue%20collections%20for%20the%20month%20of%20Sep,%202025.pdf); [ICSI GST Newsletter Sep](https://www.icsi.edu/media/webmodules/PDR/GST_Newsletter_Sep.pdf)
- **RBI nowcasting DFM:** Bhadury, Ghosh & Kumar (RBI WP 03/2020). Single-index factors are built from 6, 9 and 12 high-frequency indicators: DF-6 domestic activity, DF-9 adds trade and services, DF-12 adds financial indicators. They nowcast quarterly GDP before the official release, which comes about 7-8 weeks after quarter-end, and beat time-series benchmarks. — [RBI WPS 03/2020 PDF](https://rbidocs.rbi.org.in/rdocs/Publications/PDFs/WPSN320202AC73A5810774AF581F011FE6C42222F.PDF); [Central Banking](https://www.centralbanking.com/central-banks/economics/economic-modelling/4747071/rbi-economists-build-nowcast-using-dynamic-factor-model)
- **Academic nowcasting of Indian GDP (Oxford Bulletin, KCL):** a factor model beats bridge equations and other benchmarks, but *only for the final GDP release, not the first release*. Revisions matter. — [KCL repository PDF](https://kclpure.kcl.ac.uk/ws/files/101028693/India_21_07_17.pdf)
- **Electricity data in a composite GDP nowcast** (PMC 2025). — [PMC12148135](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12148135/)
- **Night lights:** the RBI Bulletin uses satellite night-light intensity to track short-term *state-level* activity. An arXiv paper links Indian GDP to night lights. Neither is about stock returns. — [RBI Bulletin](https://rbi.org.in/SCRIPts/BS_ViewBulletin.aspx?Id=24519); [arXiv 2103.03179](https://arxiv.org/abs/2103.03179v1)
- **Monsoon:**
  - IIMB Management Review (2021): the initial IMD monsoon forecast announcement produces significant post-announcement CARs for CNX 500 stocks, larger for "monsoon-sensitive" stocks. — [IIMB Management Review](https://www.iimb.ac.in/imr/previous-issues/effect-sep-2021.php)
  - A 2026 regime-switching dataset study finds direct monsoon effects on sectoral indices inconsistent and limited, with conditional effects in some sectors. — [Mendeley Data](https://data.mendeley.com/datasets/tkt4zj38xt/1)
  - Business Standard data: the five wettest years averaged 8.98% market returns vs 25.7% for the five driest. Market and monsoon rarely move in lockstep. — [Business Standard](https://www.business-standard.com/amp/markets/stock-market-news/market-returns-rarely-move-in-lockstep-with-monsoon-rain-shows-data-125052701653_1.html)

### Inferences
**Release calendar and lag table.** Rows not cited above are practitioner knowledge, not re-verified. Check each against the publisher's calendar.

| Series | Publisher | Typical release | Lag | Revised? | Use in equity model |
|---|---|---|---|---|---|
| Auto sales (OEM dispatches) | Companies (1st of month); SIAM (mid-month); VAHAN registrations (daily dashboard) | 1st-2nd | ~1 day; VAHAN near real-time | SIAM vs company differ | Autos sector, rural demand |
| HSBC India Manufacturing / Services PMI (S&P Global) | S&P Global | 1st and 3rd business day; flash about 10 days before month-end | ~0 days | Flash revised | Cyclicals; global-comparable diffusion |
| GST gross collections | MoF/GSTN (see above) | ~1st (cadence changed 2024) | ~1 day | Yes | Consumption and formal activity |
| E-way bills | GSTN | Early month | Days | Minor | Goods movement, a leading indicator for IIP |
| Power demand / generation | Grid-India daily reports; CEA monthly | Daily | T+1 | Minor | Real-time industrial activity |
| Rail freight, port cargo, diesel/petrol sales (PPAC) | Railways, IPA, PPAC | Early-mid month | ~1-2 weeks | Minor | Industrial and transport activity |
| Bank credit and deposit growth | RBI (fortnightly, every other Friday; sectoral monthly) | Fortnightly | ~2 weeks | Minor | Banks/NBFC sector, credit cycle |
| CPI | MOSPI | 12th | ~12 days | Yes (final) | Rates and RBI policy, consumption |
| WPI | DPIIT | ~14th | ~14 days | Yes (final after 2 months) | Margins of input-intensive sectors |
| IIP and core-8 industries | MOSPI / DPIIT (core ~20th) | 28th / ~20th | 28 / ~20 days | Yes | Industrial cycle |
| Trade balance | MoC | ~15th | ~15 days | Yes | INR, current account |
| GDP (quarterly) | MOSPI/NSO | ~end of 2nd month after quarter | ~60 days | Multiple vintages | Slow anchor; revisions large |
| RBI MPC decisions | RBI | 6 meetings a year | Event | No | Rate path; banks, NBFCs, rate-sensitives |
| Monsoon (IMD daily rainfall vs LPA; April/May forecasts) | IMD | Daily June-Sep | T+1 | No | Rural, FMCG, agri inputs, tractors |
| Card and UPI spending | NPCI (UPI monthly, ~1st); RBI payment-system data | 1st / monthly | ~1 day-1 month | Minor | Consumption nowcast |
| Night lights (VIIRS) | NASA/NOAA | Monthly composites | ~1 month+ | Reprocessed | State activity; experimental |

- **Feature engineering:** transform every macro series into (a) a YoY or 3m/3m-saar growth rate, (b) a surprise vs consensus (Bloomberg or Reuters polls, where available), and (c) a factor-model nowcast of GDP and IIP, in the spirit of RBI's DFM. Feed the *surprise* and *nowcast revision* into the equity model, not the level.
- Macro data is most useful for sector allocation (autos ← vehicle sales and VAHAN; banks ← credit growth; FMCG/rural ← monsoon, tractors, rural wages; cement and steel ← power, e-way bills, core-8). It is less useful for Nifty direction.

### Gaps
- Current GST release status (formal PIB release vs GSTN files) and e-way-bill publication cadence were not confirmed.
- PMI, VAHAN, Grid-India, PPAC and NPCI release-date details were not re-verified.
- No Indian study was found linking high-frequency macro surprises to 3-6 month equity or sector returns.
- No evidence was found on card-spending panels (private) or satellite data products sold for India.

---

## 5. Global inputs: US yields, DXY, crude, China, global risk appetite

### Takeaway
The transmission channels to Indian equities are well described: US yields and the dollar drive FPI flows and the INR; crude drives the trade deficit, inflation and the INR. However, this session's searches returned mainly commentary rather than formal spillover estimates. A useful valuation input is the spread between the Indian equity earnings yield and the US 10-year yield.

### Cited Findings
- **US yields → FPI:** higher US yields raise the risk-free alternative and pull money from EM equities. A large share of FPI AUM in Indian equities is US-domiciled, so the effect shows up quickly in flow data. This is media commentary. — [Outlook Money](https://www.outlookmoney.com/invest/us-10-year-bond-yield-near-5-percent-impact-indian-markets-fpi-flows)
- **Dollar and INR:** rising US yields usually come with a stronger dollar, which pressures the INR. — [IIFL blog](https://www.indiainfoline.com/blog/why-indian-investors-must-worry-about-us-bond-yields-and-the-dollar-index)
- **Crude:** India imports more than 85% of its oil, so crude spikes widen the import bill, pressure the INR and feed inflation. — [Outlook Money](https://www.outlookmoney.com/invest/what-rising-us-treasury-yields-mean-for-indian-markets)
- **Valuation spread:** the Sensex earnings yield minus the US 10-year yield turned negative (Feb 2024) for the first time in about 15 years. That makes Indian equities relatively less attractive to FPIs. — [Business Standard](https://www.business-standard.com/economy/news/spread-between-sensex-earnings-yield-us-govt-bond-yield-turns-negative-124021401568_1.html)
- **Pace matters:** a gradual rise in US yields is less disruptive than a sudden jump. The US 10-year briefly crossed 5% (5.01%) in 2026, the first time since 2023. — [Kotak Neo](https://www.kotakneo.com/news/global-markets/us-10-year-treasury-yield-rise-and-impact-on-indian-markets/)
- **Statsguru:** an analysis of rising US yields against the Indian market. — [Business Standard Statsguru](https://www.business-standard.com/markets/news/statsguru-analysing-impact-of-rising-us-bond-yields-on-indian-stock-market-123102900925_1.html)

### Inferences
- **Global feature set (all daily and free or cheap, e.g. FRED or exchange data):**
  - US 10-year and 2-year yields, and US real yields (TIPS).
  - DXY and USD/INR, plus the 1-year USD/INR forward premium.
  - Brent crude in INR terms.
  - VIX, MOVE and US high-yield OAS as global risk appetite.
  - MSCI EM vs India relative performance.
  - China: Caixin/NBS PMI, CNY, the Hang Seng/China A-share level (rotation competitor for EM flows), and copper and iron ore (metals sector).
  - Fed funds futures-implied path.
  - The India-US earnings-yield spread.
- Timing: US closes after Indian markets. Align US day t data to Indian day t+1 to avoid look-ahead.
- Global variables mostly explain the FPI-flow and INR channels. Given the declining FPI influence (Section 3), their weight may be lower post-2015 and post-2023 than in older studies. Let coefficients vary over time.

### Gaps
- No formal academic or central-bank estimates of US-yield, DXY or crude spillovers to Indian equities at 3-6 month horizons were retrieved in this session. RBI/BIS/IMF EM-spillover papers should be consulted.
- No evidence was retrieved on Chinese data as a predictor for Indian equities.

---

## 6. Real-time/daily ingestion architecture: point-in-time, vintages, latency, revisions, asynchronous data, online updating

### Takeaway
The main risk for a daily-ingesting 3-6 month model is look-ahead bias from revised macro data, restated fundamentals and filing-date misalignment, not missing signals. Store every observation bitemporally (event time and knowledge time), keep vintages, simulate the "ragged edge" in backtests, and use state-space or mixed-frequency methods for asynchronous inputs. Revisions to Indian GDP and IIP make vintage storage essential.

### Cited Findings
- **Real-time vintage datasets matter for nowcast evaluation.** A UK study built a mixed-frequency real-time dataset with over 10 years of vintages. — [LSE CFM DP 2018-24](https://www.lse.ac.uk/CFM/assets/pdf/CFM-Discussion-Papers-2018/CFMDP2018-24-Paper-Revised.pdf)
- **Modelling revisions improves first-release nowcasts.** A revision-augmented DFM (RA-DFM) beats a standard DFM in real time when forecasting the first GDP release. — [Bank of England WP 2018 "Uncertain Kingdom"](https://www.bankofengland.co.uk/-/media/boe/files/working-paper/2018/uncertain-kingdom-nowcasting-gdp-and-its-revisions.pdf)
- **Indian DFM accuracy differs for first vs final GDP releases.** Target choice and vintage handling matter. — [KCL/OBES](https://kclpure.kcl.ac.uk/ws/files/101028693/India_21_07_17.pdf)
- **Ragged-edge simulation:** apply the data-vintage process to simulate staggered releases and avoid look-ahead in backtests. — [MathWorks nowcasting example](https://www.mathworks.com/help/econ/nowcast-gdp-from-long-short-term-memory-neural-network.html)
- **Methods for mixed frequency and real time:**
  - Mixed-frequency VARs with time-varying parameters for real-time forecasting (J. Forecasting 2025). — [Heinrich et al.](https://macau.uni-kiel.de/servlets/MCRFileNodeServlet/macau_derivate_00008509/Journal%20of%20Forecasting%20-%202025%20-%20Heinrich%20-%20Real%E2%80%90Time%20Forecasting%20Using%20Mixed%E2%80%90Frequency%20VARs%20With%20Time%E2%80%90Varying%20Parameters.pdf)
  - Gaussian-process nowcasting with mixed-frequency data. — [arXiv 2402.10574](https://arxiv.org/pdf/2402.10574)
  - Dynamic mixed-frequency synthesis. — [arXiv 1712.03646](https://arxiv.org/pdf/1712.03646)
  - St. Louis Fed real-time research. — [St. Louis Fed WP 2015-030](https://s3.amazonaws.com/real.stlouisfed.org/wp/2015/2015-030.pdf)
- **IIP is published as a Quick Estimate and later a Final Estimate**, so the vintage must be stored. — [PIB](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2122427&reg=48&lang=2)
- **Release times are 4 pm IST for IIP and CPI**, during Indian market hours. This affects same-day vs next-day alignment. — [Business Standard](https://www.business-standard.com/amp/industry/news/mospi-announces-advancing-of-release-time-of-iip-cpi-data-to-4-pm-124110501248_1.html)

### Inferences
- **Schema:** every record carries `entity, variable, period_ref, value, published_at (timestamp IST), ingested_at, source, vintage_id, is_revision`. Features as of date D use only `published_at <= D cutoff`. US data is shifted by one Indian trading day.
- **Corporate data PIT:**
  - Use the exchange filing timestamp, from the NSE/BSE announcement XBRL or PDF.
  - Retain as-reported financials. Survivorship-free universes need delisted securities.
  - Index membership must be historical. NSE Indices publishes reconstitution circulars.
  - Shareholding is quarterly with a ~21-day lag, so the latest available pattern can be up to about 110 days stale.
- **Asynchronous and missing data:**
  - Forward-fill with an explicit "age of data" feature, or use a state-space / Kalman nowcast layer (DFM) that outputs a daily latent macro factor and its uncertainty.
  - Feed the latent factor into the equity model, not raw sparse series.
  - Add missingness indicators for structurally absent series, such as the GST breakdown after 2024.
- **Structural breaks to tag:**
  - SEBI F&O changes in 2024-25 (weekly expiries, lot sizes).
  - IIP lag change in Apr 2025.
  - GST release change in mid-2024.
  - COVID in 2020.
  - FPI→DII dominance shift around 2023.
  - Base-year revisions of CPI, IIP and GDP. A new base year is expected around 2026; verify.
- **Online updating:** for 3-6 month targets, labels arrive only 63-126 trading days later. Daily retraining adds little, because overlapping labels create heavy autocorrelation. Instead:
  - Refit weekly or monthly with purged and embargoed walk-forward CV.
  - Update the *feature/nowcast layer* daily via Kalman filtering.
  - Monitor feature drift.
  - Treat daily ingestion as updating the *conditioning information*, not the model parameters.
- **Latency budget:** for a 3-6 month horizon, end-of-day batch (about 7-9 pm IST, after NSE/NSDL/exchange flow files post) is sufficient. Real-time tick feeds add cost without clear value.

### Gaps
- No India-specific real-time vintage macro database, equivalent to ALFRED or the Philadelphia Fed RTDSM, was identified. RBI DBIE and MOSPI generally overwrite with the latest data, so vintages likely must be self-archived from the date ingestion begins. Not verified.
- No literature was retrieved specifically on PIT databases for equity-return forecasting in India.

---

## 7. Licensing and access: NSE/BSE products, free vs paid sources

### Takeaway
Free official sources cover most of the inputs for a daily-EOD model:
- NSE/BSE archives (bhavcopies, F&O, participant OI, bulk/block deals, corporate filings).
- RBI DBIE, MOSPI, NSDL FPI and AMFI.

Commercial redistribution or systematic bulk use of exchange data requires licensing through NSE Data & Analytics, with EOD capital-market and F&O data at ₹1,00,000 per year per site per medium. Deep fundamentals history (CMIE Prowess, Capitaline) and analyst consensus are the main paid needs.

### Cited Findings
- **NSE's data and info-vending arm is NSE Data & Analytics Ltd** (formerly DotEx International), a step-down 100% subsidiary of NSE. Products include L1/L2/L3 and tick-by-tick streaming feeds, snapshot feeds, EOD data and historical data. — [NSE Data & Analytics](https://www.nseindia.com/nse-data-and-analytics); [DotEx terms of use](https://dotexdata.nseindia.com/TermsAndConditions/TermsofUse.pdf)
- **Domestic EOD pricing:** Capital Market ₹1,00,000 and Futures & Options ₹1,00,000 per annum per site per medium. Realtime non-display fees are tiered. Lower data levels are priced at 25% of the full fee. — [NSE pricing file, domestic (Mar 2026)](https://nsearchives.nseindia.com//web/mediaattachment/2026-03/NSE_Pricing_file_-_Domestic_clients_20260309171343.pdf); [international (USD)](https://nsearchives.nseindia.com//web/mediaattachment/2026-03/NSE_Pricing_file_-_International_clients_20260309171502.pdf)
- **Delayed data:** vendors may display data delayed 15 minutes or more on their terminals without extra display fees. Feeds delayed beyond 15 minutes are priced as 15-minute delayed. — [NSE 15-min delayed tariff](https://nsearchives.nseindia.com/web/sites/default/files/inline-files/Download_15mins_delayeddata_tariff.pdf)
- **Other products tariff** (effective Apr 2025) and the EOD/historical subscription pages. — [NSE Other Products Tariff 01-04-2025](https://nsearchives.nseindia.com/web/sites/default/files/inline-files/Other_Products_Tariff_01042025_.pdf); [EOD/historical subscription](https://www.nseindia.com/market-data/eod-historical-data-subscription)
- **NSE data sharing and usage policy:** historical tick data is offered to prospective or new clients on a trial basis, with extension beyond 6 months requiring written approval. — [NSE Data Sharing & Usage Policy](https://nsearchives.nseindia.com/web/sites/default/files/inline-files/NSE_Data_Sharing%26Usage_Policy.pdf)
- **NSE Indices data** (index values, constituents, historical) is licensed via NSE Indices Ltd. No public fee schedule was found. — [NSE Indices data subscription](https://www.nseindia.com/static/nse-indices/index-data-subscription)
- **CMIE Prowess:** Prowess IQ covers about 37,780 companies' financials. An institutional 2021 invoice shows ₹2,55,000 for a 365-day Prowess IQ subscription; this is dated and for one buyer only. Prowess dx is the bulk-download academic delivery. — [IIT Guwahati Prowess IQ guide](https://www.iitg.ac.in/lib/prowessIQ.pdf); [college invoice PDF](https://bhavansvc.ac.in/NAAC/criteria/criteria%203/3.5.2/CMIE%20Software(2020-21).pdf); [IIM Calcutta Prowess dx](https://library.iimcal.ac.in/cmie-prowessdx/)
- **RBI DBIE / historical database** is the free official source for monetary, banking, credit, FX and rates series. — [RBI database](https://rbi.org.in/Scripts/bs_viewcontent.aspx?Id=3480)
- **MOSPI releases and calendar** are free. — [MOSPI ARC](https://mospi.gov.in/sites/default/files/ADVANCE_RELEASE_CALENDAR_2025-26.pdf)
- **Trendlyne aggregates SAST, insider and pledge disclosures per company** (web). — [Trendlyne](https://trendlyne.com/equity/insider-trading-sast/all/SURYODAY/447586/suryoday-small-finance-bank-ltd/)

### Inferences
**Source map (licensing details beyond those cited are practitioner knowledge, not re-verified):**

| Need | Free / official | Paid / vendor |
|---|---|---|
| Prices, volumes, delivery % | NSE/BSE daily bhavcopy archives | NSE Data & Analytics EOD/historical license (needed for commercial or redistribution use); vendors (Bloomberg, LSEG, TrueData, Global Datafeeds) |
| F&O, OI, participant-wise OI, India VIX | NSE archives (daily) | NSE historical F&O, tick data |
| FII/DII flows | NSE/BSE daily provisional; NSDL FPI Monitor (daily, fortnightly sector) | Vendor-cleaned series |
| MF flows and holdings | AMFI monthly; AMC monthly portfolio disclosures | Value Research, ACE MF |
| Filings: results, shareholding, pledges, insider, bulk/block | NSE/BSE corporate announcements and XBRL | Trendlyne, Tijori, Screener (cleaned; check ToS for scraping and bulk use) |
| Long fundamentals history (as-reported, delisted) | Not available free in clean form | CMIE Prowess (best academic coverage), Capitaline, ACE Equity, S&P Capital IQ, LSEG Worldscope |
| Analyst consensus and revisions | None | LSEG I/B/E/S, Bloomberg, FactSet, Capital IQ; Trendlyne forecasts (shallower history) |
| News | Exchange filings; RSS of ET, BS, Mint | RavenPack, LSEG MarketPsych, Bloomberg; GDELT (free, global) |
| Macro | RBI DBIE, MOSPI, PIB, GSTN, CEA/Grid-India, PPAC, SIAM, VAHAN, NPCI, IMD | CMIE Economic Outlook (consolidated, with consensus); Bloomberg/Haver for vintages and surveys |
| Global | FRED, exchange data | Bloomberg/LSEG |

- Screener, Trendlyne and Tijori are convenient but are retail products. Their terms generally restrict scraping and commercial reuse, and they may restate history. For a PIT-clean research model, build from exchange filings plus Prowess or Capitaline. This is an inference; the ToS were not checked.

### Gaps
- Pricing for Capitaline, ACE Equity, Trendlyne, Tijori, Screener APIs and CMIE Economic Outlook was not found.
- Current Prowess pricing is unconfirmed. An AWS Marketplace listing at $25,500/12 months could not be tied to a product: [AWS listing](https://aws.amazon.com/marketplace/pp/prodview-z55rtvji27pz4).
- The NSE Indices fee schedule was not found.
- Whether the free NSE archives may legally be used for internal commercial model training without a license was not established. Review the NSE Data Sharing & Usage Policy.
