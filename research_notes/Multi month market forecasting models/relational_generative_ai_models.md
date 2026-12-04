# Relational, Generative/Probabilistic and LLM-based AI Architectures for Stock and Market Prediction (review for a 3-6 month Indian-equity forecaster)

Notes compiled 2026-12-02. Verification legend: items marked **[verified]** were confirmed against a page fetched or searched during this session; items marked **[primary link, not re-verified]** cite the paper's primary location from prior knowledge, and their numbers should be checked before they are quoted in a final report. Backtests are distinguished from rigorous out-of-sample (OOS) evidence throughout.

## 1. Graph and relational stock models (RSR/TGC, HATS, STHGCN, THGNN, MTGNN, FinGAT, HIST, REST, MASTER, StockMixer, DoubleAdapt, CI-STHPAN, hypergraphs, dynamic adjacency, industry/supplier graphs): design, horizons, reproducibility

### Takeaway
Almost every relational stock model in the ML literature (2019-2026) is trained and tested on **1-day (sometimes 1-5 day) horizons** with ranking or IC metrics on NASDAQ/NYSE (2013-2017 era data) or CSI300/CSI800. Reported gains over plain LSTM/GRU/MLP baselines are usually small (often 0.005-0.02 IC). Results are sensitive to data splits, stopping rules and data vendor, and published code often differs from the code that produced the paper's numbers. No reviewed paper shows robust 3-6 month cross-sectional skill from the graph component itself. Treat these designs as useful building blocks (sector/industry message passing, market-state gating, learned adjacency), not as proven long-horizon predictors.

### Cited Findings
**Canonical designs (what each contributes)**
- **RSR / Temporal Graph Convolution (Feng et al., TOIS 2019).** LSTM sequential embeddings plus a "temporal graph convolution" over industry (sector-industry) and Wikidata company-relation graphs. Edge weights are time-sensitive, computed from the current embeddings. Trained with a combined pointwise-regression and pairwise-ranking loss for next-day return ranking. Data: NASDAQ (~1,026 stocks) and NYSE (~1,737 stocks), 2013-2017, 1-day horizon, top-k back-test return as the headline metric. This NASDAQ/NYSE dataset became the de facto benchmark reused by HATS successors, STHGCN, StockMixer, and others. — [Feng et al., arXiv 1809.09441](https://arxiv.org/abs/1809.09441) [primary link, not re-verified]
- **HATS (Kim et al., 2019).** Hierarchical graph attention: attention first selects among neighbours within each relation type, then attends over relation types (Wikidata relations), on top of an LSTM/GRU encoder. Tasks: daily stock and S&P500-index movement classification. — [Kim et al., arXiv 1908.07999](https://arxiv.org/abs/1908.07999) [primary link, not re-verified]
- **STHGCN (Sawhney et al., ICDM 2020).** Spatio-temporal hypergraph convolution: industry hyperedges link many stocks at once, with temporal (WaveNet-style) convolutions, applied to NASDAQ/NYSE daily ranking. It is the prototype for the later hypergraph models (e.g. CI-STHPAN). — I found no primary link in this session; see Gaps.
- **MTGNN (Wu et al., KDD 2020).** A general multivariate time-series GNN with a **graph-learning layer** that builds a sparse, directed adjacency from learnable node embeddings, plus mix-hop graph convolutions and dilated temporal convolutions. It was not built for stocks, but it is the standard template for "learned adjacency when no prior graph exists." It was tested on traffic, electricity, solar and exchange-rate data. — [Wu et al., arXiv 2005.11650](https://arxiv.org/abs/2005.11650) [primary link, not re-verified]
- **FinGAT (Hsu et al., IEEE TKDE 2021).** Hierarchical graph attention: stocks attend within their sector graph, sector embeddings attend to each other, and a multi-task head predicts both the next-week return ranking and the up/down movement, on Taiwan, S&P500 and NASDAQ data. This is one of the few with a **weekly** rather than daily horizon, and it learns a sector-level graph, which is relevant for sector-level outputs. — [Hsu et al., arXiv 2106.10159](https://arxiv.org/abs/2106.10159) [primary link, not re-verified]
- **HIST (Xu et al., 2021, Microsoft/Qlib).** Graph-based "concept-oriented shared information": a module for predefined concepts (industry/theme membership), a module that mines hidden concepts, and an individual-information module, each removing explained components in residual fashion. Data: CSI100/CSI300 via Qlib, with daily features (Alpha360) and next-day return targets, scored by IC/RankIC and top-k precision. — [Xu et al., arXiv 2110.13716](https://arxiv.org/abs/2110.13716) [primary link, not re-verified]
- **REST (Xu et al., WWW 2021).** Relational event-driven model: an event-to-stock effect is propagated through a stock graph with relation-specific propagation, so news about one firm affects its neighbours. Chinese A-shares, daily. — [Xu et al., arXiv 2102.07372](https://arxiv.org/abs/2102.07372) [primary link, not re-verified]
- **THGNN (Xiang et al., CIKM 2022).** Temporal and heterogeneous GNN. It builds a **daily dynamic graph from rolling return correlations** (separate positive and negative edge types), uses a transformer temporal encoder and heterogeneous graph attention, and was evaluated on A-share data with next-day prediction. The authors report deployment in a Chinese fund company. — [Xiang et al., arXiv 2305.08740](https://arxiv.org/abs/2305.08740) [primary link, not re-verified]
- **MASTER (Li et al., AAAI 2024).** Market-Guided Stock Transformer: alternating intra-stock (temporal) and inter-stock (cross-sectional) attention, with a **market-status gating** module that rescales features using index-level information. This is a lightweight regime-awareness mechanism. Data: CSI300/CSI800; metrics IC, RankIC, ICIR, RankICIR. — [arXiv 2312.15235](https://arxiv.org/pdf/2312.15235) [verified]
- **MASTER reproducibility.** The original experiments ran in a **confidential Qlib-based codebase**, so the public code is not the exact original. The Qlib-integrated version uses a different data source, a different time span, and CSI300/CSI500 instead of CSI800, so its results won't match the paper. A June 2025 notice says the Qlib version is not maintained by the authors and that beta and the stopping epoch may need re-tuning. — [SJTU-DMTai/MASTER](https://github.com/SJTU-DMTai/MASTER); [SJTU-Quant/MASTER](https://github.com/SJTU-Quant/MASTER); [gitee mirror notice](https://gitee.com/zhangbeibei_page/MASTER) [verified via search snippets]
- **MASTER's unusual stopping rule.** A 2026 reproduction trained MASTER on CSI300 with the original **loss-threshold stopping rule (train loss ≤ 0.95)** and Adam, and reported IC/RankIC on **4-day forward returns**. Tuning-sensitive stopping rules like this are a reproducibility and overfitting risk. — [Nyström attention reproduction, arXiv 2609.08106](https://arxiv.org/pdf/2609.08106) [verified via search snippet]
- **StockMixer (Fan & Shen, AAAI 2024).** An MLP-Mixer variant: indicator mixing, multi-scale time mixing, and stock mixing through a low-rank "market" hidden layer (stocks → latent market states → stocks) in place of an explicit graph. Evaluated on the RSR NASDAQ/NYSE/S&P500 daily datasets. — I found no primary link in this session; see Gaps.
- **CI-STHPAN (AAAI 2024).** Channel-independent PatchTST-style pre-training combined with a spatio-temporal hypergraph attention network. Hypergraphs are built from DTW similarity in addition to industry, for stock selection on NASDAQ/NYSE. — I found no primary link in this session; see Gaps.
- **DoubleAdapt (Zhao, Kong, Shen; KDD 2023).** Not a graph model: a meta-learning wrapper for incremental (rolling) retraining. A data adapter moves features and labels toward a more stable distribution, and a model adapter learns the initialization. It is solved as bi-level optimization, with the upper level trained on the next period's test error. Claims state-of-the-art results on CSI300/CSI500 via Qlib. The code is in the SJTU-Quant Qlib fork. — [arXiv 2306.09862](https://arxiv.org/abs/2306.09862) [verified]
- **Critique of DoubleAdapt.** The 2024 follow-up MetaDA argues that DoubleAdapt "fails to handle the predictable concept drifts" because it adapts using only the latest data. — [MetaDA, arXiv 2401.03865](https://arxiv.org/pdf/2401.03865) [verified via search snippet]

**Horizons, rigor and reproducibility**
- **NGAT (Niu et al., July 2025)** is one of the few papers that tests longer horizons: T = 1, 5, 10 and 21 business days. Return-trend accuracy declines slightly as T grows, while volatility prediction improves. The authors chose **T = 21** as the best balance. They say most graph stock studies focus on next-day prediction. — [arXiv 2507.02018](https://arxiv.org/html/2507.02018v1) [verified]
- NGAT's own finding is that **apart from NGAT, no graph model (GCN, GAT, LSTM+GCN, TGC/RSR-style, AD-GAT) beats a standalone LSTM across all horizons and tasks.** The paper does not report train/test date ranges or seeds and does not discuss leakage. Its claimed accuracies (~0.70-0.75 for direction, including ~0.73-0.76 at T = 1) are implausibly high for return direction. Its own text says typical next-day benchmarks reach 50-60%. — [arXiv 2507.02018](https://arxiv.org/html/2507.02018v1) [verified]
- **Longer backtest window.** A 1909.10660 study ran GNNs on Nikkei 225 constituents with a rolling-window backtest over roughly 20 years, an example of a longer evaluation than the usual 1-2 year test window. — [Matsunaga & Suzumura et al., arXiv 1909.10660](https://arxiv.org/pdf/1909.10660) [verified via search snippet]
- **General benchmark-rigor concern.** Graph-learning benchmarks rarely report confidence intervals, multiple-comparison-corrected pairwise tests or critical-difference diagrams by default, which motivates paired-test benchmarking. — [GraphNetz, arXiv 2605.09099](https://arxiv.org/pdf/2605.09099) [verified via search snippet]
- **Qlib** (Microsoft, 2020) is the common A-share benchmark harness: Alpha158/Alpha360 feature sets, CSI300/CSI500 universes, rolling and incremental workflows. Most HIST, MASTER, DoubleAdapt and TRA numbers come from it, so they share its data-vendor and split conventions. — [Qlib paper, arXiv 2009.11189](https://arxiv.org/abs/2009.11189) [primary link, not re-verified]

**Indian-market relational work**
- An **AAAI 2026** multimodal framework for the Indian market includes a relational encoder for intra-sector dependencies. The authors state that **no public relational dataset for India existed**, so they curated one. — [AAAI 2026 paper (ojs 42266)](https://ojs.aaai.org/index.php/AAAI/article/view/42266/46227) [verified via search snippet only; details not read]
- An NITK multi-level attention GAT recommends top stocks **and sectors** on a NIFTY50 dataset, modelling both stock-stock and stock-sector relations. — [NITK repository](https://idr.nitk.ac.in/handle/123456789/28613) [verified via search snippet]

### Inferences
- For a 3-6 month target, the most transferable ideas are: (a) **industry/sector hierarchy as a prior graph** (FinGAT, HIST, STHGCN hyperedges), which maps directly onto sector-level outputs; (b) a **learned or correlation-based adjacency, refreshed periodically** (MTGNN, THGNN), but built from longer windows such as 1-3 years of weekly returns, because daily-correlation graphs are noisy and mostly capture short-term co-movement; (c) **market-state gating** (MASTER) as a cheap regime conditioner.
- The 1-day benchmark gains do not carry over to multi-month horizons. At 3-6 months, the cross-sectional signal comes mostly from slow characteristics (value, quality, momentum, earnings revisions), as in the asset-pricing literature in Section 4, so a graph module is more likely to help through **pooling information across related firms** (shrinkage, peer fundamentals, supplier shocks) than through price-pattern message passing.
- For Indian data, a relational graph must be built in-house (NSE industry classification, group/promoter-company links, supplier links from annual reports, rolling correlations). The AAAI 2026 note that no public Indian relational dataset existed supports this.
- Reproducibility hygiene the user's model should adopt, since these papers often lack it: fixed date-based splits with purge/embargo gaps equal to the label horizon, multiple seeds, paired tests against a strong LightGBM/MLP baseline, and no early stopping on the test period.

### Gaps
- No primary-source links or reported numbers were verified in this session for STHGCN (Sawhney et al., ICDM 2020), StockMixer (AAAI 2024) or CI-STHPAN (AAAI 2024). Their designs are described from prior knowledge.
- Exact IC figures for HIST, MASTER and DoubleAdapt on CSI300 were not retrieved. Get them from the papers' tables before comparing.
- I found no published replication study that re-runs the main stock GNNs (RSR, HATS, HIST, THGNN, MASTER, StockMixer) under one protocol and shows which gains survive. A QuantBench "industrial-grade" benchmark platform surfaced in search but was not read.
- No paper found tests supplier/customer graphs at 3-6 month horizons on any market.

## 2. Weather-forecasting-inspired designs (GraphCast, GenCast, FGN/WeatherNext 2, encode-process-decode GNNs) and finance adaptations

### Takeaway
DeepMind's weather models give a mature, rigorously evaluated template for **probabilistic, joint (spatially coherent) forecasting on graphs**. GraphCast is a deterministic encode-process-decode GNN. GenCast is a conditional diffusion model producing ensembles. FGN (WeatherNext 2) is trained only on marginal CRPS but produces coherent joint samples via a learned global noise vector, an ensemble of models, and autoregressive rollout. The FGN recipe is the most directly portable to a multi-stock/sector/market scenario generator: it is cheap to sample and has a proper-scoring-rule loss. I found no peer-reviewed finance adaptation of GenCast or FGN.

### Cited Findings
- **GraphCast (Lam et al., Science 2023).** Encode-process-decode GNN: the encoder maps a 0.25° lat-lon grid onto a multi-mesh icosahedral graph, the processor runs 16 message-passing layers, and the decoder maps back to the grid. It is deterministic, has a 6-hour step, is rolled out autoregressively to 10 days, and is trained on ERA5 reanalysis with an MSE loss over multi-step rollouts. — [Lam et al., arXiv 2212.12794](https://arxiv.org/abs/2212.12794) [primary link, not re-verified]
- **GenCast (Price et al., Nature 2024/25).** Conditional diffusion model on the sphere. It generates 15-day global ensemble forecasts at 0.25° and beats ECMWF's ENS. It is trained on 40 years of ERA5 (1979-2018) with a standard denoising objective, trained only on single-step prediction and rolled out autoregressively. One 15-day forecast takes about 8 minutes on a TPUv5. — [GenCast arXiv 2312.15796](https://arxiv.org/abs/2312.15796) [verified]
- The share of verification targets where GenCast beats ENS differs by version: arXiv v1 says **>96% of 1,320 targets** on CRPS and ensemble-mean RMSE, v2 says **97.4%**, and the frequently quoted "97.2%" was not confirmed. — [arXiv 2312.15796 v1/v2](https://arxiv.org/html/2312.15796v2) [verified via search snippets]; Nature DOI 10.1038/s41586-024-08252-9
- **FGN, the Functional Generative Network (Alet et al., Google DeepMind, 2025), "Skillful joint probabilistic weather forecasting from marginals".** Trained on **fair CRPS of the marginals only**. Aleatoric uncertainty comes from a **low-dimensional global noise vector injected through conditional normalization layers**, which forces every location to share a common perturbation. Epistemic uncertainty comes from an **ensemble of independently trained models**. Architecture: sparse GNN encoder → graph-transformer processor on a 6-times-refined icosahedral mesh → GNN decoder. Two arXiv IDs circulate: Google's developer guide cites 2506.10772, a Hugging Face card cites 2506.14285. — [arXiv 2506.10772](https://arxiv.org/html/2506.10772v1); [Hugging Face WeatherNext2 card](https://huggingface.co/OneScience-Group/WeatherNext2) [verified via search snippets]
- **WeatherNext 2** is built on FGN, and Google says it surpasses its previous WeatherNext model on **99.9% of variables**. Google's developer docs now recommend **WeatherNext 3** for new projects. — [Google blog](https://blog.google/technology/google-deepmind/weathernext-2/?linkId=27987866); [WeatherNext developer guide](https://developers.google.com/weathernext/guides/models-wn2) [verified via search snippets]

### Inferences
- **Mapping to markets:** grid points ≈ stocks; mesh/latent nodes ≈ sectors, factors or the market; encoder ≈ stock→sector/factor aggregation; processor ≈ message passing among sectors and factors plus macro nodes; decoder ≈ sector/factor→stock. This hierarchical graph gives stock-, sector- and market-level outputs that are consistent by construction (sector forecasts as aggregates of the stock paths).
- **The FGN noise trick is a natural fit for finance.** A shared low-dimensional noise vector feeding every stock is effectively a **latent factor shock**, which yields cross-sectionally correlated scenarios (market and sector co-movement) while training only on per-stock CRPS. That is far cheaper than diffusion and avoids estimating an explicit high-dimensional covariance. Worth checking with an energy or variogram score that the joint dependence is actually right (Section 3).
- Key differences that limit transfer: weather has known physics, decades of dense stationary-ish reanalysis data and high signal-to-noise. Monthly equity returns have very low signal-to-noise (OOS R² around 0.4% per month, Section 4), heavy tails and regime shifts. Expect most of the value to come from calibrated **spread and dependence** (volatility, correlation, tail risk) rather than the mean.
- Autoregressive rollout (weekly or monthly steps to 3-6 months) compounds errors. Weather models use multi-step rollout fine-tuning to counter this. For markets, direct multi-horizon heads (predicting the 3- and 6-month outcomes directly) may be more robust than rollout, though rollout gives sample paths.

### Gaps
- I found no peer-reviewed paper that adapts GraphCast, GenCast or FGN to equity markets. Treat any finance analogue as novel or untested.
- FGN's exact quantitative skill vs GenCast and ENS (CRPS improvements, speed-up) was not retrieved, and the correct arXiv ID (2506.10772 vs 2506.14285) is unresolved.
- WeatherNext 3's architecture was not researched.

## 3. Generative and probabilistic models for joint scenarios (TimeGrad, CSDI, TSDiff, flows, Quant GANs, VAEs/FactorVAE, score-based) and proper scoring rules (CRPS, energy, variogram)

### Takeaway
General time-series diffusion models (TimeGrad, CSDI, TSDiff) are validated on electricity, traffic and solar data with CRPS-sum, not on equity cross-sections at multi-month horizons. Finance-specific generative work (Quant GANs, diffusion scenario generators, diffusion factor models) mostly tests **stylized-fact realism** (fat tails, volatility clustering, leverage effect), not forecast skill under proper scoring rules. FactorVAE is the main relational/latent-factor generative stock predictor, again at daily horizons on A-shares. A factor-structured generator, evaluated with CRPS plus energy and variogram scores on held-out periods, is the most defensible design.

### Cited Findings
- **TimeGrad (Rasul et al., ICML 2021).** An autoregressive RNN conditions a DDPM that samples the next multivariate step. Evaluated with CRPS-sum on Exchange, Solar, Electricity, Traffic, Taxi and Wikipedia. — [arXiv 2101.12072](https://arxiv.org/abs/2101.12072) [primary link, not re-verified]
- **CSDI (Tashiro et al., NeurIPS 2021).** Conditional score-based diffusion with temporal and feature-wise transformers, built for imputation and also used for forecasting. — [arXiv 2107.03502](https://arxiv.org/abs/2107.03502) [primary link, not re-verified]
- **TSDiff (Kollovieh et al., NeurIPS 2023, "Predict, Refine, Synthesize").** An unconditional diffusion model trained once and steered at inference time with self-guidance for forecasting, and usable to refine a base forecaster's predictions. — [arXiv 2307.11494](https://arxiv.org/abs/2307.11494) [primary link, not re-verified]
- **Quant GANs (Wiese et al., Quantitative Finance 2020).** Temporal convolutional generator and discriminator that reproduce S&P 500 stylized facts (heavy tails, volatility clustering, leverage effect). It is a single-asset scenario generator, not a forecaster. — [arXiv 1907.06673](https://arxiv.org/abs/1907.06673) [primary link, not re-verified]
- **FactorVAE (Duan et al., AAAI 2022).** A VAE whose latent variables are dynamic factors. A "prior" factor predictor sees only history, while the "posterior" encoder sees future returns during training, and the gap is distilled. It outputs a return mean and variance per stock, so it supports risk-aware ranking. Evaluated on A-shares, daily, via Qlib-style data. — [AAAI 2022](https://ojs.aaai.org/index.php/AAAI/article/view/20369) [primary link, not re-verified]
- **Diffusion Factor Models (Chen, Xu, Xu, Zhang; arXiv 2504.06566; v1 April 2025, revised January 2026).** Exploits the low-dimensional factor structure of returns by decomposing the score function. This is the closest work to a cross-sectional generative return model. — [arXiv 2504.06566](https://arxiv.org/abs/2504.06566v4) [verified via search snippet]
- **Other recent finance diffusion generators:**
  - Lesniewski & Trigila (arXiv 2412.00036): score-matching synthetic market data, claiming better tail consistency than a GAN predecessor.
  - Fukunishi, Qiu & Takahashi (CARF/CIRJE working paper): claim to beat GBM, GARCH, VAEs and earlier diffusion methods on higher moments and tails, with regime-conditional generation.
  - Kim, Choi & Kim (arXiv 2507.19003, July 2025): transformer denoising score matching that reproduces heavy tails, volatility clustering and the leverage effect.
  - None of these, in search snippets, report CRPS or energy-score forecast evaluation. — [arXiv 2412.00036](https://arxiv.org/pdf/2412.00036v3); [CARF-F-627](https://ideas.repec.org/p/cfi/fseres/cf627.html); [arXiv 2507.19003](https://arxiv.org/abs/2507.19003v1) [verified via search snippets]
- **Proper scoring rules.**
  - CRPS and the energy score are strictly proper; the energy score is the multivariate generalisation and reduces to CRPS in one dimension (Gneiting & Raftery 2007). — [Gneiting & Raftery, JASA 2007, DOI 10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437) [primary link, not re-verified]; univariate equivalence also stated in [arXiv 2607.01171](https://arxiv.org/pdf/2607.01171) [verified via search snippet]
  - The **variogram score** (Scheuerer & Hamill 2015) was introduced because the energy score is weak at discriminating misspecified correlation structure. It scores pairwise differences and so targets dependence directly. — [Scheuerer & Hamill, MWR 2015, DOI 10.1175/MWR-D-14-00269.1](https://doi.org/10.1175/MWR-D-14-00269.1) [primary link, not re-verified]
  - **Fair CRPS** (an ensemble-size-unbiased CRPS) is the training loss of FGN, so marginal proper-score training of ensemble generators already works at scale. — [FGN arXiv 2506.10772](https://arxiv.org/html/2506.10772v1) [verified via search snippet]

### Inferences
- Recommended evaluation stack for 3-6 month sample-path forecasts:
  - per-stock and per-sector CRPS (or quantile/pinball loss) against a climatological or historical-bootstrap baseline, as a skill score;
  - an **energy score** on the joint vector of sector returns;
  - a **variogram score** (p = 0.5) on the stock cross-section, to check correlation structure;
  - PIT histograms and coverage for calibration;
  - rank-based metrics (IC, top-minus-bottom spread) on the sample mean for the investment use case.
- Generator choice: with ~500-2,000 Indian stocks and only ~250-300 monthly observations since 2000, a **factor-structured generator** is more data-efficient than a full diffusion model over all stocks. Options are a FactorVAE/diffusion-factor style model, or an FGN-style shared noise vector plus stock-specific noise.
- Overlapping 3-6 month targets sampled monthly cut the effective sample size sharply; generative models will overfit unless heavily regularised.

### Gaps
- I found no paper that evaluates a cross-sectional equity scenario generator with CRPS, energy and variogram scores at multi-month horizons. This appears to be a genuine gap in the literature.
- FactorVAE's reported numbers (IC and Sharpe on CSI300) and the evaluation details of TimeGrad/CSDI/TSDiff were not re-verified.
- Normalising-flow stock models (e.g. conditional flows for portfolio returns) were not searched specifically.

## 4. Machine-learning asset pricing (Gu-Kelly-Xiu 2020, autoencoder 2021, Chen-Pelger-Zhu, Kelly-Malamud-Zhou "virtue of complexity", transformer AIPM): monthly-horizon results

### Takeaway
This is the best-evidenced literature for the user's horizon. It uses **monthly** data, decades-long OOS periods (recursive expanding windows, typically 1987-2016 or later) and economically meaningful evaluation. Headline results: neural networks have monthly OOS R² of only about 0.4%, yet produce long-short Sharpe ratios of about 1.35 (value-weighted), with shallow nets beating deep ones. GAN-SDF models report OOS Sharpe of about 2.1-2.6. The 2025-26 transformer AIPM reports large reductions in pricing errors from cross-asset attention. These are long-short, frictionless, US-centric results, often driven by small or illiquid stocks.

### Cited Findings
- **Gu, Kelly & Xiu, "Empirical Asset Pricing via Machine Learning" (RFS 2020).** Compares OLS, elastic net, PCR/PLS, GLM, random forests, gradient-boosted trees and NN1-NN5 on about 30,000 US stocks monthly (1957-2016), using 94 firm characteristics, interactions with 8 macro predictors, and 74 industry dummies.
  - The best NN (NN3) has a **monthly OOS R² of about 0.40%**, and shallow networks beat deeper ones.
  - The published abstract reports a **value-weighted long-short decile strategy with an annualized OOS Sharpe of 1.35**. An early 2018 draft claimed Sharpe ratios "in excess of 2.0", so version matters.
  - — [SSRN 3159577](https://papers.ssrn.com/abstract=3159577); [NBER w25398](https://www.nber.org/papers/w25398.pdf) [verified via search snippets]
- **REIT replication (Cambridge CRERC WP 2024-02).** A replication on REITs finds Sharpe ratios of 0.49-0.60 on its data and confirms that **shallow learning outperforms deeper learning**. — [CRERC WP 2024-02](https://www.landecon.cam.ac.uk/sites/default/files/2024-08/CRERC_2024-02%20WP.pdf) [verified via search snippet]
- **Autoencoder asset pricing (Gu, Kelly & Xiu, J. Econometrics 2021).** A conditional autoencoder in which factor loadings are a neural-network function of characteristics and factors are portfolios of returns. This makes it a nonlinear IPCA, reported to beat IPCA, PCA and Fama-French in total and predictive R². — [SSRN 3335536](https://papers.ssrn.com/abstract=3335536) [primary link, not re-verified]
- **Chen, Pelger & Zhu, "Deep Learning in Asset Pricing" (Management Science, 2024).**
  - A GAN-style adversarial estimation of the SDF under the no-arbitrage moment condition. One network estimates the SDF weights, another generates the test assets, and an LSTM summarises macro states.
  - The OOS annual Sharpe is reported as **2.1** in 2019 versions and **2.6 vs 1.7 for a linear benchmark** in an April 2022 draft.
  - The authors attribute the gains to the no-arbitrage constraint and macro conditioning.
  - — [arXiv 1904.00745](https://arxiv.org/pdf/1904.00745v4); [Stanford poster](https://web.stanford.edu/~lych/research/DeepAssetPricing/AI_FinTech_Poster_2019.pdf) [verified via search snippets]
- **Kelly, Malamud & Zhou, "The Virtue of Complexity in Return Prediction" (J. Finance 2024).** Theory and evidence that in market-timing regressions, models with more parameters than observations (random Fourier features on about 15 macro predictors, ridge-less limit, 12-month rolling windows, monthly US market return) can produce higher OOS Sharpe ratios, even when OOS R² is near zero or negative. — [NBER w30217](https://www.nber.org/papers/w30217) [primary link, not re-verified]
- **Nagel critique.** Subsequent critiques, notably Nagel's "Seemingly Virtuous Complexity", argue the effect reflects an implicit volatility-timed momentum strategy that comes from the short training windows, rather than complexity per se. — Not re-verified in this session; see Gaps.
- **Kelly, Kuznetsov, Malamud & Xu, "Artificial Intelligence Asset Pricing Models" (NBER w33351, January 2025, revised June 2026).**
  - Embeds a **transformer in the SDF**, using cross-asset attention to share conditional pricing information across stocks.
  - Builds a linear-transformer surrogate to decompose how the model prices assets.
  - Reports "large reductions in pricing errors" vs earlier ML models; evaluation focuses on OOS Sharpe and pricing errors for anomaly portfolios.
  - — [NBER w33351](https://www.nber.org/papers/w33351) [verified]
  - A VoxEU column says the AIPM achieved higher OOS Sharpe ratios than traditional and other ML pricing models. — [CEPR/VoxEU column](https://cepr.org/index%2ephp/voxeu/columns/artificial-intelligence-and-asset-pricing-power-transformers) [verified via search snippet]
  - The exact Sharpe values were not retrievable from the NBER landing page.

### Inferences
- The AIPM is conceptually the asset-pricing counterpart of MASTER and HIST: **attention across stocks is a learned relational graph**. At monthly frequency it is the only relational architecture in this review with serious OOS evidence. It is the most relevant template for a 3-6 month Indian model: monthly characteristics in, cross-asset attention, SDF or ranking loss.
- Practical design lessons from GKX:
  - rank-normalise characteristics cross-sectionally each month;
  - shallow (2-3 layer) networks with ensembling over seeds;
  - recursive or rolling refits;
  - report value-weighted results;
  - expect OOS R² below 1% per month, so judge the model by portfolio sorts and calibration, not R².
- Indian-market caveats: a shorter clean history (reliable fundamentals from about 2000-2005), fewer liquid stocks (about 500 with meaningful liquidity), higher costs and impact in small caps, and short-sale constraints. All of these shrink the US long-short Sharpe numbers. Prefer long-only or long-vs-benchmark evaluation.
- At 3-6 months, a 12-month rolling window (as in the virtue-of-complexity work) gives very few independent observations. Use expanding windows with strong regularisation.

### Gaps
- Exact OOS Sharpe and pricing-error numbers for the AIPM were not obtained, nor was its data period.
- Numerical results of the GKX autoencoder paper and Kelly-Malamud-Zhou were not re-verified this session, and the Nagel critique's details were not retrieved.
- I found no replication of GKX-style ML asset pricing specifically on Indian stocks in this session. The adjacent research thread should cover this.

## 5. LLMs for financial prediction (FinBERT, Lopez-Lira & Tang, BloombergGPT, FinGPT, Time-LLM, LLM agents) and look-ahead bias

### Takeaway
LLM-scored news sentiment predicts **short-horizon** (next-day to drift) returns, concentrated in small stocks and negative news, and the profits are shrinking as adoption grows. Look-ahead and memorization bias is a first-order threat for any backtest that uses an LLM trained after the test period. Point-in-time (time-restricted) models or anonymisation are required. Repurposing LLMs as numeric time-series forecasters (Time-LLM style) is not supported: ablations show that removing the LLM does not hurt. For a 3-6 month model, LLMs are best used as **feature extractors** (event tags, sentiment, supply-chain relations) with strict point-in-time controls, not as the forecaster.

### Cited Findings
- **Lopez-Lira & Tang, "Can ChatGPT Forecast Stock Price Movements?" (arXiv 2304.07619; v6 October 2025).**
  - ChatGPT headline scores correlate significantly and positively with **next-day** returns.
  - A long-short strategy earned **over 500% cumulative (before costs), October 2021-December 2022**; an April 2024 version says over 400%, so figures vary across versions.
  - GPT-4 scores also predict the subsequent drift, especially in small stocks and after negative news.
  - Predictive ability rises with model size; GPT-1, GPT-2 and BERT fail.
  - v6 adds that **strategy returns decline as LLM adoption rises**, consistent with improving price efficiency.
  - — [arXiv 2304.07619](https://arxiv.org/abs/2304.07619); [v6](https://arxiv.org/html/2304.07619v6) [verified via search snippets]
- **Glasserman & Lin (2023).** Separate **look-ahead bias** (the model knows what happened after the news) from a **distraction effect** (general knowledge of the company interferes). With anonymised headlines, in-sample performance actually improved, so distraction outweighed look-ahead bias. Out of the model's training sample, look-ahead bias is not a concern but distraction remains. — [arXiv 2309.17322](https://arxiv.org/abs/2309.17322) [verified]
- **Gao, Jiang & Yan, "A Test of Lookahead Bias in LLM Forecasts" (arXiv 2512.23847, December 2025).** Memorization "substantially amplifies the apparent predictive power" of LLM forecasts. The risk is highest for widely reported variables such as stock returns. — [arXiv 2512.23847](https://arxiv.org/html/2512.23847v1) [verified via search snippet]
- **Look-Ahead-Bench (Benhenda, January 2026).** A standardized benchmark for look-ahead bias in point-in-time LLMs within realistic financial workflows. — [arXiv 2601.13770](https://arxiv.org/pdf/2601.13770) [verified via search snippet]
- **Time-restricted LLMs (He, Lv, Manela & Wu, 2025).** They train LLMs on time-restricted text, arguing that masking (as in Glasserman & Lin) "can destroy information". — reported in the search results summary; primary URL not confirmed (see Gaps).
- **Tan et al., "Are Language Models Actually Useful for Time Series Forecasting?" (NeurIPS 2024 Spotlight).** Ablating Time-LLM, OneFitsAll and CALF by removing the LLM or replacing it with a single attention layer or transformer block matched or beat the full models with far less compute. Randomly re-initialising the LLM weights had no impact, so pre-training did not help. — [arXiv 2406.16964](https://arxiv.org/abs/2406.16964); [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6ed5bf446f59e2c6646d23058c86424b-Abstract.html) [verified]
- **Time-LLM (Jin et al., ICLR 2024).** Reprograms time-series patches into text-prototype embeddings for a frozen LLM, with "prompt-as-prefix". — [arXiv 2310.01728](https://arxiv.org/abs/2310.01728) [primary link, not re-verified]
- **BloombergGPT (Wu et al., 2023).** A 50B-parameter model trained on a mixed corpus of about 363B Bloomberg financial tokens plus about 345B general tokens. It was evaluated on financial NLP tasks (sentiment, NER, QA), not on return forecasting. — [arXiv 2303.17564](https://arxiv.org/abs/2303.17564) [primary link, not re-verified]
- **FinGPT (Yang et al., 2023).** An open-source, data-centric framework that LoRA fine-tunes open LLMs on financial news and sentiment. Its forecasting results are mostly small-sample demos. — [arXiv 2306.06031](https://arxiv.org/abs/2306.06031) [primary link, not re-verified]
- **FinBERT (Araci 2019).** BERT further pre-trained on financial text and fine-tuned on Financial PhraseBank sentiment. It is the standard cheap sentiment encoder, though Lopez-Lira & Tang report that BERT-class models fail to forecast returns in their setup. — [arXiv 1908.10063](https://arxiv.org/abs/1908.10063) [primary link, not re-verified]; [Lopez-Lira & Tang](https://arxiv.org/abs/2304.07619) [verified]
- **Chen, Kelly & Xiu, "Expected Returns and Large Language Models" (2022-23).** LLM embeddings of news across 16 international markets predict returns. Larger models such as LLaMA outperform word-based methods and ChatGPT-style sentiment in the authors' tests. — [SSRN 4416687](https://papers.ssrn.com/abstract=4416687) [primary link, not re-verified]
- A LinkedIn summary reports that Chen-Kelly-Xiu extended the Glasserman-Lin masking to people and dates and that their Sharpe ratios barely changed. Treat this as unverified. — [LinkedIn summary](https://sg.linkedin.com/in/teresalam) [unverified secondary source]
- **LLM agents.** Multi-agent trading frameworks such as TradingAgents (arXiv 2412.20138) report backtests over a few months. A 2025 study of long-horizon, broad-universe evaluation ("FINSABER", arXiv 2505.07078) reported that LLM-strategy advantages largely disappear over longer periods and wider universes. — [TradingAgents](https://arxiv.org/abs/2412.20138); [FINSABER](https://arxiv.org/abs/2505.07078) [primary links, not re-verified; treat the claims as tentative]

### Inferences
- **Point-in-time discipline is mandatory.** For any LLM-derived feature in an Indian backtest:
  - use models with a training cutoff before each test window (point-in-time model snapshots), or an older encoder such as FinBERT fine-tuned only on pre-period data;
  - anonymise company names and dates;
  - test whether results degrade after the model's knowledge cutoff (the Gao-Jiang-Yan style test).
  - Indian large caps (Reliance, HDFC Bank, etc.) are heavily covered online, so memorization risk is high.
- The news-sentiment edge is mostly short-horizon drift. Over 3-6 months, LLMs are more plausibly useful for slow features: earnings-call and annual-report tone, guidance changes, governance red flags, and **building the supplier/customer/promoter-group graph** from filings, which feeds the relational model in Section 1.
- Do not use an LLM backbone as the numeric forecaster; the Tan et al. ablations show no benefit.

### Gaps
- The primary URL for He, Lv, Manela & Wu (2025) was not confirmed.
- Exact numbers for the FINSABER and TradingAgents claims were not verified.
- I found no study of LLM sentiment predictability in Indian equities at multi-month horizons in this session.
- The Indian-language (Hindi, regional) news coverage problem was not researched.

## 6. Mixture-of-experts, regime-aware and meta-learning/online-adaptation models for non-stationary markets (concept drift)

### Takeaway
Three main families exist:
- **Routing/MoE over latent market patterns:** TRA (Temporal Routing Adaptor, Qlib).
- **Market-state conditioning:** MASTER's gating, and the macro-conditioning LSTM in Chen-Pelger-Zhu.
- **Meta-learned incremental retraining:** DoubleAdapt and its successor MetaDA.

Evidence comes almost entirely from daily A-share Qlib backtests, with modest IC gains. In the asset-pricing literature, macro-state conditioning and rolling refits are the regime tools with the longest OOS records.

### Cited Findings
- **DoubleAdapt (KDD 2023).** Data adapter plus model adapter, bi-level meta-learning for each incremental update. Claims state-of-the-art results and efficiency on CSI300/CSI500. — [arXiv 2306.09862](https://arxiv.org/abs/2306.09862) [verified]
- **MetaDA (2024).** Argues DoubleAdapt cannot handle *predictable* drifts because it adapts only to the latest data. It proposes dynamic adaptation that models how drift evolves. — [arXiv 2401.03865](https://arxiv.org/pdf/2401.03865) [verified via search snippet]
- **MASTER's market-guided gating.** It uses market (index) status to rescale stock features, a lightweight form of regime conditioning. — [arXiv 2312.15235](https://arxiv.org/pdf/2312.15235) [verified]
- **Chen-Pelger-Zhu.** The macro-state LSTM conditioning is credited, together with the no-arbitrage constraint, for the model's OOS gains. — [arXiv 1904.00745](https://arxiv.org/pdf/1904.00745v4) [verified via search snippet]
- **TRA (Lin et al., KDD 2021, "Learning Multiple Stock Trading Patterns with Temporal Routing Adaptor and Optimal Transport").** Multiple predictor "experts", with a router that assigns each sample to an expert from latent representations and recent per-expert errors. Router training uses optimal transport so that experts are used in balanced proportions. Built into Qlib on CSI300, daily. — [arXiv 2106.12950](https://arxiv.org/abs/2106.12950) [primary link, not re-verified]
- **Virtue of complexity.** Kelly-Malamud-Zhou's short 12-month rolling windows are themselves a form of fast adaptation, and critics attribute part of the gain to that implicit timing rather than to complexity. — [NBER w30217](https://www.nber.org/papers/w30217) [primary link, not re-verified]

### Inferences
- For 3-6 month forecasts:
  - Use **slow regime variables** (rates, term spread, INR/USD, crude oil, FII flows, valuation spreads, realised volatility and dispersion) as conditioning inputs or gating signals. This is MASTER/CPZ-style conditioning, not hard regime switches; regime labels identified in-sample are a look-ahead trap.
  - A small MoE (2-4 experts) with a soft router driven by these state variables is plausible, but with about 20-25 years of monthly Indian data only a handful of distinct regimes exist. Regularise heavily and compare against a single model with state interactions.
  - Monthly rolling or expanding refits with time-decay sample weighting are a cheap, robust baseline before trying DoubleAdapt-style meta-learning, which was designed for daily incremental updates.
- An FGN-style ensemble of independently trained models (Section 2) doubles as a hedge against drift: disagreement among ensemble members is a usable epistemic-uncertainty signal that should widen predictive intervals in unfamiliar regimes.

### Gaps
- The numeric results for TRA and DoubleAdapt (IC deltas on CSI300) were not retrieved.
- I found no regime-aware or MoE stock model evaluated at 3-6 month horizons, nor any tested on Indian data.
- Online conformal calibration methods for keeping intervals calibrated under drift (e.g. adaptive conformal inference) were not covered in this session and may be worth a separate look.
