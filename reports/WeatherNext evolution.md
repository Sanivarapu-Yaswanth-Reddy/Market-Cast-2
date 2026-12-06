# How WeatherNext got better: GraphCast → GenCast → FGN / WeatherNext 2 → Cyclones → WeatherNext 3

Written 2026-12-06. Sources are Google DeepMind / Google papers, blogs and developer docs, plus TechCrunch; they are listed at the end.

**How far to trust the numbers:**
- Numbers taken from abstracts, the main text or Google's own posts are stated as such.
- Figures that came only from a summarised part of a paper are marked "(summary)".
- Figures from an editable wiki are marked "(unverified)".
- All accuracy claims are Google's own evaluations, except the Operational WeatherBench ranking, which comes from Brightband's live evaluation as Google and TechCrunch report it.

## 1. The one-paragraph story

Each generation removed the single biggest limitation of the one before:

| Generation | Limitation it removed |
|---|---|
| **GraphCast (2023)** | Showed that a learned simulator trained on reanalysis could beat the best physics-based deterministic forecast, but it produced one blurry "most likely" future |
| **GenCast (2024)** | Turned that into a calibrated **ensemble** with a diffusion model, beating ECMWF's ENS on 97% of targets, but each member needed many denoising steps |
| **FGN (2025), shipped as WeatherNext 2** | Kept ensemble quality but made each member **one forward pass**: a 32-number noise vector modulates every layer, and the model is trained only on per-location CRPS. Result: 8× faster than GenCast, better on 99.9% of targets, and better-correlated spatial structure "for free" |
| **WeatherNext Cyclones (2025-26)** | Added a specialised training target (≈5,000 observed cyclones), and became the operational leader for tropical cyclones in the 2025 season |
| **WeatherNext 3 (Sept 2026)** | Stopped relying only on a 6-hour-old physics analysis. It ingests a near-live satellite mosaic and learns directly from weather stations and precipitation observations, reaching 5-10 km output refreshed hourly, with precipitation CRPS up to 60% better |

The physics model left the loop step by step: first as the forecaster, then as the uncertainty generator, and finally as the only source of the starting state.

## 2. Timeline and headline numbers

| Generation | Public date | Core idea | Grid / step / horizon | Output | Headline skill | Speed |
|---|---|---|---|---|---|---|
| **GraphCast** (Lam et al., *Science* 382) | Preprint Dec 2022; paper and blog 14 Nov 2023 | Deterministic encode-process-decode GNN on an icosahedral multi-mesh | 0.25° (~28 km), 37 pressure levels; 6 h step; 10 days | One forecast (ensemble mean-like) | Beat ECMWF HRES on >90% of 1,380 targets (2,760 combinations in the preprint); 99.7% of troposphere targets | <1 min for 10 days on one TPU v4 |
| **GenCast** (Price et al., *Nature* 2024) | Preprint Dec 2023; Nature and blog 4 Dec 2024 | Conditional **diffusion** model on the sphere, trained on 40 years of ERA5 | 0.25°; **12 h** step; 15 days; 80+ variables | 50+ member ensemble | Beat ECMWF ENS on 97.4% of 1,320 targets (abstract; the blog says 97.2%, and 99.8% beyond 36 h). Better cyclone tracks, extremes and wind-farm power | 8 min per 15-day member on one TPU v5 |
| **WeatherNext 1** ("Graph" + "Gen") | Product family, launched with GenCast's release | Operational versions: **Gen = GenCast fine-tuned on HRES-fc0** (FGN paper §3.2); Graph = the operational GraphCast line | as above | Data on Earth Engine, BigQuery, Cloud Storage | "More skilful than HRES and ENS" (developer docs) | — |
| **Weather Lab / experimental cyclone model** | 12 Jun 2025 | FGN-type stochastic network trained on reanalysis **plus ~5,000 observed cyclones over 45 years** | 15 days; 50 scenarios | Track, intensity, size, wind radii | 5-day track ≈ **140 km closer than ENS** on 2023-24 Atlantic and East Pacific (ENS's 3.5-day accuracy at 5 days: a "1.5-day gain"). Lower intensity error than NOAA HAFS-A (blog) | — |
| **FGN** (Alet et al., arXiv 2506.10772) → **WeatherNext 2** | Paper 12 Jun 2025; product 17 Nov 2025 | **Functional Generative Network**: graph transformer with a 32-dim noise vector feeding conditional layer norms; 4 independently trained seeds; trained on fair CRPS of the marginals only | 0.25°; **6 h** step; 15 days; 13 levels, 8 surface variables; initialised 4×/day | 64-member ensemble in one forward pass per member | vs GenCast: CRPS better on **99.9%** of targets, mean **6.5%**, up to 18%. vs ENS (2023, summary): better on 99.3%, mean 10.8%, max 27.7%. Cyclone tracks about 24 h of lead time better at 3-5.5 days (summary) | 15-day trajectory just under **1 min on one TPU v5p**; **8×** faster than GenCast |
| **WeatherNext Cyclones** (Alet et al., Nature 2026, paper not read: paywall) | 2026 | WeatherNext 2 specialised for cyclones | 15 days | Tracks and intensities | WN3 paper cites it as "state-of-the-art in operational tropical cyclone prediction during the 2025 hurricane season" (Cangialosi and Martinez, 2026) | — |
| **WeatherNext 3** (Rasp et al., arXiv 2609.03582) | 3 Sep 2026 | FGN scaled up (latent 768 → 1024, processor 24 → 32 layers, ~2.4× parameters), plus an **hourly 11-channel geostationary satellite mosaic** input, **station** and **precipitation-observation** training targets, and a cyclone track output | Hourly 0.1° surface outputs; station head at 0.05° (≈5 km) for temperature and dew point; ~10 km other surface; 25 km atmosphere; 15 days; **new run every hour** | 64-member FGN ensembles (2 seeds + "epistemic dropout") | Upper air ~5% better than WN2 in the medium range (summary). 2 m temperature CRPS up to 30% better than WN2 and 40% better than ENS at short leads (summary). Precipitation CRPS up to **60%** better (vs IMERG), 30% (MRMS), 10% (rain gauges). Most accurate on Brightband's Operational WeatherBench (temperature, wind, humidity). ~10% better than ECMWF AIFS-ENS v2 upper air in week one (6-week live window, summary) | Not stated |

Product notes from Google's developer docs:
- WeatherNext Graph datasets were **deprecated on 29 Jul 2026**.
- WN2 is now called an "older model"; WN3 is recommended for new projects.
- WN3 powers Search, Gemini, Maps, the Maps Platform Weather API and Earth Engine.
- An editable wiki claims WN2, WN2-mini and Cyclones were open-sourced in Aug 2026 without WN3 (unverified).

## 3. Generation by generation: what changed and why it helped

### 3.1 GraphCast: a learned simulator beats the physics model on its own terms

**Architecture:**
- **Encode-process-decode:** the encoder maps the 0.25° lat-lon grid (over a million points) onto a **multi-mesh**: the union of icosahedral meshes from M0 (12 nodes) to M6 (40,962 nodes).
- **Processor:** 16 unshared message-passing GNN layers, with long-range edges from the coarse meshes and local edges from the fine ones.
- **Decoder:** maps back to the grid.
- **Size:** about 36.7 M parameters.
- **Inputs:** the current state and the state 6 hours earlier (5 surface variables plus 6 atmospheric variables on 37 levels).
- **Rollout:** it steps forward 6 h at a time to 10 days.
- **Training data:** ERA5 for 1979-2017.
- **Operational checkpoint:** a 13-level version fine-tuned on HRES analyses (2016-2021) was released for operational use.

**Why it was better:**
- It learned the dynamics directly from 39 years of reanalysis.
- The multi-mesh gives each node one-hop access to both local and planetary-scale neighbours.
- Training with an autoregressive rollout loss (fine-tuning over several steps) reduced error accumulation.
- Result: beat HRES on >90% of 1,380 targets and 99.7% in the troposphere.
- It also improved cyclone tracks (lower median track error over 5 days; Hurricane Lee's Nova Scotia landfall seen about 9 days ahead versus about 6 for traditional forecasts), atmospheric rivers and extreme temperatures.
- 10 days took under a minute on one TPU v4, against hours on a supercomputer for HRES.

**What it could not do:**
- It was trained with a mean-squared-error objective, so as lead time grew it learned to **blur**: it predicted something close to the ensemble mean.
- It gave no probabilities and became over-smooth for extremes at long leads.
- **That limit set GenCast's goal.**

### 3.2 GenCast: from a single answer to a calibrated distribution

**What changed:**
- The forecaster became a **conditional diffusion model** adapted to the sphere. Each 12-hour step starts from noise and iteratively denoises toward a sample of the next state, conditioned on the two previous states.
- Repeating with different noise gives 50 or more ensemble members that each look like real weather (sharp, not blurred).
- It was trained on four decades of ERA5 (data to 2018, test 2019).

**Why it was better:**
- **Sampling replaces averaging:** each member is a plausible weather map rather than a blurred average, so tails, extremes and multi-modal outcomes such as a cyclone turning left or right are represented.
- **Calibration:** beat ENS on 97.4% of 1,320 targets on CRPS and ensemble-mean RMSE, and on 99.8% beyond 36 h.
- **Decision value:** better on extreme heat, cold and wind, on cyclone tracks (Typhoon Hagibis example), and on wind-farm power aggregated over groups of farms. The last one is an early sign that the joint spatial structure was right, not just each grid point.

**What it cost:**
- A diffusion member needs many denoising passes per step: 8 minutes per 15-day member on a TPU v5.
- The 12-hour step is coarser than GraphCast's 6 hours.
- About 57 M parameters in total (per the FGN paper).
- Operationally it was fine-tuned on HRES-fc0 analyses and shipped as **WeatherNext Gen**.

### 3.3 FGN / WeatherNext 2: one pass per member, noise as a function

FGN is the most consequential change, and it is the one MarketCast copies.

**How noise enters:**
- Each ensemble member is a single deterministic forward pass of a graph transformer (GenCast-like encoder/decoder, a 6-times-refined icosahedral mesh, a transformer processor).
- One **global 32-dimensional Gaussian vector z** enters every **conditional layer-norm**.
- The scale and shift of each normalisation depend on z and are **shared across all grid and mesh nodes**.
- So one small draw perturbs the whole function the network computes ("noise in function space"), rather than adding independent noise per pixel.

**Training:**
- **Fair CRPS** on each variable at each location (the marginals), with two samples per training example.
- No joint or spatial loss at all.

**Epistemic uncertainty:**
- **4 independently trained seeds** (a deep ensemble), each producing 14 members, give a 56-member evaluation ensemble; 64 members are used operationally.
- Seed-to-seed differences add model uncertainty on top of the noise, which captures weather uncertainty.

**Scale and data:**
- Much bigger per seed: about 180 M parameters (latent 768, 24 layers) against GenCast's about 57 M in total.
- **6-hour step** (back from GenCast's 12).
- Pre-trained on ERA5, fine-tuned on HRES-fc0; validated on 2022, tested on 2023; autoregressive fine-tuning up to 8 steps.
- About 490 TPU-days to train each seed.

**Why it was better:**
1. **Accuracy:**
   - vs GenCast, CRPS better on 99.9% of targets, average 6.5% and up to 18%; ensemble-mean RMSE better everywhere, average 5.8% (summary).
   - vs ENS, better on 99.3%, average 10.8% (summary), where GenCast managed 96.5% and 4.7% on the same comparison.
2. **Joint structure without a joint loss:**
   - Spatially pooled CRPS improved too: average-pooled 8.7%, max-pooled 7.5%. So did derived quantities that depend on correlations between variables or places, such as 10 m wind speed (4.8%) and the 300-500 hPa thickness (7.8%).
   - The paper notes that marginal CRPS alone does not guarantee this. The working explanation is that a low-dimensional noise shared across the globe, passed through a smooth network, can only produce spatially coherent perturbations. The paper does not prove it.
3. **Speed:** one pass per member, so a 15-day trajectory takes just under 1 minute on a TPU v5p, **8× faster** than GenCast. Hundreds of scenarios become cheap, which matters for tail probabilities.
4. **Cyclones:** track forecasts significantly better than GenCast (p < 0.05), worth about 24 h of lead time at 3-5.5 days (summary).

**Product (WeatherNext 2, 17 Nov 2025):**
- 0.25°, 6-hourly, 15 days, initialised four times a day, 64 members.
- Google's blog says "up to 1-hour" resolution, which the developer docs contradict.
- Beats WeatherNext Gen on "99.9% of variables and lead times".
- Shipped to Search, Gemini, Pixel Weather, the Maps Weather API, Earth Engine, BigQuery and Vertex AI (early access).

### 3.4 WeatherNext Cyclones: specialise the target, not the architecture

**What changed:**
- The same stochastic-network family, trained on **two data sources**: reanalysis, plus a curated database of about 5,000 observed cyclones over 45 years (track, intensity, size, wind radii).
- Reanalysis is too smooth to represent peak cyclone winds, so the observed-cyclone database supplies the intensity signal.

**Results:**
- 5-day track about 140 km closer to the truth than ENS (test years 2023-24, North Atlantic and East Pacific, NHC best tracks, NHC's verification protocol).
- Intensity error lower than NOAA's HAFS-A, a regional physics hurricane model that ENS-class global models usually lose to on intensity.

**Operational use:**
- The US National Hurricane Center watched it live in 2025.
- A CIRA reviewer judged it "comparable or greater skill than the best operational models".
- The WN3 paper cites an NHC-authored verification calling it state-of-the-art in the 2025 season.
- The Nature paper's numbers could not be read (paywall).

**Lesson:** when the training target under-represents the extremes you care about, add a curated dataset for those extremes.

### 3.5 WeatherNext 3: from reanalysis to raw observations, from 25 km to 5 km, from 6-hourly to hourly

**What changed:**

1. **Inputs:**
   - **Before:** WN2 started from a physics analysis that is only available about 6 hours after the observation time.
   - **Added in WN3:** an **11-channel 0.1° hourly geostationary satellite mosaic** with about 1 hour of latency, fed in alongside two analysis frames.
   - **Effect:** a new forecast every hour, starting from the latest satellite view.
2. **Targets:**
   - **Before:** only gridded reanalysis.
   - **Added in WN3:** direct learning from surface **stations** (about 5,000 METAR, about 15,000 Mesonet, about 3,000 ICOADS marine reports per hour; 5% of stations held out). Also gridded precipitation products (IMERG, PARDIG, both 0.1°) and IBTrACS cyclone tracks.
   - **Effect:** a station "head" can be queried anywhere at 0.05° for 2 m temperature and dew point.
3. **Scale:** latent 768 → 1024, processor 24 → 32 layers, about 2.4× WN2's parameters.
4. **Uncertainty:** 2 seeds plus "epistemic dropout" instead of 4 seeds, still 64 members, still FGN noise in the normalisation layers.

**Why it was better:**
- **Upper air:** about 5% better than WN2 in the medium range (summary).
- **2 m temperature:** CRPS up to 30% better than WN2 and 40% better than ENS at short leads (summary).
- **Precipitation:** CRPS up to 60% better (vs IMERG), 30% (vs MRMS radar) and 10% (vs gauges) at early leads. Google says this is "up to 50% more accurate" a day or more ahead.
- **Live evaluation:**
  - **Brightband's Operational WeatherBench:** top ranking on temperature, wind and humidity, ahead of AI models from Google, Microsoft, Nvidia and ECMWF and of the NWS and ECMWF physics models (TechCrunch's reading; no numeric scores published).
  - **ECMWF AIFS-ENS v2:** about 10% better upper air in week one, over a 6-week window (summary).
- **Station forecasts:** lower error than competing global models, even at unseen stations (abstract).

**Stated limitations (paper, summary):**
- Cyclone ensembles are under-spread compared with WN2.
- Mesh artefacts, and per-member station biases with 6-hour jumps.
- Antarctica is poorly constrained.
- Heavy precipitation (above 4 mm per 6 h) is not evaluated, and IMERG is not fully independent of the inputs.
- The live comparison covers only about 6 weeks.
- TechCrunch notes the model still depends on national analyses, so "true direct data assimilation" is not yet achieved.

## 4. The improvement mechanisms, ranked by how much they mattered

1. **The objective defines what you get:**
   - **MSE (GraphCast):** produced a blurred mean.
   - **Diffusion (GenCast):** produced realistic samples.
   - **Fair CRPS on marginals plus structured noise (FGN):** gave calibrated samples at one-pass cost.

   Each change of training objective produced the biggest jump in its generation.
2. **Where the randomness lives:**
   - **Per-pixel noise (diffusion):** needs many passes to turn into coherent weather.
   - **A tiny global noise vector modulating the whole network (FGN):** produces coherent fields in one pass.

   Joint skill then emerges from marginal training. This is the most transferable idea in the family.
3. **Deep ensembles for model uncertainty:**
   - **FGN:** 4 independently trained seeds.
   - **WN3:** 2 seeds plus dropout.

   Noise alone captures weather uncertainty, while seed diversity captures what the model does not know. Both are needed for calibration.
4. **Graph and mesh backbone, kept throughout:** the icosahedral multi-mesh (40,962 finest nodes in both GraphCast and WN3) carries long-range teleconnections cheaply. The processor changed from GNN message-passing to a graph transformer and grew from 16 to 24 to 32 layers.
5. **Fine-tune on the operational starting state:**
   - **Graph and Gen:** pre-trained on ERA5, fine-tuned on HRES-fc0.
   - **Effect:** removes the mismatch between the training data and the live input.
6. **Rollout fine-tuning:** autoregressive training over several steps (FGN: up to 8) controls error growth over 15 days.
7. **Specialised targets for the extremes that matter:** a cyclone database for Cyclones, and station and precipitation observations for WN3.
8. **Fresher, rawer inputs:** satellite mosaics at about 1-hour latency instead of a 6-hour-old analysis. That gave hourly refresh and large short-range gains (WN3).
9. **Scale, where data supports it:**
   - **Parameters:** about 37 M (GraphCast) → about 57 M (GenCast) → about 180 M per seed (FGN) → about 2.4× more (WN3).
   - **Training compute:** about 490 TPU-days per FGN seed.
10. **Evaluation honesty:**
    - **Metrics:** proper scores (CRPS, spatially pooled CRPS, Brier, REV) rather than pretty pictures.
    - **Comparisons:** homogeneous protocols against the strongest operational baseline (HRES → ENS → AIFS-ENS).
    - **Independence:** held-out years and held-out stations, plus a third-party live benchmark (Operational WeatherBench).

## 5. What this means for MarketCast

MarketCast's design document adapts this lineage, so each step has a counterpart.

| WeatherNext lesson | MarketCast status | Implication |
|---|---|---|
| FGN: shared low-dimensional noise in conditional norms; joint skill emerges from marginal CRPS | Copied (`model/fgn.py`, 16-dim noise in CondLN) | In weather, a shared global noise gives *correct* spatial coherence, because the atmosphere really is one coupled field. In equities it gave **too much** co-movement (0.38-0.44 against 0.26 realised; D-35, D-39). The weather assumption that one global draw should move everything coherently does not hold for stocks, whose common component is much smaller. MarketCast-Q's move to estimated loadings and a factor copula is the right departure (spec 11, Q4) |
| Deep ensemble of independently trained seeds for epistemic spread | Partly (one seed per run so far) | Q5's ensemble (Q + LightGBM-long + TFT-long, plus seed replicas) plays this role; FGN needed it to be calibrated |
| Pre-train on reanalysis, fine-tune on the operational analysis | Not applicable as such; the analogue is training on adjusted historical panels, then live end-of-day inputs | Q6's nightly loop must use exactly the features computed in training (a point-in-time store), the equivalent of the HRES-fc0 fine-tune |
| Rollout fine-tuning (up to 8 steps) | `p4_unroll.yaml` exists | At 63-126 sessions, direct heads (D-37) replace rollout; weather goes the other way because its dynamics are learnable step by step and markets' are not |
| Specialised targets for extremes (cyclone database) | Not yet | Analogue: drawdown and stress episodes (scenario tags) as extra targets or evaluation slices |
| Fresher and rawer inputs (WN3) | End-of-day only | At 3-6 months the value of hourly freshness is small; the WN3 lesson that transfers is *adding new kinds of observation* (filings, flows, pledges: Q7), not latency |
| Independent live benchmark | None | A live ledger (Q6) with partial-path checking is MarketCast's version of Operational WeatherBench |
| Scale: 37 M → 180 M per seed, with abundant data | 17 M, with about 44-70 independent quarters | Weather has about 10⁶ grid points × 40 years of nearly independent local samples; markets have a few dozen independent quarters. Do not copy the scaling trend; MarketCast should stay small and estimate what it can |

**The core caution:**
- WeatherNext's gains rest on physics that are **stationary and fully observed** at scale, and the training data contains many independent cases.
- Markets have neither, so the architectural ideas transfer (graph backbone, function-space noise, CRPS, ensembles, proper scoring) but the sizes of the gains do not.
- WeatherNext beat ENS by 10% on CRPS. MarketCast's realistic target at 63 sessions is 1-3% on returns, with the larger gains on volatility.

## 6. Gaps in this report

- The WeatherNext Cyclones Nature paper (s41586-026-10953-2) could not be read, so its 2025-season track and intensity errors are missing.
- The original WeatherNext (Graph/Gen) launch post was not found; its date is inferred from GenCast's December 2024 release.
- Several FGN and WN3 numbers come from summarised parts of the papers, not verbatim text; they are marked "(summary)" above.
- The WN3 parameter count is given only as "2.4×" (TechCrunch citing Google); WN3 speed is not published.
- GenCast's win rate is 97.4% in the abstract and 97.2% in the blog, likely different versions or target sets; FGN's comparison gives 96.5% for GenCast vs ENS on 2023 data.
- No numeric Operational WeatherBench scores were found.

## Sources

- GraphCast: [DeepMind blog, 14 Nov 2023](https://deepmind.google/discover/blog/graphcast-ai-model-for-faster-and-more-accurate-global-weather-forecasting/); [arXiv 2212.12794](https://arxiv.org/abs/2212.12794v2); [ar5iv text](https://ar5iv.org/html/2212.12794); [Canadian GDPS fine-tuning study (operational checkpoint)](https://arxiv.org/html/2408.14587v1)
- GenCast: [DeepMind blog, 4 Dec 2024](https://deepmind.google/discover/blog/gencast-predicts-weather-and-the-risks-of-extreme-conditions-with-sota-accuracy/); [arXiv 2312.15796](https://arxiv.org/abs/2312.15796)
- FGN / WeatherNext 2: [arXiv 2506.10772, "Skillful joint probabilistic weather forecasting from marginals"](https://arxiv.org/abs/2506.10772); [Google blog, 17 Nov 2025](https://blog.google/technology/google-deepmind/weathernext-2/); [WN2 developer guide](https://developers.google.com/weathernext/guides/models-wn2)
- WeatherNext product family: [developer overview](https://developers.google.com/weathernext); [models page](https://developers.google.com/weathernext/guides/models); [WeatherNext Graph page](https://developers.google.com/weathernext/guides/models-wn-graph); [Earth Engine publisher](https://developers.google.com/earth-engine/datasets/publisher/gcp-public-data-weathernext)
- Cyclones: [DeepMind Weather Lab blog, 12 Jun 2025](https://deepmind.google/discover/blog/weather-lab-cyclone-predictions-with-ai/); [Google blog on cyclones](https://blog.google/technology/google-deepmind/weather-lab-ai-cyclone-prediction-tracking/); [Nature paper (not read, paywall)](https://www.nature.com/articles/s41586-026-10953-2)
- WeatherNext 3: [arXiv 2609.03582](https://arxiv.org/abs/2609.03582); [Google blog, 3 Sep 2026](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/introducing-weathernext-3/); [TechCrunch, 3 Sep 2026](https://techcrunch.com/2026/09/03/googles-latest-ai-weather-model-gives-you-no-excuse-to-forget-your-umbrella/); [Miraheze wiki (unverified lead only)](https://ai.miraheze.org/wiki/WeatherNext)
