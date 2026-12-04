# 11 MarketCast-Q build spec (next version: 63 / 84 / 126-session forecasts, fed daily)

Written 2026-12-03 for the coding agent. **The reasoning, the literature and the numbers behind every choice are in
`reports/Multi month market forecasting models.md` (the "Q report"; sections cited below as §Q-...).** This file is
the executable part: the tasks, the files they touch, the algorithm and the acceptance test for each. The task graph is
also in `plan.yaml` (phase `Q`, ids Q1-Q10), so `python dev_plan/plan_status.py` shows what is ready.

Everything in `00_START_HERE.md` §4 still applies. The rules that matter most here:
- point-in-time data only;
- the sealed 2026 vault;
- the held-out companies;
- every run in the registry;
- gates written before the results are seen;
- no forecast leaves the machine.

The owner's standing approval to use `train.allow_before_g2=true` for gate overrides (when it serves a better model) still holds; log the override in the run registry. The US$290 cloud cap still holds.

## 0. What MarketCast-Q is, in one paragraph

MarketCast-Q extends `p5-hybrid` and does not replace it. It splits every stock's h-session return into three parts:
- a **market part (the "tide")**, forecast by a tiny shrunk model outside the network;
- a **sector part (the "current")**, read from the existing sector nodes;
- a **stock-specific part (the "swimmer")**, read from each stock's state, with its median shrunk toward zero.

The **loadings** β̂ and γ̂ that join them are *estimated* (shrunk weekly regressions), not learned. The **sector correlation** comes in an up-market and a down-market version. A **Brownian cross-horizon factor t-copula** turns the calibrated marginals into one consistent path per scenario from session 1 to 126.

As a result, the common share of each stock's variance is a computed number. That removes the two known failures:
- the h63 common share collapsing from 0.32 to 0.13 during training;
- simulated co-movement of about 0.38 against 0.26 realised (D-35, D-39).

The trunk is trained once per fold and then cached, so most of the work is heads-only training that runs on the local GPU or the CPU. Daily feeding updates the inputs every evening; the parameters are refitted only weekly, monthly, quarterly or yearly (§Q "daily and real-time update loop").

Architecture diagram: §Q "MarketCast-Q decomposes each quarter...".

## 1. Owner decisions needed (blocking items marked; do not decide them yourself)

| id | Decision | Proposed default (from the Q report) | Blocks |
|---|---|---|---|
| OD-1 | Tier of the 84-session horizon | "provisional primary": gated by D-41 below, but return skill is reported, not claimed, until confirmed once | Q2 |
| OD-2 | Adopt the D-41 gate text (§3) as written, before any 84 result exists | adopt | Q2, Q4 acceptance |
| OD-3 | Loss weight for h = 84 in `horizons.LOSS_WEIGHT` | 0.75 (between 63 → 1.0 and 126 → 0.5) | Q2 |
| OD-4 | Each new data download in Q7 (one approval per source) | ask per source; the list is in §2 Q7 | Q7 |
| OD-5 | Retire the learned trend head and read trend odds from paths only | retire (it is worse than ln 3 and frozen today) | Q4 |
| OD-6 | Cloud spend for Q1 (the pooled F5-F7 runs already planned) and for Q8 (one trunk retrain × 4 fast folds) | Q1 about US$22; Q8 about US$30-50 | Q1, Q8 |

**Status (2026-12-03):** the owner accepted the proposed defaults for OD-1, OD-2, OD-3 and OD-5. They are recorded as D-41 (84-session tier, loss weight 0.75 and gate) and D-42 (trend head retired) in `08_DECISIONS_RISKS_OPEN_QUESTIONS.md`. OD-4 (each download) and OD-6 (cloud spend) are still asked case by case.

## 2. Tasks

Each task gives:
- **Touch:** the files it changes;
- **Do:** the algorithm;
- **Accept:** the acceptance test.

Write tests first where the task says so. Mark a task done with `python dev_plan/plan_status.py --done Qn --note "..."`.

### Q1. Close D-40 and fix hygiene

**Touch:**
- `runs/` (the pooled F5-F7 runs, already queued on T4);
- `reports/`;
- the data pipeline (download and build past 2026-11-13).

**Do:**
1. Finish and score `p5-hybrid` on F5, F6 and F7, then run `eval compare --fold F5,F6,F7` exactly as D-40 specifies.
2. Write `reports/D40_gate.md` with the verdict for each of G1-G4 and the confirmation read.
3. Extend raw and processed data past 2026-11-13 with the existing downloader and builder, appending only (raw is immutable).
4. Commit the working tree on a branch (ask the owner before committing; there are about 150 uncommitted changes as of 2026-12-03).

**Hygiene notes:**
- Git exists at `C:\Program Files\Git\cmd\git.exe` but is not on PATH. `util.git_commit()` now finds it and appends `+dirty` when the tree has uncommitted changes. New runs therefore record a real commit; older runs say `nogit`.
- Cloud bundles have no `.git`, so `code_hash` stays the tie for them.

**Accept:**
- `reports/D40_gate.md` exists, with numbers produced by `eval compare`.
- `data/processed` ends at or after the last NSE session before the run date.
- A new run's `config.json` shows a 40-character commit.

### Q2. Add the 84-session horizon (needs OD-1, OD-2, OD-3)

**Touch:**
- `src/marketcast/horizons.py`: `LONG = (63, 84, 126, 252)`, `LABEL[84] = "four months"`, tier per OD-1, `LOSS_WEIGHT[84]` per OD-3.

Every file that lists long horizons must then accept 84. As of 2026-12-03 that is:
- `eval/forecast.py`, `eval/score.py`, `eval/folds.py`, `eval/conformal.py`;
- `targets/long_horizon.py`, `train/losses.py`;
- `model/horizon_heads.py`, `model/marketcast.py`, `model/tft.py`;
- `baselines/run.py`, `readout/swing.py`, `explain/evidence.py`, `cli.py`.

Grep for `126` and `_L252` to find hard-coded lists.

**Do:**
- Add 84 to the long-target builder: same validity rule as 63 and 126 (D-37).
- Apply the D-37 purge rule t + h ≤ next split start − E.
- h = 84 > 63, so it uses the long test year (validation year + 2).
- Extend B0, B1, B2 and B6-long to 84.
- D-41 is already in `08` (adopted 2026-12-03); do not change its thresholds after any 84 number is seen.

**Accept:**
- `tests/test_long_horizon.py` extended: purge and vault hold for h = 84 on every fold, the 84 target matches a hand computation on a synthetic panel, and old checkpoints still load with strict state dicts (zero-initialised new head rows).
- `baselines run --horizon 252` also writes 84 scores.
- The full test suite passes.

### Q3. Complete the baselines

**Touch:**
- New `baselines/dcc.py` (B3 DCC-GARCH on GJR marginals; the original G4 requires it).
- New `baselines/factor_model.py` (B4: IIMA four factors plus sector factors, with the estimated loadings of Q4.1, Gaussian or t residuals; MarketCast-Q's decomposition with no neural network, the decisive ablation).
- New `baselines/momentum_quantile.py` (B7: historical mean plus 12-1 momentum, as a quantile model).
- A HAR-IV volatility benchmark (HAR on 5/21/63-session RV plus India VIX², long-run mean anchor).
- Register all of them in `baselines/run.py` and `eval/compare.py`.

**Do:** score every baseline at 20/63/84/126 on the pooled fast folds, using the same cells as the hybrid.

**Accept:**
- `reports/scorecard_long.md` holds CRPS, QLIKE, coverage, energy and variogram scores for B0-B7 plus HAR-IV at the four horizons, each with its effective n (§Q "Evaluation protocol").
- New unit tests: B3's correlation matrix is PSD; B4 with zero residual variance reproduces the factor-implied covariance.

### Q4. MarketCast-Q heads (depends on Q2, Q3)

Detailed design: §Q "Horizon heads" and §Q "generative scenario layer". Build in this order, each step behind a config switch, so `p5_hybrid.yaml` stays unchanged.

1. **Estimated loadings and correlations.** New module `src/marketcast/graph/loadings.py`, output `data/graph/loadings.npz`.
   - Per weekly refresh, from the trailing 104 weeks of weekly log returns: β̂_i on the MC500 market factor and γ̂_i on the stock's own sector excess return. Shrink each toward the sector average in proportion to its standard error (empirical Bayes, as in D-38).
   - Sector excess-return correlation matrices with Ledoit-Wolf shrinkage: one estimated on down-market weeks and one on up-market weeks.
   - The stress-mixing degrees of freedom ν, fitted on training weeks.
   - Held-out companies enter no aggregate: reuse the D-38 test pattern. Point in time: the refresh at row t uses data ending at t.
2. **Embedding cache.** New `train/cache_embeddings.py` and CLI `train cache --fold Fk`.
   - Per fold, run one noise-free pass of the fold's own trunk over every date.
   - Store the stock and sector states (fp16) under `data/features/<fold>/emb.npy`, about 1.4 GB per fold.
   - Never use a trunk trained on later years (the p4-gen4 initialisation leaked F1-F3 this way).
3. **Market head ("tide").** New `baselines/market_head.py`. It is also a stand-alone baseline.
   - **Target:** σ-scaled log return of the MC500 market factor, weighted by traded value (60-day median share) until free-float weights exist.
   - **Location:** an equal-weighted combination of univariate quantile regressions on the §Q predictor list (VRP, Nifty TSMOM, lagged US returns, Brent in INR, USD/INR, US 10-year change, FPI, dispersion, connectedness, drawdown). Each regression is sign-restricted: zero the coefficient when its sign is wrong. Shrink the result toward B0 with weight w_h, chosen on pooled validation.
   - **Variance:** HAR-IV.
   - About 50 parameters per horizon.
4. **Sector and stock residual heads** in new `model/q_heads.py`. They read the cached embeddings.
   - One head per component, conditioned on a horizon embedding (√h, ln h, calendar summary of the window). Variance increments go through softplus, so variance never decreases with h.
   - Sector medians are constrained to a traded-value-weighted sum of 0.
   - The stock residual median passes through λ_h ∈ [0, 1], initialised at 0, and is demeaned across stocks.
   - **Assemble the total marginal:**
     - location: β̂μ_M + γ̂μ_S + λ_h μ_ε;
     - variance: β̂²σ_M² + γ̂²σ_S² + σ_ε²;
     - shape: skew and Tukey-h per horizon (D-34 prior 0.12);
     - grid: the existing 11-quantile monotone grid, plus a small L2-penalised direct correction.
   - **Initialisation rule:** an untrained Q head equals the B0 baseline. Assert this in a test, as D-32 does.
5. **Cross-horizon factor t-copula** in new `model/q_copula.py`.
   - Latents on the grid {20, 63, 84, 126} with corr = √(min/max).
   - Choose the sector correlation by the path's tide draw (down or up).
   - Apply a χ² stress scalar per path.
   - Map each latent through the stock's quantile function: x = Q_i,h(Φ(latent)).
   - For h ≤ 20, set the 20-session latent from the FGN rollout rank (the existing ensemble copula coupling); draw 63, 84 and 126 as Brownian increments conditional on it.
   - Fill daily values with a Brownian bridge in σ-scaled log space, with time stretched by the forecast variance term structure.
   - Sector and index readouts are weighted sums of the same paths.
6. **Training.**
   - Subsample anchors every 21 sessions, with a random offset each epoch.
   - Early-stop on the pooled validation years only.
   - Losses and weights: the table in §Q "Training losses and schedule".
   - No dependence parameter receives gradients.
   - Retire the trend head per OD-5: trend odds come from paths with the ±0.5σ rule.
   - New config: `configs/model/q1.yaml`.

**Accept (each on the pooled fast folds, one seed first, then the gate):**
- No validation decay after step 1,000, and `basket_h63` is stable.
- Simulated pooled co-movement (the D-35 estimator) is within ±0.05 of realised.
- The variogram score at 20 and 63 is within 3% of B0.
- Unit tests:
  - the untrained Q model equals B0;
  - Brownian correlations hit √(min/max) within Monte Carlo error;
  - the copula leaves every marginal unchanged (KS test on synthetic data);
  - the common share computed from loadings matches the empirical common share of the simulated paths;
  - held-out companies never enter `loadings.npz`.

### Q5. Ensemble and calibration

**Touch:** `eval/conformal.py` and a new `eval/ensemble.py`.

**Do:**
- Combine the Q model, B5-long (LightGBM) and B6-long (TFT) by quantile averaging.
- Set the weights from pooled-validation CRPS, shrunk halfway toward equal weights.
- Inflate the variance by the models' disagreement.
- Run adaptive conformal per horizon, lagged by h, with calm and stressed slices separately.

**Accept:**
- 80% coverage within 0.76-0.84 at 63 and 84 (ACI allowed), reported at 126.
- The ensemble's CRPS is no worse than its best member on pooled validation.

### Q6. Nightly loop (P6.1 and P6.2, scoped for the long horizons)

**Touch:** the empty `src/marketcast/live/`, plus `forecasts/live/ledger.csv`.

**Do:** implement the schedule table in §Q "daily and real-time update loop":
- 20:30 download, validate and PIT-stamp;
- features;
- one trunk pass, the heads and the copula (1,000 paths);
- ACI update from forecasts that matured today;
- freeze before 09:15 with input, model and forecast hashes.

Weekly, monthly, quarterly and yearly refits follow the same table. Two parts to add:
- **Partial-path monitor:** the PIT of the realised cumulative return on day d < h, inside that forecast's bridged distribution at d.
- **Pre-registered fallback:** if rolling 12-month CRPS skill over B0 at a matured horizon turns negative, move the shrink weights w_h and λ_h toward 0.

A Windows Task Scheduler entry is the owner's call; provide `RUN_NIGHTLY.bat` and do not register it yourself.

**Accept:**
- 20 consecutive sessions frozen before 09:15 (a replay on past dates is allowed for the test).
- Ledger rows are hash-complete.
- A test proves no input published after 15:30 on day t enters day t's forecast.

### Q7. Free point-in-time data (each source needs OD-4)

Sources, in priority order, with gap ids from `02_DATA_CONTRACT.md`:
- delisting and exit returns (G15);
- dividends and corporate actions (G2);
- results dates, plus the announcement-window abnormal return as a stand-in for earnings surprise (G5);
- quarterly shareholding: promoter, FII and DII holdings, and pledge % (G4), which also gives free-float weights;
- daily provisional FII/DII flows (G6);
- participant-wise OI;
- AMFI monthly scheme holdings (for co-holding edges);
- bulk and block deals with buyer type.

Every record goes into the PIT store with `published_at` and a revision flag (§Q "Inputs and the point-in-time data layer"). In version 1, macro data enters only through market-priced series that are never revised.

**Accept:** each feature family is kept only if it wins its ablation with `eval compare` on identical cells, held-in **and** held-out (rule in `10_FUTURE_DIRECTIONS.md`).

### Q8. Graph upgrades (needs Q7 for groups and co-holding; OD-6 spend)

Add these edges:
- promoter-group hypernodes with a stress down-gate (the D-38 machinery);
- mutual-fund co-holding edges (cosine similarity of holder vectors, top-k, monthly);
- input-output sector-to-sector edges (MoSPI supply-use tables; owner approval for the download);
- estimated global-to-sector exposures, replacing `edges_global.yaml` entries whose shrunk t is below a pre-set bar;
- a granular heavyweight node;
- regime-specific attention biases (down-market and up-market).

Switch on the D-38 edge features only for quantified traits. Detail: §Q "The interdependency graph".

**Accept:** an edge type stays only if QLIKE and the variogram score improve on identical cells, held-in and held-out, without worse CRPS.

### Q9. Multi-resolution encoder (trained in the same retrain as Q8)

**Do:**
- Add a weekly stream (52 patches of 5 sessions) and a monthly stream (36 patches of 21 sessions; it replaces the 12-block summary). Each is a 2-layer, 4-head Transformer at d = 128 with channel-independent patches.
- Fuse them with the daily stream through a gated residual layer.
- Add a MASTER-style market-state gate.
- Feed known-future calendar covariates to the horizon heads only, not the encoder.
- The parameter budget stays within the plan's 5-15 M range plus about 1-2 M.

**Accept:** CRPS at 63 and 84 is at least that of Q4, with no loss at 1-20 sessions.

### Q10. Text extraction and the vault

**Do:**
- Extract events and guidance from exchange filings with a frozen LLM that is point-in-time with respect to its training cutoff. Features only; no LLM produces or edits a number.
- Then run the one-shot vault evaluation for the model version and log it in `reports/vault_log.md`.
- Any API cost needs owner approval.

**Accept:**
- The vault report exists, opened once.
- With data to November 2026, the 126-session vault check is coverage only (§Q "The vault").

## 3. D-41 (ADOPTED 2026-12-03; the authoritative text is the D-41 row in `08`, summarised here)

> **Pre-registered gate for the 84-session horizon.**
>
> **Decision data:** pooled F5-F7 long-test layout per D-37 (validation year + 2), identical cells, `eval compare`, Holm-adjusted within the gate.
>
> **Tests:**
> - **G1-84 volatility:** QLIKE below B2.
> - **G2-84 calibration:** raw or ACI 80% coverage within 0.76-0.84; a raw miss is reported.
> - **G3-84 returns:** CRPS below B0 and B2, Holm p < 0.05. Reported but not gating until it has passed once on confirmation data (pooled F4-F7 test years).
>
> **Statistics:** Diebold-Mariano on per-date cross-sectional means, HAC lag ≥ h−1. Every result carries its effective n. 126 stays outlook, with no gate.

## 4. Expected numbers (treat anything far above these as a leak until proven otherwise)

The table is in §Q "Realistic accuracy expectations". In short, against B0:

| Measure | 63 sessions | 84 sessions | 126 sessions |
|---|---|---|---|
| Return CRPS | −1% to −3% | −0.5% to −2% | about 0% |
| Volatility QLIKE | −20% to −45% | −20% to −40% | −15% to −35% |

Also expect:
- 80% coverage within 0.76-0.84;
- rank IC of about 0.02-0.06;
- trend odds near base rates.

## 5. Budget

Q1-Q9 cost about US$60-120 of cloud spend in total. Q2-Q6 run on the CPU or the local 8 GB GPU because of the embedding cache. Report the run count and estimated cost to the owner before any cloud launch.
