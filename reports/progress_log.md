# Progress log

Newest first. One entry per working session: what was done, numbers produced by code, what is next.

## 2026-12-03 - research review and the MarketCast-Q build spec

- **Research:** literature review on:
  - price drivers, interdependencies and temporal architectures;
  - relational and generative models;
  - multi-month predictability, and data inputs for India.

  Report: `reports/Multi month market forecasting models.md`; notes in `research_notes/Multi month market forecasting models/`. Conclusion: at 63-126 sessions the forecastable part is spread, volatility, dependence and tails. The index level is close to unpredictable (honest quarterly out-of-sample R² is 1-4% at best).
- **Next version:**
  - `dev_plan/11_MARKETCAST_Q_BUILD_SPEC.md` is new, and `plan.yaml` gains phase Q (Q1-Q10, gate GQ).
  - Changes from p5-hybrid: estimated loadings and up/down sector correlations, a market head outside the net, sector and stock residual heads on cached embeddings, a Brownian cross-horizon t-copula, and the 84-session horizon.
  - Owner accepted the proposed defaults the same day: D-41 (84 = provisional primary, loss weight 0.75, pre-registered gate) and D-42 (trend head retired, odds from paths) are in `08`, written before any 84-session result. Downloads (OD-4) and cloud spend (OD-6) remain per-case approvals.
- **Hygiene:**
  - `util.git_commit()` finds git at `C:\Program Files\Git\cmd\git.exe` when it is not on PATH and appends `+dirty` for uncommitted trees. It was checked on this PC: it returns `e0dd26a...+dirty`.
  - The repo has 2 commits and about 150 uncommitted changes; nothing was committed.
- **Tracker:** `plan_status.py` reports 1/53 tasks done because only `P0.1.done` exists, although P1-P5 work is in the code. Markers for completed tasks still need writing; gates need owner sign-off.
- **Next:** owner answers OD-1, OD-2, OD-3 and OD-5, then Q1 and Q2.

## 2026-11-30 (long horizons, hybrid model, swing trend: D-37)

- **Owner request**: forecast monthly, quarterly, half-yearly and yearly outcomes with a hybrid model. Clarification: news, public opinion and technological or social shifts can overturn long-range outcomes, so skill is claimed for the **month (20 sessions) and quarter (63)** only; **half-year (126) and year (252)** are an outlook tier, always labelled low confidence. Plus a swing trend backed by concrete evidence and a "why". Decision record: D-37 in dev_plan/08.
- **Code** (all new behaviour is off by default; p4-gen4 configs and checkpoints behave as before):
  - `horizons.py` (one horizon list, tiers, loss weights);
  - `eval/folds.py` (per-target purge `target_limits`, long test year = val + 2, `split_rows(horizon=)`, boundary check over every horizon);
  - `targets/long_horizon.py` (long targets, long-memory input);
  - `train/data_loader.py` (direct-head targets, boundary masks, `x_long`);
  - `model/horizon_heads.py` + `model/marketcast.py` (`long_context`, `horizon_heads`, `MarketCast.horizon`);
  - `train/losses.horizon_loss`; `train/loop.py` (direct heads level-corrected on training dates, outlook parts refused for selection, `freeze_short_steps`);
  - `eval/forecast.py` (six horizons, long validity rule, `crps_rel`, `exit_share_h`, `tier`); `eval/score.py` (ensemble copula coupling for h ≤ 20, factor copula beyond, `--variant`, `--horizon`);
  - `eval/conformal.py` (adaptive conformal, `eval calibrate`);
  - `readout/swing.py` + `explain/evidence.py` (`eval swing`);
  - long-horizon baselines B0 / B1 / B2 (`baselines run --horizon 252`, ids `<model>_L252`);
  - B6-long (`model/tft.py` `long_horizons`).
  - Configs: `configs/model/p5_hybrid.yaml`, `configs/model/b6_tft_long.yaml`.
- **Tests**: 104 pass (12 new in `tests/test_long_horizon.py`):
  - purge and vault for every horizon and fold;
  - long-target rule (circuit days, exits, jumps);
  - untrained hybrid = Gaussian baseline; copula correlation;
  - ensemble copula coupling keeps ranks and marginals;
  - adaptive conformal restores 80 % coverage without look-ahead;
  - swing calls withheld on a poor track record; the "why" passes the number validator.
- **Smoke on the real panel** (CPU, tiny model):
  - `p5-hybrid` trains, evaluates, checkpoints.
  - Target-end limits: train 3436 for every horizon (2019 start − 20); val 3680 (h ≤ 63) and 3930 (h > 63, 2021 start − 20).
  - Direct-head volatility levels from training dates (target / EWMA): 1.43, 1.53, 1.62, 1.75, 1.75, 1.74.
  - Scoring works on the short layout (val 2019) and the long one (`_L252`, test 2021). B0 and B1 score all six horizons.
  - `eval calibrate` and `eval swing` (backtest + one date) run. Evidence example, Autos 2019-09-03: 63-session return −20 %, 4 % of members up; exposures to CPI (t −2.2), USD-INR (t −2.3) and copper (t 3.2), each with series id and `available_at`.
  - The smoke runs and the two smoke baseline scorings are in the registry (smoke / tiny).
- **Cloud runs launched** (code uploaded after the flat job had finished, so the ablation saw the old code):
  - `p5-hybrid-F4-s0`: job 7454186161938890752, L4 on-demand, timeout 8 h (at most about US$8). Warm start from p4-gen4. Afterwards it scores val on the short layout and on the long layout (`_L252`).
  - `b6-tft-long-F4-s0`: job 4261696976086630400, L4 flex, timeout 4 h, same scoring.
  - `scripts/cloud_vertex.ps1 -Score` now takes several `split:paths:every[:horizon]` specs joined by `+`.
- **Not done yet**:
  - B2 GARCH long horizons not smoke-tested (slow; logic covered by B0 / B1 paths);
  - sector-web dependence values (D-38) are proposed as a separate session;
  - forward-looking demand data (news, search, budget, GST, auto sales, power demand) is not on disk, and the owner must approve any download.

## 2026-11-30 (co-movement ablation, step 3: the flat run)

- **Run**: `p4-gen4-flat-F4-s0` (job 668756859305328640, L4 on-demand, SUCCEEDED 11:51-12:29 UTC, 22.6 min of training). Identical to p4-gen4 except `train.edges: []` (17,178,151 parameters, same as p4-gen4). G2 override recorded. Early-stopped at step 6,000; **best step 1,000**.
- **Yardstick caveat**: p4-gen4 trained before D-35, so its logged skill (+18.2 %) is against the old, not level-corrected yardstick; the flat run's +8.4 % is against the D-35 one. Compare raw parts and scored cells, not skill.
- **Co-movement, same steps.** The realised value is 0.260 for both runs (96 validation dates, same pooled estimator).

  | step | flat `xcorr_scen` | p4-gen4 `xcorr` (= per-scenario, pre-D-35 key) | flat `xcorr` (pooled) |
  |---|---|---|---|
  | 1,000 | 0.330 | 0.311 | 0.315 |
  | 2,000 | 0.295 | 0.346 | 0.306 |
  | 3,000 | 0.434 | 0.376 | 0.407 |
  | 4,000 | 0.475 | 0.372 | 0.456 |
  | 5,000 | 0.498 | 0.403 | 0.493 |
  | 6,000 | 0.490 | 0.444 | 0.479 |

  **Case: co-movement does NOT fall without the web. It rises as fast or faster (0.31 → 0.49 against realised 0.26), so the web is not the main cause.** The likely cause is the shared scenario noise: CondLN modulates every node state, with or without edges, from one 16-dimensional draw. Next is step 5 of the brief (proposal below, not implemented). Step 4 (edge-by-edge) is not needed for this question.
- **Raw validation parts** (flat best step 1,000 vs p4-gen4 best step 5,000): crps_z 0.5690 vs 0.5683, crps_v 0.2088 vs 0.2079, crps_basket 0.5637 vs 0.5592, qlike_h20 0.1263 vs 0.1281, cov80 0.758 vs 0.768. Guard flags: none (p4-gen4 had collapsed / trend_frozen).
- **`eval compare`** (`reports/compare_p4-gen4-flat_F4_val.md`; 41 shared dates; change > 0 = flat worse):

  | metric | h | flat vs p4-gen4 | flat vs B0 |
  |---|---|---|---|
  | QLIKE | 1 | **+2.4 %** (p < 0.001) | −21.6 % |
  | QLIKE | 5 | +1.3 % (0.48) | −32.0 % |
  | QLIKE | 20 | +5.6 % (0.097) | −45.1 % |
  | return CRPS | 1 | +0.8 % (0.37) | +0.1 % |
  | return CRPS | 5 | +1.4 % (0.26) | +1.6 % |
  | return CRPS | 20 | −2.0 % (0.40) | +0.4 % |

  Per-date energy score h1: flat 4.707, p4-gen4 4.680, B0 5.233.
  **Volatility skill lost by removing the graph**: small but real at 1 day (+2.4 % QLIKE, significant) and +5.6 % at 20 days (borderline). Returns are unchanged. The web helps volatility a little; it does not create the excess co-movement.
- **Step 5 (owner approved "Yes, run both", D-39)**: what `node_noise_dim` already does. Four own-noise channels per node: channel 0 is the stock's idiosyncratic return draw (weight √(1−ρ)), channel 1 its volatility draw, and channels 2-3 enter only the correction g. So per-stock noise already exists. The excess comes from the shared draw reaching every stock's m, ρ, loadings and g through CondLN.
  - Two variants, code default off, 4 new tests (`tests/test_comovement_variants.py`; 108 pass):
    - **A** `configs/model/p4_gen4_calm.yaml`: scales from the zero-noise pass.
    - **B** `configs/model/p4_gen4_calmg.yaml`: A, plus g without the shared draw.
  - CPU smoke: train and rollout scoring both work.
  - Code bundle uploaded with the dependence session's files (`graph/fabric.py`, `model/fabric_attn.py`, `model/processor.py`, `cli.py`) taken from the previous bundle, so its in-progress edits cannot reach a job. All four were identical at upload; only `heads.py`, `marketcast.py` and the two configs changed.
  - Jobs, L4 flex queued behind p5-hybrid / b6-tft-long, timeout 6 h each (at most about US$12 together; expected about US$4-8):
    - `p4-gen4-calm-F4-s0` = 880338080861519872;
    - `p4-gen4-calmg-F4-s0` = 882589880675205120.
  - The scoring is the same as for the flat run. Compare co-movement per step with flat and p4-gen4, plus `eval compare` against p4-gen4 / flat / B0.

## 2026-11-30 (co-movement ablation brief: prerequisites, smoke, data research for item C6)

- **Step 1 prerequisites**: `configs/model/p4_gen4_flat.yaml` present (committed locally in e0dd26a; local `main` is 1 commit ahead of `origin/main`; `git fetch` failed from this PC with "connection reset", so no pull). Present: `data/features/F4`, `data/graph/tree.json` and `corr.npz`, `data/targets`, `runs/p4-gen3-F4-s0/ckpt_best.pt` (also in the bucket), `runs/p4-gen4-F4-s0`. **`dev_plan/state/G2.done` does not exist** (only `P0.1.done`), so the step-3 command refuses to train without `train.allow_before_g2=true`; every earlier run used that override (owner decision 2026-11-16). **Owner answer 2026-11-29: overrides are allowed for this and future changes "if it means a better model"**; the cloud submit already passes `train.allow_before_g2=true` and the run registry records `g2_override=true`.
- **Step 3 launch blocked (2026-11-29)**: the Google Cloud CLI on this PC has no signed-in account any more (`gcloud auth list`: "No credentialed accounts"), and this PC has no GPU. Needs the owner to run `gcloud auth login`; then `upload-code` (the flat config is not in the bucket yet) and `submit -Config model/p4_gen4_flat.yaml -Name p4-gen4-flat -Fold F4 -Hours 8 -Score val:16:5 -Set train.workers=4 -Strategy Flex` on the preemptible L4 quota (B6 holds the on-demand L4).
- **Step 3 launched (2026-11-29)** after the owner signed in: B6 (`mc-b6-tft-F4-s0`) had already SUCCEEDED (08:21-09:24 UTC), so the on-demand L4 was free. Code uploaded, then job `668756859305328640` = `p4-gen4-flat-F4-s0`, L4 on-demand, timeout 6 h (upper bound about US$6), train then `eval score --split val --paths 16 --every 5`. Same config as p4-gen4 except `train.edges: []`; G2 override recorded.
- **Step 2 smoke** (`--smoke --set train.init_from=null`): passes on CPU; logs `xcorr` (pooled simulated), `xcorr_scen` (per-scenario correlation) and `xcorr_real`.
- **Comparability note for step 3**: p4-gen4 trained before D-35, so its log key `xcorr` is the per-scenario correlation (new key `xcorr_scen`) and its `xcorr_real` is the pooled realised value (same as now). Compare flat `xcorr_scen` with p4-gen4 `xcorr` step by step; for one estimator on both sides use flat `xcorr` vs `xcorr_real` (p4-gen4 best checkpoint re-evaluated: 0.384 vs 0.303, so about 1.27x reality, not 2x). Training code is unchanged by D-35 (yardsticks only), but the early-stopping metric differs (weights, level-corrected reference), so the stopping step may differ.
- **Step 6 research (item C6, no code)**. On disk: none of the dependence fields. What exists: NSE bhavcopy / delivery / F&O / indices, a one-day NSE reference snapshot (2026-11-16: EQUITY_L, delisted, ETF list, 37 index constituent lists, bulk and block deals of that day only), NSDL FPI monthly flows 2002-2026 (market aggregate, not per stock), RBI, FRED, IIMA factors.

  | Field | On disk | Obtainable point-in-time | Source | `available_at` | Gap id |
  |---|---|---|---|---|---|
  | Supplier / customer revenue or purchase share | no | rarely: Indian filings seldom name customers; related-party transactions are mostly group companies | annual report (Ind AS 24), half-yearly RPT disclosures (SEBI LODR Reg 23) | filing date | new |
  | Sector-to-sector purchase share | no | yes, sector level only | MOSPI supply-use / input-output tables | publication date (years after the reference year) | new |
  | Segment revenue shares | no | yes for multi-segment firms | quarterly results segment reporting (Ind AS 108), XBRL at BSE / NSE | results filing timestamp | G5 |
  | Promoter holding, pledged / encumbered shares | no | yes | quarterly shareholding pattern (LODR Reg 31; encumbrance under SAST disclosures) | filing date (shareholding pattern due within about 21 days of quarter end; to verify) | G4 |
  | FII / DII holding change, per stock | no | yes (quarterly) | same shareholding-pattern filings | filing date | G4 |
  | FII / DII daily flows, market | monthly FPI only | daily FPI yes (NSDL daily pages); DII only latest day on NSE | NSDL, NSE | publication evening -> next date | G6 |
  | Dividend history | no | yes | NSE / BSE corporate actions | announcement time (not ex-date) | G2, G15 |
  | Bulk / block deals history | one day only | yes (daily archive files) | NSE archives | deal date 23:59 IST -> next date | - |

  Obtaining most of these needs exchange filing archives (BSE XBRL, corporate-announcement exports). 00_START_HERE forbids NSE `/api/` endpoints, so this means the owner's browser exports or a licensed feed (ask before paying). Customer-level supplier shares are the weakest: likely unobtainable for most names, so item C6 would start from segment shares, shareholding and pledge. Feature layer not built (waits for the ablations).

## 2026-11-30 (B6 Temporal Fusion Transformer, D-36)

- **Check**: p4-gen4 and its baseline both scoring crps_z 0.6025 on 48 dates was a coincidence: their z outputs differ by up to 2.6 on single dates and each wins on different dates (trained z spread 0.83-0.92 vs 1.04 for EWMA).
- **Code (D-36)**: `model/tft.py` (TFT: VSNs, static encoders, LSTM enc-dec, static enrichment, interpretable attention, monotone 11-quantile heads + variance heads), `train/tft_loop.py` (trainer + scorer; `arch: tft` routes `train` and `eval score`), `configs/model/b6_tft.yaml` (d 64, ~1 M params on real data; 308 k in the smoke size). `loop.variance_levels` shared with the D-35 yardstick. 6 new tests (`tests/test_tft.py`); 92 pass. A test caught that a plain mean pinball over the tail-dense grid is off the CRPS scale (0.32 vs 0.564); probability-weighted it is 0.546.
- **Smoke** (CPU, real data, 24 stocks): trains, reaches a verdict, scores 4 val dates incl. held-out (h1 crps 0.50, in90 0.93).
- **Cloud**: `b6-tft-F4-s0` L4 on-demand job 3608129672350531584 (6 h limit, then val scoring); T4 backup 2619589554142707712 cancelled by the watcher once the L4 ran (~08:40 UTC).
- **Result** (job SUCCEEDED 09:24 UTC; fetched only `runs/b6-tft-F4-s0` and `reports/scores/b6-tft-F4-s0`, so the re-scored p4-gen3/p4-gen4 files were not touched). 3.13 M params, 48 min, early-stopped at step 7000; **best checkpoint step 2000** (val metric 0.8579; 0.859 at step 1000, then 0.862-0.875): it overfits fast. Skill +14.2% vs its own level-corrected untrained reference; guard flags none; verdict "learning".
- **`eval compare`** (`reports/compare_b6-tft_F4_val.md`; F4 val 2019 (corrected 2026-11-29: configs/folds.yaml, F4 validation is 2019, not 2017), 41 shared dates, ~20 k cells; change < 0 = B6 better; DM p in brackets):

  | metric | h | vs B5 | vs p4-gen4 |
  |---|---|---|---|
  | QLIKE (volatility) | 1 | +2.0% (0.043) | +2.1% (0.009) |
  | QLIKE | 5 | -1.7% (0.68) | +3.9% (0.10) |
  | QLIKE | 20 | **-22.7%** (<0.001) | +6.7% (0.006) |
  | return CRPS | 1 | +1.1% (0.002) | +0.3% (0.74) |
  | return CRPS | 5 | -0.4% (0.75) | -1.2% (0.37) |
  | return CRPS | 20 | **-7.4%** (0.001) | **-4.5%** (0.054) |

  Held-out companies show the same pattern. Reading: p4-gen4 stays best on volatility at every horizon (QLIKE h1 and h20 significant). B6 is the best per-stock 20-session return distribution seen so far (-7.4% vs B5, -4.5% vs p4-gen4, the latter borderline). It learns h20 quantiles directly instead of compounding daily paths, which is the likely reason. B6 has no joint scenarios of its own (Gaussian copula), so basket / energy were not compared. Suggests a hybrid: p4-gen4 scenarios with their 20-session marginals recalibrated toward B6's quantiles, or a B6-style direct h20 quantile head on the fabric model. Not built; one fold, one seed.

## 2026-11-29 (evening: yardstick fixes D-35, p4-gen4 re-evaluated)

- **Code (D-35)**: `level_correct_baseline` (baseline variance level E[rv2 / h sigma^2] and log-vol centre E[0.5 ln(rv2 / sigma^2)] from training dates), `pooled_moments` (one co-movement estimator for simulated and realised; old per-scenario correlation kept as `xcorr_scen`), `metric_weights` (p4_gen4: QLIKE parts 0.5 each), collapse margin 0.30. `scripts/reeval_yardsticks.py`. 3 new tests (`tests/test_yardsticks.py`); 86 pass. A test caught that a per-date realised ratio is biased (true 0.30 reads 0.22), so the "0.17 per-date reality" in the second correction above was wrong as well.
- **Levels on F4 training dates** (weighted like the loss): variance target / EWMA = 1.49 (h1), 1.52 (h5), 1.63 (h20); log-vol centre -0.04 (vs +0.20 implied by the mean level: range variance is skewed).
- **p4-gen4 best checkpoint vs the corrected baseline** (48 of the 96 validation dates x 8 scenarios, CPU): skill **+6.6 %** (was reported as +18.2 %). By part: crps_v -12.8 %, QLIKE -17 / -29 / -37 %; return parts: crps_z 0.0 %, relative -0.5 %, energy +0.3 %, **basket +4.8 % (worse)**, market +0.1 %; return parts together about 1 % worse than the baseline (fat-tailed EWMA, constant correlation 0.3). **Co-movement with one estimator: simulated 0.384 vs realised 0.303** (baseline 0.281). crps_z equal to 4 decimals for model and baseline: suspicious, not yet checked.
- **Reading**: all of p4-gen4's validation skill is volatility; its co-movement is too high and costs it on baskets. LightGBM comparisons in `reports/compare_p4-gen4_F4_val.md` are unaffected.

## 2026-11-29 (p4-gen4 results)

- **Run** finished 2026-11-28 16:59 UTC: early-stopped at step 10,000 (202 min), best step 5,000, verdict "learning", skill +18.2 % (relative metric now has 9 parts incl. basket CRPS, so not comparable with p4-gen3's +19.9 %). Co-movement at best **0.40** vs realised 0.26 (p4-gen3: 0.50); it drifted 0.31 -> 0.44 over training, flagged once. cov80 0.77. Trend head frozen at step 2,000 again.
- **2017, identical cells, volatility from the model's own head** (`reports/compare_p4-gen4_F4_val.md`): QLIKE vs B0 -23 / -33 / -48 %; vs B5 -0.1 % (n.s.) / **-5.4 % (p 0.013)** / **-28 % (p < 0.001)**; vs p4-gen3 +0.5 / -0.5 / -2.0 % (h20 p 0.002).
- **Return CRPS now level with the baselines**: vs B0 -0.8 % (n.s.) / +0.2 % (n.s.) / +2.5 % (n.s.); vs B5 +0.8 / +0.9 / -3.1 % (all n.s.); vs p4-gen3 **-2.1 % (p 0.002) / -2.5 % (p 0.008)** / +0.4 %. The 1-3 % significant deficit of p4-gen3 is gone.
- **Note**: `CLOUD.bat fetch` re-downloads cloud score files and overwrote the locally re-scored p4-gen3 volatility; re-run `scripts/rescore_variance.py <run>` after a fetch.
- **Open**: trend head overfits every run. **Correction (same day)**: the co-movement "drift" was overstated. The curve is not monotonic (0.31, 0.35, 0.38, 0.37, 0.40, 0.44, 0.39, 0.35, 0.37, 0.38) and the 0.26 "reality" is a noisy pooled estimate. Checked on 12 other validation dates with the best checkpoint (CPU, 32 scenarios): top-64 liquid stocks simulated 0.47 vs realised 0.44; middle 0.33 vs 0.32; least liquid 0.29 vs 0.39; random 0.34 vs 0.37. So co-movement is roughly calibrated, not twice reality; the guard's reference (0.26 over 96 dates) varies strongly with which dates are used. Likely reason for the wobble: the basket loss is shallow around the optimum (offline basket CRPS 0.2731 at rho 0.2, 0.2749 at 0.3, 0.2798 at 0.4: 1-2 % apart), so noise moves the level. Not yet verified on all 96 dates.
- **Second correction (2026-11-29, `assumptions.py` scratch check)**: the 12-date check above was an unusually high-correlation sample (realised 0.44 vs 0.26 on the 96 dates), so "roughly calibrated" was too optimistic. On the 96 validation dates the realised co-movement is **0.26 pooled (ratio of averages, what the guard uses) but 0.17 as the mean of per-date estimates (median 0.11)**; the model simulates 0.38-0.40 as a per-date correlation over scenarios. The guard compares two different definitions; neither supports "calibrated", and the model is above both. Also: **the Garman-Klass target is ~1.65-1.77x the EWMA-scale squared return** (E[rv2/sigma^2] 1.77 train / 1.65 val vs E[z^2] 0.96 / 1.24), so the untrained reference forecasts the QLIKE target ~40 % too low; the +18-20 % training "skill" is mostly that level gap (3 of 9 relative parts are QLIKE at -33 / -48 / -61 %, the other six are within 0-4 %). Comparisons against LightGBM (B5) are unaffected; comparisons against EWMA (B0) share the level gap.

## 2026-11-28 (afternoon: D-34 fat tails + basket loss, p4-gen4)

- **Offline checks** (F4, 60 train / 60 val dates): daily z kurtosis 7.7 (train) / 15.0 (val); Tukey h 0.15 return CRPS 0.5211 vs 0.5255 Gaussian (train), 0.5628 vs 0.5658 (val). Random 32-stock baskets: realised implied co-movement 0.205 on both; basket CRPS 0.2655 at rho 0.2, 0.2812 at 0.5. B0 already draws Student-t noise.
- **Code (D-34)**: `fat_tails` (Tukey-h noise, heads.py), `basket_crps` loss (losses.py, w_basket), head scalars at 10x lr (`scalar_lr_mult`), config `configs/model/p4_gen4.yaml`, warm start from p4-gen3. 4 new tests (`tests/test_tails_basket.py`); 82 pass. CPU check: p4-gen3's start has basket CRPS 0.429 vs 0.252 baseline (8 dates), flagged collapsed.
- **Cloud**: `p4-gen4-F4-s0` L4 on-demand job 8857853492283310080 started ~13:29 UTC (T4 backup 2962641580055330816 cancelled by the watcher). Step 1,000: skill +17.9 %, **co-movement 0.31 vs realised 0.26** (was 0.50; limit 0.41, passes), basket CRPS 0.561 vs 0.580 baseline, return CRPS 0.5686 vs 0.5764, cov80 0.756.

## 2026-11-28 (p4-gen3 results)

- **Run**: `p4-gen3-F4-s0` on L4 on-demand, job 3721506913360281600, GPU from ~04:09 UTC, early-stopped at step 10,000 (197.8 min), best at step 5,000, then val scoring; finished 07:32 UTC. The T4 backup was cancelled by `cloud/race_jobs.ps1` before it ran. Verdict "learning", best skill **+19.9 %** (relative metric 0.801), cov80 0.79, trend head frozen at step 2,000 (worse than "no idea").
- **Training validation (96 dates x 16 scenarios), best vs untrained baseline**: return CRPS 0.5683 vs 0.5787 (-1.8 %), volatility CRPS 0.2077 vs 0.2424 (-14 %), QLIKE h1 0.363 vs 0.540, h5 0.198 vs 0.379, h20 0.129 vs 0.333, relative CRPS / energy / market about -0.5 %.
- **Co-movement still too high**: simulated cross-stock correlation 0.48-0.61 vs realised 0.26 on these dates; the collapse guard flagged 7 of 10 evaluations and the best checkpoint passed just under the limit (0.504 vs 0.510). Not fixed by D-33.
- **2017 scoring on identical cells vs baselines** (`reports/compare_p4-gen3_F4_val.md`, 41 dates, 16 paths, volatility from the path mean): QLIKE vs B0 -18 / -26 / -35 % (p ~ 0); vs B5 +6.7 % (p < 0.001) / +4.1 % (n.s.) / -10 % (n.s.); vs p3-det +6 / +10 / +25 %. Return CRPS vs B0 +1.4 % (p 0.04) / +2.8 % (p 0.04) / +2.1 % (n.s.); vs B5 +3.0 % (p 0.002) / +3.5 % (n.s.) / -3.5 % (n.s.). vs the first generative run p4-gen: QLIKE -21 / -28 / -68 %, return CRPS h20 -12 %.
- **Volatility re-scored with the model's own variance head** (`scripts/rescore_variance.py`; `eval/score.py` now does this for D-33 runs; path-based file kept as `reports/scores/p4-gen3-F4-s0_pathvar/`): QLIKE 0.343 / 0.201 / 0.120 vs B0 -24 / -33 / -47 % (p ~ 0), **vs B5 -0.6 % (n.s.) / -4.9 % (p 0.03) / -26 % (p < 0.001)**, vs p3-det -0.8 / +0.7 / +2.7 % (level, h20 p 0.002). Held-out companies the same (h20 0.129 vs B5 0.175).
- **Reading**: the generative model now carries Phase 3's volatility skill (level with LightGBM at 1 day, clearly better at 5 and 20 days) inside proper scenarios; its return distributions are still 1-3 % worse than EWMA / LightGBM at 1-5 days and it moves stocks about twice as much in lockstep as reality. Next fixes: co-movement (0.5 vs 0.26) and return-distribution shape.

## 2026-11-27 (night: p4-gen2 cancelled, redesign D-33)

- **p4-gen2-F4-s0 cancelled** by the owner at 16:16 UTC (66 GPU-minutes, about step 3,000): no skill over the untrained baseline at steps 1,000 / 2,000.
- **Redesign (D-33)**: scale-first generative heads (`head_style: scale`): scenario size from the Phase 3 variance head, co-movement as a separate common share starting at 0.30, auxiliary QLIKE; warm start from `runs/p3-det-F4-s0/ckpt_best.pt` (trend head excluded; checkpoint uploaded to the bucket, it was missing there); validation metric = mean of part / baseline part over 8 parts; 96 evaluation dates x 16 scenarios. Config `configs/model/p4_gen3.yaml`. `MARKETCAST_SRC` lets a cloud job read `init_from` from the bucket.
- **Tests**: 6 new (`tests/test_scale_heads.py`): untrained = EWMA with correlation 0.30, size and co-movement independent, the variance head moves v but not return size, a P3 checkpoint loads and reproduces its variance forecast, QLIKE trains the variance head, relative metric arithmetic. 78 pass.
- **Measured on the way** (scratch analysis, F4, 40 train / 40 val dates): the P3 variance forecast does not transfer to next-day return size (Gaussian CRPS of z: EWMA 0.5737, P3 scale 0.5766, P3 fitted on train 0.5817; corr(log|z|, delta/2) 0.08), so return size got its own head. First design tied them: return CRPS +8 % worse, flagged by the D-32 calibration guard (cov80 0.67).
- **CPU check** (2 steps, 8 val dates x 4 scenarios): warm start loads 763 tensors; return CRPS identical to the baseline (0.48466) thanks to shared random numbers; skill +16.5 % from the volatility parts (QLIKE h1 0.299 vs 0.432, h5 0.288 vs 0.471, h20 0.132 vs 0.319, crps_v 0.2297 vs 0.2390); verdict "learning".
- **Cloud**: `p4-gen3-F4-s0` first submitted 2026-11-27 17:01 UTC (job 978797148105605120, L4 flex): no L4 capacity in us-central1 for the whole 8 h wait, expired 01:02 UTC, never billed. Resubmitted 2026-11-28: L4 on-demand `p4-gen3` (job 3721506913360281600, 03:37) and T4 flex `p4-gen3t` (job 8993533227150868480, 03:57, 10 h limit, fp32); `cloud/race_jobs.ps1` watches both and cancels the other as soon as one runs.

## 2026-11-27 (evening: "is it actually predicting" guards, D-32)

- **Code**: `src/marketcast/train/guards.py` + loop changes (D-32): skill vs an untrained copy (= baseline) at every evaluation, collapse check against realised cross-stock correlation, 80 % coverage, trend-head freeze, train/val gap, verdict in summary.json and the registry. Config keys `guard_*` in configs/train/default.yaml. 8 new tests (`tests/test_guards.py`); 72 pass. Smoke runs (gen and det) finish with a verdict.
- **Yardsticks on the 48 F4 validation dates p4-gen2 uses**: realised cross-stock correlation **0.303**; untrained baseline metric **1.7489** (crps_z 0.6032, crps_v 0.2462, crps_rel 0.5243, energy 0.7504, crps_mkt 0.7548, cov80 0.775).
- **p4-gen2 so far** (running code predates the guards): step 1000 metric 1.7456 (skill +0.2 %), xcorr 0.61 (limit 0.55: would be flagged collapsed); step 2000 metric 1.7686 (skill -1.1 %), xcorr 0.48 (passes). Better than baseline on volatility (crps_v 0.236 vs 0.246) and the market index (0.691 vs 0.755); level on single-stock returns (crps_z, energy), slightly worse on market-relative returns. The metric is dominated by the return terms, where little skill is expected.
- **Next**: read the step 3000-6000 evaluations; if skill stays <= 0, stop the job and consider re-weighting the metric towards volatility and tails (decision needed).

## 2026-11-27 (first cloud results)

- **Cloud runs finished** (fold F4, validation year 2019 (corrected 2026-11-29; this line said 2017), both early-stopped at step 11,000):
  - `p3-det-F4-s0` (Phase 3 deterministic volatility, L4 flex-start, 167 min). Scored on all 205 validation dates,
    298,032 stock-days, identical cells for every model. QLIKE at 1 / 5 / 20 days: **0.378 / 0.197 / 0.118**
    vs B0 0.483 / 0.299 / 0.227 (-22 / -34 / -48%, DM p < 1e-36) and vs B5 LightGBM 0.382 / 0.210 / 0.162
    (-1% n.s. p=0.25 / -6% p=0.0002 / -27% p=1e-6). Held-out companies score the same as held-in ones.
    **Not a gate result**: one fold, validation split, no stress slices; gate G3 needs every test year and a
    significant win at h=1 too.
  - `p4-gen-F4-s0` (generative, T4 flex-start, 202 min): **collapsed again** at full size (simulated cross-stock
    correlation 0.88 -> 0.99). Volatility CRPS good (0.235); on identical cells ~B0 at 1 and 5 days, much worse at
    20 days (QLIKE 0.457 vs 0.227). Fix D-31 (market-relative CRPS, 4 scenarios per date); 62 tests pass.
- **Relaunched** `p4-gen2-F4-s0` with D-31, L4 flex-start, 8 h limit, job `6413867842155839488`: running.
- Baselines B0 and B5 scored on F4 validation for the comparison above. Comparison script kept in the session
  scratchpad (not in the repo yet).

## 2026-11-26 (model fix and cloud training on Google Cloud)

Owner request: train in the cloud console; improve the code where it breaks or does not learn. Owner ceiling:
**US$290 total** (cannot pay more).

- **State found**: the CPU run `p4-gen-cpu2` stopped at step 1,200 (PC asleep; best validation 0.838 vs 0.944
  untrained). `RUN_BASELINES.bat` stopped during B2 F8, before the scorecard. The `data` folder had been moved to
  `Desktop\data` on 2026-11-20 (intact, 7 GB); the code now finds it (D-29). A git repository exists (one commit by the
  owner, remote on GitHub); nothing was committed or pushed in this session.
- **Diagnosis of the trained checkpoint** (F9 validation, 24 dates, 9,955 stock-days): return CRPS 0.585 = a plain
  N(0,1) (0.583), i.e. no return skill; volatility CRPS 0.252 vs B0-style reference 0.268 (real skill); **simulated
  cross-stock correlation 0.999 vs 0.175 realised**: every stock moved identically in every scenario. Cause: the plan's
  FGN design (one shared noise draw) plus a per-stock loss that never penalises it.
- **Fix (D-28)**: per-node noise, factor structure for common moves, basket energy score in the loss; untrained model
  starts at the EWMA baseline. Regression test added; 61 tests pass. CPU check, same 24 dates, 1 M-parameter model after
  300 steps: correlation **0.085** (and rising), return CRPS 0.582 (below N(0,1)), volatility 0.252, calibration flatter
  (PIT deciles 0.074-0.134 vs 0.035-0.139). Remaining: scenarios still too narrow (spread 0.86) and co-movement
  below reality; expected to improve with the full model and more steps.
- **Cloud (D-30)**: free-trial account could not use GPUs; owner upgraded it. Quotas requested and approved the same
  day: Compute Engine GPUs (all regions) 0 → 1; Vertex AI custom training L4 GPUs us-central1 0 → 1. Vertex AI API
  enabled. **Hard spend cap Rs 20,000/month on Vertex AI** ("MarketCast cap", resets monthly) + **alert budget Rs
  24,000 on all services** (10/25/50/90/100%, gross of credits). Google Cloud CLI 594.0.1 installed in
  `C:\Users\PC\google-cloud-sdk`; owner signed in. Private bucket `gs://market-cast-515916-marketcast` holds code
  and the 1.8 GB of caches. Driver: `CLOUD.bat` (`scripts/cloud_vertex.ps1`), job script `cloud/job_entry.sh`.
- **Cloud runs so far (no compute billed yet)**: smoke job on an on-demand L4 got a machine slot but failed after
  36 min with "Resources are insufficient in region: us-central1" (no free L4s). Flex-start (Dynamic Workload
  Scheduler) needs the separate *preemptible* GPU quota: preemptible L4 requested 23:45 IST (pending); preemptible T4
  quota was already 1. **Queued: `p4-gen-F4-s0`** (full 17 M generative model, fold F4, T4, flex-start, waits up to
  12 h for a GPU, runs at most 10 h, then scores the 2018 validation year with 16 paths on every 5th date), job
  `4580245285862637568`. When the preemptible L4 is approved: submit `p3-det` on an L4 with flex-start in parallel.
- **Baselines finished locally**: B2 F8 (GARCH fits accepted 89.8%, target 98%) and `reports/scorecard_baselines.md`
  (B0, B1 all folds; B2, B5 fast folds, every 5th date). Strongest: B5 LightGBM, 1-day CRPS 0.540, QLIKE 0.357.
- **Notes**: the agent's own sandboxed shell cannot read the gcloud sign-in, so cloud commands run in the
  Terminal panel. Windows blocks `.ps1` scripts; `CLOUD.bat` bypasses that for this one script only. The container
  image (`pytorch-gpu.2-4.py310`) is the newest PyTorch image a documentation summary listed, with an
  end-of-availability date of 2026-07-24 (unverified); the smoke job tests whether it still runs.

## 2026-11-16 (later the same day: CPU training started, baselines started, dashboard)

Owner decisions: train a small model on this PC now; run baselines in parallel and override gate G2 for that run
(recorded in `runs/registry.jsonl`); build a local web dashboard; leave the six other Nifty 50 names held out.

- **Training started** (`RUN_TRAIN_CPU.bat`, detached): `p4-gen-cpu-F9-s0`, 1.0 M parameters, fold F9 (train to
  2023-11-01, validate 2024), 4,000 steps at about 2 s per step. Validation score (CRPS z + CRPS v) 0.944 untrained
  → 0.892 at step 250. The batch file scores the validation year when training ends. **Not finished when this
  entry was written**; this is a chain test, not the gate model (that is `p4_gen.yaml` on the GPU machine).
- **Update 20:45**: that first run (`p4-gen-cpu-F9-s0`, lr 5e-4, 1 date per step) diverged after step 250 (training
  loss 1.18 → 1.68) and was stopped. Its replacement `p4-gen-cpu2-F9-s0` (lr 1.5e-4, 2 dates per step, 2,000 steps,
  about 4 s per step) scored 1.118 at step 200, still worse than untrained (0.944). An overfit check on 8 fixed
  dates (`--set train.overfit_dates=8`, run `overfit-gen-F9-s0`) took CRPS z from 0.65 to 0.46 and the loss from
  1.06 to about 0.65 in 240 steps, so the model and loss do learn; the full-data run simply has not had enough
  steps. `p4-gen-cpu2` was resumed from step 200 and is running. **Whether it ends better than persistence is
  not known yet.**
- **Baselines started** (`RUN_BASELINES.bat`, detached): B0, B1 all folds; B5, B2 fast folds every 5th date; then
  `reports/scorecard_baselines.md`. First results, B0 test split: CRPS h=1 0.554 / 0.567 / 0.557 on F1 / F2 / F3,
  90% coverage 0.885 / 0.878 / 0.885.
- **Dashboard** (`RUN_DASHBOARD.bat`, `src/marketcast/app/`): verified in the browser with baseline B1 on real data
  and through the API with the in-training checkpoint. A 32-scenario model rollout took 261 s while training and
  baselines shared the CPU; results are cached on disk per checkpoint.
- **GPU machine**: `RUN_TRAIN_GPU.bat` written, not run (no access from here).
- 59 tests pass.
- **Next**: when the two background jobs finish, read `reports/scorecard_baselines.md` and the Training / Model
  scores tabs; write the G2 gate report; run `RUN_TRAIN_GPU.bat` on the GPU machine.

## 2026-11-16 (coding session: everything except training)

Scope set by the owner: write and verify the code now; training waits for the GPU machine. Map of the code and
per-task status: `README_CODE.md`.

- **Data rebuilt per year** (`python -m marketcast data build-panel`): equity 8.64 M rows (4.8% fund/ETF) 2005-01-03 to 2026-11-13, 5,398
  sessions; F&O 4,163 files, 0 skipped. The pending "fix 3" rebuild is included: share-only `|ret_1d| > 0.5` fell from
  about 10,000 to 586. Known-event checks: see `reports/data_quality.txt`.
- **Numbers produced by code**
  - Calendar: 5,398 sessions; 16 special (thin Muhurat sessions, detected), 1 outage. **The raw data contains no weekend
    sessions** (budget Saturdays 2015-02-28, 2020-02-01, 2025-02-01 are absent): the downloader appears to skip weekends.
  - Index aliases: 61 renames detected. Official Nifty 50 rows: 3,469; 74 sessions since 2012-07 have no index file.
  - Security master: 4,192 keys (3,739 shares, 453 funds); 1,096 exits, reason known for 79; 72 tickers reused by more
    than one company (`reports/P1_symbol_conflicts.csv`).
  - Universe: MC500 has 500 members at all 43 rebalances, median 7.3% replaced per rebalance. Overlap with Nifty 500:
    80.8% by count (target 80), **92.4% by traded value (target 95: miss)**.
  - Sector map: 751 companies from constituent lists, 245 from the hand map, 1,254 keyword, 1,489 unclassified.
    Unclassified share of MC500 traded value: 6.6% in 2005, below 1% from 2008 (acceptance 5%: fails 2005 only).
  - Derivatives: NIFTY ATM IV vs India VIX correlation 0.940 over 2014-05 to 2025-12 (target 0.9).
  - Targets: z std inside 0.9–1.2 in every year; `|ℓ| > 30%` on unflagged rows 0.0022% (acceptance 0.05%).
  - Held-out: 231 companies = 20 named + 211 stratified, 15.2% of the 1,515 ever in MC500.
  - Graph: 27 industries, 23 sectors, 13 macro sectors; 234 monthly correlation refreshes, mean 2.87 of 10 neighbours
    replaced (rule: at most 3). Feature store: 5,398 × 2,399 × 53 channels; normalised IQR 1.34–1.68 on train.
  - PIT property check on the live store: 0 violations in 500 queries.
- **Verified**: 58 tests pass (formulas by hand, PIT rules a–d, fold boundaries, model structure, losses, rollout,
  portfolio engine, real-data leakage checks). CPU smoke runs of `p3_det`, `p4_gen` and `p4_unroll` on fold F4 complete
  (3 steps each, tiny model) and a smoke checkpoint was rolled out and scored. Baselines B0 and B1 spot-checked on 5
  validation dates (B0: CRPS 0.541 at h = 1, 90% coverage 0.895).
- **Not verified**: any real training run; GPU memory and speed of the 17.0 M-parameter default; bf16 autocast;
  DataLoader workers on Windows; full-fold baseline runs.
- **Found and fixed**: (1) conda MKL crashes silently when Python starts without `conda activate` (how the .bat files
  start it); (2) pip torch and conda NumPy each load an OpenMP runtime and abort on the first BLAS call. Both are
  handled in `marketcast/__init__.py`. CPU torch 2.15.0 was installed into `marketcast-data` for these tests.
- **Needs the owner**
  1. ~~Infosys in the stratified held-out set.~~ **Decided by the owner the same day: excluded** (D-27,
     `configs/heldout_exclusions.yaml`); `INE018I01` took its slot; targets, graph and features were rebuilt and the
     58 tests re-run. Still open: six other Nifty 50 names the sha rule picked (Adani Ports, Hindustan Unilever,
     Jio Financial, L&T, Tata Motors PV, Trent). Hindalco is held out on purpose (named 20).
  2. Verify `configs/calendar_events.yaml`, `configs/sector_manual.yaml`, `configs/edges_global.yaml` (all written from
     memory, flagged unreviewed) and decide on re-downloading weekend sessions.
  3. P1.3 hand checks (20 stock-days, events of the 30 largest stocks) and the G1 / G2 gate reports.
  4. `git init` through GitHub Desktop; no commit was made (git is not on PATH).
- **Next**: full baseline runs (B0, B1, B2, B5 on all folds) → scorecard → G2 report → training on the GPU machine.
  Not written yet: B3 DCC, B4 factor model, B6, BT3, BS1–2, slices/CIs/plots in the scorecard, Phase 5, live pipeline.
- No task marked done in `dev_plan/state/` this session.

## 2026-11-16 (setup agent, before Fable)

- **Data**: NSE raw download complete (P0.1 report: every acceptance check passes). Processed tables built by `BUILD_DATA.bat`: equity_daily (8.34 M rows, 2005-01-03 to 2026-11-13), indices_daily (295,794 rows), fo_daily (785,783 rows, 2010 to 2026), fred_global (40 series).
- **Data issues found and fixed in `scripts/marketcast_build_panel.py`**:
  1. NSE PREVCLOSE is not adjusted for splits or bonuses (both file formats). Splits and bonuses are now inferred from price gaps matching standard ratios (D-22). Spot checks: RELIANCE 2017-09-07 0.5, HDFCBANK 2019-09-19 0.5, GARFIBRES 2025-01-03 0.2, KAMDHENU 2025-01-08 0.1, SHRIRAMFIN 2025-01-10 0.2.
  2. NSE PREVCLOSE is sometimes a placeholder (1.40, 5.00, 37.10 against closes of 540, 616, 7,574). Returns now use the company's own previous close.
  3. company_id = ISIN[:9] merged different ETFs (INF ISINs share 9 characters within a fund house) and side-by-side share classes (ordinary + DVR). The rule now applies only to INE ISINs that replace each other in time.
  - **Fix 3 needs a rebuild**: run `BUILD_DATA.bat` (about 15 minutes; FRED, indices and F&O are skipped because they exist). Then read `reports/data_quality.txt`: the share-only `|ret_1d| > 0.5` count should drop from about 10,000 to a few hundred.
- **Code**: P0.2 scaffold (package `src/marketcast`, CLI `python -m marketcast`, pytest config), P0.1 inventory module, P2.4 metric library. 22 tests pass under pandas 3.1.1, numpy 2.x, scipy 1.17.1, statsmodels 0.15.0, scoringrules 0.10.0.
- **Not done**: git init (git is not on PATH on the data PC; use GitHub Desktop: File → Add local repository → Market Cast → create repository), GPU machine record (P0.2), P0.3 per-year refactor.
- **Next**: rebuild data → P0.3 (move builder into `src/marketcast/data/build_panel.py`, per-year partitions) → P1.1, P1.2.


## 2026-11-29 - p5-hybrid F4 val result (D-37), B6-long, long baselines
- Runs: p5-hybrid-F4-s0 (best step 1000, early-stopped ~6000, overfits after), b6-tft-long-F4-s0 (best 3000). Both cloud jobs FAILED at the very end with "Stale file handle": job_entry.sh was re-uploaded while they ran. Training and the short-layout scores were saved; b6 re-scored locally, hybrid _L252 pass lost. Fixed in scripts/cloud_vertex.ps1 (job_entry.sh only re-uploaded if changed) - never upload it while a job is RUNNING.
- Hybrid vs p4-gen4 (identical cells, 41 dates, one val year 2019): return CRPS h1 -4.4%, h5 -6.1%, h20 -6.4% (p 0.0035); QLIKE equal at h20 (+0.04%), h1 +1.5% (p 0.0004).
- Hybrid vs B0: QLIKE -48% at h20; CRPS -4.1% at h20. Long horizons: QLIKE -52..-38% vs B0/B2, but QLIKE h252 is +14.8% WORSE than B2 (p 0.004). CRPS: h63 -0.8% vs B0 (n.s.), -1.2% vs B2; h126 +5.5% vs B0 and +3.8% vs B2 (worse); h252 +2.0% vs B0 (worse), -2.8% vs B2.
- Hybrid vs B6-long: CRPS h63 -4.5% (p 0.001); h126/h252 better but n.s.
- B6-long vs B0 (L252 layout): QLIKE -15..-63%; CRPS h63 +3.8%, h126 +12.0%, h252 +3.7% (worse).
- Calibration (ACI, 80% band): raw h20 0.768, h63 0.784, h126 0.703, h252 0.642; ACI lifts h126 to 0.808 and h252 to 0.760.
- Reading: quarter is the only long horizon with a real return edge; half-year/year are outlook tier, as expected.

## 2026-12-01 - pooling the hybrid over F5-F7 (D-37), variant A timed out
- Submitted (owner approved, ~US$8 expected, US$12 cap): p5-hybrid-F5-s0 job 7092617260702892032 (on-demand), p5-hybrid-F6-s0 job 7242080473336250368 (flex), p5-hybrid-F7-s0 job 5363235003792621568 (flex). max_steps 3000, 4 h cap, scores val+test, short and _L252. F1-F3 skipped: the p4-gen4 F4 init saw data to 2018 (leak).
- p4-gen4-calm-F4-s0 (variant A) hit its 6 h limit at step 9900 (~2.1 s/step), best metric 0.914 at step 5000. Scenario xcorr held 0.31-0.37 over steps 6000-9000 (realised 0.26) instead of drifting to 0.44 (p4-gen4) / 0.50 (flat). Not scored yet. Variant B (calmg) also ended CANCELLED (presumably the same timeout; logs not read).

## 2026-12-02 - workforce-mentality audit and fixes (reports/workforce_audit_2026-12-02.md)
Tests written before each fix (tests/test_workforce_gaps.py, 6 tests); full suite 123 pass.
- C1 gate pre-registered as D-40 (before any F5-F7 number exists; F4 val excluded as already seen).
- A1 `eval compare` now compares the per-date energy and variogram scores (paired by date). First real use (F4 val):
  the hybrid's VARIOGRAM score is 11.1 % worse than B0 at h20 (Holm p < 0.0001) and +5 / +7 % at h1 / h5, while
  energy is 1.6-2.4 % better. Measured: the hybrid's pairwise dependence is worse than the EWMA correlation
  baseline's, consistent with the excess co-movement; invisible in per-stock CRPS. vs p4-gen4: variogram +1.4 % (n.s.).
- A2 Holm-adjusted p (dm_p_holm) over every test of a compare table; `--fold F5,F6,F7` pools folds; the table states how
  many model configurations are logged on the fold (F4: 12). hybrid vs p4-gen4 CRPS h20 stays significant after
  Holm (0.0035 -> 0.035).
- A3/A4/A5 run records: `code_hash` (sha256 of the package source, line endings normalised), content-based
  `data_snapshot` ("content:" prefix; old "sha256:" path+mtime hashes are not comparable across machines),
  `overrides` (train.allow_* = true) in every registry line. `CLOUD fetch-registry` refreshes runs/registry_cloud.jsonl
  (it was stale since 2026-11-29 because only selective copies were made).
- B4 upload-code refuses to replace a changed job_entry.sh while any job is RUNNING / PENDING / QUEUED.
- B3 level-bias check (new score column lvr = log(realised / forecast); QLIKE-optimal level = log mean ratio).
  B0, F4 val, long layout: bias h1 -0.15, h5 -0.04, h20 +0.01, h63 +0.04, h126 +0.32, h252 +0.62. Oracle level fix moves
  B0's QLIKE h63 only 0.208 -> 0.207 (hybrid 0.097): the 20/63 volatility gap is NOT level bias (my hypothesis (b)
  refuted there). CORRECTED the same day: B6-long (also re-scored) has the SAME level miss at 126 / 252 (+0.35 / +0.59 vs B0 +0.32 / +0.62): windows from 2019 dates run into the 2020 crash, so every model under-forecast; comparing B0 after an oracle fix with the hybrid's raw score (my first reading) was unfair. With the level fixed on both sides B6-long still beats B0 at every horizon (h63 0.076 vs 0.207, h252 0.097 vs 0.219), so the learned models' QLIKE edge is cross-sectional, not level. The hybrid itself has no lvr column yet (needs a GPU re-score). Prediction "B0's bias grows with h, B6's stays near 0" was wrong: both share it. First version of the diagnostic used the geometric mean and was wrong (caught
  because the "fixed" QLIKE came out higher than the raw one).
- C2 D-39 read from metrics.jsonl (console logs expire after 2 days): pooled co-movement peak A 0.35, B 0.43, p4-gen4
  0.44, flat 0.49 (realised 0.26); QLIKE h20 at best step A = B = 0.1295, p4-gen4 0.128. A is the candidate; B adds
  nothing. Both best checkpoints still unscored (GPU).
- Hybrid local CPU scoring of the F4 test years: no progress line in several hours of CPU, killed by a shutdown;
  CPU scoring of the graph model is not feasible, needs a GPU job.
- Cloud: p5-hybrid-F6 FAILED after 24 h in the flex queue without a GPU (no charge); F5 (flex 4909638078823399424)
  and F7 (5363235003792621568) still PENDING. us-central1 L4 capacity is the blocker.

### Ladder B1: the hybrid overfits after step 1000
| Rung | Answer | Status |
|---|---|---|
| 0 | val metric best at step 1000; train/val gap 0.034 -> 0.138 by step 5000 | measured |
| 1 | p4-gen4 (same trunk, same lr) does not: gap 0.025-0.045 over 10000 steps | measured |
| 2 | the decline is in the long joint parts: basket_h63 0.754 -> 1.159 (+54 %), pinball_h63 +10 %, common share hcorr_h63 0.32 -> 0.13; short parts barely move (qlike_h20 +6 %, crps_z +0.5 %) | measured |
| 3 | the h63 copula common share collapses on training data, so baskets are forecast as too independent | hypothesis |
| 4 | overlapping 63-day windows give few independent quarters (~44 in 2008-2018), so the long heads can fit the training years' paths | hypothesis |
| test | one run with the long heads' rho / loadings frozen at their p4-gen4-implied values, or long targets subsampled every 21 rows; pass = basket_h63 at the best step not above step 1000's and no rise > 2 % after it. ~US$3 of GPU | designed, needs owner OK |

### Ladder B2: the trend head is below chance
| Rung | Answer | Status |
|---|---|---|
| 0 | trend cross-entropy above ln 3 = 1.099 (uniform): hybrid 1.14 / 1.31, p4-gen4 1.22 / 1.30, then frozen by the guard | measured |
| 1 | it predates the hybrid (p4-gen4 too), so it is not caused by D-37 | measured |
| 2 | above-uniform CE means confident and wrong, not just uninformative | measured (by definition of CE) |
| 3 | the 2019 class mix may differ from the training years', so even the training-prior constant predictor could score above ln 3 (then "uniform" is the wrong yardstick) | hypothesis |
| test | CE of the constant training-prior predictor on each validation year, from the labels on disk (CPU, minutes) | designed |
- B2 rung 3 TESTED (2026-12-02, scratch trend_prior.py): cross-entropy of the constant training-class-mix predictor on
  each validation year: F2 1.072, F3 1.095, F4 1.085, F5 1.073, F6 1.048, F7 1.104 (mean of h5 and h20; ln 3 = 1.099).
  Hypothesis refuted: a dateless prior beats uniform on 5 of 6 folds, so "uniform" is a fair (slightly lenient)
  yardstick and the learned head (1.22-1.31) is genuinely over-confident. Next rung (hypothesis): market direction is
  close to unpredictable (first principles) and the head fits training noise. Proposal, not done: retire the learned
  head (w_trend 0) and keep only the path-based trend (`trend_from_paths`, what swing calls use), gated on beating the
  training-prior CE per fold.

## 2026-12-02 - fold runs moved to T4 (owner: "Try T4 GPUs")
- Cancelled the still-pending L4 flex jobs F5 (4909638078823399424) and F7 (5363235003792621568) first, so no L4 job can
  start later and write into the same run folder as its T4 replacement.
- On-demand T4: refused at once, HTTP 429 "custom_model_training_nvidia_t4_gpus" quota exceeded with nothing running
  (measured: on-demand T4 quota is effectively 0 for this project). Flex T4 uses the preemptible quota and was accepted.
- Queued on flex T4 (n1-standard-8 + T4, mixed precision off, 10 h cap, max_steps 3000, 24 h wait):
  F5 6354409551860596736, F6 8376525784549949440, F7 1614370944053149696.
- Cost: about US$0.73/h, so at most ~US$7.3 a run and ~US$22 for all three (the L4 plan was ~US$12 at most).
  Expected lower; to be re-estimated from the first T4 run's measured seconds per step.
- Pre-mortem: (1) T4 too slow: 10 h cap; checkpoints every 10 min, so a timeout means a resubmit (resume), not lost
  work; (2) out of memory on 16 GB: check the first log lines; (3) no T4 free either: the queue waits up to 24 h.
- These runs use the code bundle already in the bucket (the same training code as p5-hybrid-F4), on purpose for pooling;
  their records therefore lack the new code_hash / overrides fields.
- F5 on T4 RUNNING since ~17:44 (job 6354409551860596736); F6 / F7 PENDING. Measured from the log: 2.1 GB of GPU memory,
  no errors; 1.50 s/step while the short heads are frozen (steps < 1500; the F4 L4 run did ~1.1 s/step there). Estimate
  (hypothesis until step 1500 is passed): ~3 s/step after the unfreeze, so training ~2 h incl. evaluations, plus
  ~40 min for the four scoring passes: ~3 h, ~US$2.2 a run, far inside the 10 h cap.
- Protocol deviation found in the log (my pre-mortem missed it): lr is cosine over max_steps (`loop.lr_at`), so
  max_steps=3000 anneals the F5-F7 runs (lr 6.5e-5 at step 1400 vs 9.97e-5 for F4). Recorded in D-40 before any
  F5-F7 result; runs left as they are because the three decision folds share one recipe.
- F5 (T4) measured: 2.14 s/step after the unfreeze (estimate was ~3), 4.1 GB, no errors; training done 19:22 UTC
  (1 h 42 min incl. startup), best step 2000 (val metric 0.908), finished at 3000. Training-eval on val 2020:
  pinball_h63 0.874 -> 0.857 -> 0.840 and basket_h63 1.61 -> 1.54 -> 1.47 kept improving to step 3000 (unlike F4, where
  they rose after step 1000; one fold, confounded with the annealed lr). Co-movement 0.38 at best vs realised 0.43
  (2020 crash year: the model is BELOW realised here). Raw cov80 at best 0.736 (< D-40 G3's 0.76; ACI check pending).
  Revised estimate: ~2.5 h and ~US$1.8 per run.
- F5 (T4 flex, 6354409551860596736) SUCCEEDED 20:13 UTC: 2.5 h, ~US$1.8. Fetched (cp, not rsync) its 8 score files:
  short and _L252 layouts, val (43 / 46 dates) and test (50 dates), all six horizons; no lvr column (old bundle, as
  intended). F5 numbers deliberately NOT read: the owner has not yet decided the proposed variogram amendment to
  D-40, which must be settled before any F5-F7 number is seen.
- F6 RUNNING on T4 since 20:18 UTC (8376525784549949440); F7 PENDING. Baselines B0 / B2 (short and _L252, val and
  test) are complete for F5-F7 (24 files).
- F6 (T4 flex, 8376525784549949440) SUCCEEDED 22:57 UTC: 2.06 s/step after the unfreeze, 4.1 GB, no errors, best
  step 3000 (still improving at the last eval, like F5). Fetched its 8 score files: short and _L252, val (42 / 45
  dates) and test (49-50 dates), all six horizons. Numbers NOT read (variogram amendment to D-40 still undecided).
- F7 (1614370944053149696) RUNNING on T4 since 23:02 UTC, warm start and level setting done, no errors at 23:06.
- F7 (T4 flex, 1614370944053149696) SUCCEEDED 01:24 UTC 2026-12-03: ~2.0 s/step after the unfreeze, no errors, best step
  3000. Fetched its 8 score files: short and _L252, val (42 / 45 dates) and test (49 dates), all six horizons. Cloud
  registry refreshed (`CLOUD fetch-registry`). All three D-40 decision folds (F5-F7) and their B0 / B2 baselines are now on
  this PC; total T4 spend ~US$5.5 (3 x ~2.5 h). No F5-F7 metric has been read: the gate waits for the owner's decision on
  the proposed variogram amendment to G4.

## 2026-12-03 - MarketCast-Q phase started (spec dev_plan/11; owner: "Start off with the new phase ... use subagents")
- D-43 (owner: "add the variogram and other needed things") recorded BEFORE any F5-F7 number: variogram + energy at
  h20 / h63 in G4, exact files and layouts (h63 vs the 63-session layout B0_L63 / B2_L63, scored for F5-F7), Holm per
  family, G3 definition, held-out sign, F4 test not yet scored, context. `eval gate` computes the verdict (tests/test_gate.py).
- Q2: 84 added (horizons.LONG, tier "provisional", weight 0.75, D-41); tests extended; old configs unchanged.
- Measured: this PC has NO NVIDIA GPU (Intel UHD, i5-10310U 4 cores, 16 GB, CPU-only torch); the Q report's
  "local 8 GB GPU" does not exist here. Embedding cache on CPU: 2.0-2.3 s / date, F4 span 3,453 dates.
- Q4.2 embedding cache (train/cache_embeddings.py, `python -m marketcast cache --run ...`): reproduces the hybrid's
  heads exactly (test); running locally F4 -> F7 (~9 h).
- Q4.4 heads (model/q_heads.py), data join (train/q_data.py), trainer / scorer (train/q_train.py, `python -m
  marketcast q train|score`), configs/model/q1.yaml. Tests: untrained Q = B0 exactly; monotone quantiles; variance
  non-decreasing in h; weighted-zero sector medians; demeaned residuals; copula common share = min(sys/total, 0.95).
  Two bugs caught by those tests: a negative Tukey tail parameter broke monotonicity (now t >= 0); the copula
  decomposition did not add up when the 95 % cap bound (residual now set so the share is exact).
- Subagents (results re-verified by running their tests):
  - Q4.5 copula (model/q_copula.py): 24 tests pass; M=1000 x N=500 x 4 anchors sampled in 0.9 s.
  - Q4.1 loadings (graph/loadings.py, data/graph/loadings.npz, reports/loadings_report.md): 6 tests pass; 976
    weekly refreshes; beta median 1.11, gamma median 0.47; common share of weekly variance median 0.31.
    MEASURED, against the report's expectation: on sector EXCESS returns R_down ~ R_up (0.010 vs 0.008, down > up in
    49 % of refreshes); on total sector returns 0.405 vs 0.249 (99.7 %). The down-market tightening travels through
    beta x M; the copula's sector regime switch will add little. nu ~ 5-8.5.
  - Q4.3 tide (baselines/market_head.py, reports/market_head_report.md): 11 tests pass. Pooled F4-F7 test CRPS vs
    B0-market -0.9 / -1.6 / 0.0 / -0.2 % at 20 / 63 / 84 / 126 (none significant); the gain comes from fixing
    B0-market's spread (training std of Z_h 1.16-1.27 vs B0 1.05), the 12 predictors add nothing measurable
    (Clark-West p 0.10-0.78); several declared signs were contradicted and zeroed (12-1 momentum, VRP at 63-126, FPI).
    HAR-IV variance -38 to -48 % QLIKE pooled but unstable per fold. No leak found (truncation and staleness checks).
- Q3 baselines (subagent; 10 tests re-verified): B3 DCC-GARCH (baselines/dcc.py; F4 a = 0.020, b = 0.845), B7
  historical-mean + 12-1 momentum quantile (baselines/momentum_quantile.py), BHAR HAR-IV (baselines/har_iv.py); registered
  in baselines/run.py. 5-date F4 val smoke (noisy, no claims): BHAR QLIKE ~40-65 % below B0 at every horizon -> the
  volatility yardstick Model-Q must beat; B3 inherits B2's weak long QLIKE; B7 slightly better CRPS at 20-84.
- Model-Q end-to-end smoke on a 40-date F4 cache: join 0.1 s/date, forecast + copula + score 1.1 s/date, common share
  ~0.38; untrained (= B0) 80 % coverage 0.80 at h63.
- Full suite: 193 passed (2026-12-03 ~20:00).
- D-40 / D-43 GATE RUN (p5-hybrid, pooled F5-F7 val; reports/D40_gate.md): verdict "no return skill claimed beyond
  volatility". G1: h20 passes (CRPS -7.6 % vs B0, -7.0 % vs B2, Holm p ~0, held-out same sign), h63 fails (-3.1 % vs
  B0_L63, Holm p 0.13; -3.9 % vs B2_L63, p 0.0008). G2 fails at h63 (QLIKE -15 % vs B2_L63, p 0.62; h20 -50 %, p ~0).
  G3 fails: raw 80 % coverage 0.737 / 0.744, ACI 0.795 / 0.754 (h63 below 0.76). G4 passes (energy -4.3 % at h20;
  variogram +3.2 % n.s.). Confirmation (test years, read once): h20 -5.1 % vs B0 (Holm 0.006) but -4.3 % vs B2 (Holm
  0.13); h63 +1.0 / +0.3 % (worse). Monthly return skill is real against B0 but not robust against B2 on test; the
  quarter has none. This is the bar Model-Q has to clear.
- Running at usage cutoff (detached, scratchpad logs): embedding-cache chain (F5 started 21:15, then F6, F7),
  q_f4.ps1 (q1 train + q1 / q0 score on F4 val), baselines_l252_84.ps1 (84-session long-layout re-scores).

## 2026-12-04 — BHAR scored on F4 val; Model-Q vs BHAR (development fold, not decision data)
Measured (41 dates, h20, Holm over 8 tests): q1-F4-s0 vs BHAR — QLIKE -6.8% (p_holm 0.0004), CRPS +1.2% (n.s.),
energy +1.7% (p_holm 0.02), variogram +8.3% (p_holm 0.007). q0 (untrained) vs BHAR: QLIKE +79%, CRPS +0.9%.
BHAR CRPS 0.6569 is below B0 0.6642 and B2 0.6617: HAR-IV is the strongest single baseline on F4 for both volatility and
the return distribution. Hypothesis: Model-Q's dependence layer over-disperses joint scenarios (energy/variogram worse
than every baseline); check the common-share cap and copula correlations before the F5-F7 gate.

## 2026-12-04 — Root cause of Model-Q's poor joint scores on F4 val (development fold; scripts q_disp / q_cov2 / q_widen / q_corr in the session scratchpad)
Correction: the earlier hypothesis "the copula over-disperses" is wrong. Measured on the 50-name basket, h20:
- Marginals too NARROW out of sample: predicted Z variance 0.83 (top 50) / 1.15 (rest) vs realised squared error 1.28 / 1.73
  (ratio 1.5); cov80 0.71 / 0.74. On training dates the same model is close to calibrated (ratio 1.10-1.18, cov80 0.78-0.80),
  so this is a regime shift (2019 dispersion relative to sigma_hat above the training years), not a loss bug (masking checked).
  B0's fixed z_std^2 = 1.10 happens to sit closer to 2019.
- Implied average pairwise correlation 0.28 vs realised about 0.21 (B0 0.16, BHAR 0.17); common share 0.33.
- The common-move location is not a driver (zeroing the medians changes nothing).
Counterfactuals (diagnostic only, chosen on val, NOT a fit): widening x1.2 plus factor std x0.6 brings the variogram to
B0 (215.4 vs 215.0; was 233.7) and the energy score from 5.450 to 5.396 (B0 5.303). The remaining energy gap (+1.7%) is
unexplained; hypothesis: the learned per-stock width allocation (q1 narrows liquid names most).
Remedies that need no val-tuned constants: walk-forward ACI on the marginals (Q5, lagged realised coverage) and a
point-in-time trailing calibration of the factor scale to realised basket correlation. Not yet implemented.

## 2026-12-04 — Intraday data (Angel One) and the nightly updater
- Owner opened an Angel One SmartAPI account; credentials live only in the git-ignored .env. Probe (scripts/angel_probe.py):
  intraday history starts 2016-10-03; delisted stocks are absent (survivorship), so intraday inputs must be optional/masked.
  Owner approved the 15-minute backfill: 1,696 model-panel stocks mapped to tokens (291 unmapped), running via
  scripts/angel_intraday.py (resumable, paced); survey and plan in reports/intraday_data_sources.md.
- D-44 calibration layer (train/q_calib.py, 9 tests) built; q1c on F4 val: energy +0.6 %, variogram +1.2 % vs B0 (both n.s.).
- Nightly updater `python -m marketcast nightly` (src/marketcast/nightly.py, 6 tests; wrapper scripts/nightly.ps1):
  lock -> last-10-day NSE archive + FRED download -> Angel top-up -> rebuild (build_panel ... targets; folds and the
  held-out list frozen, because the held-out list is recomputed from "ever in MC500") -> history check (any past
  (date, key) cell that changes fails the run with code 3) -> reports/nightly/<date>.md. The downloader now writes to
  the real data folder (it used <project>/data/raw, which is empty since the 2026-11-20 move). Not yet scheduled; first
  real run not yet done (it rewrites the target arrays, so it must not overlap the F7 embedding cache).

## 2026-12-05 — First nightly run, and the pre-registered gate on q1c (F5-F7)
- Nightly catch-up (2026-11-13 -> 2026-12-04): +14 sessions, +0 companies, history check: no past cell changed.
  Scheduled as "MarketCast Nightly", weekdays 19:00.
- Angel One 15-minute backfill: 1,696/1,696 stocks fetched. Access-rate refusals left 62 + 3 date windows missing
  (the second pass refilled the 62; the last 3 - HLEGLAS, BAYERCROP, BERGEPAINT - were refilled with `fetch --symbols`;
  no stock now has a gap).
- Gate D-40/D-43 on q1c (calibrated Model-Q), pooled F5-F7 val, reports/D40_gate_q1c.md (measured):
  verdict **no return skill claimed**. G1 fail (h63 passes: CRPS -2.1 % vs B0, -2.9 % vs B2, Holm p 0.02 / 0.002;
  h20 fails: -2.3 % vs B0, Holm p 0.078). G2 fail (QLIKE h20 -52 %, p 0; h63 -19 %, p 0.48). G3 pass (80 % coverage
  0.827 / 0.802). G4 pass (energy and variogram no worse than B0; the D-44 layer removed the joint-score deficit).
  Test-year confirmation: every sign favours q1c (-0.9 % to -2.3 % CRPS) but none survives Holm.

## 2026-12-05 — Intraday Model-Q (q2i, D-45): features, survival leak, F4 and the F5-F7 gate
- Built `data/intraday.py` (8 tests): daily summaries of the Angel One 15-minute bars (intraday RV vs sigma over 5/22
  sessions, overnight-gap share, downside share, jump share, last-hour volume share) -> DATA/features/intraday.
  MC500 coverage (cover22 > 0.5): 2017 0.85, 2019 0.88, 2021 0.94, 2023 0.98, 2025 0.99.
- Survival leak found and closed (measured): bars are missing mostly for later-delisted stocks, so a per-stock mask would
  leak survival. Missing stocks copy the feature row of their nearest barred neighbour on daily characteristics; a boosted
  "has bars" classifier: AUC 0.696 on long-context inputs alone, 0.695 with the intraday block (before the fix: 0.772).
- F4 val (development): q2ic vs q1c return CRPS h20 -0.61 % vs -0.28 %, h63 -1.22 % vs -1.02 %, h84 -0.79 % vs -0.03 %
  (vs B0); QLIKE about equal.
- Gate D-40/D-43 on q2ic, pooled F5-F7 val (reports/D40_gate_q2ic.md): G1 PASS (h20 -2.7 % / -2.0 %, h63 -2.6 % / -3.5 %
  vs B0 / B2, Holm p <= 0.026), G2 fail (h63 QLIKE -19 %, p 0.47), G3 pass, G4 pass. Test-year confirmation FAILS:
  h20 -1.2 % / -0.3 %, h63 +0.3 % vs B0 (sign flip) / -0.4 %, none significant; the claim is withdrawn.
  q2ic's test years are weaker than q1c's (-1.7 / -0.9 / -1.6 / -2.3 %): the validation gain did not carry over.
  Verdict: no return skill claimed; q1c and q2ic are both "consistently slightly better than B0/B2, not provably".

## 2026-12-06 — Two-week gate (D-46): both candidates pass
- Built: h = 10 in horizons.SHORT (tier "two-week"); `eval gate --spec d46` (h10 only, alpha 0.025 per candidate,
  4 new tests; the D-40 spec reproduces the q1c report exactly). B0 / B2 rerun on F5-F7 val and test for h = 10 rows only
  (stored h1/5/20 rows kept; the rerun's means agree within about 0.4 %, Monte Carlo path noise).
- Candidates fixed before any 10-session number (D-46): q10 (q1 + grid 10) and q10i (+ intraday). Training 2008 -> year
  before validation, as every fold. Reports: reports/D46_gate_q10c.md, reports/D46_gate_q10ic.md.
- Measured, pooled F5-F7 validation (2020-2022), q10c: CRPS h10 -1.49 % vs B0, -1.19 % vs B2 (Holm p 0.001 both; held-out
  -1.49 / -1.41 %); QLIKE -42.7 % vs B2 (p 0); 80 % coverage 0.827; energy -1.0 %, variogram -0.5 % (n.s.). q10ic within
  0.03 points of q10c on every test. Verdict for both: **two-week skill**.
- Confirmation, test years 2021-2023: q10c -0.97 % vs B0 (Holm p 0.025), -0.62 % vs B2 (p 0.16); q10ic -1.00 % / -0.65 %.
  Same sign as validation (no flip), so under D-46 (5) the claim stands; it is weaker on the test years and significant vs
  B0 only. Correction: the F5-F7 test years are 2021-2023 (configs/folds.yaml), not 2023-2025 as said in chat on 12-05.

## 2026-12-06 — Review, evaluation corrections (D-48) and the fresh-years check (D-47)
- Full review: reports/review_2026-12-06.md (bugs, checks passed, research cross-check with sources, next candidate).
- D-48 fixes: DM variance now EWC with t_nu (LLSW 2018). The old Newey-West lag counted 5-session observations and gave
  p-values that were too small (tests/test_dm_ewc.py). Baseline seeds use crc32 instead of salted hash(). The nightly run
  rebuilds intraday features. The cache extension reads the right file. .gitignore no longer hides src/marketcast/data.
- Gates rerun under EWC (*_ewc.md): q1c and q2ic no return claim (unchanged); q10c and q10ic still pass D-46, narrowly
  (Holm 0.0237 / 0.0221 vs alpha 0.025).
- Tide leak (w_h chosen on the gate's own validation year), measured with walk-forward w_h (q10wf-F5..F7-s0): h10
  changes move <= 0.06 points, no verdict changes. Negligible.
- D-47 fresh check, frozen F7 models on 2024-2025 (93 dates): q10c CRPS h10 -0.61 % vs B0 (p 0.21), -1.37 % vs B2
  (p 0.087, Holm 0.17): **G1 FAIL, the two-week return claim is withdrawn**. Volatility confirmed: QLIKE -30 % vs B0
  (p 1e-5), -45 % vs B2 (p 0.001); coverage 0.812; variogram -2.6 % vs B0 (p 0.004). q10ic similar.
- Level check: an oracle level fix on B2 leaves q10c's QLIKE edge at about -32 % (headline -43 %); the baselines' level
  bias is the 2020-22 regime, not the lognormal offset (1.675 formula vs 1.863 empirical).

## 2026-12-06 — Final model, trained to 2025 only (D-49)
- Owner's choice: "Train to 2025 only". The vault stays sealed and no forecast is issued from a 2026 decision date.
- New plumbing (tests/test_final_model.py, 4 tests):
  - `ModelPanel.seal(end)`: every panel opened in the process ends before `end`.
  - `Loadings.load` drops refreshes past a sealed panel (they are point in time).
  - `q_data.trunk_allowed`: an earlier fold's trunk is allowed when its training and validation years end on or before
    this fold's training end.
  - `q_train.train(refit_epochs=N)`.
- scripts/final_model.py, fold Vault, trunk p5-hybrid-F7-s0:
  - Stage A `q10sel` (train 2008-2024, early stop on 2025): best epoch 5, val metric 0.884 vs the untrained B0 identity.
  - Stage B `q10final`: refit on 2008-2025 rows for 5 epochs.
- Calibrated forecast at 2025-12-31 for 498 stocks: runs/q10final-Vault-s0/forecast_2025-12-31.parquet.
  - The model expects volatility to rise from a calm late December: variance 1.15x B0 at h10, 1.49x at h126 (medians).
  - Stage-A 2025 coverage was 0.82 at h10 and 0.87-0.91 at h63-h126, so long bands lean wide in calm years.
- Report: reports/final_model.md. Label: volatility, risk bands and co-movement; no return-skill claim.

## 2026-12-06 — Trading test of the frozen F7 q10 model on 2024-2025 (owner question: "what money could a person make")
- 49 non-overlapping 10-session periods, 498 stocks; signal = model median 10-day return minus the cross-sectional mean.
- Rank IC 0.018 (t 1.34; positive in 65 % of periods): not significant.
- Top-minus-bottom decile, gross: +5.3 %/yr, Sharpe 0.50. Turnover 52 % per period. Net of a 20 bp round trip: 0.0 %/yr;
  net of 40 bp: -5.3 %/yr. Long-only top decile: +14.4 %/yr vs the equal-weight universe's +11.6 % (gross).
- Volatility: rank correlation with next-10-day realised variance 0.74 (model) vs 0.64 (EWMA); mean |log error| 0.45 vs 0.61.
- Conclusion: no tradable directional edge after costs; the volatility forecasts are the usable part (sizing, risk bands).

## 2026-12-06 — World-model preparation plan
- Owner's goal: a model that reads real-world data (human needs, industry movement, news) to predict market direction.
- dev_plan/12_WORLD_MODEL_PREP.md: evaluation clocks (language-model hindsight leak: text claims only after the
  reader's cutoff), on-disk inventory (F&O files 2010-2026 enable an implied-vol test with no download), Tier 1-3
  candidate sources with timestamps, design, prep steps P1-P6, and the owner's open decisions. Nothing downloaded.

## 2026-12-06 — Sources approved (D-50) and vault split
- Approved: GST, FADA, Grid-India power demand, MoSPI IIP / CPI, RBI sector credit; company filings + transcripts and
  GDELT. Not Google Trends. Language-model reading: pilot only, up to US$10.
- Vault split in code (eval/folds.py, `LIVE_START` 2026-07-01, `allow_live`; tests/test_final_model.py): Jan-Jun 2026
  sealed for the final numeric gate, Jul 2026 on is the live window. Full suite passes.
- Access check (dev_plan/12 section 7): GST, RBI, GDELT, NSE / BSE RSS fine; FADA and Grid-India need another route;
  MoSPI needs an owner-registered account.

## 2026-12-06 — Filings collection started (D-50)
- `data/filings.py` + `python -m marketcast filings poll|pdfs|loop` (tests/test_filings.py): polls NSE's official
  announcements RSS (archive file, not /api/), stores every item append-only with its dissemination time
  (DATA/raw/filings/nse_rss.parquet), logs each poll with a gap flag, downloads attachments of MC500 companies (paced 1/s).
- First poll 2026-12-06 18:49 IST: 73 items (Saturday; 47 are fund NAV notices), 1 MC500 attachment.
- Running as a loop every 180 s from this session; it stops if the PC sleeps or restarts.
- 2026-12-06 19:31 IST: collection moved to the Windows scheduled task "MarketCast filings" (owner approved): runs
  scripts/filings_service.py with pythonw (no window) at logon and is re-checked hourly; one instance (task setting and
  a process lock, tested); no stored password, never wakes the PC. Log: DATA/raw/filings/loop.log.

## 2026-12-08 — Trader's hub: live volatility from Angel One bars
- `/hub` on the dashboard server (app/static/hub.html; live/hub.py, live/feed.py): 15-minute bars for the 40 most traded
  stocks (the market basket) plus watchlist additions, refreshed after each bar closes in market hours; quotes every
  minute. Shows today's move against the expected range, today's volatility vs forecast, and the 1-20 session outlook
  before today vs now. Ranges of movement only; no buy or sell calls.
- Model (live/har.py, `python -m marketcast live fit`): pooled HAR-RV on 15-minute realised variance, direct per horizon
  (1, 2, 3, 7, 14, 20 sessions), 200 stocks; a separate fit for the 40-stock basket; an intraday clock turns a partial day
  into a nowcast. Every fit target ends <= 2025-12-31; 2026 bars are inputs only, from live-window dates (D-50).
- Pre-set test (fit <= 2023, test 2024-2025; reports/live_har.md): QLIKE 17-27 % below the naive 22-session mean for stocks,
  14-24 % for the basket; +-1.645 sigma coverage 91-93 % (stocks), 89-95 % (basket).
- Forecast ledger (D-50): DATA/live/ledger.jsonl, one sha256-chained record per new state. Scoring it is not built yet.
- First live run 2026-12-08 (after the close): basket +0.03 % vs an expected +-1.29 %; 2 of 40 stocks outside their range.
  Angel One refused one burst with "exceeding access rate"; the feed now backs off and skips a failing stock.

## 2026-12-08 — Hub model: HAR-X tested and not adopted; live ledger scoring
- HAR-X (pre-registered in live/har.py before any number): HAR plus the share of today's variance from falls, from
  intraday jumps (bipower) and from the overnight gap, and leverage terms over 1, 5, 22 sessions. Adoption rule: lower
  QLIKE at >= 5 of 6 horizons, Holm-significant DM (EWC) at >= 3, coverage error not worse by > 1 point.
- Result on 2024-2025 (200 stocks): QLIKE -0.84 % / -0.48 % / -0.54 % at h1 / h2 / h3, +0.07 % / +1.15 % / +0.48 % at
  h7 / h14 / h20; no DM p below 0.34 (Holm p = 1 everywhere). Rule: 3 of 6 lower (fail), 0 significant (fail). The hub
  keeps HAR (reports/live_har.md). The make-up of variance adds almost nothing beyond its trailing levels here.
- A short-horizon-only HAR-X (h <= 3) is a post-hoc idea from this table: it may only be judged on the live ledger.
- live/score.py scores the hub's ledger as outcomes arrive (closing forecast per session; QLIKE vs the naive 22-session
  mean; 1.645-sigma coverage); shown as "Live record" on /hub. First outcomes after the 2026-12-09 close.

## 2026-12-08 — Hub ranges follow the model's confidence (stocks)
- Owner's request: make each range depend on how confident the model is about the next move. live/har.py fits a 90 %
  quantile regression of ln(|move| / forecast sigma) on confidence inputs (vol-of-vol, last forecast surprise, liquidity,
  the forecast level); range = k(confidence) x sigma instead of a fixed 1.645 x sigma. The hub labels each stock's
  confidence high / normal / low (terciles of k) and the ledger records the k shown, so live scoring uses it.
- Adoption rule pre-registered in live/har.py before any number: (a) lower interval score (alpha 0.1) at >= 5 of 6
  horizons, (b) Holm-significant DM (EWC) at >= 3, (c) coverage 88-92 % at every horizon, (d) 85-95 % in every
  confidence tercile.
- Result on 2024-2025, 200 stocks: interval score lower at 6 of 6 (-0.3 % to -1.2 %); Holm p 0.048 / 0.0001 / 0.002 at
  7 / 14 / 20 sessions (3 significant); coverage 90.3-91.7 %; 89.9-92.0 % in every tercile; ranges 3.1-5.2 % narrower
  on average (k from about 1.42 to 1.72). All four pass: stocks use confidence-based ranges.
- Market basket: the same method gave ranges 7-13 % wider with 93-98 % coverage and a worse interval score at most
  horizons. Disclosed deviation: the rule said the basket follows the stock decision; after seeing these numbers it
  keeps the fixed 1.645 range unless its own interval score is lower at >= 5 of 6 horizons. Status quo, decided post hoc.
- The gain is modest by design: with 15-minute realised variance the HAR sigma already absorbs most of what moves the
  range; option-implied volatility remains the larger untested lever.

## 2026-12-08 — Hub model: option-implied volatility (HAR-IV) tested; adopted for the basket only
- HAR-IV (pre-registered in live/har.py before any number): HAR plus the near-month ATM Black-76 implied volatility of
  the stock (iv) and of NIFTY (miv), from the F&O bhavcopy (data/derivatives.py), taken at the PREVIOUS session's close
  (the hub cannot rely on day t's bhavcopy during or at the close of t); forward-filled <= 5 sessions; 5-200 % bounds.
  Rows without an iv use the HAR forecast (fallback). Scored as the system the hub would run, on HAR's exact rows.
- Stocks, 2024-2025 (200 stocks; 73.7 % of test rows have an iv): QLIKE -1.8 / -3.1 / -4.1 / -5.5 / -6.3 / -7.2 % at
  h1 / 2 / 3 / 7 / 14 / 20; coverage error 0.78 vs 1.74 points. Raw DM p 0.02-0.12, Holm 0.14-0.19 at every horizon.
  Rule: (a) 6 of 6 pass, (b) 0 significant (3 needed) FAIL, (c) pass. Not adopted: stocks keep HAR.
  Reported: on rows with an iv only, -2.6 % to -10.5 %; with same-day iv (an upper bound for live option quotes),
  -3.0 % to -8.8 %, so live option quotes would add about 1-2 points over the previous-close value.
- Basket (NIFTY iv): QLIKE -2.5 % to -11.4 % at all 6 horizons, coverage within 1 point -> adopted (its own rule:
  (a) and (c); DM p 0.26-0.61 reported, one series). The confidence-range rule reran on top: unchanged verdicts.
- Hub: the basket outlook now uses NIFTY's implied volatility; stocks without F&O or without a recent iv fall back to HAR.
  The trust card states both results. 23 live tests pass (iv lag / fill / bounds, fallback, same-row scoring).
- Data freshness: fo_features ends 2026-12-04; the 2026-12-07 nightly stopped during the Angel One top-up before the
  rebuild, so the hub carries Friday's iv forward (within the 5-session limit).

## 2026-12-08 — Live trial of HAR-IV for stocks (owner's choice: track it live instead of overriding the rule)
- Pre-registered in live/score.py before any trial forecast: the hub keeps HAR for stocks and writes the HAR-IV forecast
  (model["trial_stock"], fitted with the rest by `live fit`) to the ledger as `stocks_iv` for every stock that has an
  implied volatility that session. Scored on the same (stock, session, horizon) rows as HAR.
- Decision point: the first time the 20-session horizon has >= 60 scored decision sessions (about April 2027). Rule
  unchanged from the backtest: lower QLIKE at >= 5 of 6 horizons, Holm-significant DM (EWC) at >= 3, coverage error
  not worse by > 1 point. Running numbers before then are shown on /hub as provisional and never trigger a switch.
- First trial record 2026-12-08: 38 of the 40 basket stocks carry a trial forecast (2 have no options). 25 live tests pass.
- Risk to the trial: the nightly task ("MarketCast Nightly") stopped on 2026-12-07 and 2026-12-08 at the Angel One
  top-up (task result 0x8007042B, process terminated); the task is set to stop on battery and the PC was on battery.
  Until it completes, fo_features ends 2026-12-04 and the trial runs on carried-forward implied volatility (limit 5
  sessions, after which stocks fall back to HAR and drop out of the trial).

## 2026-12-12 Market mood (past week, weighted toward today): tested, not adopted

- Owner asked to condition the model on the market's mood over the past week, weighting recent days more.
- Pre-registered in live/har.py before any number: basket's last five sessions weighted 1-5 toward today;
  m_rv (weighted turbulence), m_rel (against its month), m_dn / m_up (week's fall / rise in normal-day units).
  MOOD-V adds them to the variance model; MOOD-R adds m_rel, m_dn, m_up to the confidence-range inputs. Same rows,
  same rules as HAR-IV (stocks a/b/c, basket a/c) and the range rule vs the range in use.
- Result (2024-2025): MOOD-V stocks better at 1-3 days (up to -1.4 % QLIKE), worse at 7-20 days (up to +1.7 %),
  nothing significant -> fail. Basket better at 1 day only (-3.3 %), worse at 14-20 days (+5.8 to +7.7 %) -> fail.
  MOOD-R stocks: interval score within +-0.3 %, ranges under 0.6 % narrower -> fail. Basket: coverage off -> fail.
- Reading: the week's mood carries a little information for the next few days and none beyond; the model's own
  trailing volatility already holds it. Forecasts in use unchanged (coefficients identical after the refit).
- The hub shows the current mood as context (labelled as not used). Report: reports/live_har.md. Tests: 31 live.
- Not changed: the scenario sampler (model/q_copula.py) still draws its regime per path; conditioning it is separate work.
