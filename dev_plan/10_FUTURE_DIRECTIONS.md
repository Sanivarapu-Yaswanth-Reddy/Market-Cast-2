# 10 Future directions (owner notes, 2026-11-27)

Ideas the owner wants kept for later tuning and extension. None of this is built yet unless marked **[built]**.
Every item must follow the existing rules: point-in-time data only (`available_at` <= 15:30 IST cutoff, 02),
tuning on validation years only, every run counted in `runs/registry*.jsonl`, the 2026 Vault stays sealed until
the final gate. An idea is kept only if it beats the current model on identical cells
(`python -m marketcast eval compare`) on held-in **and** held-out companies.

## A. Price forecasts (ranges, not single numbers)

**[built, 2026-11-29, D-37]** month / quarter / half-year / year horizons (20 / 63 / 126 / 252 sessions) through the
hybrid's direct heads (`model/horizon_heads.py`), with confidence tiers: month and quarter are the validated
primary tier; half-year and year are an outlook, always labelled low confidence. Sector swing-trend calls with
numeric evidence: `readout/swing.py`. Still to do here: the price fan itself (`readout/price.py`, dashboard card).

* The scenario model (Phase 4) already simulates return paths per stock. Convert them to price paths:
  `price_{t+k} = close_t * exp(sum of simulated log returns to t+k)`, then report quantiles
  (median, 10-90 %, 5 % tail) for 1, 5 and 20 sessions ahead.
* Where: a new `src/marketcast/readout/price.py`; a price fan chart per stock in the dashboard
  (`app/engine.py`, `app/static/index.html`).
* Care: the model works on adjusted returns, so apply splits, bonuses and dividends known at t only.
* Test: price-band coverage on unseen years (80 % band should contain about 80 % of outcomes) and
  CRPS of price vs a random-walk-with-EWMA-volatility baseline.
* Expectation: the median will stay close to today's price; the value is in the width and tails.
  Daily direction is close to unpredictable from prices alone.

## B. Market situation, public emotion and the movement that follows

Each is a candidate feature set, added one at a time and tested by ablation (with vs without).

| Source | What it captures | PIT timestamp to use | Attach to |
|---|---|---|---|
| News headlines (company and market) scored for sentiment | public mood, surprises | publication time; after 15:30 belongs to the next date | stock node, sector node |
| Social media / search interest (e.g. trends for a ticker) | retail attention, hype, fear | collection time, lag 1 day to be safe | stock node |
| Earnings dates and results surprises | scheduled jumps in volatility | announcement time | stock node (event flag + days-to-event) |
| RBI policy, Union Budget, election and GDP dates | market-wide scheduled risk | official calendar, known in advance | MARKET / INDIA_RATES nodes |
| FII / DII daily flows | foreign and domestic money pressure | NSE publication (evening) -> next date | FLOWS global node (extend) |
| Put-call ratio, option skew, India VIX term structure | how fearful traders are | end-of-day F&O files | stock / VIX_IN nodes |
| Bulk / block deals, promoter pledges, insider trades | informed selling or buying | exchange disclosure time | stock node |

Forward-looking **demand** sources for the swing-trend evidence (owner, 2026-11-29: "what the public might demand
in the future"). None is on disk; ask the owner before any download. Each needs a point-in-time `available_at`:
GST collections (monthly press release date), SIAM / FADA auto sales (release date), Grid-India power demand
(daily report, next day), Union Budget sector allocations (budget day), search interest (collection date + 1),
news sentiment (publication time), RBI sectoral credit deployment (release date, about 30 days after month end).

Notes
* Sentiment models (text -> score) must be frozen or trained only on text published before each fold's
  training cutoff, otherwise they leak the future.
* Store raw text and scores in the PIT store with `available_at`, like every other source.
* Expect the biggest gains on volatility and tails around events, smaller on direction.

## C. Web of sector interdependencies (extensions)

**[built]** today (graph/fabric.py, model/fabric_attn.py):
* Hierarchy stock -> industry -> sector -> macro sector -> market, both directions (`up*`, `down*` edges).
* Each company's influence on its parent is weighted by its share of the parent's traded value
  (significance prior, D-07) and the attention layer learns how much to trust that weight.
* Each stock's 10 most correlated peers, refreshed monthly (`corr` edges), including across sectors.
* 16 global/macro nodes (oil, USD-INR, US equities, rates, metals, VIX, flows, ...) wired to the sectors
  they affect (`glob` edges, configs/edges_global.yaml; `reviewed: false`, owner should review).

To add:
1. **Supplier-customer and business-group edges** (`supply`, `group`; planned in 04 and 06 P4): e.g. a
   steel maker's shock reaching auto makers, or a group company's news reaching its siblings. Curate for the
   top 100 names with a source and `available_at` per link.
2. **Sector -> sector edges** from India's input-output tables (which sector buys from which), so a shock to
   one sector can travel directly to the sectors that depend on it, not only via macro/market.
3. **Free-float market-cap weights** instead of traded value for the significance prior, once the data gap
   G4 is closed (weights closer to index weights).
4. **Lead-lag edges**: stock A's move today predicting stock B tomorrow, learned only on training years.
5. **Interpretability**: show in the dashboard which companies and sectors the model's attention leaned on
   for a forecast (attention weights are already computed; they just need exporting).
6. **Per-edge dependence weights from quantified company traits** (owner idea, 2026-11-29). Today an edge's
   weight is one significance prior (traded-value share) plus a learned scalar per relation type and head
   (`lam`, `bias`, `feat` in `model/fabric_attn.py`): the model cannot tell a stock that depends heavily on its
   parent sector or on a supplier from one that barely does. Replace the scalar with a small vector of
   numeric dependence features per edge, fed through a small learned layer into the attention score.
   Quantified traits only, no free-text descriptions (a description cannot be validated, kept point-in-time
   or ablated; a number can):
   * revenue or purchase share tied to the parent sector or to a named supplier or customer (from annual
     report segment and related-party disclosures; `available_at` = filing date)
   * product-line overlap with the parent industry (share of revenue in each business segment)
   * shareholding and governance measures as proxies for how a company reacts: promoter holding and its
     change, promoter pledge, FII and DII holding change, dividend-payout consistency (`available_at` =
     exchange filing date)
   Start with the top 100 names, as for `supply` and `group` edges. Test by ablation against the current
   scalar weights with `eval compare`, and check whether co-movement error falls in the bucket of
   low-dependence pairs.
   Motivation: simulated co-movement is about 0.4 against a realised 0.26 (reports/progress_log.md), and the
   web is one suspected cause. Run the no-graph ablation `configs/model/p4_gen4_flat.yaml` first: if the flat
   run keeps the same co-movement, the shared noise in `CondLN` (`model/fgn.py`) is the main cause and edge
   weighting alone will not fix it.
7. **Edge-by-edge ablation of the co-movement excess** (hypotheses from reading the code on 2026-11-29, none
   measured yet). After the flat run, remove one edge type at a time (`train.edges` subsets of tree / corr /
   glob) and record simulated vs realised co-movement for each. Two specific suspects:
   * `corr` edges shrink each pair toward its sector-pair mean (rho_tilde = 0.5 rho_hat + 0.5 rho_bar in
     `graph/fabric.py`), which raises correlation for weakly correlated pairs. Try less shrinkage or none.
   * The `corr` edges hand the model the historical co-movement pattern as an input feature, so it can copy
     that pattern into the scenarios. Try dropping the feature but keeping the peer link.
8. **Per-edge sensitivity gate in the down pass.** The gate in `model/processor.py` is one sigmoid per node
   (a learned beta to the whole parent), not per parent-child pair, so every child of a sector gets its
   parent's signal scaled by its own single number. A per-edge gate driven by the dependence features of
   item 6 would let a stock weakly tied to its industry shrug off the sector signal. Depends on item 6.
9. **Shared-noise channel.** `CondLN` (`model/fgn.py`) gives every stock in a scenario the same modulation
   from one 16-dimensional draw, whatever the graph does. If the flat run shows this is the main cause of the
   co-movement excess, test giving each stock its own noise component alongside the shared one (check
   `node_noise_dim` in `model/marketcast.py` first, it may already be partly there) and score with the
   basket loss.

## D. Systematic tuning (once p4-gen2 passes)

* Small validation-only search, about 8 short cloud runs on the fast folds (estimate US$20-40, within the
  US$290 ceiling): learning rate, relative-CRPS weight `w_rel`, model width, noise sizes.
* Lower the trend-head weight `w_trend` or stop that head early: it overfit after about step 3,000 in p3-det.
* Report the number of runs tried so the multiple-testing corrections (deflated Sharpe) stay honest.

## E. Going live on recent dates

1. Update data past 2026-11-13 (last date currently in data/processed).
2. Forecast from a recent date in the dashboard, then score it against what actually happened
   (a rolling live check, separate from the Vault).
