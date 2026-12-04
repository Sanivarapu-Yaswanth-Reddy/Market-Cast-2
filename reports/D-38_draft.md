# D-38 draft: data-driven dependence values of the sector web

For the main session to merge into `dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md` (decision log, section 1) and
`reports/progress_log.md`. Plan: section 5 of `kind-herding-karp` (D-37 / D-38). Full numbers:
`reports/sector_web_dependence.md`.

## Row for the decision log

| D-38 | **Sector-web dependence values as edge features (2026-11-29; built, switched off).** New `graph/dependence.py` (`python -m marketcast graph dependence` → `data/graph/dependence.npz`, 58 MB, 234 monthly refreshes 2007-06 … 2026-11, 515 s on the CPU). Per refresh, from winsorised daily log returns with trailing windows ending on the refresh row (point in time; fold-independent like `corr.npz`): **tree edges** (stock→industry→sector→macro→market, parent = traded-value-weighted return of the OTHER held-in MC1000 children): 250-session beta (stocks: empirical-Bayes shrunk toward the leave-one-out industry mean), R², downside beta, 500-session tail co-crash P(child worst 5 % \| parent worst 5 %), 1-day lead-lag both ways, 3-year beta on 21-session returns; **corr edges** (row-aligned with `corr.npz`): unshrunk 250-day ρ, 21-session ρ, lead-lag both ways, tail dependence; **global→sector**: beta, corr, R², t and t_excess (driver t in sector ~ 1 + market_ex_sector + driver); daily drivers on 1-session changes, monthly drivers (metals, agri, IIP, repo, FPI) on 21-session blocks; plus per-stock driver t-stats; **sector→sector**: lead-lag, partial lead-lag, partial correlation (candidate `sec` edge, not wired). Held-out companies enter no aggregate and no prior (tested). **Model:** `Fabric(..., edge_features=True)` gives every edge feat [E, 9] (column 0 = the old scalar); `EdgeAttention(n_edge_feat=9)` weight [n_rel, 9, heads], zero-init, load hook puts an old [n_rel, heads] weight in column 0; `Processor(n_edge_feat, edge_gate)` adds a zero-init per-edge down-gate term (C8). Defaults off: default layers keep the old [n_rel, heads] layout, so p4-gen4 and every older checkpoint and its AdamW state are unchanged | the owner wants the web's interdependencies set from evidence. Measured (MC500 held-in, 2025-12-31): industry explains a median 26 % of a stock's daily variance (IQR 16-38 %; NMDC 72 %, IRCON 69 %, DLF 68 % … BHARTIARTL 8 %, ASIANPAINT 7 %, GODREJIND 1 %); median co-crash 0.40 vs 0.05 if independent; macro sector→market R² 0.33 (IT) to 0.80 (Commodities). Of 46 curated global→sector pairs only US_EQ→IT (t_excess +3.5) and VIX_IN→Financials (−2.6) are clearly supported, 5 are in between (e.g. OIL→Services −1.8, OIL→Oil & Gas +0.9) and 39 show no exposure beyond the market; two uncurated pairs are strong (CREDIT→IT −2.8, GLOBAL_VOL→IT −2.4). No stable economic sector→sector lag: the strongest partial lead-lag is 0.06 and significant in ≤ 22 % of refreshes; the raw matrix is dominated by stale prices of thin aggregates | p5-hybrid-dep-F4 vs p5-hybrid-F4 shows no gain on primary-tier CRPS (drop the switch), or the owner reviews `edges_global.yaml`, or MOSPI input-output / shareholding / segment data are approved for download |

## What the numbers say (short)

- **Stock → industry.** Dependence differs a lot between stocks, which the old single traded-value share could
  not express. Commodity and state-linked names (NMDC, SAIL, IRCON, RVNL, PSU banks) move with their industry
  (R² 0.6-0.7). Consumer brands, telecom and a few idiosyncratic stocks barely do (R² < 0.1). Sector medians:
  Metals & Mining 0.47, Construction 0.45, Realty 0.44 … FMCG 0.15, Consumer Services 0.15.
- **Shrinkage.** Shrinking toward the industry mean (empirical Bayes) moves betas by a median of 0.02 (90th
  percentile 0.08, at most 0.23). It mainly pulls in the low, noisy betas of weakly linked stocks: GODREJIND
  moves from 0.17 to 0.28 and INDIACEM from 0.41 to 0.57.
- **Global drivers.** Through the as-of series the model sees (a foreign move of day d enters Indian session
  d+1), the overnight signal is small. US equities and global volatility matter for the market (corr +0.21 and
  −0.21) and specifically for IT. Oil, USD-INR and US rates show almost no exposure beyond the market at sector
  level, but some single companies do (OIL: ONGC t +4.8, OIL t +4.4). That is what the optional per-company
  `glob_stock` edges are for (`glob_stock_t` is in the cache).
- **Monthly drivers** (metals, agri, IIP, repo, FPI) have about 36 points per 3-year estimate. "No evidence" for
  them mostly means no power, not proof of no link.
- **Sector lead-lag.** There is nothing stable enough to justify a `sec` edge type yet. Input-output tables
  would be the better source (listed in the report with `available_at` rules; not downloaded).

## For the owner (needs a decision; nothing has been changed)

1. `configs/edges_global.yaml` (`reviewed: false`): the report's section D lists 39 curated pairs with no evidence
   and 2 uncurated pairs with strong evidence. Keep, prune or add? With edge features on, the model sees each
   pair's t_excess and can learn to down-weight weak pairs, so pruning is optional.
2. External data (none downloaded): MOSPI supply-use / input-output tables, quarterly shareholding patterns,
   promoter pledges, segment reporting, export share, ALFRED vintages. Each has an `available_at` rule in
   section F of the report.

## Wiring the main session must add (files this session did not touch)

- `model/marketcast.py` → `ModelConfig`: `edge_features: bool = False`, `edge_gate: bool = False`; and
  `Processor(cfg.d, cfg.proc_layers, cfg.proc_heads, cfg.proc_ff, cfg.cond_dim, cfg.dropout, cfg.hub_cap,
  cfg.grad_checkpoint, n_edge_feat=N_EDGE_FEAT if cfg.edge_features else 1, edge_gate=cfg.edge_gate)`, with
  `from marketcast.graph.fabric import N_EDGE_FEAT` (= 9).
- `train/data_loader.py` → `Store(fold, use_edges, universe, edge_features=False)` passing
  `Fabric(self.panel, use_edges, edge_features=edge_features)`. The existing `torch.from_numpy(d)` already
  handles the [E, 9] float32 feat. Construct the Store from the model config in `train/loop.py`,
  `eval/score.py` and the swing/readout code, so a run is always scored with the features it was trained on.
- `configs/model/p5_hybrid_dep.yaml`: `model.edge_features: true`, `model.edge_gate: true`, warm start from
  p4-gen4 / p5-hybrid. The load hook maps the old feat weights. Keep the `processor.layers.*.down_gate_feat`
  keys out of `init_skip`: they are new and simply missing from the old checkpoint (`strict=False` warm start).
- Cloud: `data/graph/dependence.npz` (58 MB) must travel with `data/graph/` for any run with edge features. A
  run with `edge_features: false` neither reads nor needs it.

## Tests

- `tests/test_dependence.py`, synthetic market:
  - recovers planted betas (2.0 and 0.3), an industry lead-lag, a peer lead-lag, an oil exposure and a sector
    lead-lag;
  - point in time: replacing every row after refresh r with garbage leaves all values of refresh r and earlier
    identical;
  - held-out isolation: garbage in the held-out columns, including a 10¹² traded value, changes no held-in value.
- `tests/test_edge_features.py`:
  - default layout unchanged;
  - an old state dict loads into a wide layer, with column 0 = the old weight;
  - zero-initialised features and gate leave outputs bit-identical, and the new weights do get gradients;
  - the pre-D-38 smoke checkpoint `p4-gen4-F4-s0-smoke` loads strictly, its AdamW state resumes and steps, and
    it warm-starts a wide processor;
  - on the real caches, `Fabric(edge_features=True)` keeps every src/dst/log_w and widens feat to [E, 9] with
    column 0 equal to the default feat.
