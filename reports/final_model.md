# Final MarketCast-Q model (D-49): trained on 2008-2025, vault sealed

Generated 2026-12-06T13:29:27 by scripts/final_model.py. Label: **volatility, risk bands and co-movement; no return-skill claim (D-47)**.

- Trunk p5-hybrid-F7-s0 (fitted 2008-2021, selected on 2022), embeddings through 2025-12-31.
- Stage A `q10sel-Vault-s0`: heads trained 2008-2024, early-stopped on 2025: best epoch 5, val metric 0.8843 (pinball + QLIKE relative to the untrained B0-identity model; < 1 = better).
- Stage B `q10final-Vault-s0`: same config refit on 2008-2025 rows for 5 epochs (no selection). Targets of 2025 rows end at least 20 sessions before 2026-01-01.
- Calibration (D-44): history from the stage-A model's 2025 residuals (out of sample for it).
- Forecast issued at the last 2025 session (2025-12-31) for h = [10, 20, 63, 84, 126] sessions: `runs\q10final-Vault-s0\forecast_2025-12-31.parquet`. Its outcomes lie in the sealed vault: nothing here reads them.

## Forecast summary (medians across stocks)

| h | stocks | vol_ann_median | ewma_vol_ann_median | band80_median | ret_q50_median |
|---|---|---|---|---|---|
| 10 | 498 | 0.3558 | 0.2568 | 0.1547 | 0.0012 |
| 20 | 498 | 0.3714 | 0.2568 | 0.2111 | 0.0037 |
| 63 | 498 | 0.3855 | 0.2568 | 0.3974 | 0.0123 |
| 84 | 498 | 0.4007 | 0.2568 | 0.4478 | 0.0135 |
| 126 | 498 | 0.4012 | 0.2568 | 0.5374 | 0.0201 |

## Reading the forecast (measured, 2026-12-06)

- vol_ann is in realised-range units and ewma_vol_ann in close-to-close units, so compare them through the B0 variance offset
  (1.579). Like for like, the model's variance forecast over B0's is, at the median stock: h10 1.15x, h20 1.25x, h63 1.36x,
  h84 / h126 1.48-1.49x (10th-90th percentile at h10: 0.76x-1.83x). The model expects volatility to rise from a calm late
  December, more so at longer horizons.
- Over 2025, realised variance ran below B0's level (median log ratio -0.16), and the stage-A 80 % bands covered 0.82 at h10
  but 0.87-0.91 at h63-h126. **The long-horizon bands lean conservative (too wide) in calm years.** The h10 level was
  right on the fresh 2024-2025 check (coverage 0.812, D-47).
- Median 10-session centre +0.1 %, 6-month +2.0 %: drift only. No return skill is claimed.

## 2025 band coverage of the stage-A model (sanity only: 2025 is not fresh)

| h | cov80_2025 |
|---|---|
| 10 | 0.8218 |
| 20 | 0.8478 |
| 63 | 0.866 |
| 84 | 0.8992 |
| 126 | 0.9126 |

Evidence of skill lives in reports/D46_gate_q10c_ewc.md (validation and test years) and reports/D47_fresh_check.md (2024-2025: volatility confirmed, return claim withdrawn).