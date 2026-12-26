# MarketCast

**A probabilistic scenario engine for Indian equities.** For a chosen trading day, MarketCast reads only what was known at the
15:30 IST close, imagines **up to 1,000 possible futures** for about 500 of the most traded NSE stocks at once, and turns
them into ranges: how far prices could move, the odds of a dip, and which sectors carry the risk.
It forecasts **risk, not direction**, and never says buy or sell.

Built as a school AI investigatory project (2026–27). **[Watch the 2-minute video →](https://claude.ai/artifact/5zV7hG5SGy6D698VVxftCa)**

![The sector web the model passes messages across](dev/report_assets/fig_fabric_web.png)

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. No peeking | Every fact is stamped with the time it became public; queries return only what was known by the close | `src/marketcast/pit/` |
| 2. Read the past | A Transformer (4 blocks, 4 heads) reads 60 days × ~60 measurements of each stock into a 256-number state | `model/encoder.py` |
| 3. Connect the market | A graph network passes messages up, down and across the sector web: stocks → industries → sectors → macro sectors → market, plus correlated peers and 16 global drivers (oil, rupee, US stocks…) | `graph/`, `model/processor.py` |
| 4. Imagine futures | 16 shared random numbers shift every layer at once (a "market mood"), so each run is a different, believable future | `model/fgn.py` |
| 5. Calibrate | MarketCast-Q splits each move into tide (market), current (sector) and swimmer (stock), and calibrates the ranges | `model/q_heads.py`, `decision/` |
| 6. Read out | 1,000 paths become ranges, Value-at-Risk, dip odds and sector exposure | `readout/`, `app/` |

The model has 17.3 million learned parameters and was trained on cloud GPUs with walk-forward folds, with a sealed
"vault" period held back from all model choices.

![Architecture](dev/report_assets/fig_architecture.png)

## Results on years the model never saw (2024–25)

- **Volatility:** forecasts were **30 % better than EWMA and 45 % better than GARCH** (QLIKE, pre-registered test).
- **Direction:** a small edge in early tests did **not** hold on fresh years (p = 0.21 / 0.087), so the claim was withdrawn.
- **Live trader's hub:** volatility from 15-minute bars (HAR-RV), with option-implied volatility for the NIFTY basket
  and a pre-registered live trial for single stocks. Every forecast is written to a ledger and scored.

## Run it

```bash
conda env create -f environment-data.yml      # CPU environment (environment-gpu.yml for training)
conda activate marketcast-data
pip install -e . --no-deps
python -m pytest -q                           # 260 tests; the real-data ones skip without the data caches
python -m marketcast app                      # research dashboard and trader's hub at http://127.0.0.1:8765
python -m marketcast --help                   # every command: data, graph, features, train, eval, live, nightly
```

The data (21 years of NSE files, about 8.69 million daily price rows), the trained model files and account keys are
**not** in this repository. `README_DATA.md` lists the sources and how to rebuild the data; `README_CODE.md` maps
every command and module; `dev_plan/` holds the original design and `reports/` the test reports and gate results.

## Repository map

```
src/marketcast/   the package: data, pit, features, graph, targets, model, train, eval, baselines,
                  decision, readout, live (trader's hub), app (dashboard), nightly (7 pm job)
tests/            260 automated tests
configs/          model, training and graph settings
dev_plan/         design documents and gates
reports/          gate reports, scorecards, nightly summaries, progress log
dev/              scripts that build the project report, logbook figures and the video
scripts/, cloud/  data download, cloud training (run through scripts/cloud_vertex.ps1)
```

## Not advice

MarketCast shows ranges and odds of price moves for learning and research. It gives no buy or sell signals and no
views on individual stocks.
