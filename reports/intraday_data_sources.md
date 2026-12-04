# Intraday data sources for NSE equities (survey, 2026-12-04)

Purpose: decide where MarketCast can get intraday bars for a sub-daily ("several steps per day") model.
Nothing has been downloaded and no account has been opened. Claims below come from web sources; the ones marked
"unverified" need a one-instrument test with the owner's account before any plan relies on them.

| Source | Minute history starts | Cost | Per-request window | Account needed | Notes |
|---|---|---|---|---|---|
| Angel One SmartAPI | ~2016 (per a secondary blog quoting the FAQ; unverified) | free | 30-60 days of 1-min (sources differ) | Angel One trading account | rate limits ~2-3 req/s, ~5000/h, recently reduced |
| Zerodha Kite Connect (Connect plan) | ~Feb 2015 for most equities, late 2015 for some (forum staff) | Rs 500 / month per app (historical included since Feb 2025) | 60 days of 1-min | Zerodha account | 3 req/s; free "Personal" plan has no market data |
| Dhan HQ | last ~5 years (official support page) | stated free; a data subscription may depend on activity (unclear) | 90 days | Dhan account | active instruments only |
| Upstox V3 | Jan 2022 | free | 1 month for 1-15 min | Upstox account | too short for training |
| Fyers (free tier) | 1 year | free | - | Fyers account | too short |
| TrueData / Global Datafeeds | not published | paid (vendor plans) | - | vendor contract | authorised NSE vendors; tick history sold by retention window |
| NSE Data & Analytics | full | institutional licence | - | licence | out of budget |

## What this means for MarketCast
1. **History depth: 2015/2016 at best.** Training folds that start in 2008 get no intraday data for 2008-2014.
   Intraday inputs must be optional, with a mask (missing = daily-only), as the model already does for F&O.
   The decision folds F5-F7 (validation 2020-2022) would have about 4-6 years of intraday history behind them.
2. **Survivorship (hypothesis, to verify):** broker APIs list currently traded instruments, so stocks that were
   delisted or merged before today will likely have no intraday history. Evaluation must stay on the full
   point-in-time panel; intraday only adds inputs, never removes stocks.
3. **Size:** about 1,000 stocks x 10 years at 15-minute bars is roughly 60 million rows (1-minute: about 900 million).
   At about 2 requests/s and 30-60-day windows, a full 15-minute backfill is about 1 day of polite downloading.
   15-minute bars are enough for the proposed segments (open hour, midday, closing hour) and for realised
   volatility / intraday co-movement.
4. **Terms:** broker data is licensed for the account holder's own use; MarketCast's output must not redistribute
   raw bars. NSE internal /api/ endpoints stay off-limits.

## Recommendation
- Primary: **Angel One SmartAPI** (free, reportedly from 2016). Secondary / cross-check: **Kite Connect**
  (Rs 500/month, from 2015, best-documented history).
- First step after the owner opens an account and shares an API key: a one-instrument test (e.g. RELIANCE,
  1-minute and 15-minute, earliest available date, plus one delisted symbol) to confirm depth and survivorship.
  Then a written download plan (symbols, date range, size, time) for approval before the backfill.

## Measured with the owner's Angel One SmartAPI account (2026-12-04, scripts/angel_probe.py, about 45 requests)
- **Start of intraday history: 3 October 2016** (RELIANCE and INFY both: 0 bars in Sept 2016, full bars from 2016-10-03,
  1-minute and 15-minute alike). Hypothesis: this is a rolling ~10-year window, so the start may move forward over time;
  downloading early protects against that.
- **Survivorship confirmed:** DHFL, JETAIRWAYS and VIDEOIND (delisted) are not in the symbol search at all; RCOM
  (suspended, still listed) is, with bars. Intraday inputs therefore exist only for stocks still listed today and
  must be masked (missing = daily-only) for the rest; scoring stays on the full point-in-time panel.
- Bars: 25 per day at 15 minutes (09:15-15:30), 375 at 1 minute; a holiday simply has no bars.

## Download plan (awaiting the owner's approval, OD-4)
- What: 15-minute OHLCV bars, NSE cash segment (-EQ series), for every MarketCast panel stock that resolves to an
  Angel One token, from 2016-10-03 to the latest completed session.
- Requests: one request per stock per ~200-day window (SmartAPI's documented 15-minute window), about 19 per stock,
  about 19,000 in all; paced at about 1.5 requests/s and under 4,500/hour, so about 4-5 hours, resumable.
- Size: about 60 million rows, about 0.5-1 GB as parquet under data/raw/intraday_angel/ (one file per stock).
- Nightly afterwards: the same call for the last session only (about 1,000 requests, under 15 minutes).
- Licence: for the account holder's own use; raw bars are never published.
