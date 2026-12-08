# 12 World-model preparation (owner goal, 2026-12-06)

**Goal (owner's words):** "actually predict the market", with a model that pays attention to everything: it reads
real-world data, understands where the market could head, and uses human needs and industry movements to judge
what is worth betting on.

**Where we start (measured):** the price-only model forecasts volatility, risk bands and co-movement better than
EWMA and GARCH on unseen years. It has **no tradable directional edge**: on 2024-2025 the rank IC was 0.018 (t 1.3),
and the long-short book made +5.3 %/yr gross and about 0 net of a 20 bp round trip (reports/progress_log.md, 2026-12-06).
The world model has to add information that prices do not yet contain.

**Honest target:** not certainty. The target is a small, repeatable directional edge at 1-3 months (20-63 sessions),
for sectors first and then stocks. Every call comes with a probability, the evidence behind it and a track record,
and it must survive costs on data no choice has touched. As a scale: a rank IC of 0.03-0.05 that holds out of sample
is a strong result for professional quant funds.

This document is preparation only: nothing here is built or downloaded yet.

---

## 1. Evaluation first: three clocks (decide before building)

| Kind of input | Leak risk | Where it can be tested honestly |
|---|---|---|
| Prices and numeric world data with real release dates (GST, power demand, vehicle sales, IIP, options) | Look-ahead only through wrong timestamps or revised values | Walk-forward folds F1-F9 as today, then the sealed 2026 vault |
| **Text read by a language model** (news, filings, call transcripts) | **Hindsight:** the reader was trained on text written after the events, so it "knows" what happened next | **Only on dates after the reader's training cutoff.** Claude Opus 5.5's cutoff is June 2026, so July 2026 onwards is clean for it; older dates are contaminated |
| Anything live | None, if the forecast is recorded before the outcome | An append-only, hashed forecast ledger, scored as outcomes arrive |

What the research says about the text leak, and the rules it implies:
- Glasserman and Lin (2023) found two distortions. Look-ahead (the model remembers returns) and distraction (general
  knowledge of a famous company colours its reading). Anonymising company names in headlines helped
  ([arXiv 2309.17322](https://arxiv.org/abs/2309.17322)).
- The leak is larger for prominent companies and longer horizons; about 54-62 % of apparent predictability survives
  when it is removed ([arXiv 2612.05165](https://arxiv.org/pdf/2612.05165)). Chronologically consistent models
  (ChronoBERT / ChronoGPT) are one fix ([FINM 33200 notes](https://finm-33200.github.io/discussions/llms_and_lookahead_bias.html)).
- A "lookahead propensity" probe asks the model whether it recalls the outcome, and uses that as a control
  ([arXiv 2512.23847](https://arxiv.org/pdf/2512.23847)).

**Rules adopted for preparation (proposed D-50):**
1. The language model only **extracts facts** (event, entity, sector, size, direction claimed by the text). It never
   predicts returns. Prediction stays in our model, trained walk-forward.
2. Extraction prompts anonymise the company and date where the fact allows it. Every extraction carries the reader
   model id and its training cutoff.
3. A recall probe runs on a sample of each batch. A batch that shows recall is flagged and excluded from historical
   evaluation.
4. Text features are claimed only on dates after the reader's cutoff, i.e. July 2026 onwards plus live. Historical
   text backtests are for development only and are labelled "contaminated".
5. The vault plan becomes: numeric features are gated on 2026 H1, and text features on the post-cutoff window. This
   needs the owner's decision (section 6).

## 2. Data already on disk (no download needed)

| Data | Range | Use in the world model |
|---|---|---|
| Daily prices, delivery %, indices (NSE bhavcopies) | 2005 / 2012 - 2026 | Core panel (built) |
| **F&O bhavcopy (futures and options)** | 2010 - 2026 | Implied volatility, put-call ratio, open-interest build-up: what the options market expects. **First test: does our vol forecast beat implied vol?** That is the one place proven skill could turn into money |
| 15-minute bars (Angel One, own use) | 2016-10 - 2026 | Intraday features (built, D-45) |
| FPI flows (NSDL), RBI repo, US/India policy uncertainty | 2002 / 2003 - 2026 | Money flows, policy mood |
| FRED: 12 commodity prices, oil, FX, global indices, rates, credit spreads, India CPI / IIP / trade | up to 2026 | Global and cost drivers (most wired as `glob` nodes) |
| IIMA India factor returns | to 2025-12 | Style regime |

Known gap: FRED serves revised macro values (G16), so official release-day values are better for anything released monthly.

## 3. Candidate new sources (each needs the owner's OK before download, OD-4)

**Tier 1: numbers about human needs and industry activity.** No language-model leak, and testable on the folds and vault.

| Source | What it tells the model | History | Timestamp (available_at) | Access |
|---|---|---|---|---|
| GST collections (monthly PIB / GST Council release) | Economy-wide consumption and trade, by state | 2017-07 on | Release day (about the 1st of the next month) | Free public PDFs ([GST Council archive](https://www.gstcouncil.gov.in/en/archive-press-release)) |
| Vehicle retail sales (FADA monthly release) | Household demand: 2-wheelers (rural), cars, tractors, commercial vehicles (freight) | about 2018 on | Release day (about the 6th) | Free press releases |
| All-India power demand (Grid-India daily PSP report) | Industrial and household activity, heat waves | about 2013 on | Next morning | Free daily PDFs ([report.grid-india.in](https://report.grid-india.in/)) |
| IIP and CPI by sector (MoSPI eSankhyiki API) | Factory output by industry; prices of what people buy | 1994 / 2011 on | Release day (IIP about 28 days after the month) | Free API, login ([CPI API manual](https://api.mospi.gov.in/API/CPI%20API%20User%20Manual.pdf)) |
| RBI sector-wise bank credit (DBIE) | Where borrowing (investment and demand) is flowing | 2007 on | Release day (about 30 days after the month) | Free |
| Peak power supply (CEA monthly) | Cross-check of the Grid-India series | 2010s on | Release day | Free PDFs |

**Tier 2: text and attention.** Clean only after the reader's cutoff (section 1).

| Source | What it tells the model | History | Timestamp | Access and notes |
|---|---|---|---|---|
| Company announcements and results (BSE / NSE archive filings) | Orders, capacity, guidance, management changes, results | 2010s on | Filing timestamp | Public PDFs. Use archive files, never NSE's internal /api/; check BSE terms before bulk download |
| Earnings-call transcripts | Management's view of demand and costs | about 2021 on (mandatory upload) | Upload time (within 5 working days of the call) | Filed with the exchanges |
| GDELT news (DOC API; GKG on BigQuery) | News volume and tone by theme, organisation and place, every 15 minutes | GKG 2015 on; DOC API rolling 3 months | Publication time | Free; BigQuery has a free first TB a month, then paid per scan ([GDELT data](https://gdeltproject.org/data.html)) |
| Google Trends (official API, alpha) | What people search for: early demand and fear | Rolling 5 years | Collection day + 1 | Free, application needed ([Trends API](https://developers.google.com/search/apis/trends)) |

**Tier 3 (later):** shareholding and pledges, bulk and block deals, Union Budget allocations by ministry, weather and monsoon (IMD).

## 4. How it fits the current model (design to prepare, not built)

1. **Point-in-time world store:** every new series goes into `data/pit` in the same `series / valid_date / value /
   available_at` form as global_long. Text facts go in a new `events` table: `event_id, available_at, source, entity
   (company key or sector), event_type, direction_claimed, size, novelty, reader_model, reader_cutoff,
   recall_flag, raw_ref`.
2. **Exposure, not stories:** a demand series reaches a sector or company only through an exposure estimated from
   data on training years (the D-38 dependence method), e.g. a sector's beta to vehicle sales. No hand-written
   "this affects that".
3. **Into the sector web:** world series become new global nodes or forcing channels, and events attach to stock or
   sector nodes. All new inputs start with zero-initialised weights (the model starts identical to today's) and are
   kept only if an ablation on identical cells shows gain on held-in AND held-out companies.
4. **Targets that match the thesis:** sector and stock direction relative to the market at 20 and 63 sessions, plus
   the existing volatility and band targets.
5. **Evidence pack:** every call lists the facts, exposures and historical hit rate behind it (the swing-trend design
   in plan section 8).

## 5. Preparation work, in order

| # | Step | Needs |
|---|---|---|
| P1 | **Implied-vol test:** build implied volatility from the on-disk F&O files (2010-2025). Compare our 10- and 20-session vol forecasts with the options market's on fold years | Nothing (on disk) |
| P2 | **Forecast ledger:** append-only, hashed record of every forecast before its outcome, scored nightly | Code only. Running it on 2026 dates needs the vault decision (section 6) |
| P3 | **PIT world store + event schema:** tables, timestamp rules, tests (no data yet) | Nothing |
| P4 | **Tier 1 connectors:** download, parse release-day values, backfill | Owner OK per source |
| P5 | **Reader pilot:** extraction prompt + anonymisation + recall probe on ~200 filings for two sectors (autos, consumer goods); measure extraction accuracy by hand-check | Owner OK for the filings download; language-model API cost estimated and asked first |
| P6 | **Pre-register the world-model gates** (directional IC and net long-short vs the price-only model, by sector, on the clean windows) before any world-feature number is read | Nothing |

## 6. Owner decisions (answered 2026-12-06, D-50)

Approved: all Tier 1 sources; Tier 2 filings + transcripts and GDELT (not Google Trends); language-model reading
pilot only, up to US$10; vault split (Jan-Jun 2026 sealed, Jul 2026 on = live window). The original questions:


1. **Tier 1 sources:** which to download (GST, FADA, power demand, IIP/CPI, RBI credit).
2. **Tier 2 sources:** filings and transcripts, GDELT, Google Trends application; and a spending limit for
   language-model API use.
3. **Vault and live use.** A live forecast ledger reads 2026 prices as inputs. Options:
   (a) keep the whole of 2026 sealed and start live in 2027;
   (b) split it: 2026 H1 stays sealed for numeric gates, H2 is used for the text window and the live ledger.

## 7. Access check of the approved sources (2026-12-06, small test requests only)

| Source | Result | Route for the downloader |
|---|---|---|
| GST collections | OK: GST Council pages list monthly revenue PDFs | Parse monthly PDFs; available_at = release date |
| FADA vehicle retail | List page is built by JavaScript; directory listing refused (403) | Find the release PDF links another way (press archive pages or the PDF naming pattern); otherwise use SIAM or trade-press tables, which needs a fresh OK |
| Grid-India daily power demand | report.grid-india.in did not resolve from this machine (DNS) or timed out; the main site loads | Retry from another network or time; fallback is CEA monthly peak reports (the URL tried was a 404, so the path needs finding) |
| MoSPI IIP / CPI | API is live (Swagger UI); the CPI manual describes a login | A free MoSPI account is needed: **the owner registers and puts the credentials in .env**; I never handle them |
| RBI sector-wise bank credit | OK: RBI sectoral deployment page loads | Monthly Excel files from the RBI page |
| Company filings | NSE's official RSS feed of announcements works (recent items only); BSE notices RSS works; NSE archive PDFs download | **Collect going forward from the RSS feeds, starting now, for the live / text window.** Backfill of Jul-Dec 2026 has no public list without NSE's internal /api/ (not allowed); BSE's listing also runs through its own web API, so its terms need checking first |
| GDELT news | OK: DOC API returns daily tone and volume per query | At most 1 request every 5 seconds (enforced, 429 otherwise); roughly 500 companies x 1 query = about 45 minutes per pass |
