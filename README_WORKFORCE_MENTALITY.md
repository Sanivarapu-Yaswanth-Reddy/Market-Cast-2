# MarketCast workforce mentality

> **Root before remedy. Map before motion. Bedrock before brilliance.**

## The motto

MarketCast tries to describe the future of a market that is mostly unpredictable. That job leaves no room
for guessing about our own work. Before we fix anything, we find out why it broke. Before we build anything, we
know how it will be built, how we will check it, and how it could fail. Before we do anything clever, we make
sure the foundation under it cannot shift.

The three lines of the motto summarise the seven principles below:

| Motto line | Meaning | Principles it carries |
|---|---|---|
| **Root before remedy** | Do not treat a symptom. Keep asking *why* until you reach a cause you can measure and change. | 1. Ladder of 5 Whys, 7. First principles |
| **Map before motion** | Do the homework, draw the whole problem, and plan the *how* before writing code or spending money. | 2. The How's, 3. Research and homework, 4. Mind map |
| **Bedrock before brilliance** | Clever ideas, including ones borrowed from other fields, only count when they stand on a foundation that is correct, point-in-time and tested. | 5. Interdisciplinary ideas, 6. Perfecting the foundation |

A shorter version for the top of a notebook or a commit:

> *We do not predict the future. We earn the right to describe it.*

This file covers **how we think and work**. The other READMEs cover what we build:
[`README_DATA.md`](README_DATA.md) is the data catalogue, [`README_CODE.md`](README_CODE.md) maps the code,
and [`dev_plan/00_START_HERE.md`](dev_plan/00_START_HERE.md) holds the plan and its non-negotiable rules. The
principles here are meant to strengthen those rules. Where this file and the plan disagree, the plan wins.

---

## Contents

1. [The Ladder of 5 Whys (Toyota)](#1-the-ladder-of-5-whys-toyota)
2. [The How's](#2-the-hows)
3. [Efficient research and homework analysis](#3-efficient-research-and-homework-analysis)
4. [A well-defined mind map](#4-a-well-defined-mind-map)
5. [Innovative ideas and interdisciplinary approaches](#5-innovative-ideas-and-interdisciplinary-approaches)
6. [Perfecting the foundation](#6-perfecting-the-foundation)
7. [First principles thinking](#7-first-principles-thinking)
8. [How the seven fit together: the working loop](#8-how-the-seven-fit-together-the-working-loop)
9. [Daily, per-task and per-gate checklists](#9-daily-per-task-and-per-gate-checklists)
10. [Anti-patterns we refuse](#10-anti-patterns-we-refuse)
11. [Glossary](#11-glossary)

Each principle uses the same layout: **what it is**, **why it matters for MarketCast**, **how we practise it**,
**a worked example from this project**, and **warning signs** that it is being skipped.

---

## 1. The Ladder of 5 Whys (Toyota)

### What it is

Sakichi Toyoda developed the method, and Taiichi Ohno made it part of the Toyota Production System. When
something goes wrong, you ask *"why did this happen?"*, then ask the same question about the answer, and keep
going down the ladder. Five is a rule of thumb, not a limit. You stop when you reach a cause that is

* **actionable**: you can change it;
* **verifiable**: you can measure whether it is really the cause;
* **upstream**: fixing it prevents a whole class of failures, not just this one.

Toyota pairs it with *genchi genbutsu*, "go and see". Every rung of the ladder has to rest on evidence you
looked at yourself: a log, a number, a line of code. A plausible story is not enough.

### Why it matters for MarketCast

A forecasting system fails quietly. A leaked feature, a mis-adjusted split or a mis-scaled loss does not crash
anything. It produces scores that look slightly too good or slightly wrong. If we patch the symptom, for
example by clipping an output, re-weighting a loss or tuning a threshold, the real fault survives and spoils
every later result. The 5 Whys stops that from happening.

### How we practise it

1. **State the problem as a number, not a feeling.** "Co-movement is too high" is weak. "Simulated pairwise
   co-movement is about 0.40 against a realised 0.26" is a problem statement.
2. **Write each rung down** in `reports/progress_log.md` or the relevant gate report. Mark every rung as
   **measured** or **hypothesis**.
3. **Branch when needed.** Real failures often have more than one cause. A 5 Whys ladder can become a small
   tree. Follow each branch until it reaches a measurable cause.
4. **Turn the last rung into a test.** The fix is not done until a test or an ablation would catch the
   failure if it came back.
5. **Ask the inverse question too:** "why did this *not* fail where we expected it to?" Unexplained success
   is as suspicious as unexplained failure, especially in backtests.

### Worked example: excess co-movement in the scenario model

From the notes in `dev_plan/10_FUTURE_DIRECTIONS.md` §C. The ladder below shows how to reason about it. Only
the first rung is measured, and the rest are hypotheses that are still waiting for their test.

| Rung | Question | Answer | Status |
|---|---|---|---|
| 0 | What is wrong? | Stocks in simulated scenarios move together more than stocks in reality (≈ 0.40 vs 0.26). | **measured** |
| 1 | Why? | Something in the model gives every stock in a scenario a common push. | hypothesis |
| 2 | Why would that push exist? | Either the **sector web** spreads signals too strongly, or the **shared noise** (`CondLN` in `model/fgn.py`) modulates every stock from the same 16-dimensional draw. | hypothesis, two branches |
| 3a | Why would the web over-spread? | `corr` edges shrink each pair toward its sector-pair mean (`ρ̃ = 0.5ρ̂ + 0.5ρ̄` in `graph/fabric.py`), which raises correlation for weakly linked pairs. The down-pass gate is also one per node, not per edge. | hypothesis |
| 3b | Why would shared noise over-couple? | One draw modulates all nodes, and per-node noise may be too small to break that tie. | hypothesis |
| 4 | Which branch is it? | **Run the no-graph ablation** (`configs/model/p4_gen4_flat.yaml`). If the flat model keeps the excess, the noise is the main cause. If the excess disappears, the web is the cause. | **measured** (2026-11-29): the flat model drifted *more* (0.32 → 0.49), so the web is not the cause; branch 3b |
| 4b | Where does the shared draw reach a stock? | D-39: **A** reads scale, common share and loadings from a calm (zero-noise) pass; **B** also feeds the free correction g the calm state. | **measured** on F4 training evals (one seed, 2026-12-02): A peaks at 0.35 (p4-gen4 0.44, flat 0.49); B peaks at 0.43, so B adds nothing over A; all stay above 0.26 from step 1000 on. Not yet scored on identical cells |
| 5 | What upstream change prevents the whole class? | Score joint behaviour (energy and variogram scores, co-movement by dependence bucket) as a standard part of `eval compare`, so no future change can quietly re-inflate co-movement. | **done for energy and variogram** (2026-12-02, `eval/compare.py`, tested); co-movement by dependence bucket still to do |

The ladder tells us *which experiment to run first*. Without it, the natural move would be to start
re-weighting edges, which item C6 itself warns "alone will not fix it" if the noise turns out to be the cause.

### Warning signs that the 5 Whys was skipped

* A fix that clips, caps or re-scales an output without an explanation of why the output was wrong.
* "It works now" with no test that would fail if it broke again.
* A ladder whose rungs are all hypotheses and none was ever checked.

---

## 2. The How's

### What it is

The 5 Whys looks backwards, from a symptom to its cause. **The How's** look forwards, from a goal to concrete
actions. The engineering name is a *how-how diagram*. You state the goal and ask "how?", then ask "how?" of each
answer, until every leaf is a task someone could start today.

Seven "hows" make a plan complete. A plan that cannot answer all seven is not ready.

| The How | The question it forces |
|---|---|
| **How exactly?** | What are the steps, inputs, outputs and the algorithm? |
| **How will we know it worked?** | What is the acceptance test, metric and threshold, fixed *before* we look at results? |
| **How could it fail?** | What are the failure modes, the leakage risks and the edge cases? (Do a pre-mortem.) |
| **How much?** | Compute, money, data size and human time. Does it fit the US$290 cloud ceiling? |
| **How long?** | A realistic duration, and which tasks it blocks or unblocks. |
| **How do we undo it?** | Can it be reverted? Which run, data snapshot or commit do we fall back to? |
| **How will others reproduce it?** | Run id, config hash, data snapshot hash, seed and the exact command. |

### Why it matters for MarketCast

`dev_plan/06_BUILD_PLAN.md` is The How's applied to the whole project. Every task there lists inputs, outputs,
algorithm and acceptance test. Rule 9 ("log every run") is the last How. Rule 8 ("harness before model") is
the second How: you cannot know whether a model worked until the yardstick exists.

### How we practise it

* Before any non-trivial task, write a short **How block** (seven lines, one per How) in the task note or the
  progress log.
* **Write the acceptance test before the code.** If the threshold is decided after seeing the number, it is
  not a test.
* **Run a pre-mortem**: "it is a month from now and this failed. What went wrong?" List three answers and guard
  against each.
* **Report the cost before launching** anything that spends money or GPU hours: run count, expected hours and
  estimated US$.

### Worked example: the price fan (`dev_plan/10_FUTURE_DIRECTIONS.md` §A)

**Goal:** show a per-stock price range for 1, 5 and 20 sessions ahead.

```
Show price fans
├── How exactly?      price_{t+k} = close_t · exp(Σ simulated log returns) → quantiles (p05, p10, p50, p90, p95)
│                     new module readout/price.py; dashboard card in app/engine.py + static/index.html
├── How will we know? 80% band covers ≈ 80% of outcomes on unseen years; price CRPS beats
│                     random-walk-with-EWMA-volatility
├── How could it fail? adjusted vs raw prices mixed up; a split known after t applied at t (PIT leak);
│                     the median read as a "target price"
├── How much?         CPU only, from paths that already exist; no cloud spend
├── How long?         one module, one card, one coverage test
├── How do we undo?   readout is additive; remove the card, nothing upstream changes
└── How reproduce?    scored through eval score with the run id and data snapshot recorded
```

### Warning signs that The How's were skipped

* "Let's just try it and see" with no metric chosen in advance.
* A cloud run launched without a cost estimate.
* A result that nobody can regenerate because the config or seed was not recorded.

---

## 3. Efficient research and homework analysis

### What it is

Do the homework before the work. Find out what is already known, what already exists, and what the data
actually says, before deciding anything. *Efficient* means research has a budget and a question. It ends
in a decision, not in a reading list.

### Why it matters for MarketCast

The project already stands on a lot of prior work: WeatherNext and GraphCast for the architecture, the
forecast-verification literature for fair CRPS and the energy score, the GARCH and DCC family for baselines,
and the IIMA factor library for Indian factors. Ignoring prior work wastes months. Copying it without checking
whether it fits Indian equities wastes them too.

### How we practise it

**The research loop (time-boxed):**

1. **Frame one question.** For example: "Does shrinking `corr` edges toward the sector mean inflate
   co-movement?" A topic such as "graph neural networks for finance" is too broad to answer.
2. **Search in order of trust and cost.**
   1. Our own repo: code, configs, `dev_plan/`, `reports/`, and the run registry. *Read the code before
      proposing a change to it.*
   2. Our own data: one query on the PIT store often settles what an hour of reading would not.
   3. Primary sources: papers, official exchange and regulator documents, library docs.
   4. Secondary sources: blog posts and forum answers. Use them as pointers to primary sources, never as
      evidence.
3. **Write a one-paragraph verdict**: what we learned, how sure we are, and what we will do. Mark claims as
   *measured*, *cited* or *assumed*.
4. **Stop at the budget.** If the time box runs out, record what is still unknown and the cheapest experiment
   that would settle it.

**Homework before any data source is trusted:**

* Who publishes it, and on what terms? (NSE data is for personal and research use. See `README_DATA.md`.)
* When does each value become public? That gives the `available_at`. A value without one cannot enter the
  store.
* Is it revised later? (FRED holds *latest revised* values, not first releases.)
* What is missing? (Pre-2011 bhavcopies have no ISIN. Constituent lists are today's snapshot, not history.)

**Homework before any model change:**

* What did the last run actually score, and on which folds?
* Has this idea been tried already? Check the run registry and the decisions log in
  `dev_plan/08_DECISIONS_RISKS_OPEN_QUESTIONS.md`.
* How many runs have we tried so far? The count feeds the multiple-testing correction, so every extra
  experiment has a statistical cost as well as a compute cost.

### Worked example

Before adding news sentiment (§B of `10_FUTURE_DIRECTIONS.md`), the homework includes one critical point:
a sentiment model trained on text from after a fold's training cutoff **leaks the future**, even if each
headline is timestamped correctly. Research done early turns into a design constraint ("frozen, or trained
only on pre-cutoff text") before any code is written, not into a bug found after the vault is opened.

### Warning signs that the homework was skipped

* A claim with no source, no measurement and no "assumed" label.
* A new data source wired in before its publication time is known.
* An idea re-implemented that the registry shows was tried and rejected.

---

## 4. A well-defined mind map

### What it is

A mind map is a picture of the whole problem on one page. The goal sits at the centre, its main parts branch
out from it, and the details hang off each part. *Well-defined* means:

* each branch is **mutually exclusive**: no two branches cover the same thing;
* together the branches are **collectively exhaustive**: nothing important is left off the map;
* every leaf ends in something **concrete**: a file, a metric, a task or an open question;
* **dependencies are visible**, so you can see what blocks what.

### Why it matters for MarketCast

MarketCast has many parts that depend on each other: data, point-in-time store, targets, features, graph,
model, training, evaluation, readouts and product. A change in one ripples into the others. A mind map shows
the ripple before it happens. For example, if you change a target definition, you can see straight away that
features, baselines, scores and the trend rule all hang off it.

### The MarketCast mind map

```mermaid
mindmap
  root((MarketCast<br/>scenario engine))
    Foundation
      Point-in-time store
        valid_date + available_at
        15:30 IST cutoff
      company_id key
      Survivorship-inclusive universe
      Raw is immutable
      Walk-forward folds
        purge 20 + embargo 20
      Sealed 2026 vault
      Held-out companies
    Data
      NSE cash, delivery, F&O
      Indices and India VIX
      FRED global and macro
      IIMA factors
      Gaps
        index membership history
        flows, announcements
        news and events
    Targets
      T1 returns z
      T2 volatility
      T3 Nifty trend, drawdown, stress
      T4 affected sectors
    Model
      Sector fabric graph
        tree edges
        corr edges
        global edges
      Encode, process, decode
      FGN shared noise
      Fair CRPS training
      Horizon heads
      Hybrid long horizons D-37
        primary 20 and 63 sessions
        outlook 126 and 252, low confidence
        Gaussian-factor copula
    Evaluation
      Baselines B0 to B6
      CRPS, energy, variogram
      Calibration and PIT
        adaptive conformal ACI
      VaR backtests
      eval compare ablations
        Holm correction, pooled folds
      Pre-registered gate D-40
    Product
      Dashboard
      Portfolio JSON
      Number validator
      No buy or sell calls
      Swing trend with evidence
    Open threads
      Co-movement excess
      Hybrid overfits after step 1000
      Trend head below chance
      Price fans
      Sentiment and events
      Per-edge dependence weights D-38
```

### How we practise it

* **Start every new feature or investigation with a small mind map** of its own. Ten nodes are enough. Put it
  in the task note.
* **Check it against the big map.** Which branches does this touch? Which rules from the Foundation branch
  apply?
* **Run a MECE check**: is anything on the map twice? Is anything missing? Ask "what else could cause or
  affect this?" until the answer is "nothing material".
* **Keep it alive.** When a thread is closed or a new one opens, update the map. A stale map misleads more
  than no map at all.

### Warning signs that the map is missing or stale

* A change that "only touches the model" breaks a baseline or a readout.
* Two people (or two sessions) working on the same thing without knowing it.
* Nobody can say in one sentence where a new idea fits.

---

## 5. Innovative ideas and interdisciplinary approaches

### What it is

Most hard problems have already been solved, or half-solved, in some other field under a different name.
Borrowing a proven method is often faster and safer than inventing one. The skill is to recognise **the
shape of the problem**, not its surface. A stock market and the atmosphere look nothing alike, yet both are
chaotic systems where we can forecast the *distribution* of outcomes better than the outcome itself.

### Why it matters for MarketCast

MarketCast is already an interdisciplinary project. Its core idea is a weather forecasting architecture
(WeatherNext and GraphCast) adapted to equities. That one borrowing gave us encode-process-decode on a graph,
ensemble scenarios, fair CRPS and the culture of calibrated verification, years of work we did not have to
reinvent.

### The borrowing table: fields we already draw on, and fields worth exploring

| Field | Problem it solved | What it gives MarketCast | Status |
|---|---|---|---|
| **Weather forecasting** (WeatherNext, GraphCast, ensemble NWP) | forecasting a chaotic, coupled system | graph architecture, ensemble paths, fair CRPS, reliability diagrams | **in use**: the core design |
| **Forecast verification** (meteorology, hydrology) | judging probabilistic forecasts honestly | CRPS, energy score, variogram score, PIT histograms | **in use**: MarketBench |
| **Clinical trials** | not fooling yourself with your own data | pre-registered endpoints (trend rule fixed before training), a sealed holdout opened once (the vault), blinded evaluation | **in use**: rules 5–7 |
| **Toyota Production System** | building quality in, not inspecting it in | 5 Whys, *andon* (stop the line at a gate failure), *poka-yoke* (tests that make a leak impossible), *kaizen* | **in use**: this file, the gates, the leakage suite |
| **Accounting and audit** | numbers others can trust | an audit trail per run (run id, hashes), and the validator that rejects any text whose numbers do not match the JSON | **in use**: rules 9–10 |
| **Economics: input-output tables** | how a shock in one industry reaches the industries that depend on it | sector-to-sector edges weighted by real purchase flows | idea (C2) |
| **Epidemiology: contagion models** | how something spreads through a network, and how fast | treat a sector shock as a contagion over the fabric; estimate a "reproduction number" per edge type | idea |
| **Seismology: aftershock models** | events that trigger clusters of further events | self-exciting (Hawkes-type) volatility after shocks and earnings surprises | idea |
| **Reliability engineering** | estimating rare failures from little data | extreme-value tails for the 99% VaR region, where history is thin | idea |
| **Hydrology: flood forecasting** | communicating risk to the public | the "outcome fan" and plain-language exceedance odds ("in 90 of 100 scenarios…") | partly in use: product spec §8 |
| **Aviation safety** | stopping small errors compounding | checklists before every launch, blameless incident reports | **in use**: the checklists in §9 below |
| **Supply-chain management** | tracing dependencies between firms | supplier-customer and business-group edges with numeric dependence weights | idea (C1, C6) |

### How we practise it

1. **Name the shape.** Describe the problem in plain words with every finance term removed. For example:
   "a signal spreads through a network, and we over-estimate how strongly connected nodes move together."
2. **Ask who else has that shape.** Epidemiologists (contagion), power-grid engineers (cascading failure),
   ecologists (food webs).
3. **Take the method, check the assumptions.** A borrowed method is a hypothesis. Does its key assumption
   (stationarity, independence, a physical conservation law) hold for Indian equities? Write down which
   assumptions do not carry over.
4. **Make it earn its place.** Every borrowed idea goes through the same gate as any other: point-in-time
   inputs, tuning on validation years only, and a win in `eval compare` on held-in **and** held-out companies.
   An exciting origin story is not evidence.

### Warning signs

* "Nobody has done this before" said without a search. Usually someone has, in another field.
* A borrowed method used without listing the assumptions that do not transfer.
* Novelty treated as a reason to skip the baseline comparison.

---

## 6. Perfecting the foundation

### What it is

Everything built later inherits the flaws of what lies beneath it. A crack in the foundation cannot be fixed
from the tenth floor. Perfecting the foundation means investing most care where errors are **cheapest to fix
now and most expensive to fix later**: data correctness, point-in-time discipline, keys, splits and the
evaluation harness.

### Why it matters for MarketCast

In forecasting, a foundation error does not just lower accuracy. It can **invert conclusions**. One feature
that leaks a single day of the future can make a useless model look brilliant, and every decision built on
that result is then wrong. This is why the eleven non-negotiable rules in `dev_plan/00_START_HERE.md` §4 exist,
and why rule 8 says *harness before model*.

### The foundation layers (bottom to top)

```
 ┌──────────────────────────────────────────────────────────────────────────┐
 │ 7  Product & readouts      dashboard, portfolio JSON, number validator  │
 ├──────────────────────────────────────────────────────────────────────────┤
 │ 6  Model                   fabric graph, FGN noise, heads, rollout       │
 ├──────────────────────────────────────────────────────────────────────────┤
 │ 5  Evaluation harness      baselines, metrics, scorecards, eval compare  │  ← must exist before 6
 ├──────────────────────────────────────────────────────────────────────────┤
 │ 4  Targets & features      formulas, masks, per-fold normalisers         │
 ├──────────────────────────────────────────────────────────────────────────┤
 │ 3  Splits                  walk-forward folds, purge, embargo, vault     │
 ├──────────────────────────────────────────────────────────────────────────┤
 │ 2  Point-in-time store     valid_date, available_at, 15:30 IST cutoff    │
 ├──────────────────────────────────────────────────────────────────────────┤
 │ 1  Identity & universe     company_id, survivorship, corporate actions   │
 ├──────────────────────────────────────────────────────────────────────────┤
 │ 0  Raw data                immutable, logged in data/manifest.csv        │
 └──────────────────────────────────────────────────────────────────────────┘
```

### How we practise it

* **Make each invariant a test.** "Point-in-time or nothing" is enforced by `pit check` and the leakage
  suite, not by memory. If a rule matters, a test fails when it is broken (*poka-yoke*).
* **Rebuild, never patch.** Raw is immutable. Every derived table is regenerated by code, so a fix in the
  builder repairs every downstream table at once.
* **Check by hand where machines cannot.** Spot-check corporate actions against known events, and verify
  20 stock-days by hand. Some foundation checks need a person, and that is fine.
* **Pay down foundation debt first.** Before adding a feature, look at the open items in the status table of
  `README_CODE.md` §5. An unclosed foundation gap (for example the unverified event dates, or the 92.4% vs
  95% universe overlap) can silently cap how good everything above it can ever be.
* **Gates are real.** A gate (G1, G2, …) is a deliberate stop with a written report. Gate overrides exist
  for good reasons, for example when the owner has approved progress that serves a better model. An override
  is always **recorded** in the run registry, never silent. The foundation rules themselves (PIT, vault,
  held-out companies) are never overridden.

### Worked example: why `company_id` and not ticker

A face-value split issues a new ISIN for the same company. Tickers get reused: 72 reused tickers are listed in
`reports/P1_symbol_conflicts.csv`. A model keyed on tickers would quietly merge two different companies'
histories, or split one company into two, and no loss curve would ever reveal it. Choosing
`company_id = first 9 characters of the ISIN` at layer 1 removes that whole class of errors for every layer
above it. That is foundation work: invisible when done right, ruinous when done wrong.

### Warning signs

* Results that look too good. Treat them as a foundation bug until proven otherwise.
* A derived file edited by hand "just this once".
* A new model trained while the baselines it must beat are not yet scored.

---

## 7. First principles thinking

### What it is

Reasoning from first principles means breaking a problem down to the facts you know are true, and
rebuilding the solution from them, instead of reasoning by analogy ("everyone does it this way") or by
habit ("we did it this way last time"). Aristotle called a first principle "the first basis from which a
thing is known". In practice, ask: *What do we know for certain? What follows from it? What are we only
assuming?*

### Why it matters for MarketCast

Finance is full of inherited conventions: point targets, buy and sell signals, Gaussian risk, and one model
per stock. MarketCast exists because the first-principles view gives a different answer from the
conventions.

### The first principles MarketCast is built on

| Fundamental truth | What follows from it | Where it shows up |
|---|---|---|
| Tomorrow's price direction is close to unpredictable from public prices alone. | Do not sell a point forecast. Forecast the **distribution**. The value is in spread, skew and tails. | T1 "honest expectation", price fans, the ban on buy and sell calls |
| Volatility clusters and is far more forecastable than direction. | Volatility (T2) is the main source of skill, so build and judge the model there first. | Product spec §3 |
| Stocks fall *together* in a crisis, and a portfolio's risk lives in that joint behaviour. | Model the joint distribution (coherent paths over a graph), not 500 separate stocks, and score joint metrics. | Energy and variogram scores, the co-movement checks |
| A fact can only be used once it was public. | Every value needs an `available_at`, and the cutoff rule is absolute. | Rule 1, the PIT store |
| A test you can retake is not a test. | One sealed holdout, opened once per model version, with a log. | The 2026 vault |
| Every extra experiment raises the chance of a lucky result. | Count every run, and correct for multiple testing. | Rule 9, the run registry |
| Words can be wrong in ways numbers cannot hide. | Numbers come only from code, and text is checked against them. | Rule 10, the validator |

### How we practise it

1. **List your assumptions explicitly.** Next to each one, write *known* (measured or proven), *convention*
   (inherited) or *guess*.
2. **Challenge every convention.** "Why must it be done this way?" If the only answer is "it usually is",
   the convention is up for replacement, though only after a test shows the replacement is better.
3. **Rebuild from the knowns.** Derive the design from the knowns alone, then compare it with the
   conventional design. Where they differ, there is either an insight or a mistake, and you have to find out
   which.
4. **Combine with the 5 Whys.** The 5 Whys takes you down to a root cause. First principles asks whether the
   thing at the root needs to exist at all.

### Worked example

*Convention:* "Measure a stock-return model by its accuracy at predicting the next return."
*First principles:* the next return is mostly noise, so accuracy will hover near chance for any model and
cannot separate good from bad. What a risk user needs is to know **how wide the range is and how often reality
falls outside it**. *Rebuilt design:* score with fair CRPS and calibration coverage (90% ranges must cover
88–92% of outcomes in calm *and* stressed periods), and judge against GARCH, historical simulation and factor
baselines. That is exactly MarketBench, derived rather than inherited.

### Warning signs

* "That's how the industry does it" used as the only argument.
* A metric chosen because it is popular, not because it measures what the user needs.
* Assumptions that nobody has written down, so nobody can challenge them.

---

## 8. How the seven fit together: the working loop

The principles are not a menu. They form one loop that every task, from a bug fix to a new model generation,
goes around:

```mermaid
flowchart LR
    A["7 First principles<br/>What is actually true?"] --> B["3 Research & homework<br/>What is already known?"]
    B --> C["4 Mind map<br/>Where does this fit, what does it touch?"]
    C --> D["5 Interdisciplinary<br/>Who has solved this shape before?"]
    D --> E["2 The How's<br/>Steps, test, cost, risks, undo"]
    E --> F["6 Foundation<br/>Is the ground under it solid?"]
    F --> G["Build & measure<br/>eval compare, held-in + held-out"]
    G -->|surprise or failure| H["1 Ladder of 5 Whys<br/>Root cause, then a test"]
    H --> A
    G -->|clean win| I["Record & update the map<br/>registry, progress log, decisions"]
    I --> A
```

| Stage | Output that proves the stage was done |
|---|---|
| First principles | a short list of knowns, conventions and guesses |
| Research | a one-paragraph verdict marked *measured*, *cited* or *assumed* |
| Mind map | a small map, plus the branches of the big map it touches |
| Interdisciplinary | the borrowed method, with the assumptions that do not transfer |
| The How's | a seven-line How block, with the acceptance test written before the code |
| Foundation | the invariants this work relies on, and the tests that enforce them |
| Build & measure | a run id, a scorecard and an `eval compare` result |
| 5 Whys (on surprise) | a ladder with rungs marked measured or hypothesis, ending in a test |
| Record | entries in `reports/progress_log.md`, the run registry and, if a decision was taken, `dev_plan/08_…` |

---

## 9. Daily, per-task and per-gate checklists

### Start of a session

- [ ] Read the last entry in `reports/progress_log.md`.
- [ ] Run `python dev_plan/plan_status.py`. What is done, and what is ready?
- [ ] Is anything running (a download, a training run, a cloud job)? Do not start a duplicate.
- [ ] Pick **one** task. Write its first-principles knowns and its How block.

### Before writing code for a task

- [ ] The question is stated as a number or a testable claim.
- [ ] The homework is done: repo, data, registry and decisions log checked.
- [ ] A small mind map shows what the change touches.
- [ ] The acceptance test and threshold are written down **before** results are seen.
- [ ] A pre-mortem lists three ways it could fail, with a guard for each.
- [ ] Cost and run count are estimated, and anything that spends money is cleared with the owner.

### Before calling a result real

- [ ] Point-in-time: every input has an `available_at` at or before the cutoff.
- [ ] No vault dates touched (decision dates ≥ 2026-01-01) unless a gate allows it and it is logged.
- [ ] Held-out companies were excluded from training, normalisers and graph statistics.
- [ ] Compared against baselines on identical cells, on held-in **and** held-out companies.
- [ ] The run is recorded with run id, config hash, data snapshot and seed.
- [ ] If the result is surprisingly good, the 5 Whys was run on *why* before celebrating.

### At a gate

- [ ] The gate report follows the template in `dev_plan/05_EVALUATION_HARNESS.md` §10.
- [ ] Borderline numbers are written out and taken to the owner, not rounded into a pass.
- [ ] Any override is recorded with its reason. Foundation rules are never overridden.

### End of a session

- [ ] Append to `reports/progress_log.md`: date, tasks, changes, numbers, blockers and the next task.
- [ ] Update the mind map if a thread opened or closed.
- [ ] Note open hypotheses as hypotheses, so the next session does not mistake them for facts.

---

## 10. Anti-patterns we refuse

| Anti-pattern | Why it is dangerous | The principle that prevents it |
|---|---|---|
| **Symptom patching**: clip it, cap it, move on | the root cause survives and corrupts later results | 1 Ladder of 5 Whys |
| **Moving the goalposts**: choose the metric or threshold after seeing results | turns every experiment into a win | 2 The How's |
| **Vibes research**: claims with no source or measurement | decisions built on sand | 3 Research and homework |
| **Tunnel vision**: changing one part blind to its neighbours | breaks distant parts silently | 4 Mind map |
| **Not-invented-here**: reinventing a solved problem | wastes months | 5 Interdisciplinary |
| **Shiny-object syndrome**: novelty without a baseline | exciting, unproven, often worse | 5 + 6 |
| **Building on sand**: training before the harness exists, or on leaky data | results that are confidently wrong | 6 Foundation |
| **Cargo-cult conventions**: "everyone does it this way" | inherits other people's blind spots | 7 First principles |
| **Peeking at the vault** | the one honest test is used up | 6 Foundation |
| **Unlogged runs** | multiple-testing corrections become fiction | 2 + 6 |

---

## 11. Glossary

| Term | Meaning here |
|---|---|
| **5 Whys** | Toyota's method of repeatedly asking "why?" until reaching an actionable, verifiable root cause |
| **How-how diagram** | the forward mirror of the 5 Whys: goal → "how?" → concrete tasks |
| **Pre-mortem** | imagining a task has already failed and listing why, before starting it |
| **Genchi genbutsu** | "go and see": base each conclusion on evidence you looked at directly |
| **Poka-yoke** | mistake-proofing: design so that an error is impossible or caught at once (for us, tests) |
| **Andon** | the cord that stops the line when a defect appears (for us, a failed gate stops the phase) |
| **Kaizen** | continuous small improvement (for us, ablation by ablation) |
| **MECE** | mutually exclusive, collectively exhaustive: the test of a well-defined mind map |
| **First principles** | facts known to be true, from which a design is rebuilt without inherited assumptions |
| **PIT (point-in-time)** | using only information that was public at the decision cutoff |
| **Vault** | the sealed 2026 holdout, opened once per model version and logged |
| **Ablation** | removing one component and re-measuring, to learn what that component contributes |
| **Fair CRPS** | a proper score for ensemble forecasts that rewards both accuracy and honest spread |

---

> **Root before remedy. Map before motion. Bedrock before brilliance.**
> *We do not predict the future. We earn the right to describe it.*
