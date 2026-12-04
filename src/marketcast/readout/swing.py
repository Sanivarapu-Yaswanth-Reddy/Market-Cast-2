"""Swing-trend calls per sector, with evidence and a measured track record (decision D-37, 2026-11-29).

    python -m marketcast eval swing --run p5-hybrid-F4-s0 --backtest --split val      # track record (walk-forward)
    python -m marketcast eval swing --run p5-hybrid-F4-s0 --date 2019-10-15           # one date, with evidence

WHAT A CALL IS. For horizon h in the primary tier (20 = a month, 63 = a quarter) and each sector, the hybrid's
joint scenarios of every member stock (direct-head marginals, eval/score.hybrid_marginals) are aggregated into
the sector's simple return (significance weights fixed at t, readout/sectors.py convention) and classified with
the fixed trend rule of targets/labels.py: up if the h-session log return > +0.5 sigma_s sqrt(h), down if
< -0.5 sigma_s sqrt(h), else sideways; sigma_s = the sector index's EWMA daily volatility at t. Two versions:
    absolute   the sector's own return
    relative   the sector minus the market (same scenario): "will it beat the market"
P(down / sideways / up) = share of scenarios.

WHEN A CALL IS MADE. Only if the top class has probability >= P_MIN AND the walk-forward track record of
similar calls (same horizon, version and class, probability within +-0.1) on validation dates holds up: at least
N_MIN past calls with a hit rate >= P_MIN - SLACK. Otherwise the answer is "no clear swing". Outlook horizons
(126, 252) never produce calls (horizons.tier).

WHY. Every call carries its evidence pack (explain/evidence.py) and a template sentence built from those numbers
only; any language-model rephrasing must pass explain/validate_numbers.py, so no number is invented.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from marketcast.eval.forecast import to_marginals
from marketcast.horizons import PRIMARY
from marketcast.targets.labels import CLASS_NAMES, TREND_THRESHOLD, trend_from_paths

P_MIN, N_MIN, SLACK, BAND = 0.5, 20, 0.05, 0.10
EWMA_LAMBDA, SIGMA_WINDOW = 0.94, 250


def _ewma_sigma(x: np.ndarray, lam: float = EWMA_LAMBDA) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return float("nan")
    s2 = float(np.var(x[:20]))
    for v in x[20:]:
        s2 = lam * s2 + (1 - lam) * v * v
    return float(np.sqrt(s2))


def sector_members(sector_of_col: np.ndarray, weight: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """{sector id: (positions in the forecast's stock list, weights)}."""
    out = {}
    for s in np.unique(sector_of_col):
        idx = np.flatnonzero(sector_of_col == s)
        out[int(s)] = (idx, np.asarray(weight[idx], dtype=np.float64))
    return out


def sector_probabilities(zh: dict, sigma: np.ndarray, weight: np.ndarray, sector_of_col: np.ndarray, panel, row: int, cols: np.ndarray,
                         horizons=PRIMARY, thr: float = TREND_THRESHOLD) -> pd.DataFrame:
    """One row per (sector, h, version) with p_down / p_sideways / p_up from joint scenarios zh {h: [M, N]}."""
    from marketcast.explain.evidence import sector_index_returns

    w = np.nan_to_num(np.asarray(weight, dtype=np.float64), nan=0.0) + 1e-12
    hist = np.arange(max(0, row - SIGMA_WINDOW + 1), row + 1)
    mkt_daily = sector_index_returns(panel, hist, cols, w)
    rows = []
    for h in horizons:
        if h not in zh:
            continue
        r = np.expm1(np.asarray(zh[h], dtype=np.float64) * sigma[None, :] * np.sqrt(h))           # [M, N] simple returns
        rm = np.log1p((r * w).sum(1) / w.sum())
        for s, (idx, ws) in sector_members(sector_of_col, w).items():
            if len(idx) < 3:
                continue
            rs = np.log1p((r[:, idx] * ws).sum(1) / ws.sum())
            daily = sector_index_returns(panel, hist, cols[idx], ws)
            sig_s, sig_rel = _ewma_sigma(daily), _ewma_sigma(daily - mkt_daily)
            for version, x, sg in (("absolute", rs, sig_s), ("relative", rs - rm, sig_rel)):
                if not np.isfinite(sg):
                    continue
                p = trend_from_paths(x, sg, h, thr)
                rows.append({"sector_id": s, "h": int(h), "version": version, "p_down": p[0], "p_sideways": p[1], "p_up": p[2],
                             "sigma": sg, "n_members": int(len(idx)), "median_return": float(np.median(x))})
    return pd.DataFrame(rows)


def realised_classes(panel, row: int, cols: np.ndarray, weight: np.ndarray, sector_of_col: np.ndarray, probs: pd.DataFrame,
                     thr: float = TREND_THRESHOLD) -> pd.Series:
    """The realised class (0/1/2) of each probs row: the same aggregation on what actually happened (targets read
    the future: backtests only). -1 if the window runs past the data."""
    from marketcast.explain.evidence import sector_index_returns

    w = np.nan_to_num(np.asarray(weight, dtype=np.float64), nan=0.0) + 1e-12
    out = []
    mem = sector_members(sector_of_col, w)
    for r in probs.itertuples():
        h = int(r.h)
        if row + h >= len(panel.dates):
            out.append(-1)
            continue
        fut = np.arange(row + 1, row + h + 1)
        idx, ws = mem[int(r.sector_id)]
        xs = np.nansum(sector_index_returns(panel, fut, cols[idx], ws))
        if r.version == "relative":
            xs -= np.nansum(sector_index_returns(panel, fut, cols, w))
        band = thr * r.sigma * np.sqrt(h)
        out.append(2 if xs > band else (0 if xs < -band else 1))
    return pd.Series(out, index=probs.index)


def call_of(p: pd.Series) -> tuple[int, float]:
    v = np.array([p["p_down"], p["p_sideways"], p["p_up"]])
    return int(v.argmax()), float(v.max())


def reliability(bt: pd.DataFrame, h: int, version: str, cls: int, p: float) -> dict:
    """Track record of similar past calls: same h / version / top class, probability within +-BAND."""
    if bt is None or not len(bt):
        return {"n": 0, "hit_rate": float("nan")}
    v = bt[(bt["h"] == h) & (bt["version"] == version) & (bt["call"] == cls) & (bt["p_call"].sub(p).abs() <= BAND) & (bt["realised"] >= 0)]
    return {"n": int(len(v)), "hit_rate": float((v["realised"] == cls).mean()) if len(v) else float("nan")}


def decide(row: pd.Series, bt: pd.DataFrame | None) -> dict:
    """The call (or "no clear swing") for one probability row, with its track record."""
    cls, p = call_of(row)
    rec = reliability(bt, int(row["h"]), row["version"], cls, p)
    issued = p >= P_MIN and rec["n"] >= N_MIN and rec["hit_rate"] >= P_MIN - SLACK
    return {"call": CLASS_NAMES[cls] if issued else "no clear swing", "class": cls, "p": p, "track_n": rec["n"],
            "track_hit_rate": rec["hit_rate"], "issued": bool(issued)}


def template_sentence(sector: str, h: int, version: str, dec: dict, evidence: list[dict]) -> str:
    """The 'why', from the numbers only (validated by explain/validate_numbers.py when rephrased)."""
    span = {20: "next month", 63: "next quarter"}.get(h, f"next {h} sessions")
    what = "against the market" if version == "relative" else "in absolute terms"
    if not dec["issued"]:
        head = (f"{sector}, {span} ({what}): no clear swing. The most likely outcome is {CLASS_NAMES[dec['class']]} at "
                f"{round(100 * dec['p'])} of 100 scenarios")
        if dec["track_n"] < N_MIN:
            return head + f", but only {dec['track_n']} similar past calls exist to check it against."
        return head + f", and similar past calls were right {round(100 * dec['track_hit_rate'])} of 100 times."
    s = (f"{sector}, {span} ({what}): {dec['call']} in {round(100 * dec['p'])} of 100 scenarios; "
         f"{dec['track_n']} similar calls on validation dates were right {round(100 * dec['track_hit_rate'])} of 100 times.")
    ex = [e for e in evidence if e["kind"] == "exposure"][:2]
    for e in ex:                                     # numbers printed exactly as stored (rounded in explain/evidence.py)
        s += (f" Evidence: the sector moves with {e['name']} (beta {e['beta']}, t {e['t']}); its latest value "
              f"{e['latest']} pushes it {'up' if e['push'] > 0 else 'down'} (series {e['source']}, public before the decision date).")
    at = [e for e in evidence if e["kind"] == "attribution"][:2]
    if at:
        s += " The forecast leaned most on " + " and ".join(f"{e['name']} ({round(100 * e['share'])}%)" for e in at) + "."
    s += " Based on prices, the sector web, commodities and macro data only (no news or demand surveys yet)."
    return s


def _store_and_model(run: str, device):
    from marketcast.eval.score import load_run
    from marketcast.train.data_loader import Store

    model, ck = load_run(run, device)
    tc = ck["cfg"]["train"]
    store = Store(ck["fold"], tuple(tc["edges"]), tc["universe"])
    norm = None
    if "norm_median" in ck:
        import torch

        norm = (torch.from_numpy(ck["norm_median"]).to(device), torch.from_numpy(ck["norm_scale"]).to(device))
    return model, ck, store, norm


def _sector_codes(store, cols: np.ndarray) -> tuple[np.ndarray, list[str]]:
    tree = store.fabric.tree
    sec = np.asarray(tree["industry_sector"])[np.asarray(tree["stock_industry"])]
    return sec[cols], list(tree["sectors"])


def backtest(run: str, split: str = "val", every: int = 10, paths: int = 64) -> pd.DataFrame:
    """Walk-forward track record on the run's fold split: probabilities and realised classes per date."""
    import torch

    from marketcast import REPORTS
    from marketcast.eval.folds import split_rows
    from marketcast.eval.score import forecast_date
    from marketcast.util import write_parquet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck, store, norm = _store_and_model(run, device)
    rows = getattr(split_rows(ck["fold"], store.dates, horizon=max(PRIMARY)), split)[::every]
    out = []
    for row in rows:
        fc, cols = forecast_date(model, store, int(row), paths, device, norm, seed=ck["seed"], model_id=run)
        sec, _ = _sector_codes(store, cols)
        w = np.nan_to_num(np.asarray(store.panel["med_turn60"][row, cols], dtype=np.float64), nan=0.0)
        sig = np.asarray(store.panel["sigma"][row, cols], dtype=np.float64)
        pr = sector_probabilities(to_marginals(fc, sig)[0], sig, w, sec, store.panel, int(row), cols)
        if not len(pr):
            continue
        pr["realised"] = realised_classes(store.panel, int(row), cols, w, sec, pr)
        pr["date"] = store.dates[row]
        cp = pr.apply(call_of, axis=1)
        pr["call"], pr["p_call"] = [c for c, _ in cp], [p for _, p in cp]
        out.append(pr)
    bt = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    write_parquet(bt, REPORTS / "scores" / run / f"swing_{ck['fold']}_{split}.parquet")
    return bt


def reliability_table(bt: pd.DataFrame) -> pd.DataFrame:
    """Hit rate by (h, version, called class, probability bin): the calibration of swing calls."""
    if not len(bt):
        return pd.DataFrame()
    b = bt[bt["realised"] >= 0].copy()
    b["p_bin"] = pd.cut(b["p_call"], [0.0, 0.4, 0.5, 0.6, 0.7, 1.0])
    b["hit"] = b["realised"] == b["call"]
    t = b.groupby(["h", "version", "call", "p_bin"], observed=True).agg(n=("hit", "size"), hit_rate=("hit", "mean"),
                                                                        mean_p=("p_call", "mean")).reset_index()
    t["call"] = t["call"].map(lambda c: CLASS_NAMES[int(c)])
    return t


def explain_date(run: str, date: str, paths: int = 64, split: str = "val") -> dict:
    """Calls + evidence + 'why' for every sector on one decision date (needs a backtest for the track record)."""
    import torch

    from marketcast import DATA, REPORTS
    from marketcast.eval.score import forecast_date
    from marketcast.explain.evidence import attribution, exposures, trend_state
    from marketcast.horizons import tier

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck, store, norm = _store_and_model(run, device)
    row = int(store.dates.searchsorted(pd.Timestamp(date)))
    from marketcast.eval.folds import assert_not_vault

    assert_not_vault(store.dates[[row]], who="eval swing")
    btp = REPORTS / "scores" / run / f"swing_{ck['fold']}_{split}.parquet"
    bt = pd.read_parquet(btp) if btp.exists() else None
    if bt is not None:                                                           # only calls already RESOLVED before t count
        rix = store.dates.get_indexer(pd.DatetimeIndex(bt["date"]))
        bt = bt[(rix >= 0) & (rix + bt["h"].to_numpy() < row)]
    fc, cols = forecast_date(model, store, row, paths, device, norm, seed=ck["seed"], model_id=run)
    sec, names = _sector_codes(store, cols)
    w = np.nan_to_num(np.asarray(store.panel["med_turn60"][row, cols], dtype=np.float64), nan=0.0)
    sig = np.asarray(store.panel["sigma"][row, cols], dtype=np.float64)
    pr = sector_probabilities(to_marginals(fc, sig)[0], sig, w, sec, store.panel, row, cols)
    has_h = bool(model.cfg.horizon_heads)
    meta = json.loads((DATA / "features" / "meta.json").read_text(encoding="utf-8"))
    pit_p = DATA / "pit" / "global_long.parquet"
    pit_long = pd.read_parquet(pit_p) if pit_p.exists() else None
    b = store.make(row, train=False, k_steps=1, long_ctx=bool(model.cfg.long_context)).to(device)
    calls = []
    for r in pr.itertuples(index=False):
        rs = pd.Series(r._asdict())
        dec = decide(rs, bt)
        idx = np.flatnonzero(sec == r.sector_id)
        ev = exposures(store.panel, store.glob, meta["global_nodes"], meta["global_channels"], row, cols[idx], w[idx] + 1e-12,
                       pit_long, store.dates[row])
        ev += trend_state(store.panel, row, cols[idx], w[idx] + 1e-12)
        if has_h and int(r.h) in model.cfg.horizon_heads:
            ev += attribution(model, b, idx, w[idx] + 1e-12, int(r.h), meta["stock_channels"], meta["global_nodes"])
        calls.append({"sector": names[r.sector_id], "h": int(r.h), "tier": tier(int(r.h)), "version": r.version,
                      "p": {"down": r.p_down, "sideways": r.p_sideways, "up": r.p_up}, **dec, "evidence": ev,
                      "why": template_sentence(names[r.sector_id], int(r.h), r.version, dec, ev)})
    return {"date": str(store.dates[row].date()), "run": run, "calls": calls,
            "note": "Swing calls rest on prices, the sector web, commodities and macro data only; accuracy is measured, never guaranteed."}


def main(run: str, date: str | None = None, backtest_split: str | None = None, every: int = 10, paths: int = 64, out: str | None = None) -> int:
    from marketcast import REPORTS
    from marketcast.util import md_table, write_text

    if backtest_split:
        bt = backtest(run, backtest_split, every, paths)
        tab = reliability_table(bt)
        write_text("\n".join([f"# Swing-trend track record: {run} ({backtest_split})", "",
                              f"Generated {pd.Timestamp.now().isoformat(timespec='seconds')} by `python -m marketcast eval swing --backtest`. "
                              f"Walk-forward, every {every}th decision date, {paths} scenarios. A call is the most likely class; "
                              "hit = the realised class matched.", "", md_table(tab.round(3)) if len(tab) else "(no calls)", ""]),
                   REPORTS / (out or f"swing_track_{run}_{backtest_split}.md"))
        print(tab.round(3).to_string(index=False) if len(tab) else "no calls")
    if date:
        res = explain_date(run, date, paths)
        p = REPORTS / (out or f"swing_{run}_{res['date']}.json")
        write_text(json.dumps(res, indent=1, default=float), p)
        for c in res["calls"]:
            if c["issued"]:
                print(c["why"])
        print(f"{sum(c['issued'] for c in res['calls'])} calls issued of {len(res['calls'])}; details in {p}")
    return 0
