"""Score the Trader's hub forecast ledger (DATA/live/ledger.jsonl) against what happened, as outcomes arrive.

This is the hub's LIVE record: every forecast was written to the hash-chained ledger before its outcome existed, so
nothing here can be fitted to hindsight.

WHICH FORECAST: for each decision session (`as_of`) the LAST record issued after that session closed (partial =
False) is scored: the forecast a trader would have held overnight. Sessions with only intraday records score their
last intraday record, flagged `intraday`.

SCORES (per series, per horizon h, once the h sessions after as_of have all closed):
    qlike     y / f - ln(y / f) - 1, y = realised mean rv over the h sessions, f = forecast mean daily variance
    naive     the same for the mean rv of the 22 sessions up to as_of (the benchmark of reports/live_har.md)
    inside    |close-to-close return over the h sessions| <= the range shown: k * forecast sigma, k as recorded in the
              ledger (1.645 for records without one; confidence-based when that range is in use) (aim: 90 %)
    interval_score  the range's width + 20 x any distance outside it (lower is better)
Realised values come from the same 15-minute bars as the model's inputs (live/har.daily).

LIVE TRIAL OF HAR-IV FOR STOCKS (pre-registered 2026-12-08, before any trial forecast existed). On 2024-2025 HAR-IV
lowered stock QLIKE at 6 of 6 horizons but at none significantly (reports/live_har.md), so the hub keeps HAR and also
writes the HAR-IV forecast to the ledger (`stocks_iv`) for every stock that has an implied volatility that day. Both are
scored on the same (stock, session, horizon) rows: only rows that have both.
    DECISION POINT: the first time the 20-session horizon has >= 60 scored decision sessions (about 80 sessions after
    the first trial record, around April 2027). The running numbers are shown before that as provisional; they never
    trigger a switch, and the rule is applied once, at that point, to every pair scored by then.
    RULE (the backtest rule, unchanged): HAR-IV for stocks if (a) QLIKE lower at >= 5 of 6 horizons, (b) a DM test
    (EWC, D-48) on the per-session mean QLIKE difference is Holm-significant at 5 % at >= 3 horizons, and (c) the mean
    |coverage - 90 %| is not worse by more than 1 point (both with the range multiplier the hub showed).
    The verdict is reported; switching is a refit (`live fit`) with the owner's approval, logged in the progress log.
    AMENDMENT (2026-12-12, written before the market-mood refit's result was known): the comparison is "the stock model
    in use" vs "the same model plus implied volatility". If a refit changes the model in use (live/har.py MOOD-V),
    both sides of every later record change together, so each scored pair stays like for like; the rule is unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from marketcast.live import har


def read_ledger(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def pick(records: list[dict]) -> dict[str, dict]:
    """as_of -> the record to score (last closed one, else last intraday one)."""
    out: dict[str, dict] = {}
    for r in records:
        cur = out.get(r["as_of"])
        if cur is None or not r["partial"] or cur["partial"]:
            out[r["as_of"]] = r
    return out


def _one(daily: pd.DataFrame, as_of: pd.Timestamp, vol_ann: dict, horizons, k: dict | None = None) -> list[dict]:
    if daily is None or daily.empty or as_of not in daily.index:
        return []
    i = int(daily.index.get_loc(as_of))
    after = daily.iloc[i + 1:]
    naive = float(daily.rv.iloc[max(0, i - 21): i + 1].mean())
    rows = []
    for h in horizons:
        v = vol_ann.get(str(h))
        if v is None or len(after) < h:
            continue
        f = float(v) ** 2 / 252.0                                   # forecast mean daily variance
        y = float(after.rv.iloc[:h].mean())
        r = float(after.ret.iloc[:h].fillna(0.0).sum())
        q = lambda x: y / x - np.log(y / x) - 1
        half = float((k or {}).get(str(h), har.Z90)) * np.sqrt(f * h)        # the range the hub actually showed
        rows.append({"h": int(h), "qlike": q(f), "qlike_naive": q(naive), "inside": abs(r) <= half,
                     "interval_score": float(har.interval_score(np.array([abs(r)]), np.array([half]))[0]), "ends": str(after.index[h - 1].date())})
    return rows


def score(records: list[dict], stocks: dict[str, pd.DataFrame], market: pd.DataFrame | None, horizons) -> dict:
    """records: ledger; stocks: key -> har.daily frame; market: har.daily frame of the basket."""
    picked = pick(records)
    rows, pending = [], 0
    for as_of, rec in sorted(picked.items()):
        t = pd.Timestamp(as_of)
        series = [("market", rec["market"], market, rec.get("market_k"))] + \
                 [("stock", v, stocks.get(k), (rec.get("stocks_k") or {}).get(k)) for k, v in rec["stocks"].items()]
        for who, vol, daily, kk in series:
            got = _one(daily, t, vol, horizons, kk)
            pending += len(horizons) - len(got)
            rows += [{"as_of": as_of, "series": who, "intraday": bool(rec["partial"]), **g} for g in got]
    df = pd.DataFrame(rows)
    summary = []
    if len(df):
        for (who, h), g in df.groupby(["series", "h"]):
            summary.append({"series": who, "h": int(h), "n": int(len(g)), "sessions": int(g.as_of.nunique()),
                            "qlike": float(g.qlike.mean()), "qlike_naive": float(g.qlike_naive.mean()),
                            "gain_pct": float(100 * (1 - g.qlike.mean() / g.qlike_naive.mean())), "inside": float(g.inside.mean()),
                            "interval_score": float(g.interval_score.mean())})
    return {"decision_sessions": len(picked), "first": min(picked) if picked else None, "scored": int(len(df)), "pending": int(pending),
            "summary": summary}


TRIAL_H, TRIAL_SESSIONS = 20, 60


def trial(records: list[dict], stocks: dict[str, pd.DataFrame], horizons) -> dict | None:
    """The pre-registered live trial of HAR-IV for stocks (module docstring): HAR vs HAR-IV on the same rows."""
    from marketcast.eval.metrics import diebold_mariano

    picked = pick(records)
    rows = []
    for as_of, rec in sorted(picked.items()):
        t, k_all = pd.Timestamp(as_of), rec.get("stocks_k") or {}
        for key, v_iv in (rec.get("stocks_iv") or {}).items():
            v_har, daily = rec["stocks"].get(key), stocks.get(key)
            if v_har is None:
                continue
            a = {g["h"]: g for g in _one(daily, t, v_har, horizons, k_all.get(key))}
            b = {g["h"]: g for g in _one(daily, t, v_iv, horizons, k_all.get(key))}
            rows += [{"as_of": as_of, "key": key, "h": h, "q_har": a[h]["qlike"], "q_iv": b[h]["qlike"],
                      "in_har": a[h]["inside"], "in_iv": b[h]["inside"]} for h in a if h in b]
    if not any(rec.get("stocks_iv") for rec in picked.values()):
        return None
    df = pd.DataFrame(rows)
    first = min(a for a, r in picked.items() if r.get("stocks_iv"))
    out = {"first": first, "scored": int(len(df)), "summary": [], "decision_sessions": TRIAL_SESSIONS, "decision_h": TRIAL_H,
           "sessions_at_decision_h": 0, "decided": False, "verdict": None}
    if not len(df):
        return out
    p = {}
    for h, g in df.groupby("h"):
        per = g.groupby("as_of")[["q_har", "q_iv"]].mean()
        p[int(h)] = float(diebold_mariano(per.q_iv.to_numpy(), per.q_har.to_numpy(), h=int(h), method="ewc").pvalue) if len(per) >= 10 else None
        out["summary"].append({"h": int(h), "n": int(len(g)), "sessions": int(len(per)), "qlike_har": float(g.q_har.mean()),
                               "qlike_iv": float(g.q_iv.mean()), "change_pct": float(100 * (g.q_iv.mean() / g.q_har.mean() - 1)),
                               "inside_har": float(g.in_har.mean()), "inside_iv": float(g.in_iv.mean()), "p_dm": p[int(h)]})
    sm = {r["h"]: r for r in out["summary"]}
    out["sessions_at_decision_h"] = sm.get(TRIAL_H, {}).get("sessions", 0)
    if out["sessions_at_decision_h"] >= TRIAL_SESSIONS and all(h in sm and p[h] is not None for h in horizons):
        holm, run = {}, 0.0
        for i, h in enumerate(sorted(horizons, key=lambda h: p[h])):
            run = max(run, min(1.0, (len(horizons) - i) * p[h]))
            holm[h] = run
        lower = {h: sm[h]["qlike_iv"] < sm[h]["qlike_har"] for h in horizons}
        sig = sum(lower[h] and holm[h] < 0.05 for h in horizons)
        dev = lambda key: float(np.mean([abs(sm[h][key] - 0.90) for h in horizons]))
        a, b, c = sum(lower.values()) >= 5, sig >= 3, dev("inside_iv") <= dev("inside_har") + 0.01
        out.update({"decided": True, "p_holm": {str(h): v for h, v in holm.items()},
                    "verdict": {"a": bool(a), "b": bool(b), "c": bool(c), "adopt": bool(a and b and c)}})
    return out
