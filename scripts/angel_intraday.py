"""Backfill and nightly top-up of 15-minute NSE bars from Angel One SmartAPI (owner-approved 2026-12-04;
plan in reports/intraday_data_sources.md).

    python scripts/angel_intraday.py map                 # panel stock -> Angel token table
    python scripts/angel_intraday.py fetch [--limit N]   # resumable backfill / top-up, one parquet per stock

Credentials come from the git-ignored .env (never printed). Pacing: <= 1.5 requests/s and <= 4,500/hour.
Bars are stored as received (timestamp IST, open, high, low, close, volume); nothing is published.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

DATA = Path("C:/Users/PC/OneDrive/Desktop/data")
OUT = DATA / "raw" / "intraday_angel"
START = dt.date(2016, 10, 3)
INTERVAL = "FIFTEEN_MINUTE"


def env():
    for line in Path(".env").read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def build_map() -> pd.DataFrame:
    master = sorted(OUT.glob("_scripmaster_*.json"))[-1]
    sm = pd.DataFrame(json.loads(master.read_text()))
    sm = sm[sm.exch_seg == "NSE"]
    tok = {s: t for s, t in zip(sm.symbol, sm.token)}
    sec = pd.read_parquet(DATA / "pit" / "ref_security_master.parquet")
    hist = pd.read_parquet(DATA / "pit" / "ref_symbol_history.parquet").sort_values("valid_to")
    latest = hist.groupby("key").symbol.last()
    sys.path.insert(0, "src")
    from marketcast.targets.build import ModelPanel

    keys = set(str(k) for k in ModelPanel().keys)
    sec = sec[(pd.to_datetime(sec.last_date) >= pd.Timestamp(START)) & sec.key.isin(keys)]
    rows = []
    for key in sec.key:
        sym = latest.get(key)
        t, series = None, None
        if sym is not None:
            for s in ("EQ", "BE", "BZ", "SM", "ST"):
                if f"{sym}-{s}" in tok:
                    t, series = tok[f"{sym}-{s}"], s
                    break
        rows.append({"key": key, "symbol": sym, "token": t, "series": series})
    m = pd.DataFrame(rows)
    m.to_parquet(OUT / "_token_map.parquet", index=False)
    print(f"{len(m)} model-panel stocks alive on/after {START}; mapped {m.token.notna().sum()} "
          f"({m.series.value_counts().to_dict()}), unique tokens {m.token.nunique()}; unmapped {m.token.isna().sum()} (master {master.name})")
    return m


class Paced:
    def __init__(self, per_s=1.0, per_h=3500):
        self.gap, self.per_h, self.t, self.hour = 1.0 / per_s, per_h, 0.0, []

    def wait(self):
        now = time.time()
        self.hour = [x for x in self.hour if now - x < 3600]
        if len(self.hour) >= self.per_h:
            time.sleep(3600 - (now - self.hour[0]) + 1)
        d = self.gap - (time.time() - self.t)
        if d > 0:
            time.sleep(d)
        self.t = time.time()
        self.hour.append(self.t)


def login():
    import pyotp
    from SmartApi import SmartConnect

    env()
    api = SmartConnect(api_key=os.environ["ANGEL_API_KEY"])
    s = api.generateSession(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"], pyotp.TOTP(os.environ["ANGEL_TOTP_SECRET"]).now())
    if not s.get("status"):
        raise SystemExit(f"login failed: {s.get('message')}")
    return api


def fetch(limit: int | None = None, window_days: int = 180, symbols: list[str] | None = None):
    m = pd.read_parquet(OUT / "_token_map.parquet").dropna(subset=["token"]).drop_duplicates("token")
    if symbols:
        m = m[m.symbol.isin(symbols)]
    if limit:
        m = m.head(limit)
    end = dt.date.today()
    api, pace, t_login = login(), Paced(), time.time()
    n_req, n_err, t0 = 0, 0, time.time()
    for i, r in enumerate(m.itertuples(index=False)):
        f = OUT / f"tok_{r.token}.parquet"
        old = pd.read_parquet(f) if f.exists() else None
        frm = (pd.Timestamp(old.ts.max()).date() + dt.timedelta(days=1)) if old is not None and len(old) else START
        parts = []
        while frm <= end:
            to = min(frm + dt.timedelta(days=window_days), end)
            for attempt in range(5):
                if time.time() - t_login > 4 * 3600:
                    api, t_login = login(), time.time()
                pace.wait()
                n_req += 1
                try:
                    res = api.getCandleData({"exchange": "NSE", "symboltoken": str(r.token), "interval": INTERVAL,
                                             "fromdate": f"{frm} 09:00", "todate": f"{to} 15:45"})
                except Exception as e:                                   # network / throttle: back off and retry
                    res = {"status": False, "message": str(e)[:120]}
                if res and res.get("status"):
                    break
                n_err += 1
                time.sleep(min(60, 5 * 2 ** attempt))
            else:
                print(f"GIVE UP {r.key} {r.symbol} {frm}..{to}: {res.get('message') if res else None}", flush=True)
                break
            d = res.get("data") or []
            if d:
                parts.append(pd.DataFrame(d, columns=["ts", "open", "high", "low", "close", "volume"]))
            frm = to + dt.timedelta(days=1)
        if parts:
            new = pd.concat(parts, ignore_index=True)
            new["ts"] = pd.to_datetime(new.ts)
            allb = pd.concat([old, new], ignore_index=True) if old is not None else new
            allb = allb.drop_duplicates("ts").sort_values("ts")
            allb.to_parquet(f, index=False)
        if (i + 1) % 25 == 0 or i + 1 == len(m):
            el = time.time() - t0
            print(f"{i + 1}/{len(m)} stocks, {n_req} requests ({n_err} retries), {el / 60:.1f} min, "
                  f"eta {el / (i + 1) * (len(m) - i - 1) / 60:.0f} min", flush=True)
    api.terminateSession(os.environ["ANGEL_CLIENT_CODE"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["map", "fetch"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--window", type=int, default=180)
    ap.add_argument("--symbols", help="comma-separated symbols (gap refill)")
    a = ap.parse_args()
    build_map() if a.cmd == "map" else fetch(a.limit, a.window, a.symbols.split(",") if a.symbols else None)
