"""Live market data for the Trader's hub from Angel One SmartAPI (the owner's account; approved 2026-12-04 for the
15-minute bars, scripts/angel_intraday.py).

Two calls, both paced (<= 1 request/s, as the backfill):
    candles(tokens, frm)   15-minute bars from `frm` to now for each token (one request per token)
    quotes(tokens)         last price and today's open / high / low / previous close, 50 tokens per request

Credentials are read from the git-ignored .env at the project root and never printed or logged. Live bars are kept
under DATA/live/bars (one parquet per token); the raw archive (DATA/raw/intraday_angel) is never written here.
Bars and quotes are licensed for own use and never leave this PC (the hub server binds to 127.0.0.1).
"""
from __future__ import annotations

import datetime as dt
import os
import threading
import time
from pathlib import Path

import pandas as pd

from marketcast import DATA
from marketcast.util import get_logger

log = get_logger("live.feed")
ROOT = Path(__file__).resolve().parents[3]
LIVE_BARS = DATA / "live" / "bars"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
OPEN, CLOSE = dt.time(9, 15), dt.time(15, 30)


def now_ist() -> dt.datetime:
    return dt.datetime.now(IST)


def market_open(t: dt.datetime | None = None) -> bool:
    """Weekday and inside 09:15-15:30 IST. Exchange holidays are not known here: on one the feed returns no bars."""
    t = t or now_ist()
    return t.weekday() < 5 and OPEN <= t.time() <= CLOSE


def _env() -> None:
    p = ROOT / ".env"
    if not p.exists():
        raise FileNotFoundError("Angel One credentials (.env) not found at the project root")
    for line in p.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class Feed:
    """One logged-in SmartAPI session, re-opened after 4 hours or on an auth error; one request in flight at a time."""

    def __init__(self, per_s: float = 1.0):
        self.gap, self._t, self._api, self._login_t = 1.0 / per_s, 0.0, None, 0.0
        self._lock = threading.Lock()

    def _wait(self):
        d = self.gap - (time.time() - self._t)
        if d > 0:
            time.sleep(d)
        self._t = time.time()

    def _session(self):
        if self._api is None or time.time() - self._login_t > 4 * 3600:
            import pyotp
            from SmartApi import SmartConnect

            _env()
            api = SmartConnect(api_key=os.environ["ANGEL_API_KEY"])
            s = api.generateSession(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"], pyotp.TOTP(os.environ["ANGEL_TOTP_SECRET"]).now())
            if not s.get("status"):
                raise ConnectionError(f"Angel One login failed: {s.get('message')}")
            self._api, self._login_t = api, time.time()
            log.info("Angel One session opened")
        return self._api

    def _call(self, fn, *args):
        for attempt in range(5):
            with self._lock:
                api = self._session()
                self._wait()
                try:
                    res = getattr(api, fn)(*args)
                except Exception as e:                     # network / throttle
                    res = {"status": False, "message": str(e)[:120]}
            if res and res.get("status"):
                return res
            msg = str((res or {}).get("message", "")).lower()
            if "token" in msg or "session" in msg:
                self._api = None                           # force a fresh login
            # Angel One answers "exceeding access rate" when the per-second / per-minute quota is hit: wait it out
            time.sleep(15 * (attempt + 1) if "access rate" in msg else 2 * (attempt + 1))
        raise ConnectionError(f"Angel One {fn} failed: {(res or {}).get('message')}")

    def candles(self, token: str, frm: dt.date, to: dt.date | None = None) -> pd.DataFrame:
        to = to or now_ist().date()
        res = self._call("getCandleData", {"exchange": "NSE", "symboltoken": str(token), "interval": "FIFTEEN_MINUTE",
                                           "fromdate": f"{frm} 09:00", "todate": f"{to} 15:45"})
        d = res.get("data") or []
        b = pd.DataFrame(d, columns=["ts", "open", "high", "low", "close", "volume"])
        b["ts"] = pd.to_datetime(b.ts)
        return b

    def quotes(self, tokens: list[str]) -> dict[str, dict]:
        out = {}
        for i in range(0, len(tokens), 50):
            res = self._call("getMarketData", "OHLC", {"NSE": [str(t) for t in tokens[i: i + 50]]})
            for q in (res.get("data") or {}).get("fetched") or []:
                out[str(q.get("symbolToken"))] = {"ltp": float(q["ltp"]), "open": float(q["open"]), "high": float(q["high"]),
                                                  "low": float(q["low"]), "prev_close": float(q["close"])}
        return out


def live_bars(token: str) -> pd.DataFrame | None:
    p = LIVE_BARS / f"tok_{token}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def save_live_bars(token: str, new: pd.DataFrame) -> pd.DataFrame:
    """Merge new bars into DATA/live/bars/tok_<token>.parquet (latest copy of a bar wins: a forming bar is replaced)."""
    LIVE_BARS.mkdir(parents=True, exist_ok=True)
    old = live_bars(token)
    allb = pd.concat([old, new], ignore_index=True) if old is not None else new
    allb = allb.drop_duplicates("ts", keep="last").sort_values("ts")
    allb.to_parquet(LIVE_BARS / f"tok_{token}.parquet", index=False)
    return allb
