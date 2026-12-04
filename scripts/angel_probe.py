"""One-off probe of Angel One SmartAPI intraday history (reports/intraday_data_sources.md, step 1).

Reads credentials from the git-ignored .env file (ANGEL_API_KEY, ANGEL_CLIENT_CODE, ANGEL_PIN, ANGEL_TOTP_SECRET);
never prints them. Checks: earliest 1-minute and 15-minute candles for RELIANCE, and whether delisted symbols can be
found at all (survivorship). Writes nothing except the printed summary. About 15 requests, under the rate limits.
"""
import os
import time
from pathlib import Path

import pyotp
from SmartApi import SmartConnect


def env():
    for line in Path(".env").read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    need = ["ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_SECRET"]
    miss = [k for k in need if not os.environ.get(k)]
    if miss:
        raise SystemExit(f"missing in .env: {miss}")


def main():
    env()
    api = SmartConnect(api_key=os.environ["ANGEL_API_KEY"])
    s = api.generateSession(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"], pyotp.TOTP(os.environ["ANGEL_TOTP_SECRET"]).now())
    if not s.get("status"):
        raise SystemExit(f"login failed: {s.get('message')}")
    print("login ok")

    def token(sym):
        r = api.searchScrip("NSE", sym)
        rows = [d for d in (r.get("data") or []) if d.get("tradingsymbol") in (f"{sym}-EQ", sym)]
        return rows[0]["symboltoken"] if rows else None

    def candles(tok, interval, frm, to):
        time.sleep(0.6)
        r = api.getCandleData({"exchange": "NSE", "symboltoken": tok, "interval": interval, "fromdate": frm, "todate": to})
        d = r.get("data") or []
        return len(d), (d[0][0] if d else None), r.get("message")

    tok = token("RELIANCE")
    print("RELIANCE token", tok)
    for year in (2014, 2015, 2016, 2017, 2018, 2020):
        for iv in ("ONE_MINUTE", "FIFTEEN_MINUTE"):
            n, first, msg = candles(tok, iv, f"{year}-03-02 09:15", f"{year}-03-06 15:30")
            print(f"  {iv:14s} {year}-03 week: {n:4d} bars, first {first}  ({msg})")
    for sym in ("DHFL", "JETAIRWAYS", "RCOM", "VIDEOIND"):
        time.sleep(0.6)
        t = token(sym)
        print(f"delisted/suspended {sym}: token {t}")
        if t:
            n, first, msg = candles(t, "FIFTEEN_MINUTE", "2018-03-02 09:15", "2018-03-06 15:30")
            print(f"  15-min 2018-03 week: {n} bars ({msg})")
    api.terminateSession(os.environ["ANGEL_CLIENT_CODE"])


if __name__ == "__main__":
    main()
