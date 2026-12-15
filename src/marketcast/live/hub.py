"""Trader's hub back end: live volatility forecasts for a watchlist and the market basket, updated as bars arrive.

    GET  /hub                 the page (app/static/hub.html)
    GET  /api/hub/state       everything the page draws (cheap: computed from bars already in memory)
    POST /api/hub/refresh     fetch new bars and quotes now (runs in the background; the state shows progress)
    POST /api/hub/watch       {"symbol": "TCS", "remove": false} add or remove a watchlist symbol

WHAT IS LIVE
    * 15-minute bars from Angel One, fetched for every watched stock at each bar close during market hours
      (09:15-15:30 IST, weekdays) and once at start-up; quotes (last price) every QUOTE_S seconds in market hours.
    * The HAR-RV model (live/har.py) is FIXED: fitted on targets ending <= 2025-12-31. Live data only enter as inputs.
    * "Before today" = the forecast made at the previous session's close. "Now" = the same model with today's session
      included: a nowcast while the session runs (har.py: rv_so_far + the remaining share at last night's rate), the
      realised value once it has closed.

GUARDS
    * D-50: the decision session must be in the live window (>= 2026-07-01); `assert_not_vault(..., allow_live=True)`.
    * Forecast ledger (D-50): each new state (new bar or new session) appends one record to DATA/live/ledger.jsonl,
      chained by sha256 (each record carries the previous record's hash), so forecasts are on file before outcomes.
      live/score.py scores it as outcomes arrive; the result is `live_record` in the state.
    * Internal use only (00 rule 11): ranges of movement, never buy or sell calls. The server binds to 127.0.0.1.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import threading
import time

import numpy as np
import pandas as pd

from marketcast import DATA
from marketcast.live import har
from marketcast.live.feed import Feed, live_bars, market_open, now_ist, save_live_bars
from marketcast.util import get_logger

log = get_logger("live.hub")
WATCH_PATH = DATA / "live" / "watchlist.json"
LEDGER = DATA / "live" / "ledger.jsonl"
HIST_SESSIONS = 420                 # archive sessions kept in memory per stock (x250 needs 250, plus slack)
QUOTE_S = 60
MAX_EXTRA = 20


def _ann(var_h: float, h: int) -> float:
    return float(np.sqrt(var_h * 252.0 / h))


class Hub:
    def __init__(self, feed: Feed | None = None, autostart: bool = True):
        from marketcast.data.security_master import load_master

        self.model = har.load_model()
        self.H = [int(h) for h in self.model["horizons"]]
        self.rng = self.model.get("range") or {}                         # per series; {} = the fixed 1.645 range
        self.F = np.asarray(self.model["clock"]["F"])
        self.tmap = pd.read_parquet(har.BARS / "_token_map.parquet").dropna(subset=["token"]).drop_duplicates("key")
        m = load_master().set_index("key")
        self.name = m["company_name"].to_dict()
        self.basket = {b["key"]: b["weight"] for b in self.model["basket"]}
        self.feed = feed or Feed()
        self.lock = threading.Lock()
        self.status = {"busy": None, "error": None, "bars_at": None, "quotes_at": None, "started": now_ist().isoformat(timespec="seconds")}
        self.quotes: dict[str, dict] = {}
        self._hist: dict[str, pd.DataFrame] = {}
        self._last_logged = None
        self._cache = (None, None)                  # (data stamp, state): the page polls; recompute only on new data
        self.extra = json.loads(WATCH_PATH.read_text()) if WATCH_PATH.exists() else []
        self._thread = None
        self._iv = (None, {}, None)                 # (file mtime, per-key implied vol, NIFTY implied vol)
        if autostart:
            self.start()

    # ------------------------------------------------------------------ watchlist
    def token(self, key: str) -> str | None:
        r = self.tmap[self.tmap.key == key]
        return str(r.token.iloc[0]) if len(r) else None

    def symbol(self, key: str) -> str:
        r = self.tmap[self.tmap.key == key]
        return str(r.symbol.iloc[0]) if len(r) else key

    def watch_keys(self) -> list[str]:
        return list(self.basket) + [k for k in self.extra if k not in self.basket]

    def watch(self, symbol: str, remove: bool = False) -> dict:
        s = symbol.strip().upper()
        r = self.tmap[self.tmap.symbol.str.upper() == s]
        if not len(r):
            raise ValueError(f"{symbol!r} has no Angel One token in the model panel")
        key = str(r.key.iloc[0])
        if remove:
            if key in self.basket:
                raise ValueError(f"{s} is part of the market basket and stays on the list")
            self.extra = [k for k in self.extra if k != key]
        elif key not in self.extra and key not in self.basket:
            if len(self.extra) >= MAX_EXTRA:
                raise ValueError(f"at most {MAX_EXTRA} extra symbols")
            self.extra.append(key)
        WATCH_PATH.parent.mkdir(parents=True, exist_ok=True)
        WATCH_PATH.write_text(json.dumps(self.extra))
        if not remove:
            self.refresh(keys=[key])
        return {"extra": self.extra}

    # ------------------------------------------------------------------ data
    def _archive(self, key: str) -> pd.DataFrame:
        if key not in self._hist:
            t = self.token(key)
            b = har.load_bars(t) if t else None
            if b is None or b.empty:
                self._hist[key] = pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
            else:
                b = b.assign(ts=har._naive_ist(b["ts"]))
                days = b.ts.dt.normalize().drop_duplicates().sort_values()
                self._hist[key] = b[b.ts >= days.iloc[max(0, len(days) - HIST_SESSIONS)]].reset_index(drop=True)
        return self._hist[key]

    def bars(self, key: str) -> pd.DataFrame:
        a, t = self._archive(key), self.token(key)
        lb = live_bars(t) if t else None
        if lb is None or lb.empty:
            return a
        lb = lb.assign(ts=har._naive_ist(lb["ts"]))
        return pd.concat([a, lb], ignore_index=True).drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)

    def refresh(self, keys: list[str] | None = None, quotes_only: bool = False) -> None:
        """Fetch bars (and quotes) in a background thread; returns at once."""
        if self.status["busy"]:
            return
        threading.Thread(target=self._refresh, args=(keys, quotes_only), daemon=True).start()

    def _refresh(self, keys, quotes_only):
        keys = keys or self.watch_keys()
        try:
            failed = []
            if not quotes_only:
                today = now_ist().date()
                for i, k in enumerate(keys):
                    self.status["busy"] = f"fetching bars {i + 1} of {len(keys)}"
                    t = self.token(k)
                    if not t:
                        continue
                    b = self.bars(k)
                    last = pd.Timestamp(b.ts.max()).date() if len(b) else today - dt.timedelta(days=7)
                    frm = min(last, today)                                   # refetch the last day: a forming bar is replaced
                    try:
                        new = self.feed.candles(t, frm, today)
                    except ConnectionError as e:                             # one stock failing does not stop the others
                        failed.append(self.symbol(k))
                        log.warning("bars for %s: %s", self.symbol(k), e)
                        continue
                    if len(new):
                        save_live_bars(t, new)
                self.status["bars_at"] = now_ist().isoformat(timespec="seconds")
            self.status["busy"] = "fetching quotes"
            toks = [t for t in (self.token(k) for k in self.watch_keys()) if t]
            self.quotes = self.feed.quotes(toks)
            self.status["quotes_at"] = now_ist().isoformat(timespec="seconds")
            self.status["error"] = (f"bars not updated for {len(failed)} stocks ({', '.join(failed[:5])}{', ...' if len(failed) > 5 else ''})"
                                    if failed else None)
        except Exception as e:                                                # shown on the page; the loop keeps going
            log.warning("refresh failed: %s", e)
            self.status["error"] = str(e)
        finally:
            self.status["busy"] = None

    def start(self):
        if self._thread:
            return

        def loop():
            self._refresh(None, False)
            next_bars, next_q = self._next_bar_time(), time.time() + QUOTE_S
            while True:
                time.sleep(5)
                if not market_open() or self.status["busy"]:
                    continue
                if now_ist() >= next_bars:
                    self._refresh(None, False)
                    next_bars, next_q = self._next_bar_time(), time.time() + QUOTE_S
                elif time.time() >= next_q:
                    self._refresh(None, True)
                    next_q = time.time() + QUOTE_S

        self._thread = threading.Thread(target=loop, daemon=True, name="hub-refresh")
        self._thread.start()

    @staticmethod
    def _next_bar_time() -> dt.datetime:
        """One minute after the next 15-minute bar closes (bars start at :15, :30, :45, :00)."""
        t = now_ist()
        m = (t.minute // 15 + 1) * 15
        return t.replace(minute=0, second=0, microsecond=0) + dt.timedelta(minutes=m + 1)

    # ------------------------------------------------------------------ forecasts
    def implied(self) -> tuple[dict, pd.Series | None]:
        """Implied volatility from the F&O bhavcopy (data/derivatives.py, refreshed nightly); reloaded when the file changes."""
        p = har.PROCESSED / "fo_features" / "stocks.parquet"
        try:
            mt = p.stat().st_mtime
            if self._iv[0] != mt:
                self._iv = (mt, *har.load_iv())
        except Exception as e:                                               # no IV: every forecast uses the HAR fallback
            log.warning("implied volatility not loaded: %s", e)
        return self._iv[1], self._iv[2]

    def _k(self, rng: dict, f: pd.Series) -> dict[int, float]:
        """Range multiplier per horizon from the confidence inputs at one session (fixed 1.645 without a range model)."""
        out = {}
        for h in self.H:
            rm = (rng or {}).get(str(h))
            if not rm:
                out[h] = har.Z90
                continue
            c = [f.get("vov"), f.get("surp"), f.get("s_jump"), f.get("s_gap")]
            if rm.get("liq_median") is not None:
                c.append(f.get("liq_raw", np.nan) - rm["liq_median"])
            c += [f.get(e, np.nan) for e in rm.get("extra", [])]                 # market mood inputs (MOOD-R), same order as har._conf
            c = np.asarray(c, float)
            out[h] = float(har.range_k(rm, c[None, :])[0]) if np.all(np.isfinite(c)) else float(np.exp(rm["coef_const"]))
        return out

    def _confidence(self, rng: dict, k1: float) -> str | None:
        rm = (rng or {}).get(str(self.H[0]))
        if not rm:
            return None
        return "high" if k1 < rm["k_t1"] else "low" if k1 > rm["k_t2"] else "normal"

    def _series(self, bars: pd.DataFrame, model: dict, quote: dict | None, rng: dict | None = None,
                iv: pd.Series | None = None, miv: pd.Series | None = None, trial: dict | None = None,
                mkt: pd.DataFrame | None = None) -> dict | None:
        """One series' forecasts. `mkt`: the market's mood by date (har.mood of the basket, today's nowcast included);
        None for the basket itself, which computes its own from its bars."""
        d = har.daily(bars)
        if len(d) < 30:
            return None
        today = pd.Timestamp(now_ist().date())
        last_day = d.index[-1]
        b_last = bars[bars.ts.dt.normalize() == last_day]
        slot = int(har.slot_of(b_last.ts).max()) if len(b_last) else len(self.F) - 1
        partial = bool(last_day == today and market_open() and slot < len(self.F) - 1)
        f_done = float(self.F[slot]) if partial else 1.0
        # forecast made at the previous close ("before today")
        cols = model[str(self.H[0])].get("cols", har.BASE_COLS)              # HAR / HAR-X / +IV, as the fit decided
        row = lambda f_: f_.iloc[[-1]]
        own = mkt is None
        fp = har.features(d.iloc[:-1], iv, miv, har.mood(d.iloc[:-1]) if own else mkt)
        kp = self._k(rng, fp.iloc[-1])                                         # range multipliers held overnight
        prev = {h: float(har.predict_frame(model[str(h)], row(fp), h)[0]) for h in self.H}
        rv_now = float(d.rv.iloc[-1] + (1.0 - f_done) * prev[1]) if partial else float(d.rv.iloc[-1])
        d2 = d.copy()
        if partial:                                    # the rest of the day is expected at last night's rate, half of it falls
            rem = (1.0 - f_done) * prev[1]
            d2.loc[d2.index[-1], "rv"] = rv_now
            d2.loc[d2.index[-1], "neg"] = float(d.neg.iloc[-1]) + 0.5 * rem
        mood_now = har.mood(d2) if own else mkt
        fa = har.features(d2, iv, miv, mood_now)
        fn = fa.iloc[-1]
        kn = self._k(rng, fn)
        now = {h: float(har.predict_frame(model[str(h)], row(fa), h)[0]) for h in self.H}
        ivc = [c for c in cols if c in ("iv", "miv")]
        iv_used = bool(ivc) and bool(np.all(np.isfinite(row(fa).reindex(columns=cols).to_numpy(float))))
        now_trial = None                                                 # live trial (score.py): only with its own inputs
        if trial and np.all(np.isfinite(row(fa).reindex(columns=trial[str(self.H[0])]["cols"]).to_numpy(float))):
            now_trial = {str(h): _ann(float(har.predict_frame(trial[str(h)], row(fa), h)[0]), h) for h in self.H}
        iv_col = "iv" if "iv" in ivc else "miv" if ivc else None
        iv_ann = float(np.sqrt(np.exp(fn[iv_col]) * 252)) if iv_col and iv_col in fn and np.isfinite(fn[iv_col]) else None
        # Reference price. Angel One quotes measure against NSE's OFFICIAL previous close (an average of the last 30
        # minutes), which is what a trader's app shows; the last 15-minute bar's close differs a little. With a quote for
        # today, the headline move and today's path both use the official close; without one, the bars alone.
        prev_close = float(d.close.iloc[-2])
        last = float(d.close.iloc[-1])
        if quote and last_day == today and quote.get("prev_close"):
            prev_close, last = float(quote["prev_close"]), float(quote["ltp"])
        move = float(np.log(last / prev_close))
        s1 = float(np.sqrt(prev[1]))
        # today's path: cumulative move from the previous close at each bar end, and the range expected by then
        lc = np.log(b_last.close.to_numpy(float) / prev_close) if len(b_last) else np.array([])
        sl = har.slot_of(b_last.ts) if len(b_last) else np.array([], dtype=int)
        path = [{"slot": har.SLOTS[int(s)], "move": float(m), "band": float(kp[1] * np.sqrt(prev[1] * self.F[int(s)]))} for s, m in zip(sl, lc)]
        mood = None
        if own and np.isfinite(fn.get("m_rv", np.nan)):
            mood = {"rel": float(fn["m_rel"]), "drift": float(fn["m_dn"] + fn["m_up"]), "vol_ann": float(np.sqrt(np.exp(fn["m_rv"]) * 252)),
                    "used": bool(set(har.MOOD) <= set(cols)), "used_range": bool(any((rng or {}).get(str(h), {}).get("extra") for h in self.H))}
        return {"_mood": mood_now if own else None, "mood": mood, "session": str(last_day.date()), "partial": partial, "share_done": f_done, "last": last, "prev_close": prev_close,
                "move": move, "band_today": kp[1] * s1, "k_today": kp[1], "z": move / s1 if s1 > 0 else None, "surprise": abs(move) > kp[1] * s1,
                "confidence": self._confidence(rng, kn[1]), "confidence_today": self._confidence(rng, kp[1]),
                "k_now": {str(h): v for h, v in kn.items()},
                "iv_used": iv_used, "iv_ann": iv_ann, "now_trial": now_trial,
                "vol_today_ann": float(np.sqrt(rv_now * 252)), "vol_fc_today_ann": float(np.sqrt(prev[1] * 252)),
                "prev": {str(h): _ann(v, h) for h, v in prev.items()}, "now": {str(h): _ann(v, h) for h, v in now.items()},
                "band_now": {str(h): float(kn[h] * np.sqrt(v)) for h, v in now.items()}, "path": path,
                "history": [{"d": str(i.date()), "rv_ann": float(np.sqrt(v * 252))} for i, v in d.rv.iloc[-120:].items()]}

    def state(self) -> dict:
        from marketcast.eval.folds import assert_not_vault

        stamp = (self.status["bars_at"], self.status["quotes_at"], tuple(self.extra), market_open(), now_ist().date())
        if self._cache[0] == stamp:
            st = self._cache[1]
            return {**st, "status": {**self.status, "market_open": market_open(), "ist": now_ist().isoformat(timespec="seconds")}}
        with self.lock:
            keys = self.watch_keys()
            bars = {k: self.bars(k) for k in keys}
            ivs, nifty = self.implied()
            # the market first: its mood over the past week (today's nowcast included) is an input to every stock
            mb = har.basket_bars({k: bars[k] for k in self.basket if not bars[k].empty}, self.basket)
            market = self._series(mb, self.model["market"], None, self.rng.get("market"), None, nifty) if len(mb) else None
            mkt = market.pop("_mood") if market else None
            mkt = mkt if mkt is not None else pd.DataFrame(columns=har.MOOD, dtype=float)
            stocks = []
            for k in keys:
                if bars[k].empty:
                    continue
                s = self._series(bars[k], self.model["stock"], self.quotes.get(self.token(k) or ""), self.rng.get("stock"), ivs.get(k), nifty,
                                 self.model.get("trial_stock"), mkt)
                if s:
                    s.pop("_mood", None)
                    stocks.append({"key": k, "symbol": self.symbol(k), "name": self.name.get(k, ""), "basket": k in self.basket,
                                   "weight": self.basket.get(k), **s})
            if market:
                q = [(self.basket[s["key"]], s["move"]) for s in stocks if s["basket"] and s["session"] == market["session"]]
                if q and self.quotes:                                         # live basket move from quotes between bars
                    w = np.array([a for a, _ in q])
                    market["move"] = float(np.log1p(np.sum(w * np.expm1([m for _, m in q])) / w.sum()))
                    market["z"] = market["move"] / (market["band_today"] / market["k_today"])
                    market["surprise"] = abs(market["move"]) > market["band_today"]
                    # and today's path on the same (official close) footing: weighted simple moves of the stocks at each bar
                    by_slot: dict[str, list] = {}
                    for s in stocks:
                        if s["basket"] and s["session"] == market["session"]:
                            for p in s["path"]:
                                by_slot.setdefault(p["slot"], []).append((self.basket[s["key"]], p["move"]))
                    bands = {p["slot"]: p["band"] for p in market["path"]}
                    market["path"] = [{"slot": sl, "band": bands.get(sl, market["band_today"]),
                                       "move": float(np.log1p(sum(a * np.expm1(m) for a, m in v) / sum(a for a, _ in v)))}
                                      for sl, v in sorted(by_slot.items()) if sl in bands]
            as_of = market["session"] if market else None
            from marketcast.live.score import read_ledger, score, trial

            recs, dailies = read_ledger(LEDGER), {k: har.daily(bars[k]) for k in keys if not bars[k].empty}
            record = score(recs, dailies, har.daily(mb) if len(mb) else None, self.H)
            record["trial_iv"] = trial(recs, dailies, self.H)
            if as_of:
                assert_not_vault(pd.DatetimeIndex([as_of]), allow_live=True, who="hub")
            out = {"status": {**self.status, "market_open": market_open(), "ist": now_ist().isoformat(timespec="seconds")},
                   "as_of": as_of, "market": market, "stocks": stocks, "horizons": self.H,
                   "live_record": record,
                   "model": {"created_utc": self.model["created_utc"], "spec": self.model.get("spec", "HAR"), "decision": self.model.get("decision"),
                             "iv_stock": self.model.get("iv_stock", False), "iv_market": self.model.get("iv_market", False),
                             "iv_decision": self.model.get("iv_decision"), "eval_iv": self.model.get("eval_iv"),
                             "mood_stock": self.model.get("mood_stock", False), "mood_market": self.model.get("mood_market", False),
                             "mood_range_stock": self.model.get("mood_range_stock", False), "mood_range_market": self.model.get("mood_range_market", False),
                             "eval_mood": self.model.get("eval_mood"),
                             "range_spec": self.model.get("range_spec", "fixed"), "market_range": self.model.get("market_range", "fixed"), "range_decision": self.model.get("range_decision"),
                             "eval_range_stock": self.model.get("eval_range_stock"), "target_end": self.model["target_end"],
                             "n_stocks": self.model["n_stocks"], "clock_F": [float(v) for v in self.F], "eval_stock": self.model["eval_stock"], "eval_market": self.model["eval_market"]}}
            self._ledger(out)
            self._cache = (stamp, out)
            return out

    def _ledger(self, st: dict) -> None:
        """Append one hash-chained record when the data behind the forecast changed (new bar, new session)."""
        if not st["market"]:
            return
        stamp = (st["as_of"], len(st["market"]["path"]), st["status"]["bars_at"])
        if stamp == self._last_logged:
            return
        prev_hash = "0" * 64
        if LEDGER.exists():
            lines = LEDGER.read_text(encoding="utf-8").strip().splitlines()
            if lines:
                prev_hash = json.loads(lines[-1])["hash"]
        rec = {"issued_ist": st["status"]["ist"], "as_of": st["as_of"], "partial": st["market"]["partial"],
               "share_done": round(st["market"]["share_done"], 4), "model": st["model"]["created_utc"],
               "market": st["market"]["now"], "stocks": {s["key"]: s["now"] for s in st["stocks"]},
               "market_k": st["market"].get("k_now"), "stocks_k": {s["key"]: s.get("k_now") for s in st["stocks"]},
               "stocks_iv": {s["key"]: s["now_trial"] for s in st["stocks"] if s.get("now_trial")}, "prev_hash": prev_hash}
        rec["hash"] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        self._last_logged = stamp
