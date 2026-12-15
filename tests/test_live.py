"""Trader's hub: the intraday HAR model (live/har.py) and the forecast ledger (live/hub.py)."""
import json

import numpy as np
import pandas as pd
import pytest

from marketcast.live import har


def _bars(days=40, seed=0, vol=0.004, start="2025-10-01"):
    """Synthetic 15-minute bars, 25 per session, IST naive."""
    rng = np.random.default_rng(seed)
    rows, px = [], 100.0
    for d in pd.bdate_range(start, periods=days):
        px *= np.exp(rng.normal(0, vol))                                     # overnight gap
        for k in range(25):
            o = px
            px *= np.exp(rng.normal(0, vol))
            rows.append({"ts": d + pd.Timedelta(minutes=555 + 15 * k), "open": o, "high": max(o, px), "low": min(o, px), "close": px, "volume": 100})
    return pd.DataFrame(rows)


def test_daily_rv_is_gap_plus_intraday_squares():
    b = _bars(3)
    d = har.daily(b)
    assert len(d) == 3
    day2 = b[b.ts.dt.normalize() == d.index[1]]
    lc, lo = np.log(day2.close.to_numpy()), np.log(day2.open.to_numpy())
    r = np.r_[lc[0] - lo[0], np.diff(lc)]
    gap = lo[0] - np.log(b[b.ts.dt.normalize() == d.index[0]].close.iloc[-1])
    assert d.rv.iloc[1] == pytest.approx((r ** 2).sum() + gap ** 2)
    assert d.ret.iloc[1] == pytest.approx(lc[-1] - np.log(b[b.ts.dt.normalize() == d.index[0]].close.iloc[-1]))


def test_corporate_action_gap_is_dropped():
    b = _bars(3)
    b.loc[b.ts.dt.normalize() == b.ts.dt.normalize().iloc[-1], ["open", "high", "low", "close"]] *= 0.5   # a 1:2 split overnight
    d = har.daily(b)
    assert d.gap2.iloc[-1] == 0.0 and np.isnan(d.ret.iloc[-1])


def test_bars_at_or_after_the_close_are_ignored():
    b = _bars(2)
    extra = b.iloc[[-1]].assign(ts=b.ts.iloc[-1].normalize() + pd.Timedelta(hours=15, minutes=30), close=b.close.iloc[-1] * 1.2)
    assert har.daily(pd.concat([b, extra])).rv.iloc[-1] == pytest.approx(har.daily(b).rv.iloc[-1])


def test_clock_is_a_rising_share_ending_at_one():
    F = har.clock([_bars(30, s) for s in range(3)])
    assert len(F) == 25 and F[-1] == pytest.approx(1.0) and all(np.diff(F) >= 0) and 0 < F[0] < 1


def test_targets_look_forward_and_features_look_back():
    rv = pd.Series(np.arange(1, 31, dtype=float), index=pd.bdate_range("2025-01-01", periods=30))
    t, f = har.targets(rv), har.features(rv)
    assert np.exp(t["y1"].iloc[0]) == pytest.approx(2.0)                      # the NEXT session
    assert np.exp(t["y3"].iloc[0]) == pytest.approx(3.0)                      # mean of sessions 2..4
    assert t["end3"].iloc[0] == rv.index[3]
    assert np.exp(f["x5"].iloc[9]) == pytest.approx(np.mean(np.arange(6, 11)))  # sessions 6..10, nothing after


def test_fit_respects_the_target_end():
    frames = [har.design(har.daily(_bars(300, s, start="2024-06-03"))) for s in range(2)]   # x250 needs ~250 sessions
    end = frames[0].index[270]
    a = har.fit_h(frames, 1, end)
    b = har.fit_h(frames, 1, frames[0].index[-1])
    assert a["n"] < b["n"] and len(a["coef"]) == 1 + len(har.LAGS)


def test_predict_var_scales_with_horizon_and_level():
    m = {"coef": [0.0, 1.0, 0.0, 0.0, 0.0], "s2": 0.0}
    x = np.array([[np.log(1e-4), 0, 0, 0]])
    assert har.predict_var(m, x, 1)[0] == pytest.approx(1e-4)
    assert har.predict_var(m, x, 20)[0] == pytest.approx(20e-4)


def test_ledger_chains_hashes(tmp_path, monkeypatch):
    from marketcast.live import hub as H

    monkeypatch.setattr(H, "LEDGER", tmp_path / "ledger.jsonl")
    h = H.Hub.__new__(H.Hub)
    h._last_logged = None

    def st(n, bars_at):
        return {"as_of": "2026-12-08", "status": {"ist": "t", "bars_at": bars_at},
                "market": {"partial": True, "share_done": 0.5, "path": [0] * n, "now": {"1": 0.1}},
                "stocks": [{"key": "K", "now": {"1": 0.2}}], "model": {"created_utc": "m"}}

    h._ledger(st(3, "a"))
    h._ledger(st(3, "a"))                                                      # same data: not logged twice
    h._ledger(st(4, "b"))
    recs = [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert len(recs) == 2 and recs[0]["prev_hash"] == "0" * 64 and recs[1]["prev_hash"] == recs[0]["hash"]
    import hashlib
    body = {k: v for k, v in recs[1].items() if k != "hash"}
    assert hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() == recs[1]["hash"]


def test_live_window_guard():
    from marketcast.eval.folds import assert_not_vault

    assert_not_vault(pd.DatetimeIndex(["2026-12-08"]), allow_live=True, who="hub")
    with pytest.raises(PermissionError):
        assert_not_vault(pd.DatetimeIndex(["2026-03-02"]), allow_live=True, who="hub")


def test_daily_components_neg_bipower_jump():
    b = _bars(3, seed=2)
    d = har.daily(b)
    day = b[b.ts.dt.normalize() == d.index[1]]
    prev_close = np.log(b[b.ts.dt.normalize() == d.index[0]].close.iloc[-1])
    lc, lo = np.log(day.close.to_numpy()), np.log(day.open.to_numpy())
    r = np.r_[lc[0] - lo[0], np.diff(lc)]
    gap = lo[0] - prev_close
    neg = (r[r < 0] ** 2).sum() + (gap ** 2 if gap < 0 else 0.0)
    bv = np.pi / 2 * (np.abs(r[1:]) * np.abs(r[:-1])).sum() * len(r) / (len(r) - 1)
    assert d.neg.iloc[1] == pytest.approx(neg)
    assert d.bv.iloc[1] == pytest.approx(bv)
    assert d.jump.iloc[1] == pytest.approx(max(d.rvi.iloc[1] - bv, 0.0))


def test_one_big_bar_shows_up_as_a_jump():
    b = _bars(3, seed=3, vol=0.001)
    last = b.ts.dt.normalize() == b.ts.dt.normalize().iloc[-1]
    b.loc[b.index[last][12:], ["close"]] *= 1.03                              # one +3 % bar at midday, prices stay there
    b.loc[b.index[last][13:], ["open"]] *= 1.03
    d = har.daily(b)
    assert d.jump.iloc[-1] / d.rv.iloc[-1] > 0.5 > d.jump.iloc[-2] / d.rv.iloc[-2]


def test_harx_features_from_a_daily_frame():
    d = har.daily(_bars(40, seed=4))
    f = har.features(d)
    assert set(har.X_COLS) <= set(f.columns)
    assert (f.lev1.dropna() <= 0).all() and (f.s_jump.dropna() >= 0).all()
    assert list(har.features(d.rv).columns) == har.BASE_COLS                      # a bare rv series gives plain HAR inputs


def test_adoption_rule_needs_all_three_parts():
    idx = pd.bdate_range("2024-01-01", periods=300)
    rng = np.random.default_rng(0)
    base = {h: pd.Series(0.5 + rng.normal(0, 0.05, 300), index=idx) for h in har.HORIZONS}
    better = {h: base[h] - 0.05 for h in har.HORIZONS}                         # clearly lower loss every day
    ev = lambda q, c: pd.DataFrame({"h": list(har.HORIZONS), "qlike_har": q, "cover90_har": c})
    e_b = ev([0.5] * 6, [0.90] * 6)
    d = har.decide(e_b, ev([0.45] * 6, [0.90] * 6), base, better)
    assert d["a"] and d["b"] and d["c"] and d["adopt"]
    d = har.decide(e_b, ev([0.45] * 6, [0.80] * 6), base, better)               # better loss but coverage 10 points off
    assert not d["c"] and not d["adopt"]
    d = har.decide(e_b, ev([0.51] * 6, [0.90] * 6), base, base)                 # no gain
    assert not d["adopt"]


def test_ledger_scoring_uses_closing_forecast_and_waits_for_outcomes():
    from marketcast.live import score as S

    d = har.daily(_bars(30, seed=5))
    as_of = d.index[25]
    vol = {"1": 0.2, "7": 0.2}
    recs = [{"as_of": str(as_of.date()), "partial": True, "market": {"1": 9.9, "7": 9.9}, "stocks": {"K": {"1": 9.9, "7": 9.9}}},
            {"as_of": str(as_of.date()), "partial": False, "market": vol, "stocks": {"K": vol}}]
    out = S.score(recs, {"K": d}, d, (1, 7))
    assert out["decision_sessions"] == 1 and out["scored"] == 2 and out["pending"] == 2     # 4 sessions after as_of: h7 waits
    row = [r for r in out["summary"] if r["series"] == "stock"][0]
    y, f = d.rv.iloc[26], 0.2 ** 2 / 252
    assert row["h"] == 1 and row["qlike"] == pytest.approx(y / f - np.log(y / f) - 1)       # the closing record, not 9.9


def test_interval_score_rewards_narrow_and_punishes_misses():
    s = har.interval_score(np.array([0.5, 2.0]), np.array([1.0, 1.0]))
    assert s[0] == pytest.approx(2.0) and s[1] == pytest.approx(2.0 + 20 * 1.0)


def test_range_k_falls_back_to_the_fixed_multiplier():
    assert har.range_k({}, np.zeros((3, 4))) == pytest.approx(np.full(3, har.Z90))


def _range_frame(n=6000, seed=0):
    """Synthetic decision rows where moves are truly bigger when vov is high: the range model must learn that."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    vov = rng.uniform(0, 1, n)
    f = pd.DataFrame({c: np.log(1e-4) for c in har.BASE_COLS}, index=idx)
    f["vov"], f["surp"], f["s_jump"], f["s_gap"] = vov, rng.uniform(0, 1, n), 0.0, 0.0
    f["liq_raw"] = rng.normal(10, 1, n)
    f["r1"] = rng.normal(0, 1, n) * 0.01 * (0.6 + vov)                                # sigma 1 % scaled by 0.6..1.6
    f["end1"] = pd.Series(idx, index=idx).shift(-1)
    return f.dropna()


def test_fit_range_learns_that_unstable_volatility_needs_a_wider_range():
    f = _range_frame()
    fits = {"coef": [0.0, 1.0, 0.0, 0.0, 0.0], "s2": 0.0}                           # sigma = 1 %
    rm = har.fit_range([f], 1, f.index[-1], fits, har.BASE_COLS, liq=True)
    assert rm["coef"][1] > 0.5 and abs(rm["coef"][2]) < 0.2                           # vov matters, surp (pure noise) does not
    k = har.range_k(rm, har._conf(f, rm["liq_median"]))
    inside = np.abs(f.r1.to_numpy()) <= k * 0.01
    assert 0.88 < inside.mean() < 0.92
    hi = f.vov.to_numpy() > 0.66
    assert 0.85 < inside[hi].mean() < 0.95 and k[hi].mean() > k[~hi].mean()


def test_range_rule_rejects_bad_low_confidence_coverage():
    idx = pd.bdate_range("2024-01-01", periods=300)
    rng = np.random.default_rng(1)
    base = pd.Series(1.0 + rng.normal(0, 0.05, 300), index=idx)
    losses = {h: (base - 0.1, base) for h in har.HORIZONS}
    ev = lambda low: pd.DataFrame({"h": list(har.HORIZONS), "is_fixed": [1.0] * 6, "is_adaptive": [0.9] * 6, "cover_adaptive": [0.90] * 6,
                                   "cover_high_conf": [0.9] * 6, "cover_mid_conf": [0.9] * 6, "cover_low_conf": [low] * 6})
    assert har.decide_ranges(ev(0.90), losses)["adopt"]
    d = har.decide_ranges(ev(0.84), losses)
    assert not d["d"] and not d["adopt"]


def test_scoring_uses_the_range_that_was_shown():
    from marketcast.live import score as S

    d = har.daily(_bars(30, seed=6))
    as_of = d.index[25]
    vol = {"1": 0.2}
    r = abs(float(d.ret.iloc[26]))
    sig = np.sqrt(0.2 ** 2 / 252)
    k_in, k_out = (r / sig) * 1.01, (r / sig) * 0.99                                  # just wide enough / just too narrow
    rec = lambda k: [{"as_of": str(as_of.date()), "partial": False, "market": vol, "stocks": {}, "market_k": {"1": k}, "stocks_k": {}}]
    assert S.score(rec(k_in), {}, d, (1,))["summary"][0]["inside"] == 1.0
    assert S.score(rec(k_out), {}, d, (1,))["summary"][0]["inside"] == 0.0


def test_implied_vol_input_is_lagged_filled_and_bounded():
    days = pd.bdate_range("2025-01-01", periods=12)
    iv = pd.Series([0.30, 0.31, np.nan, 0.33, 3.0, 0.35, 0.36, 0.37, 0.38, 0.39], index=days[:10]).dropna()
    lag, same = har.iv_input(iv, days)
    np.testing.assert_allclose(same.iloc[0], np.log(0.30 ** 2 / 252))
    assert np.isnan(lag.iloc[0])                                     # nothing before the first session
    np.testing.assert_allclose(lag.iloc[1], same.iloc[0])            # previous close only
    np.testing.assert_allclose(same.iloc[2], same.iloc[1])           # a missing day is filled from the last value
    np.testing.assert_allclose(same.iloc[4], same.iloc[3])           # 300 % a year counts as missing, then filled
    np.testing.assert_allclose(same.iloc[11], same.iloc[9])          # filled at most IV_FFILL sessions past the data
    lag0, same0 = har.iv_input(None, days)
    assert lag0.isna().all() and same0.isna().all()


def test_iv_fill_stops_after_the_limit():
    days = pd.bdate_range("2025-01-01", periods=10)
    lag, same = har.iv_input(pd.Series([0.3], index=days[:1]), days)
    assert same.iloc[har.IV_FFILL].round(8) == round(float(np.log(0.09 / 252)), 8)
    assert np.isnan(same.iloc[har.IV_FFILL + 1])


def test_predict_frame_falls_back_where_iv_is_missing():
    base = {"coef": [-9.0, 0.5, 0.1, 0.1, 0.1], "s2": 0.2, "cols": har.BASE_COLS}
    iv = har.with_fallback({"coef": [-9.0, 0.3, 0.1, 0.1, 0.1, 0.4, 0.0], "s2": 0.1, "cols": har.BASE_COLS + har.IV_STOCK}, base)
    g = pd.DataFrame({"x1": [-9.0, -9.0], "x5": [-9.0, -9.0], "x22": [-9.0, -9.0], "x250": [-9.0, -9.0],
                      "iv": [-8.0, np.nan], "miv": [-9.0, -9.0]})
    v = har.predict_frame(iv, g, 1)
    np.testing.assert_allclose(v[1], har.predict_var(base, g[har.BASE_COLS].to_numpy()[1:], 1)[0])
    np.testing.assert_allclose(v[0], har.predict_var(iv, g[iv["cols"]].to_numpy()[:1], 1)[0])
    assert har.req_cols(iv) == har.BASE_COLS
    v2 = har.predict_frame(iv, g.drop(columns=["iv", "miv"]), 1)          # no iv column at all: all fallback
    np.testing.assert_allclose(v2, har.predict_var(base, g[har.BASE_COLS].to_numpy(), 1))


def test_har_iv_is_scored_on_the_same_rows_as_har():
    rng = np.random.default_rng(3)
    frames = []
    for s in range(4):
        b = _bars(days=320, seed=s, start="2023-01-02")
        d = har.daily(b)
        iv = pd.Series(np.sqrt(d.rv.rolling(5, min_periods=1).mean() * 252).to_numpy() * rng.uniform(0.9, 1.1, len(d)), index=d.index)
        if s == 0:
            iv = iv.iloc[:0]                                             # one stock without options
        frames.append(har.design(d, iv, iv))
    eval_split, end = har.EVAL_SPLIT, har.TARGET_END
    try:
        har.EVAL_SPLIT, har.TARGET_END = d.index[200], d.index[-1]
        base = {h: har.fit_h(frames, h, har.EVAL_SPLIT) for h in har.HORIZONS}
        ivm = {h: har.with_fallback(har.fit_h(frames, h, har.EVAL_SPLIT, cols=har.BASE_COLS + har.IV_STOCK), base[h]) for h in har.HORIZONS}
        e0, e1 = har.evaluate(frames, base), har.evaluate(frames, ivm, har.BASE_COLS + har.IV_STOCK)
    finally:
        har.EVAL_SPLIT, har.TARGET_END = eval_split, end
    assert (e0.n == e1.n).all()
    assert (e1.share_own < 1).all() and (e1.share_own > 0.5).all()


def test_trial_scores_har_and_har_iv_on_the_same_rows():
    from marketcast.live import score as S

    d = har.daily(_bars(30, seed=7))
    dates = [str(x.date()) for x in d.index[20:26]]
    recs = [{"as_of": a, "partial": False, "market": {"1": 0.2}, "stocks": {"A": {"1": 0.2}, "B": {"1": 0.2}},
             "stocks_k": {}, "stocks_iv": {"A": {"1": 0.25}}} for a in dates]          # B has no option-based forecast
    assert S.trial([{**r, "stocks_iv": {}} for r in recs], {"A": d, "B": d}, (1,)) is None
    out = S.trial(recs, {"A": d, "B": d}, (1,))
    row = out["summary"][0]
    assert out["first"] == dates[0] and row["n"] == len(dates) and row["sessions"] == len(dates)   # A only, every session
    y = d.rv.iloc[21:27].to_numpy()
    q = lambda v: float(np.mean(y / (v ** 2 / 252) - np.log(y / (v ** 2 / 252)) - 1))
    assert row["qlike_har"] == pytest.approx(q(0.2)) and row["qlike_iv"] == pytest.approx(q(0.25))
    assert not out["decided"] and out["verdict"] is None                       # far from the decision point


def test_trial_decides_once_enough_sessions_have_scored():
    from marketcast.live import score as S

    d = har.daily(_bars(120, seed=8))
    true = np.sqrt(d.rv.mean() * 252)
    recs = [{"as_of": str(x.date()), "partial": False, "market": {}, "stocks": {"A": {"1": float(true * 2.5), "20": float(true * 2.5)}},
             "stocks_k": {}, "stocks_iv": {"A": {"1": float(true), "20": float(true)}}} for x in d.index[:-20]]
    old = S.TRIAL_SESSIONS
    try:
        S.TRIAL_SESSIONS = 60
        out = S.trial(recs, {"A": d}, (1, 20))
    finally:
        S.TRIAL_SESSIONS = old
    assert out["sessions_at_decision_h"] >= 60 and out["decided"]
    assert out["verdict"]["a"] is False                                        # 2 of 2 lower, but 5 lower horizons are needed


def _mood_daily(n=60, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"rv": np.exp(rng.normal(np.log(1e-4), 0.3, n)), "ret": rng.normal(0, 0.01, n)}, index=idx)


def test_mood_weights_the_last_week_toward_today():
    md = _mood_daily()
    m = har.mood(md)
    t = 40
    w = np.arange(1, 6) / 15.0
    m22 = md.rv.iloc[t - 21:t + 1].mean()
    assert m.m_rv.iloc[t] == pytest.approx(np.log(md.rv.iloc[t - 4:t + 1].to_numpy() @ w))
    assert m.m_rel.iloc[t] == pytest.approx(m.m_rv.iloc[t] - np.log(m22))
    drift = (md.ret.iloc[t - 4:t + 1].to_numpy() @ w) / np.sqrt(m22)
    assert m.m_dn.iloc[t] + m.m_up.iloc[t] == pytest.approx(drift)
    assert m.m_dn.iloc[t] <= 0 <= m.m_up.iloc[t] and min(abs(m.m_dn.iloc[t]), m.m_up.iloc[t]) == 0
    assert m.m_rv.iloc[:4].isna().all()                                                # needs five sessions


def test_mood_today_counts_five_times_a_week_ago():
    md = _mood_daily()
    t = 40
    a, b = md.copy(), md.copy()
    a.iloc[t, a.columns.get_loc("ret")] += 0.01                                       # the same shock today ...
    b.iloc[t - 4, b.columns.get_loc("ret")] += 0.01                                   # ... or a week ago
    base = har.mood(md)
    da = (har.mood(a).m_dn + har.mood(a).m_up - base.m_dn - base.m_up).iloc[t]
    db = (har.mood(b).m_dn + har.mood(b).m_up - base.m_dn - base.m_up).iloc[t]
    assert da == pytest.approx(5 * db)


def test_mood_never_looks_ahead():
    md = _mood_daily()
    cut = har.mood(md.iloc[:40])
    full = har.mood(md)
    pd.testing.assert_frame_equal(cut, full.iloc[:40])


def test_stock_features_take_the_market_mood_by_date():
    md = _mood_daily()
    m = har.mood(md)
    stock = _mood_daily(seed=8).iloc[10:50]                                            # a stock with a shorter history
    f = har.features(stock, mkt=m)
    pd.testing.assert_series_equal(f.m_rel, m.m_rel.reindex(stock.index), check_names=False)


def test_range_inputs_with_mood_keep_the_hub_order():
    g = pd.DataFrame({"vov": [0.1], "surp": [0.2], "s_jump": [0.3], "s_gap": [0.4], "liq_raw": [10.5],
                      "m_rel": [0.6], "m_dn": [-0.7], "m_up": [0.0]})
    c = har._conf(g, 10.0, har.MOOD_R)
    assert c.tolist() == [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -0.7, 0.0]]


def test_mood_range_rule_needs_dm_for_stocks_only():
    idx = pd.bdate_range("2024-01-01", periods=300)
    rng = np.random.default_rng(2)
    base = pd.Series(1.0 + rng.normal(0, 0.3, 300), index=idx)
    noise = pd.Series(rng.normal(0, 0.3, 300), index=idx)
    losses = {h: (base - 0.001 + noise, base) for h in har.HORIZONS}                 # a tiny, noisy gain: not significant
    ev = pd.DataFrame({"h": list(har.HORIZONS), "is_base": [1.0] * 6, "is_mood": [0.999] * 6, "cover_mood": [0.90] * 6})
    assert not har.decide_mood_range(ev, losses, gate_dm=True)["adopt"]
    assert har.decide_mood_range(ev, losses, gate_dm=False)["adopt"]
