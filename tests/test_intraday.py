"""Acceptance tests for the intraday daily summaries (D-45, data/intraday.py), written before the code."""
import numpy as np
import pandas as pd

from marketcast.data.intraday import FEATS, N_INTRA, daily_proxy, day_stats, intraday_chars, rolling_features

SLOTS = pd.date_range("09:15", "15:15", freq="15min").time            # 25 bars a day, as Angel One serves them


def _bars(days, rng, vol=0.002, volume=1000.0):
    rows, last = [], 100.0
    for d in days:
        for k, t in enumerate(SLOTS):
            o = last * (np.exp(rng.normal(0, 0.01)) if k == 0 else 1.0)   # overnight gap on the first bar only
            c = o * np.exp(rng.normal(0, vol))
            rows.append({"ts": pd.Timestamp.combine(d, t), "open": o, "high": max(o, c), "low": min(o, c), "close": c,
                         "volume": volume * (3.0 if t >= pd.Timestamp("14:30").time() else 1.0)})
            last = c
    return pd.DataFrame(rows)


def test_day_stats_formulas():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", periods=3).date
    b = _bars(days, rng)
    s = day_stats(b)
    assert list(s.index) == list(pd.to_datetime(days))
    d1 = b[b.ts.dt.date == days[1]]
    r = np.diff(np.log(np.r_[d1.open.iloc[0], d1.close.values]))       # open of the first bar, then bar closes
    assert np.isclose(s.rvi.iloc[1], (r ** 2).sum())
    assert np.isclose(s.down.iloc[1], (r[r < 0] ** 2).sum())
    assert np.isclose(s.bv.iloc[1], np.pi / 2 * (np.abs(r[1:]) * np.abs(r[:-1])).sum())
    prev_close = b[b.ts.dt.date == days[0]].close.iloc[-1]
    assert np.isclose(s.gap.iloc[1], np.log(d1.open.iloc[0] / prev_close) ** 2)
    assert np.isnan(s.gap.iloc[0])                                      # no previous day in the file
    assert np.isclose(s.close_vol.iloc[1], 4 * 3000 / (21 * 1000 + 4 * 3000))   # 14:30..15:15 = last hour


def test_split_sized_gap_is_dropped():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2020-01-01", periods=2).date
    b = _bars(days, rng)
    b.loc[b.ts.dt.date == days[1], ["open", "high", "low", "close"]] *= 0.5        # a 1:2 split, unadjusted bars
    assert np.isnan(day_stats(b).gap.iloc[1])


def test_rolling_is_point_in_time_and_masked():
    rng = np.random.default_rng(2)
    dates = pd.bdate_range("2020-01-01", periods=60)
    b = _bars(dates[10:].date, rng)                                     # no bars on the first 10 sessions
    sigma = np.full(len(dates), 0.02)
    f = rolling_features(day_stats(b), dates, sigma)
    assert f.shape == (len(dates), N_INTRA) and N_INTRA == len(FEATS) + 1
    assert np.all(f[:10, -1] == 0) and np.all(np.isnan(f[:10, :-1]))   # coverage 0, features missing
    assert np.isclose(f[40, -1], 1.0)
    # changing bars after session 40 must not move anything at or before it
    b2 = b.copy()
    late = b2.ts >= pd.Timestamp(dates[41])
    b2.loc[late, "close"] *= np.exp(rng.normal(0, 0.05, late.sum()))
    f2 = rolling_features(day_stats(b2), dates, sigma)
    np.testing.assert_array_equal(f[:41], f2[:41])
    assert not np.allclose(np.nan_to_num(f[45:]), np.nan_to_num(f2[45:]))


def test_relative_level_reads_intraday_vs_ewma():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2020-01-01", periods=40)
    lo = rolling_features(day_stats(_bars(dates.date, rng, vol=0.002)), dates, np.full(40, 0.02))
    hi = rolling_features(day_stats(_bars(dates.date, rng, vol=0.004)), dates, np.full(40, 0.02))
    i = FEATS.index("rvi22")
    assert np.isclose(hi[-1, i] - lo[-1, i], np.log(4.0), atol=0.25)   # double the bar vol = 4x the variance


def test_chars_hide_missingness():
    """A stock without bars must look like any other stock: no per-stock mask, proxy vol ranks, random other ranks."""
    T, K = 5, 400
    rng = np.random.default_rng(4)
    arr = np.full((T, K, N_INTRA), np.nan, dtype=np.float32)
    arr[..., -1] = 0.0
    have = np.arange(K) < 300
    arr[3, have, :-1] = rng.normal(size=(300, N_INTRA - 1))
    arr[3, have, -1] = 1.0
    proxy = rng.normal(size=(K, 2))
    c = intraday_chars(arr, 3, np.arange(K), proxy)
    assert c.shape == (K, N_INTRA)
    assert np.all(c[:, -1] == 0.5)                                        # date-level flag only
    assert np.all(np.abs(c[:, :-1]) <= 0.5)
    # missing stocks copy a real row (hot-deck), chosen by the nearest daily-vol stand-in
    gap = np.abs(c[~have, None, :-1] - c[None, have, :-1]).max(-1).min(-1)
    assert np.all(gap <= 0.05)                       # equal to a real row up to the rank shift of the duplicates
    arr[3, have, :2] = proxy[have] + rng.normal(0, 0.1, size=(300, 2))          # intraday vol tracks daily vol
    c = intraday_chars(arr, 3, np.arange(K), proxy)
    assert np.corrcoef(c[~have, 1], proxy[~have, 1])[0, 1] > 0.8 and np.corrcoef(c[~have, 0], proxy[~have, 0])[0, 1] > 0.8
    assert abs(c[~have, 2].mean()) < 0.1 and c[~have, 2].std() > 0.2
    np.testing.assert_array_equal(c, intraday_chars(arr, 3, np.arange(K), proxy))   # reproducible
    pre = intraday_chars(arr, 3, np.arange(K), proxy, era=False)
    assert np.all(pre[:, :-1] == 0) and np.all(pre[:, -1] == -0.5)


def test_daily_proxy_units():
    rv2 = np.full((22, 3), 0.0004)
    p = daily_proxy(rv2, np.array([0.02, 0.01, np.nan]))
    assert np.allclose(p[0], 0.0) and np.allclose(p[1], np.log(4.0)) and np.all(np.isnan(p[2]))
