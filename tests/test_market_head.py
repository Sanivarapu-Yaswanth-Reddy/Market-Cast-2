"""Q4.3 market head ("the tide"): acceptance tests on synthetic data (written before the module).

Covered (11_MARKETCAST_Q_BUILD_SPEC.md Q4 item 3):
    * sign restriction zeroes a wrong-signed coefficient (that predictor then contributes the unconditional quantile)
    * with w_h = 0 the forecast equals B0-market exactly
    * quantiles are monotone
    * univariate linear quantile regression recovers a planted slope
    * HAR-IV regression recovers planted coefficients
    * no predictor value with available_at after the 15:30 IST cutoff enters (a late value WOULD change the forecast)
    * training never uses a target window crossing the validation boundary (minus embargo)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from marketcast.baselines import market_head as MH
from marketcast.pit.lags import cutoff

IST = "Asia/Kolkata"


# --------------------------------------------------------------------------- synthetic world
def _daily_pit(series: str, values: pd.Series) -> pd.DataFrame:
    """A FRED-style daily series: observation of calendar day d is available at d+1 06:00 IST."""
    d = pd.DatetimeIndex(values.index)
    return pd.DataFrame({"series": series, "valid_date": d, "value": values.to_numpy(float),
                         "available_at": (d.normalize() + pd.Timedelta(days=1, hours=6)).tz_localize(IST)})


def _monthly_pit(series: str, values: pd.Series, lag_days: int = 35) -> pd.DataFrame:
    d = pd.DatetimeIndex(values.index)
    return pd.DataFrame({"series": series, "valid_date": d, "value": values.to_numpy(float),
                         "available_at": (d + pd.offsets.MonthEnd(0) + pd.Timedelta(days=lag_days, hours=9)).tz_localize(IST)})


def synth_world(seed: int = 0, start: str = "2008-01-01", end: str = "2017-12-29"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    T = len(dates)
    vol = 0.01 * np.exp(0.3 * np.cumsum(rng.standard_normal(T)) / np.sqrt(T) * 5)
    ell = 0.0003 + vol * rng.standard_normal(T)
    rv2 = (vol * (1 + 0.2 * rng.standard_normal(T))) ** 2
    vix = 100 * np.sqrt(252 * vol ** 2) * (1.1 + 0.05 * rng.standard_normal(T))
    cal = pd.date_range(dates[0] - pd.Timedelta(days=400), dates[-1], freq="D")
    walk = lambda s: pd.Series(np.cumsum(rng.standard_normal(len(cal))) * s, index=cal)   # noqa: E731
    months = pd.date_range(cal[0], cal[-1], freq="MS")
    pit = pd.concat([
        _daily_pit("NASDAQCOM", np.exp(8 + walk(0.01))),
        _daily_pit("DCOILBRENTEU", np.exp(4 + walk(0.02))),
        _daily_pit("DEXINUS", np.exp(4 + walk(0.004))),
        _daily_pit("DGS10", 3 + walk(0.03)),
        _monthly_pit("INDIRLTLT01STM", pd.Series(7 + rng.standard_normal(len(months)) * 0.3, index=months)),
        _monthly_pit("IRSTCI01INM156N", pd.Series(6 + rng.standard_normal(len(months)) * 0.3, index=months)),
        _monthly_pit("FPI_EQUITY_NET", pd.Series(rng.standard_normal(len(months)) * 1e4, index=months), lag_days=1),
    ], ignore_index=True)
    K = 30
    z = rng.standard_normal((T, K)) + 0.5 * rng.standard_normal((T, 1))
    xs = MH.cross_section_stats(z, np.ones((T, K), dtype=bool))
    return dates, ell, rv2, vix, pit, xs


CFG = {"horizon": 20, "embargo": 20,
       "folds": {"T1": {"train": ["2008-01-01", "2013-12-31"], "val": ["2014-01-01", "2014-12-31"],
                        "test": ["2015-01-01", "2015-12-31"], "test_long": ["2016-01-01", "2016-12-31"]}}}


@pytest.fixture(scope="module")
def world():
    return synth_world()


@pytest.fixture(scope="module")
def md(world):
    dates, ell, rv2, vix, pit, xs = world
    return MH.MarketData.build(dates, ell, rv2, vix, pit, xs=xs)


@pytest.fixture(scope="module")
def head(md):
    return MH.MarketHead(horizons=(20, 63), data=md, cfg=CFG).fit("T1")


# --------------------------------------------------------------------------- the regressions
def test_univariate_qr_recovers_planted_slope():
    rng = np.random.default_rng(1)
    n = 1500
    x = rng.standard_normal(n)
    y = 1.0 + 0.5 * x + rng.standard_t(5, n) * 0.8
    for tau in (0.1, 0.5, 0.9):
        a, b = MH.qr_fit(x, y, tau)
        assert abs(b - 0.5) < 0.08, (tau, b)
        true_a = 1.0 + 0.8 * float(np.quantile(rng.standard_t(5, 400_000), tau))
        assert abs(a - true_a) < 0.12, (tau, a, true_a)


def test_sign_restriction_zeroes_wrong_signed_coefficient():
    rng = np.random.default_rng(2)
    n = 400
    X = rng.standard_normal((n, 2))
    y = -0.6 * X[:, 0] + 0.6 * X[:, 1] + rng.standard_normal(n)
    taus = MH.QUANTILES
    wrong = MH.LocationModel(["a", "b"], {"a": 1, "b": 1}).fit(X, y)       # a is declared +, truth is -
    assert not wrong.keep[0].any() and np.all(wrong.b[0] == 0.0)
    assert wrong.keep[1].all() and np.all(wrong.b[1] > 0)
    q0 = np.quantile(y, taus)
    np.testing.assert_allclose(wrong.a[0], q0)                               # zeroed -> unconditional quantile
    # the zeroed predictor contributes the same quantiles whatever its value
    lo = wrong.component(np.array([[-3.0, 0.0]]))[0]
    hi = wrong.component(np.array([[3.0, 0.0]]))[0]
    np.testing.assert_allclose(lo, hi)
    np.testing.assert_allclose(lo[0], q0)
    right = MH.LocationModel(["a", "b"], {"a": -1, "b": 1}).fit(X, y)
    assert right.keep[0].all() and np.all(right.b[0] < 0)


def test_har_recovers_planted_coefficients():
    rng = np.random.default_rng(3)
    n = 3000
    F = rng.standard_normal((n, 4))
    beta = np.array([0.2, 0.3, 0.15, 0.25])
    y = 0.1 + F @ beta + 0.05 * rng.standard_normal(n)
    har = MH.HAR().fit(F, y)
    np.testing.assert_allclose(har.coef[1:], beta, atol=0.01)
    assert abs(har.coef[0] - 0.1) < 0.01
    assert abs(np.sqrt(har.s2) - 0.05) < 0.005


# --------------------------------------------------------------------------- the head
def test_quantiles_monotone(head, md):
    rows = head.heads[20].split.test
    for r in rows[::7]:
        for h, out in head.predict(int(r)).items():
            assert out["q"].shape == (len(MH.QUANTILES),)
            assert np.all(np.diff(out["q"]) >= 0), (h, out["q"])
    # also the unshrunk combination with a forced crossing input
    for h in (20, 63):
        qc = head.heads[h].loc.predict(md.X[rows])
        assert np.all(np.diff(qc, axis=1) >= 0)


def test_w_zero_equals_b0_exactly(head):
    r = int(head.heads[20].split.test[10])
    saved = {h: hh.w for h, hh in head.heads.items()}
    try:
        for hh in head.heads.values():
            hh.w = 0.0
        tide, b0 = head.predict(r), head.predict_b0(r)
        for h in head.horizons:
            np.testing.assert_array_equal(tide[h]["q"], b0[h]["q"])
            assert tide[h]["w"] == 0.0
    finally:
        for h, w in saved.items():
            head.heads[h].w = w
    # B0-market is the Gaussian random walk in Z units: zero median, symmetric, scale = training daily z std
    q = head.predict_b0(r)[20]["q"]
    assert abs(q[5]) < 1e-12 and np.allclose(q, -q[::-1])


def test_w_chosen_on_grid(head):
    for hh in head.heads.values():
        assert 0.0 <= hh.w <= 1.0 and abs(hh.w * 10 - round(hh.w * 10)) < 1e-9


def test_late_pit_value_never_enters(world, head):
    """A NASDAQ print for calendar day d published at d 16:00 IST (after the 15:30 cutoff) must not reach the
    forecast of session d; it reaches session d+1. The fitted US-return slope is forced positive so the late
    value demonstrably WOULD move the forecast if it leaked."""
    dates, ell, rv2, vix, pit, xs = world
    r = int(head.heads[20].split.test[30])
    d = dates[r]
    late = pd.DataFrame({"series": ["NASDAQCOM"], "valid_date": [d], "value": [1e9],
                         "available_at": [cutoff(d) + pd.Timedelta(minutes=30)]})
    # the regular prints of days d .. d+5 are replaced by the late one (otherwise the d+1 06:00 print supersedes it)
    gap = (pit["series"] == "NASDAQCOM") & (pit["valid_date"] >= d) & (pit["valid_date"] <= d + pd.Timedelta(days=5))
    pit_late = pd.concat([pit[~gap], late], ignore_index=True)
    md_late = MH.MarketData.build(dates, ell, rv2, vix, pit_late, xs=xs)
    j = md_late.names.index("us_ret_21")
    base = head.data
    np.testing.assert_array_equal(md_late.X[: r + 1], base.X[: r + 1])          # nothing at or before d changes
    assert md_late.X[r + 1, j] != base.X[r + 1, j]                              # the late print lands on d+1
    hh = head.heads[20]
    saved = (hh.loc.a.copy(), hh.loc.b.copy(), hh.loc.keep.copy(), hh.loc.lo.copy(), hh.loc.hi.copy(), hh.w)
    try:
        hh.loc.b[j], hh.loc.keep[j], hh.loc.lo[j], hh.loc.hi[j], hh.w = 1.0, True, -np.inf, np.inf, 1.0
        h_late = head.with_data(md_late)
        np.testing.assert_array_equal(h_late.predict(r)[20]["q"], head.predict(r)[20]["q"])
        assert not np.allclose(h_late.predict(r + 1)[20]["q"], head.predict(r + 1)[20]["q"])
        # a naive as-of on valid_date (the leak this guards against) WOULD change the forecast of session d
        naive = MH.pit_asof(pit_late, "NASDAQCOM", dates, use_valid_date=True)
        honest = MH.pit_asof(pit_late, "NASDAQCOM", dates)
        assert naive[r] == 1e9 and honest[r] != 1e9
    finally:
        hh.loc.a, hh.loc.b, hh.loc.keep, hh.loc.lo, hh.loc.hi, hh.w = saved


def test_pit_asof_matches_store_rule():
    """Latest row with available_at <= cutoff; ties on available_at go to the newest valid_date."""
    dates = pd.DatetimeIndex(["2020-01-06", "2020-01-07", "2020-01-08"])
    pit = pd.DataFrame({"series": "X", "valid_date": pd.DatetimeIndex(["2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"]),
                        "value": [1.0, 2.0, 3.0, 4.0],
                        "available_at": pd.DatetimeIndex(["2020-01-04 06:00", "2020-01-07 06:00", "2020-01-08 06:00",
                                                          "2020-01-08 15:31"]).tz_localize(IST)})
    np.testing.assert_array_equal(MH.pit_asof(pit, "X", dates), [1.0, 2.0, 3.0])


def test_training_never_crosses_validation_boundary(world, md, head):
    from marketcast.eval.folds import split_rows

    dates = md.dates
    for h, hh in head.heads.items():
        first_val = int(split_rows("T1", dates, cfg=CFG, horizon=h).val[0])
        assert hh.anchors.max() + h <= first_val - CFG["embargo"], h
        assert hh.train_rows.max() + h <= first_val - CFG["embargo"], h
    # behavioural: scrambling every return AFTER the earliest admissible window end leaves all fitted
    # training parameters unchanged (only the validation-chosen w may move)
    dates_, ell, rv2, vix, pit, xs = world
    lim = min(int(split_rows("T1", dates, cfg=CFG, horizon=h).val[0]) - CFG["embargo"] for h in head.horizons)
    rng = np.random.default_rng(9)
    ell2, rv22, vix2 = ell.copy(), rv2.copy(), vix.copy()
    ell2[lim + 1:] = rng.standard_normal(len(ell) - lim - 1) * 0.05
    rv22[lim + 1:] *= 7.0
    vix2[lim + 1:] *= 3.0
    md2 = MH.MarketData.build(dates_, ell2, rv22, vix2, pit, xs=xs)
    h2 = MH.MarketHead(horizons=head.horizons, data=md2, cfg=CFG).fit("T1")
    for h in head.horizons:
        a, b = head.heads[h], h2.heads[h]
        np.testing.assert_array_equal(a.anchors, b.anchors)
        np.testing.assert_array_equal(a.loc.a, b.loc.a)
        np.testing.assert_array_equal(a.loc.b, b.loc.b)
        assert a.z_std == b.z_std and a.mu_v == b.mu_v and a.sd_v == b.sd_v
        if a.har is not None:
            np.testing.assert_array_equal(a.har.coef, b.har.coef)


def test_vault_refused(md):
    cfg = {"horizon": 20, "embargo": 20, "folds": {"Vault": {"train": ["2008-01-01", "2014-12-31"], "val": ["2015-01-01", "2015-12-31"],
                                                              "test": ["2026-01-01", "2099-12-31"]}}}
    dates = pd.bdate_range("2008-01-01", "2026-06-30")
    T = len(dates)
    rng = np.random.default_rng(0)
    ell = 0.01 * rng.standard_normal(T)
    mdv = MH.MarketData.build(dates, ell, ell ** 2, np.full(T, 15.0), md.pit_long, xs=None)
    with pytest.raises(PermissionError):
        MH.MarketHead(horizons=(20,), data=mdv, cfg=cfg).fit("Vault")


def test_crps_from_quantiles_matches_gaussian_closed_form():
    from scipy import stats

    from marketcast.eval.metrics import crps_normal

    y = np.array([-2.0, -0.3, 0.0, 0.7, 2.5])
    q = np.tile(1.3 * stats.norm.ppf(MH.QUANTILES), (len(y), 1))
    np.testing.assert_allclose(MH.crps_quantiles(q, y), crps_normal(0.0, 1.3, y), rtol=2e-3, atol=2e-4)
