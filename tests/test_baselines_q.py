"""Q3 baselines: B3 DCC-GARCH, B7 historical-mean + momentum quantiles, HAR-IV (dev_plan/11 §Q3).

Synthetic, file-free acceptance tests written before the code:
    B3   forecast correlation matrices are symmetric PSD with unit diagonal at every step and mean-revert to Qbar;
         a = b = 0 is constant correlation; the composite-likelihood estimator recovers planted (a, b)
    B7   predicted quantiles are monotone; with no signal they collapse to the unconditional quantiles; a planted
         slope is recovered
    HAR  recovers planted coefficients on a synthetic log-RV process; forecast variance positive, non-decreasing in h
    all  forecast / long_forecast return the shapes run_fold expects, and the shared scorer accepts them
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from marketcast.eval.folds import Split
from marketcast.targets import returns as R

LONG_T = (63, 84)                                  # any long horizons: the baselines must not hard-code a list


# --------------------------------------------------------------------------- a tiny synthetic fold
class FakePanel:
    def __init__(self, arrays: dict, dates: pd.DatetimeIndex, market: pd.DataFrame):
        self.a, self.dates, self._mkt = arrays, dates, market
        self.keys = np.array([f"K{i:03d}" for i in range(arrays["ell"].shape[1])])

    def __getitem__(self, name):
        return self.a[name]

    @property
    def heldout(self):
        return np.asarray(self.a["heldout"], dtype=bool)

    def market(self):
        return self._mkt


def synth_ctx(T=900, K=8, seed=0, n_ho=2, ell=None, rv2=None, vix=None, train=(260, 600), val=(640, 780)):
    from marketcast.baselines.common import Ctx

    rng = np.random.default_rng(seed)
    if ell is None:
        f = rng.standard_t(6, (T, 1)) * np.sqrt(0.3)
        ell = 0.015 * (f + np.sqrt(0.7) * rng.standard_t(6, (T, K))) / np.sqrt(1.5)
    if rv2 is None:
        rv2 = ell ** 2 * np.exp(0.3 * rng.standard_normal((T, K))) + 1e-6
    dates = pd.bdate_range("2010-01-04", periods=T)
    s2, n = R.ewma_var(ell)
    sigma = np.where(n >= R.EWMA_VALID_N, np.maximum(np.sqrt(s2), R.SIGMA_ABS_FLOOR), np.nan)
    z = R.scaled_return(ell, sigma)
    heldout = np.zeros(K, bool)
    heldout[K - n_ho:] = True
    if vix is None:
        vix = 15.0 * np.exp(0.2 * rng.standard_normal(T))
    mrv2 = np.nanmean(rv2, axis=1) * 0.5
    arrays = {"ell": ell, "rv2": rv2, "sigma": sigma, "z": z, "v": R.log_rv(rv2), "target_mask": np.isfinite(ell),
              "stale": np.zeros((T, K), bool), "jump_unexplained": np.zeros((T, K), bool), "med_turn60": np.ones((T, K)),
              "heldout": heldout, "member500": np.ones((T, K), bool)}
    mkt = pd.DataFrame({"vix": vix, "m_rv2": mrv2}, index=dates)
    p = FakePanel(arrays, dates, mkt)
    split = Split("SYN", np.arange(*train), np.arange(*val), np.arange(val[1] + 60, T - 90))
    f32 = lambda a: np.asarray(a, dtype=np.float32)            # noqa: E731
    return Ctx("SYN", p, split, f32(z), f32(ell), f32(arrays["v"]), f32(sigma), arrays["target_mask"], arrays["member500"], heldout)


def check_shapes(bl, ctx, row, M=64):
    """What run_fold does with a baseline: forecast, long_forecast at the forecast's columns, the shared scorer."""
    from marketcast.eval.forecast import score_forecast, truth_for

    rng = np.random.default_rng(1)
    fc = bl.forecast(row, M, rng)
    cols = pd.Index(ctx.panel.keys).get_indexer(fc.keys)
    n = len(cols)
    assert n == len(ctx.cols(row)) and (cols >= 0).all()
    assert fc.ell is not None and fc.ell.shape == (M, 20, n) and fc.v.shape == (M, 20, n)
    assert np.isfinite(fc.ell).all() and np.isfinite(fc.v).all()
    zl, vl = bl.long_forecast(row, cols, M, rng, LONG_T)
    assert set(zl) == set(LONG_T) and set(vl) == set(LONG_T)
    for h in LONG_T:
        assert zl[h].shape == (M, n) and vl[h].shape == (n,)
        assert np.isfinite(zl[h]).all() and (vl[h] > 0).all()
    fc.zh = {**(fc.zh or {}), **zl}
    fc.var_h = {**(fc.var_h or {}), **vl}
    df, _ = score_forecast(fc, truth_for(ctx.panel, row, cols, horizon=max(LONG_T)), rng)
    from marketcast.eval.forecast import HORIZONS

    assert set(df["h"]) >= {1, 5, 20, *[h for h in LONG_T if h in HORIZONS]}      # the scorer scores horizons.ALL
    assert df["crps"].notna().all() and df["qlike"].notna().any()
    return fc, zl, vl


# --------------------------------------------------------------------------- B3 DCC
def _rand_corr(n, rng):
    a = rng.standard_normal((n, 3 * n))
    c = a @ a.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def test_dcc_forecast_correlations_psd_unit_diag_and_mean_revert():
    from marketcast.baselines import dcc as D

    rng = np.random.default_rng(0)
    n, T = 12, 400
    e = rng.multivariate_normal(np.zeros(n), _rand_corr(n, rng), size=T)
    e[-5:] = 3.0 * rng.standard_normal((5, n))                            # recent shocks push Q away from Qbar
    e[rng.random((T, n)) < 0.03] = np.nan                                  # missing days
    qbar = D.long_run(e)
    q1 = D.q_next(e, 0.05, 0.85, qbar)
    rs = D.forecast_corr(q1, qbar, 0.05, 0.85, 30)
    rbar = D.normalise(qbar)
    dist = []
    for r in rs:
        assert np.allclose(r, r.T) and np.allclose(np.diag(r), 1.0)
        assert np.linalg.eigvalsh(r).min() > -1e-10
        dist.append(np.linalg.norm(r - rbar))
    assert dist[0] > 0.05
    assert all(b <= a + 1e-12 for a, b in zip(dist, dist[1:]))           # monotone reversion to Qbar
    assert dist[-1] < 0.25 * dist[0]
    # long-horizon (h-step average) correlation: also a correlation matrix, between R_{t+1} and Rbar
    rh = D.horizon_corr(q1, qbar, 0.05, 0.85, 63)
    assert np.allclose(np.diag(rh), 1.0) and np.linalg.eigvalsh(rh).min() > -1e-10
    assert np.linalg.norm(rh - rbar) < dist[0]


def test_dcc_zero_params_is_constant_correlation():
    from marketcast.baselines import dcc as D

    rng = np.random.default_rng(1)
    e = rng.standard_normal((300, 6)) * np.linspace(0.5, 3, 300)[:, None]
    qbar = D.long_run(e)
    q1 = D.q_next(e, 0.0, 0.0, qbar)
    assert np.allclose(q1, qbar)
    for r in D.forecast_corr(q1, qbar, 0.0, 0.0, 20):
        assert np.allclose(r, D.normalise(qbar))
    qs = D.dcc_filter(np.nan_to_num(e), 0.0, 0.0, qbar)
    assert np.allclose(qs, qbar[None])


def test_dcc_estimator_recovers_planted_parameters():
    from marketcast.baselines import dcc as D

    rng = np.random.default_rng(2)
    n, T, a, b = 6, 3000, 0.06, 0.90
    qbar = _rand_corr(n, rng) * 0.6 + 0.4 * np.eye(n)
    q = qbar.copy()
    e = np.empty((T, n))
    for t in range(T):
        r = D.normalise(q)
        e[t] = np.linalg.cholesky(r) @ rng.standard_normal(n)
        q = (1 - a - b) * qbar + a * np.outer(e[t], e[t]) + b * q
    ah, bh, _ = D.estimate(e)
    assert abs(ah - a) < 0.02 and abs(bh - b) < 0.04
    # constant correlation data: the news coefficient is ~0
    e0 = rng.multivariate_normal(np.zeros(n), D.normalise(qbar), size=T)
    a0, _, _ = D.estimate(e0)
    assert a0 < 0.01


def test_dcc_baseline_shapes():
    pytest.importorskip("arch")
    from marketcast.baselines.dcc import Dcc

    ctx = synth_ctx(T=900, K=6)
    bl = Dcc()
    bl.fit(ctx)
    assert 0.0 <= bl.a and 0.0 <= bl.b and bl.a + bl.b < 1.0
    check_shapes(bl, ctx, 650)


# --------------------------------------------------------------------------- B7 momentum quantiles
def test_quantile_regression_monotone_and_collapses_without_signal():
    from marketcast.baselines.momentum_quantile import QUANTILES, fit_quantiles, predict_quantiles

    rng = np.random.default_rng(3)
    n = 6000
    y = rng.standard_t(5, n) * 0.8 + 0.1
    qs = np.array(QUANTILES)
    # zero signal (constant features): exactly the unconditional sample quantiles
    m = fit_quantiles(np.zeros((n, 2)), y)
    p = predict_quantiles(m, np.zeros((5, 2)))
    assert np.all(np.diff(p, axis=1) >= 0)
    emp = np.quantile(y, qs)
    assert np.allclose(p, emp[None, :], atol=0.02)
    # uninformative features: close to the unconditional quantiles everywhere
    x = rng.standard_normal((n, 2))
    m = fit_quantiles(x, y)
    p = predict_quantiles(m, rng.standard_normal((50, 2)))
    assert np.all(np.diff(p, axis=1) >= 0)
    assert np.abs(p - emp[None, :]).max() < 0.25
    # planted signal: median slope recovered
    y2 = 0.5 * x[:, 1] + rng.standard_normal(n) * 0.5
    m = fit_quantiles(x, y2)
    lo, hi = predict_quantiles(m, np.array([[0.0, -1.0], [0.0, 1.0]]))
    assert abs((hi[5] - lo[5]) / 2 - 0.5) < 0.05


def test_momentum_features_point_in_time():
    from marketcast.baselines.momentum_quantile import features

    ctx = synth_ctx()
    cols = np.arange(8)
    f1 = features(ctx, 500, cols)
    ctx.ell[501:] = 0.5                                                   # the future cannot move today's features
    ctx.z[501:] = 9.0
    f2 = features(ctx, 500, cols)
    assert np.array_equal(f1, f2) and f1.shape == (8, 2)
    assert abs(f1[:, 1].mean()) < 1e-9                                    # rank-normalised momentum is centred


def test_momentum_quantile_baseline_shapes():
    from marketcast.baselines.momentum_quantile import MomentumQuantile

    ctx = synth_ctx(T=900, K=8)
    bl = MomentumQuantile(every=5)
    bl.fit(ctx)
    fc, zl, _ = check_shapes(bl, ctx, 650)
    assert 20 in fc.zh and fc.zh[20].shape == (64, len(fc.keys))         # the 20-session marginal is B7's own
    for h in (20, *LONG_T):
        assert bl.models[h] is not None                                   # fitted, not the B0 fallback
        q = bl.quantiles(650, ctx.cols(650), h)
        assert q.shape == (len(fc.keys), 11) and np.all(np.diff(q, axis=1) >= 0)


# --------------------------------------------------------------------------- HAR-IV
def _har_panel(beta, T=1600, K=12, seed=4, noise=0.3):
    """log rv2_{t+1} = b0 + b5 f5 + b21 f21 + b63 f63 + bvix lvix + banchor anchor + eps, with the features
    computed here independently of the module (log of the mean RV2 over the last w sessions, mean log RV2 over 252)."""
    rng = np.random.default_rng(seed)
    lv = np.empty(T)
    lv[0] = 0.0
    for t in range(1, T):
        lv[t] = 0.95 * lv[t - 1] + 0.3 * rng.standard_normal()
    lvix = np.log((0.15 ** 2) / 252.0) + 0.4 * lv
    vix = 100.0 * np.sqrt(np.exp(lvix) * 252.0)
    lrv = np.full((T, K), -8.0) + 0.5 * rng.standard_normal((T, K))
    rv2 = np.exp(lrv)
    for t in range(252, T - 1):
        f = [np.log(rv2[t - w + 1: t + 1].mean(0)) for w in (5, 21, 63)]
        anchor = np.log(rv2[t - 251: t + 1]).mean(0)
        x = np.vstack([np.ones(K), *f, np.full(K, lvix[t]), anchor])
        rv2[t + 1] = np.exp(beta @ x + noise * rng.standard_normal(K))
    ell = np.sqrt(rv2) * rng.standard_normal((T, K))
    return synth_ctx(T=T, K=K, ell=ell, rv2=rv2, vix=vix, train=(300, 1300), val=(1340, 1480), n_ho=2)


def test_har_recovers_planted_coefficients():
    from marketcast.baselines.har_iv import FEATURES, HarIV

    beta = np.array([-0.7, 0.30, 0.25, 0.15, 0.10, 0.10])                 # const, 5, 21, 63, vix, anchor
    ctx = _har_panel(beta)
    bl = HarIV(every=1)
    bl.fit(ctx)
    assert list(FEATURES) == ["lrv5", "lrv21", "lrv63", "lvix", "anchor"]
    got = bl.coef[1]
    assert np.abs(got[1:] - beta[1:]).max() < 0.06, got
    assert bl.info["vix_proxy_share"] == 0.0


def test_har_variance_positive_nondecreasing_and_point_in_time():
    from marketcast.baselines.har_iv import HarIV

    ctx = synth_ctx()
    bl = HarIV()
    bl.fit(ctx)
    row = 650
    cols = ctx.cols(row)
    hs = (1, 5, 20, *LONG_T)
    vh = bl.variance(row, cols, hs)
    arr = np.vstack([vh[h] for h in hs])
    assert (arr > 0).all() and np.all(np.diff(arr, axis=0) >= 0)
    ctx.panel.a["rv2"][row + 1:] *= 50.0                                   # the future cannot move the forecast
    vh2 = bl.variance(row, cols, hs)
    assert all(np.allclose(vh[h], vh2[h]) for h in hs)


def test_har_baseline_shapes():
    from marketcast.baselines.har_iv import HarIV

    ctx = synth_ctx(T=900, K=8)
    bl = HarIV()
    bl.fit(ctx)
    fc, _, vl = check_shapes(bl, ctx, 650)
    assert set(fc.var_h) >= {1, 5, 20}
    assert (fc.var_h[20] <= vl[63] + 1e-15).all()
