"""Acceptance tests for the Model-Q point-in-time calibration layer (D-44), written before the implementation."""
import numpy as np
import pytest

from marketcast.model.q_copula import CopulaSpec, implied_corr
from marketcast.train.q_calib import Calibrator, basket_corr_scale, realised_corr

GRID = (20, 63)


def _hist(T=600, n=60, scale=1.5, rho=0.3, seed=0):
    """Synthetic history: standardised residuals e (equicorrelated rho, sd = scale) for every row and horizon."""
    rng = np.random.default_rng(seed)
    rows = np.arange(T)
    e = {}
    for h in GRID:
        f = rng.standard_normal((T, 1))
        e[h] = scale * (np.sqrt(rho) * f + np.sqrt(1 - rho) * rng.standard_normal((T, n)))
    w = np.tile(np.linspace(2.0, 1.0, n), (T, 1))
    return rows, e, w


def _cal(rows, e, w, **kw):
    c = Calibrator(GRID, window=250, basket=50, min_rows=60, **kw)
    for i, r in enumerate(rows):
        c.add(int(r), {h: e[h][i] for h in GRID}, {h: np.ones(e[h].shape[1], bool) for h in GRID}, w[i])
    return c


def test_width_factor_recovers_planted_scale():
    rows, e, w = _hist(scale=1.5)
    k, _ = _cal(rows, e, w).at(599)
    # e is |z - median| / (half-width80 / z_0.9) units: the 80 % band covers 80 % when k = 80th pct of |e| / z_0.9
    for h in GRID:
        assert k[h] == pytest.approx(1.5, rel=0.08)


def test_realised_corr_recovers_planted_rho():
    rows, e, w = _hist(scale=1.0, rho=0.3, T=600)
    _, rho = _cal(rows, e, w).at(599)
    for h in GRID:
        assert rho[h] == pytest.approx(0.3, abs=0.08)


def test_point_in_time_future_rows_ignored():
    rows, e, w = _hist()
    a = _cal(rows, e, w).at(400)
    e2 = {h: e[h].copy() for h in GRID}
    for h in GRID:
        e2[h][400 - h + 1:] *= 10.0              # outcomes not yet complete at row 400 for horizon h
    b = _cal(rows, e2, w).at(400)
    for h in GRID:
        assert a[0][h] == pytest.approx(b[0][h]) and a[1][h] == pytest.approx(b[1][h])


def test_too_little_history_returns_neutral():
    rows, e, w = _hist(T=50)
    k, rho = _cal(rows, e, w).at(49)
    assert all(k[h] == 1.0 for h in GRID) and all(rho[h] is None for h in GRID)


def test_realised_corr_formula_on_known_matrix():
    rng = np.random.default_rng(1)
    f = rng.standard_normal((20000, 1))
    e = np.sqrt(0.2) * f + np.sqrt(0.8) * rng.standard_normal((20000, 30))
    assert realised_corr(e.mean(1), (e ** 2).mean(1), 30) == pytest.approx(0.2, abs=0.02)


def _spec(n=50, S=4, seed=0):
    rng = np.random.default_rng(seed)
    R = np.full((S, S), 0.4) + 0.6 * np.eye(S)
    return CopulaSpec(beta=rng.uniform(0.6, 1.4, n), gamma=rng.uniform(0.5, 1.5, n), sector=rng.integers(0, S, n),
                      s_m=np.array([1.0, 1.0]), s_s=np.full((S, 2), 0.6), s_e=np.full((n, 2), 1.5), R_up=R, grid=GRID)


def _mean_corr(spec, idx, k):
    m = implied_corr(spec, idx[:, None], idx[None, :], k)
    return m[np.triu_indices(len(idx), 1)].mean()


@pytest.mark.parametrize("target", [0.1, 0.25, 0.5])
def test_factor_scale_hits_target_corr(target):
    spec = _spec()
    idx = np.arange(50)
    c = basket_corr_scale(spec, idx, 0, target)
    spec.s_m = spec.s_m * np.array([c, 1.0])
    spec.s_s = spec.s_s * np.array([c, 1.0])[None, :]
    assert _mean_corr(spec, idx, 0) == pytest.approx(target, abs=0.01)


def test_factor_scale_neutral_when_target_matches():
    spec = _spec()
    idx = np.arange(50)
    assert basket_corr_scale(spec, idx, 1, _mean_corr(spec, idx, 1)) == pytest.approx(1.0, abs=0.01)
