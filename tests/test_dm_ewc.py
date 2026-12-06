"""D-48: the EWC (equal-weighted cosine) Diebold-Mariano variant of Lazarus, Lewis, Stock and Watson (2018)."""
import numpy as np
from scipy import stats

from marketcast.eval.metrics import diebold_mariano, ewc_lrv


def _ar1(n, rho, rng):
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = rho * x[t - 1] + e[t]
    return x


def test_ewc_size_on_autocorrelated_nulls():
    """Under the null (mean 0) with overlap-like AR(1) dependence and T = 110, EWC keeps the 5 % size;
    the old lag-(h+5) Newey-West on observation units over-rejects."""
    rng = np.random.default_rng(0)
    rej_ewc = rej_nw = 0
    N = 1500
    for _ in range(N):
        d = _ar1(110, 0.6, rng)
        rej_ewc += diebold_mariano(d, np.zeros_like(d), method="ewc").pvalue < 0.05
        rej_nw += diebold_mariano(d, np.zeros_like(d), h=63, method="nw").pvalue < 0.05
    assert 0.025 < rej_ewc / N < 0.075
    assert rej_nw / N > rej_ewc / N + 0.03


def test_ewc_lrv_matches_variance_for_iid():
    rng = np.random.default_rng(1)
    vals = [ewc_lrv(rng.standard_normal(400))[0] for _ in range(300)]
    assert abs(np.mean(vals) - 1.0) < 0.06


def test_ewc_detects_a_real_difference_and_uses_t_nu():
    rng = np.random.default_rng(2)
    d = 0.5 + _ar1(120, 0.3, rng)
    r = diebold_mariano(d, np.zeros_like(d), method="ewc")
    nu = int(np.floor(0.4 * 120 ** (2 / 3)))
    assert r.detail["nu"] == nu and r.pvalue < 0.01
    assert np.isclose(r.pvalue, 2 * stats.t.sf(abs(r.stat), nu))
