"""Q4.5 cross-horizon factor t-copula (model/q_copula.py): acceptance tests, written before the module.

Every statistical test uses a fixed seed and a Monte-Carlo tolerance stated in standard errors (SE); the KS family
in each case is held at a family-wise level of 0.01 (Bonferroni), so a correct sampler fails with probability < 1 %.
"""
from __future__ import annotations

import time

import numpy as np
import pytest
from scipy import special, stats

from marketcast.model import q_copula as QC

GRID = (20, 63, 84, 126)
TAUS = np.array([0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99])


def make_spec(n=8, s=3, nu=None, regime=False, seed=0, r_up=0.25, r_down=0.75, no_sector=True, grid=GRID):
    g = np.random.default_rng(seed)
    beta = g.uniform(0.6, 1.4, n)
    gamma = g.uniform(0.4, 1.2, n)
    sector = np.arange(n) % s
    if no_sector:
        sector[-1] = -1                                   # one stock with no sector term
    h = np.asarray(grid, float)
    s_m = 0.9 * np.sqrt(h / 20.0)                         # factor scales per horizon (only ratios matter)
    s_s = np.outer(g.uniform(0.5, 1.0, s), np.sqrt(h / 20.0) ** 0.9)
    s_e = np.outer(g.uniform(0.8, 1.5, n), np.sqrt(h / 20.0) ** 1.1)
    R_up = np.full((s, s), r_up) + (1 - r_up) * np.eye(s)
    R_down = (np.full((s, s), r_down) + (1 - r_down) * np.eye(s)) if regime else None
    return QC.CopulaSpec(beta=beta, gamma=gamma, sector=sector, s_m=s_m, s_s=s_s, s_e=s_e,
                         R_up=R_up, R_down=R_down, nu=nu, grid=grid)


def corr_se(rho, m):
    return (1.0 - rho ** 2) / np.sqrt(m)


# --------------------------------------------------------------------------- Brownian cross-horizon correlation
def test_brownian_corr_matrix():
    c = QC.brownian_corr(GRID)
    assert c.shape == (4, 4)
    assert np.allclose(np.diag(c), 1.0)
    assert np.isclose(c[1, 2], np.sqrt(63 / 84)) and np.isclose(c[1, 3], np.sqrt(63 / 126))
    assert np.isclose(c[2, 3], np.sqrt(84 / 126)) and np.allclose(c, c.T)


@pytest.mark.parametrize("nu,regime", [(None, False), (5.0, True)])
def test_latents_hit_brownian_correlation(nu, regime):
    m = 20000
    spec = make_spec(nu=nu, regime=regime)
    out = QC.sample(spec, m, np.random.default_rng(1))
    target = QC.brownian_corr(GRID)
    series = [out["W_M"], out["W_S"][:, 0], out["W_S"][:, 2], out["W_E"][:, 0], out["W_E"][:, 5]]
    for w in series:                                      # each [M, H], unit variance per anchor
        assert np.all(np.abs(w.std(0) - 1.0) < 4 * np.sqrt(0.5 / m))
        emp = np.corrcoef(w.T)
        for a in range(4):
            for b in range(a + 1, 4):
                assert abs(emp[a, b] - target[a, b]) < 4 * corr_se(target[a, b], m), (a, b, emp[a, b])


# --------------------------------------------------------------------------- exact marginals
@pytest.mark.parametrize("nu,regime", [(None, False), (5.0, False), (5.0, True), (None, True)])
def test_every_uniform_is_uniform(nu, regime):
    m = 20000
    spec = make_spec(nu=nu, regime=regime)
    out = QC.sample(spec, m, np.random.default_rng(2))
    assert out["u_stock"].shape == (m, 8, 4) and out["u_tide"].shape == (m, 4) and out["u_sector"].shape == (m, 3, 4)
    samples = []
    for k in range(4):
        samples += [out["u_stock"][:, i, k] for i in (0, 3, 7)]
        samples += [out["u_tide"][:, k], out["u_sector"][:, 1, k]]
    ps = np.array([stats.kstest(x, "uniform").pvalue for x in samples])
    assert ps.min() > 0.01 / len(ps), ps.min()
    for x in (out["u_stock"], out["u_tide"]):
        assert np.all((x > 0) & (x < 1))
    if regime:                                            # the down state really is used
        assert 0.3 < out["down"].mean() < 0.7


def test_composite_latent_is_standard_normal_even_with_regime():
    spec = make_spec(nu=4.0, regime=True)
    out = QC.sample(spec, 20000, np.random.default_rng(3))
    ps = [stats.kstest(out["c"][:, i, k], "norm").pvalue for i in (0, 4, 7) for k in range(4)]
    assert min(ps) > 0.01 / len(ps)
    # the composite is independent of the stress scalar (so c / sqrt(s) is exactly Student-t)
    r = np.corrcoef(out["c"][:, 0, 1] ** 2, out["stress"])[0, 1]
    assert abs(r) < 4 / np.sqrt(20000)


# --------------------------------------------------------------------------- implied correlation and common share
@pytest.mark.parametrize("regime", [False, True])
def test_gaussian_empirical_corr_matches_implied(regime):
    m = 30000
    spec = make_spec(nu=None, regime=regime)
    out = QC.sample(spec, m, np.random.default_rng(4))
    z = out["c"]
    # Gaussian case: the copula normal scores equal the composite latents
    assert np.allclose(special.ndtri(out["u_stock"][:, :, 1]), z[:, :, 1], atol=1e-6)
    pairs = [(0, 3, 1), (1, 4, 2), (0, 1, 1), (2, 5, 3), (0, 7, 0)]   # same sector, cross sector, no sector
    for i, j, k in pairs:
        rho = QC.implied_corr(spec, i, j, k)
        emp = np.corrcoef(z[:, i, k], z[:, j, k])[0, 1]
        assert abs(emp - rho) < 4 * corr_se(rho, m), (i, j, k, emp, rho)
    for i, j, k, k2 in [(0, 3, 1, 3), (2, 2, 0, 2), (1, 2, 1, 2)]:     # cross-horizon
        rho = QC.implied_corr(spec, i, j, k, k2)
        emp = np.corrcoef(z[:, i, k], z[:, j, k2])[0, 1]
        assert abs(emp - rho) < 4 * corr_se(rho, m), (i, j, k, k2, emp, rho)
    assert np.isclose(QC.implied_corr(spec, 3, 3, 2), 1.0)
    # a stock's own cross-horizon corr is the Brownian value times the overlap of its unit weights (= the Brownian
    # value exactly when the factor mix is the same at both horizons)
    a, b, e = spec.unit_weights()
    w1, w3 = np.array([a[3, 1], b[3, 1], e[3, 1]]), np.array([a[3, 3], b[3, 3], e[3, 3]])
    assert np.isclose(QC.implied_corr(spec, 3, 3, 1, 3), np.sqrt(63 / 126) * w1 @ w3)
    flat = QC.CopulaSpec(beta=spec.beta, gamma=spec.gamma, sector=spec.sector, s_m=1.0, s_s=0.7, s_e=1.2,
                         R_up=spec.R_up, R_down=spec.R_down)
    assert np.isclose(QC.implied_corr(flat, 3, 3, 1, 3), np.sqrt(63 / 126))


def test_common_share_matches_empirical():
    m = 30000
    spec = make_spec(nu=None, regime=True)
    out = QC.sample(spec, m, np.random.default_rng(5))
    cs = spec.common_share()                              # [N, H]
    assert cs.shape == (8, 4) and np.all((cs > 0) & (cs < 1))
    for i in (0, 2, 7):
        for k in (0, 1, 3):
            sec = spec.sector[i]
            x = [out["W_M"][:, k]] + ([out["W_S"][:, sec, k]] if sec >= 0 else [])
            X = np.column_stack(x)
            y = out["c"][:, i, k]
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            r2 = 1.0 - np.var(y - X @ coef) / np.var(y)
            se = 2 * np.sqrt(cs[i, k]) * (1 - cs[i, k]) / np.sqrt(m)
            assert abs(r2 - cs[i, k]) < 4 * se + 1e-3, (i, k, r2, cs[i, k])
    b, gm, sm, ss, se_ = 1.2, 0.5, 0.8, 0.6, 1.1
    tot = b * b * sm * sm + gm * gm * ss * ss + se_ * se_
    assert np.isclose(QC.common_share(b, gm, sm, ss, se_), (b * b * sm * sm + gm * gm * ss * ss) / tot)
    assert cs[7, 0] == pytest.approx(QC.common_share(spec.beta[7], 0.0, spec.s_m[0], 0.0, spec.s_e[7, 0]))


# --------------------------------------------------------------------------- regime-dependent sector correlation
def test_regime_selects_sector_correlation():
    m = 30000
    spec = make_spec(nu=None, regime=True, r_up=0.2, r_down=0.7)
    out = QC.sample(spec, m, np.random.default_rng(6))
    down = out["down"]
    assert np.array_equal(down, out["W_M"][:, 1] / np.sqrt(out["stress"]) < 0.0)
    off = ~np.eye(3, dtype=bool)
    for k in range(4):
        c_dn = np.corrcoef(out["W_S"][down, :, k].T)[off].mean()
        c_up = np.corrcoef(out["W_S"][~down, :, k].T)[off].mean()
        assert abs(c_dn - 0.7) < abs(c_dn - 0.2) and abs(c_dn - 0.7) < 0.03
        assert abs(c_up - 0.2) < abs(c_up - 0.7) and abs(c_up - 0.2) < 0.03
    # a deeper threshold makes the down state rarer, at the right rate
    spec2 = make_spec(nu=None, regime=True)
    spec2.down_threshold = -1.0
    out2 = QC.sample(spec2, m, np.random.default_rng(7))
    p = stats.norm.cdf(-1.0)
    assert abs(out2["down"].mean() - p) < 4 * np.sqrt(p * (1 - p) / m)


# --------------------------------------------------------------------------- joint tails
def test_t_copula_raises_joint_lower_tail():
    m = 60000
    res = {}
    for nu in (None, 4.0):
        spec = make_spec(nu=nu, regime=False)
        out = QC.sample(spec, m, np.random.default_rng(8))
        u = out["u_stock"][:, :, 1]
        res[nu] = np.mean((u[:, 0] < 0.05) & (u[:, 3] < 0.05))
    # equal correlation: the same spec, only nu differs
    se = np.sqrt(res[None] * (1 - res[None]) / m)
    assert res[4.0] > res[None] + 5 * se, res


# --------------------------------------------------------------------------- conditioning on the 20-session rollout
def test_given20_returned_exactly_and_conditional_brownian():
    m = 30000
    spec = make_spec(nu=None, regime=True)
    g = np.random.default_rng(9)
    given = {"W_M": g.standard_normal(m), "W_S": g.standard_normal((m, 3)), "W_E": g.standard_normal((m, 8))}
    out = QC.sample(spec, m, np.random.default_rng(10), given20=given)
    assert np.array_equal(out["W_M"][:, 0], given["W_M"])
    assert np.array_equal(out["W_S"][:, :, 0], given["W_S"])
    assert np.array_equal(out["W_E"][:, :, 0], given["W_E"])
    rho = np.sqrt(20 / 63)
    for w in (out["W_M"], out["W_S"][:, 1], out["W_E"][:, 4]):
        emp = np.corrcoef(w[:, 0], w[:, 1])[0, 1]
        assert abs(emp - rho) < 4 * corr_se(rho, m)
        slope = np.polyfit(w[:, 0], w[:, 1], 1)[0]       # E[W63 | W20] = sqrt(20/63) W20
        assert abs(slope - rho) < 4 * np.sqrt((1 - rho ** 2) / m)
    # sector increments still use the path's R: given20 sectors independent -> corr at 126 = (106/126) R_ab
    down = out["down"]
    for mask, r in ((down, 0.75), (~down, 0.25)):
        emp = np.corrcoef(out["W_S"][mask, 0, 3], out["W_S"][mask, 2, 3])[0, 1]
        target = 106 / 126 * r
        assert abs(emp - target) < 4 * corr_se(target, mask.sum())


def test_given20_partial_and_t_marginals():
    m = 20000
    spec = make_spec(nu=5.0, regime=True)
    g = np.random.default_rng(11)
    given = {"W_M": g.standard_normal(m)}
    out = QC.sample(spec, m, np.random.default_rng(12), given20=given)
    assert np.array_equal(out["W_M"][:, 0], given["W_M"])
    ps = [stats.kstest(out["u_stock"][:, i, k], "uniform").pvalue for i in (0, 5) for k in range(4)]
    assert min(ps) > 0.01 / len(ps)
    with pytest.raises(ValueError):
        QC.sample(spec, m, np.random.default_rng(12), given20={"W_E": np.zeros((m, 3))})


def test_deterministic_given_rng():
    spec = make_spec(nu=5.0, regime=True)
    a = QC.sample(spec, 500, np.random.default_rng(13))
    b = QC.sample(spec, 500, np.random.default_rng(13))
    for key in ("W_M", "W_S", "W_E", "stress", "c", "u_stock", "u_tide"):
        assert np.array_equal(a[key], b[key])


# --------------------------------------------------------------------------- quantile mapping
def test_map_uniforms_knots_and_monotone():
    g = np.random.default_rng(14)
    n = 5
    knots = stats.norm.ppf(TAUS)
    q = np.sort(g.normal(0, 1, (n, len(TAUS))), axis=1) + np.arange(n)[:, None]
    u_k = np.tile(TAUS, (n, 1)).T                         # [Q, N] uniforms exactly at the knots
    x = QC.map_uniforms(u_k, q, TAUS)
    assert np.allclose(x, q.T, atol=1e-10)
    u = np.linspace(1e-6, 1 - 1e-6, 4001)[:, None].repeat(n, 1)
    x = QC.map_uniforms(u, q, TAUS)
    assert np.all(np.diff(x, axis=0) >= -1e-12)
    # identity when the quantiles are the standard-normal knots (horizon_heads.quantile_at_np convention)
    qid = np.tile(knots, (n, 1))
    uu = g.uniform(size=(100, n))
    assert np.allclose(QC.map_uniforms(uu, qid, TAUS), stats.norm.ppf(uu), atol=1e-9)
    # [M, N, H] uniforms with [N, H, Q] knots
    q3 = np.stack([q, q + 1.0], axis=1)                    # [N, 2, Q]
    u3 = g.uniform(size=(50, n, 1)).repeat(2, axis=2)     # the same uniform at both horizons
    x3 = QC.map_uniforms(u3, q3, TAUS)
    assert x3.shape == (50, n, 2)
    assert np.allclose(x3[:, :, 1] - x3[:, :, 0], 1.0)


def test_map_uniforms_matches_horizon_heads():
    hh = pytest.importorskip("marketcast.model.horizon_heads")
    g = np.random.default_rng(15)
    q = np.sort(g.normal(0, 1, (6, 11)), axis=1)
    u = g.uniform(size=(200, 6))
    ref = hh.quantile_at_np(q, stats.norm.ppf(u))
    assert np.allclose(QC.map_uniforms(u, q, np.array(hh.QUANTILES)), ref, atol=1e-10)


# --------------------------------------------------------------------------- daily Brownian bridge
def bm_anchor_values(cum_var, steps, m, rng):
    """Anchor values of a Brownian motion in cum_var time: the bridge must then be that Brownian motion."""
    tau = cum_var[:, np.asarray(steps) - 1]                # [N, A]
    dtau = np.diff(np.concatenate([np.zeros((tau.shape[0], 1)), tau], 1), axis=1)
    return np.cumsum(rng.standard_normal((m, tau.shape[0], tau.shape[1])) * np.sqrt(dtau), axis=2)


def make_cum_var(k=126):
    d = np.arange(1, k + 1, dtype=float)
    hi = np.where(d <= 21, 2.5, 1.0)                       # a high-volatility first month
    flat = np.ones(k)
    flat[70:75] = 0.0                                      # a flat (zero-variance) stretch inside a window
    return np.cumsum(np.stack([np.ones(k), hi, flat]), axis=1)


def test_bridge_passes_anchors_exactly_and_shapes():
    cv = make_cum_var()
    steps = list(GRID)
    rng = np.random.default_rng(16)
    av = bm_anchor_values(cv, steps, 200, rng)
    x = QC.bridge(av, steps, cv, np.random.default_rng(17))
    assert x.shape == (200, 3, 126)
    assert np.array_equal(x[:, :, np.array(steps) - 1], av)
    assert np.all(x[:, 2, 70:75] == x[:, 2, 69:70])        # zero variance -> no movement
    y = QC.bridge(av, steps, cv, np.random.default_rng(17))
    assert np.array_equal(x, y)


def test_bridge_increment_variance_follows_cum_var():
    m = 20000
    cv = make_cum_var()
    steps = list(GRID)
    av = bm_anchor_values(cv, steps, m, np.random.default_rng(18))
    x = QC.bridge(av, steps, cv, np.random.default_rng(19))
    inc = np.diff(np.concatenate([np.zeros((m, 3, 1)), x], axis=2), axis=2)
    dtau = np.diff(np.concatenate([np.zeros((3, 1)), cv], axis=1), axis=1)
    v = inc.var(axis=0)
    pos = dtau > 0
    assert np.all(np.abs(v[pos] / dtau[pos] - 1.0) < 5 * np.sqrt(2.0 / m)), np.abs(v[pos] / dtau[pos] - 1).max()
    assert np.all(v[~pos] < 1e-20)
    # the high-volatility first month really carries more of the wiggle
    assert v[1, :20].mean() > 2.0 * v[0, :20].mean()


def test_bridge_with_rollout_start():
    m = 5000
    k0 = 20
    cv = make_cum_var()
    rng = np.random.default_rng(20)
    start = np.cumsum(rng.standard_normal((m, 3, k0)) * np.sqrt(np.diff(np.concatenate([np.zeros((3, 1)),
                                                                     cv[:, :k0]], 1), axis=1)), axis=2)
    later = [63, 84, 126]
    tau = cv[:, np.array(later) - 1] - cv[:, k0 - 1:k0]
    dtau = np.diff(np.concatenate([np.zeros((3, 1)), tau], 1), axis=1)
    av = start[:, :, -1:] + np.cumsum(rng.standard_normal((m, 3, 3)) * np.sqrt(dtau), axis=2)
    x = QC.bridge(av, later, cv, np.random.default_rng(21), start=start)
    assert x.shape == (m, 3, 126)
    assert np.array_equal(x[:, :, :k0], start)
    assert np.array_equal(x[:, :, np.array(later) - 1], av)
    inc = np.diff(x, axis=2)[:, :, k0 - 1:]                 # days k0+1 .. 126
    dt = np.diff(cv, axis=1)[:, k0 - 1:]
    pos = dt > 0
    v = inc.var(0)
    assert np.all(np.abs(v[pos] / dt[pos] - 1.0) < 5 * np.sqrt(2.0 / m))


def test_bridge_rejects_bad_time():
    cv = make_cum_var()
    av = np.zeros((4, 3, 4))
    bad = cv.copy()
    bad[0, 50] = bad[0, 49] - 0.1
    with pytest.raises(ValueError):
        QC.bridge(av, list(GRID), bad, np.random.default_rng(0))
    with pytest.raises(ValueError):
        QC.bridge(av, [20, 84, 63, 126], cv, np.random.default_rng(0))
    # a 1-D cum_var term structure is shared by all stocks
    x = QC.bridge(av, list(GRID), np.arange(1, 127, dtype=float), np.random.default_rng(0))
    assert x.shape == (4, 3, 126)


# --------------------------------------------------------------------------- validation and speed
def test_spec_validation():
    sp = make_spec()
    with pytest.raises(ValueError):
        QC.CopulaSpec(beta=sp.beta, gamma=sp.gamma, sector=sp.sector + 5, s_m=sp.s_m, s_s=sp.s_s, s_e=sp.s_e,
                      R_up=sp.R_up)
    with pytest.raises(ValueError):
        QC.CopulaSpec(beta=sp.beta, gamma=sp.gamma, sector=sp.sector, s_m=sp.s_m, s_s=sp.s_s, s_e=sp.s_e,
                      R_up=2.0 * sp.R_up)
    with pytest.raises(ValueError):
        QC.CopulaSpec(beta=sp.beta, gamma=sp.gamma, sector=sp.sector, s_m=sp.s_m, s_s=sp.s_s, s_e=sp.s_e,
                      R_up=sp.R_up, regime_anchor=50)


def test_speed_1000_paths_500_stocks():
    n, s = 500, 23
    g = np.random.default_rng(22)
    R = np.corrcoef(g.standard_normal((s, 200)))
    R2 = 0.5 * R + 0.5 * np.full((s, s), 0.6) + 0.5 * 0.4 * np.eye(s)
    np.fill_diagonal(R2, 1.0)
    spec = QC.CopulaSpec(beta=g.uniform(0.5, 1.5, n), gamma=g.uniform(0.2, 1.2, n), sector=g.integers(-1, s, n),
                         s_m=np.ones(4), s_s=np.ones((s, 4)) * 0.7, s_e=np.ones((n, 4)) * 1.3,
                         R_up=R, R_down=R2, nu=5.0)
    QC.sample(spec, 50, np.random.default_rng(0))         # warm-up
    t0 = time.perf_counter()
    out = QC.sample(spec, 1000, np.random.default_rng(23))
    dt = time.perf_counter() - t0
    assert out["u_stock"].shape == (1000, 500, 4)
    assert dt < 5.0, dt
