"""Q4.1 estimated loadings and sector correlations (graph/loadings.py) on synthetic markets with planted structure.

    1  planted betas / gammas (0.6 / 1.4 and 1.4 / 0.6 held-in, 0.8 / 1.3 held-out) are recovered; a noisy
       short-history stock is shrunk toward its sector mean; a stock with < 52 weeks gets the sector prior and a flag;
       stocks of the "Unclassified" sector get sector -1 and gamma 0;
    2  point in time: garbage in every row after refresh r leaves refresh r and earlier bit-identical;
    3  held-out isolation: garbage (and a huge traded value) in held-out columns changes no held-in value, no matrix,
       no variance, no prior and no nu;
    4  R_up / R_down are symmetric positive-definite correlation matrices, and on a market where sectors co-move more
       in down weeks the down matrix has the larger mean off-diagonal;
    5  nu is recovered roughly on planted t(5) weekly data (shared stress mixing) and is large on Gaussian data;
    6  the loader: at(row) returns the latest refresh <= row, save / load round trip.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from marketcast.graph import loadings as LD

N_WEEKS = 300
T = 5 * N_WEEKS
SECTORS = ["Big", "S1", "S2", "S3", "S4", "Unclassified"]


class FakePanel:
    def __init__(self, arrays: dict, dates: pd.DatetimeIndex, heldout: np.ndarray, keys: np.ndarray):
        self._a, self.dates, self._ho, self.keys = arrays, dates, heldout, keys

    def __getitem__(self, name):
        return self._a[name]

    @property
    def heldout(self):
        return self._ho

    def market(self):
        return pd.DataFrame({"session_bad": np.zeros(len(self.dates), dtype=bool)}, index=self.dates)


def _tree(sec_of: np.ndarray, sectors: list[str]) -> dict:
    """One industry per sector; two macro sectors."""
    k = len(sec_of)
    return {"industries": [f"{s} | {s}-ind" for s in sectors], "sectors": list(sectors),
            "macros": ["Mac0", "Mac1"], "stock_industry": [int(s) for s in sec_of], "industry_sector": list(range(len(sectors))),
            "sector_macro": [i % 2 for i in range(len(sectors))], "keys": [f"S{i:03d}" for i in range(k)]}


def _arrays(r: np.ndarray, sig: np.ndarray, tv: np.ndarray) -> dict:
    t_n, k = r.shape
    return {"ell": r.astype(np.float32), "z": (r / sig[None, :]).astype(np.float32), "sigma": np.tile(sig, (t_n, 1)).astype(np.float32),
            "med_turn60": np.tile(tv, (t_n, 1)).astype(np.float32), "member500": np.ones((t_n, k), bool),
            "member1000": np.ones((t_n, k), bool), "stale": np.zeros((t_n, k), bool), "jump_unexplained": np.zeros((t_n, k), bool)}


# --------------------------------------------------------------------------- the main synthetic market
def _market(seed: int = 0):
    """Sector 0 is big (15 held-in stocks with 8x the traded value), sectors 1-4 small (12 held-in each), each of
    sectors 0-4 has one held-out stock, and 3 "Unclassified" stocks have no sector current. Weekly regimes: in down
    weeks the market drifts down and a common shock h hits the small sectors (Longin-Solnik asymmetry)."""
    rng = np.random.default_rng(seed)
    sec_of, ho, tv = [], [], []
    for s, n_in in enumerate((15, 12, 12, 12, 12)):
        sec_of += [s] * (n_in + 1)
        ho += [False] * n_in + [True]
        tv += [8e6 if s == 0 else 1e6] * (n_in + 1)
    sec_of += [5] * 3
    ho += [False] * 3
    tv += [1e6] * 3
    sec_of, ho, tv = np.array(sec_of), np.array(ho), np.array(tv)
    k = len(sec_of)
    first = {s: int(np.flatnonzero(sec_of == s)[0]) for s in range(6)}
    P1, P2 = first[1], first[2]                                   # planted held-in stocks
    N, V = first[3], first[4]                                     # noisy short history / very short history
    H = int(np.flatnonzero(ho & (sec_of == 3))[0])                # planted held-out stock
    tv[N] = 1e5                                                   # N's noise must not swamp its own sector aggregate
    beta, gamma = np.ones(k), np.ones(k)
    for s in range(5):
        idx = np.flatnonzero((sec_of == s) & ~ho)
        for arr in (beta, gamma):
            arr[idx] = rng.uniform(0.6, 1.4, len(idx))
        beta[P1], gamma[P1], beta[P2], gamma[P2] = 0.6, 1.4, 1.4, 0.6
        beta[N] = gamma[N] = beta[V] = gamma[V] = 1.0
        fixed = np.isin(idx, (P1, P2, N, V))
        for arr in (beta, gamma):                                 # held-in sector means are exactly 1
            arr[idx[~fixed]] += (len(idx) - arr[idx].sum()) / (~fixed).sum()
    beta[H], gamma[H] = 0.8, 1.3
    gamma[sec_of == 5] = 0.0

    week = np.arange(T) // 5
    down = rng.random(N_WEEKS) < 0.5
    dn = down[week]
    f_m = np.where(dn, -0.006, 0.006) + 0.006 * rng.standard_normal(T)
    h = np.where(dn, 0.008, 0.001) * rng.standard_normal(T)
    a = np.zeros((T, 6))
    a[:, 0] = 0.002 * rng.standard_normal(T)
    a[:, 1:5] = h[:, None] + 0.004 * rng.standard_normal((T, 4))
    w_sec = np.array([np.where((sec_of == s) & ~ho, tv, 0).sum() for s in range(6)])
    c = (a[:, :5] * w_sec[:5]).sum(axis=1) / w_sec[:5].sum()
    u = a.copy()
    u[:, :5] -= c[:, None]                                        # traded-value-weighted sector currents sum to 0
    u[:, 5] = 0.0
    sig = np.full(k, 0.015)
    sig[N] = 0.045
    e = 0.003 * rng.standard_normal((T, k))                       # se(gamma) ~ 0.05 over 104 weeks
    e[:, N] = 0.04 * rng.standard_normal(T)
    r = beta[None, :] * f_m[:, None] + gamma[None, :] * u[:, sec_of] + e
    r[: T - 5 * 70, N] = np.nan                                   # listed 70 weeks before the end
    r[: T - 5 * 30, V] = np.nan                                   # listed 30 weeks before the end
    keys = np.array([f"S{i:03d}" for i in range(k)])
    panel = FakePanel(_arrays(r, sig, tv), pd.bdate_range("2004-06-01", periods=T), ho, keys)
    info = dict(P1=P1, P2=P2, N=N, V=V, H=H, sec_of=sec_of, beta=beta, gamma=gamma)
    return panel, _tree(sec_of, SECTORS), info


@pytest.fixture(scope="module")
def built():
    panel, tree, info = _market()
    return panel, tree, info, LD.build(panel, tree)


def _snap_last(out):
    return LD.Loadings.from_arrays(out).at(int(out["refresh_rows"][-1]))


def test_planted_loadings_recovered_and_shrunk(built):
    panel, tree, info, out = built
    s = _snap_last(out)
    P1, P2, N, V, H = (info[k] for k in ("P1", "P2", "N", "V", "H"))
    # LOO sector of a planted stock carries (12 - beta)/11 of the market: about 0.05 of bias on top of se ~0.04
    assert abs(s.beta_raw[P1] - 0.6) < 0.15 and abs(s.gamma_raw[P1] - 1.4) < 0.15
    assert abs(s.beta_raw[P2] - 1.4) < 0.15 and abs(s.gamma_raw[P2] - 0.6) < 0.15
    assert abs(s.beta_raw[H] - 0.8) < 0.15 and abs(s.gamma_raw[H] - 1.3) < 0.15      # held-out: own fit vs held-in aggregates
    assert s.n_obs[P1] == 104 and s.flags[P1] == 0
    for i in (P1, P2):                                                               # shrunk toward the sector, not past it
        sec_mean = float(s.beta_sec_mean[s.sector[i]])
        assert abs(s.beta[i] - sec_mean) <= abs(s.beta_raw[i] - sec_mean) + 1e-9
        assert 0.7 < s.w_beta[i] <= 1.0
    assert abs(s.beta[P1] - 0.6) < 0.2 and abs(s.gamma[P1] - 1.4) < 0.2
    # noisy short history (70 weeks, 7x the noise): a large se pulls it strongly toward its sector mean
    assert 52 <= s.n_obs[N] <= 70 and s.flags[N] == 0
    assert s.beta_se[N] > 3 * s.beta_se[P1] and s.w_beta[N] < 0.6 and s.w_gamma[N] < 0.6
    sec3 = float(s.beta_sec_mean[3])
    assert abs(s.beta[N] - sec3) < abs(s.beta_raw[N] - sec3) or abs(s.beta_raw[N] - sec3) < 1e-6
    # under 52 weeks: the sector prior (equal-weighted mean of the fitted held-in members) and a flag
    assert s.n_obs[V] < LD.MIN_WEEKS and s.flags[V] & LD.FLAG_SHORT
    fitted4 = (s.sector == 4) & ~panel.heldout & (s.n_obs >= LD.MIN_WEEKS)
    assert s.beta[V] == pytest.approx(float(np.mean(s.beta_raw[fitted4])), abs=1e-5)
    assert s.gamma[V] == pytest.approx(float(np.mean(s.gamma_raw[fitted4])), abs=1e-5)
    # Unclassified: no sector current
    unc = info["sec_of"] == 5
    assert (s.sector[unc] == -1).all() and (s.gamma[unc] == 0).all() and (s.flags[unc] & LD.FLAG_NO_SECTOR).all()
    assert np.all(np.abs(s.beta[unc] - 1.0) < 0.15)
    # cross-section: held-in loadings track the planted ones where the current is identifiable (sector 0's current is
    # tiny by construction, se(gamma) ~0.18 there, so its gammas are rightly shrunk about halfway: checked separately)
    hin = ~panel.heldout & np.isin(info["sec_of"], (1, 2, 3, 4)) & ~np.isin(np.arange(len(unc)), (N, V))
    assert np.corrcoef(s.beta[hin], info["beta"][hin])[0, 1] > 0.9
    assert np.corrcoef(s.gamma[hin], info["gamma"][hin])[0, 1] > 0.9
    big = ~panel.heldout & (info["sec_of"] == 0)
    assert np.median(s.gamma_se[big]) > 2 * np.median(s.gamma_se[hin]) and np.mean(s.w_gamma[big]) < np.mean(s.w_gamma[hin])
    # residual variance ~ 5 days x 0.003^2 for an ordinary stock
    assert s.resid_var_w[P1] == pytest.approx(5 * 0.003 ** 2, rel=0.35)
    assert s.mkt_var_w > 0 and np.all(s.sec_var_w[:5] > 0)
    assert list(s.sector_names) == SECTORS


def test_values_use_only_rows_up_to_the_refresh(built):
    panel, tree, info, out = built
    rr = out["refresh_rows"]
    cut = int(rr[len(rr) // 2])
    rng = np.random.default_rng(7)
    arrays = {k: np.array(v, copy=True) for k, v in panel._a.items()}
    for k in ("ell", "z"):
        arrays[k][cut + 1:] = rng.standard_normal(arrays[k][cut + 1:].shape) * 0.05
    arrays["med_turn60"][cut + 1:] = rng.uniform(1, 1e7, arrays["med_turn60"][cut + 1:].shape)
    for k in ("member500", "member1000"):
        arrays[k][cut + 1:] = rng.random(arrays[k][cut + 1:].shape) > 0.5
    out2 = LD.build(FakePanel(arrays, panel.dates, panel.heldout, panel.keys), tree)
    np.testing.assert_array_equal(out["refresh_rows"], out2["refresh_rows"])
    upto = np.flatnonzero(rr <= cut)
    assert len(upto) > 20
    for key in LD.PER_REFRESH:
        np.testing.assert_array_equal(out[key][upto], out2[key][upto], err_msg=key)
    later = np.flatnonzero(rr > cut)
    assert not np.array_equal(out["beta"][later], out2["beta"][later], equal_nan=True)       # garbage did reach later refreshes
    assert not np.array_equal(out["R_down"][later], out2["R_down"][later], equal_nan=True)


def test_heldout_columns_never_move_held_in_values(built):
    panel, tree, info, out = built
    rng = np.random.default_rng(11)
    ho = np.flatnonzero(panel.heldout)
    arrays = {k: np.array(v, copy=True) for k, v in panel._a.items()}
    arrays["ell"][:, ho] = rng.standard_normal((T, len(ho))) * 0.08
    arrays["z"][:, ho] = arrays["ell"][:, ho] / 0.015
    arrays["med_turn60"][:, ho] = 1e12                                    # would dominate any aggregate it entered
    out2 = LD.build(FakePanel(arrays, panel.dates, panel.heldout, panel.keys), tree)
    hin = ~panel.heldout
    for key in LD.PER_REFRESH:
        a, b = out[key], out2[key]
        if key in LD.PER_STOCK:
            np.testing.assert_array_equal(a[:, hin], b[:, hin], err_msg=key)
        else:
            np.testing.assert_array_equal(a, b, err_msg=key)               # matrices, variances, priors, nu
    assert not np.array_equal(out["beta_raw"][:, ho], out2["beta_raw"][:, ho], equal_nan=True)   # their own rows did change


def test_sector_correlations_are_valid_and_asymmetric(built):
    panel, tree, info, out = built
    off = ~np.eye(len(SECTORS), dtype=bool)
    for name in ("R_up", "R_down"):
        R = out[name].astype(np.float64)
        assert np.isfinite(R).all()
        np.testing.assert_allclose(R, np.swapaxes(R, 1, 2), atol=1e-6)
        np.testing.assert_allclose(np.diagonal(R, axis1=1, axis2=2), 1.0, atol=1e-5)
        assert np.linalg.eigvalsh(R).min() > 0
        assert np.abs(R[:, off]).max() <= 1.0
    small = np.ix_([1, 2, 3, 4], [1, 2, 3, 4])
    m_dn = np.array([R[small][~np.eye(4, dtype=bool)].mean() for R in out["R_down"]])
    m_up = np.array([R[small][~np.eye(4, dtype=bool)].mean() for R in out["R_up"]])
    assert (m_dn > m_up + 0.2).mean() > 0.95
    md_all = out["R_down"][:, off].mean(axis=1)
    mu_all = out["R_up"][:, off].mean(axis=1)
    assert md_all.mean() > mu_all.mean() + 0.05
    assert (out["n_down"] + out["n_up"] == LD.WINDOW_WEEKS).all() and out["n_down"].min() > 30


# --------------------------------------------------------------------------- nu
def _t_market(nu: float | None, seed: int = 3, n_weeks: int = 600):
    """4 equal sectors x 5 stocks; weekly market and sector shocks share one stress scalar per week (a factor
    t-copula with nu degrees of freedom, or Gaussian if nu is None), spread evenly over the week's 5 sessions."""
    rng = np.random.default_rng(seed)
    t_n = 5 * n_weeks
    sec_of = np.repeat(np.arange(4), 5)
    k = len(sec_of)
    mix = np.ones(n_weeks) if nu is None else np.sqrt(nu / rng.chisquare(nu, n_weeks))
    fm = 0.03 * mix * rng.standard_normal(n_weeks)
    a = 0.02 * mix[:, None] * rng.standard_normal((n_weeks, 4))
    u = a - a.mean(axis=1, keepdims=True)
    wk = np.arange(t_n) // 5
    r = (fm[wk, None] + u[wk][:, sec_of]) / 5 + 0.0005 * rng.standard_normal((t_n, k))
    keys = np.array([f"S{i:03d}" for i in range(k)])
    panel = FakePanel(_arrays(r, np.full(k, 0.015), np.full(k, 1e6)), pd.bdate_range("2004-06-01", periods=t_n),
                      np.zeros(k, bool), keys)
    return panel, _tree(sec_of, ["A", "B", "C", "D"])


def test_nu_recovered_on_planted_t5():
    panel, tree = _t_market(5.0)
    out = LD.build(panel, tree)
    nu = out["nu"]
    assert np.isfinite(nu).all() and (nu >= LD.NU_BOUNDS[0]).all() and (nu <= LD.NU_BOUNDS[1]).all()
    assert 3.3 <= nu[-1] <= 8.0
    panel_g, tree_g = _t_market(None)
    assert LD.build(panel_g, tree_g)["nu"][-1] > 12.0


# --------------------------------------------------------------------------- the loader
def test_loader_at_and_round_trip(built, tmp_path):
    panel, tree, info, out = built
    L = LD.Loadings.from_arrays(out)
    rr = out["refresh_rows"]
    assert (np.diff(rr) == LD.REFRESH_EVERY).all()
    s = L.at(int(rr[3]) + 4)
    assert s.refresh_row == int(rr[3])
    np.testing.assert_array_equal(s.beta, out["beta"][3])
    assert s.R_up.shape == (len(SECTORS), len(SECTORS)) and s.sec_var_w.shape == (len(SECTORS),)
    with pytest.raises(LookupError):
        L.at(int(rr[0]) - 1)
    p = tmp_path / "loadings.npz"
    LD.save(out, p)
    L2 = LD.Loadings.load(p, panel=panel)
    s2 = L2.at(int(rr[-1]) + 100)
    np.testing.assert_array_equal(s2.gamma, out["gamma"][-1])
    assert s2.nu == pytest.approx(float(out["nu"][-1]))
    assert list(L2.keys) == list(panel.keys)
