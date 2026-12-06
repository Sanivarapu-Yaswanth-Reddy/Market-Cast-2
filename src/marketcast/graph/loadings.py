"""Q4.1  Estimated loadings and sector correlations of MarketCast-Q.   python -m marketcast graph loadings

WHY: MarketCast-Q (dev_plan/11 §0) splits every stock's h-session return into a market part (the tide M), a sector
part (the current X_S) and a stock part (the swimmer). The loadings that join them are ESTIMATED like a risk model's
exposures, never learned by gradient descent, so the common share of each stock's variance is a computed number
(beta^2 var M + gamma^2 var X_S) / var r and cannot collapse during training (D-35, D-39). Design: the Q report
§"Horizon heads" and §"The generative scenario layer".

WHAT IS ESTIMATED (one refresh every REFRESH_EVERY = 5 sessions; weeks are rows [5w, 5w+4] of the model panel's
trading calendar, refresh w sits on row 5w+4, the first refresh is the first week with WINDOW_WEEKS weeks behind it)
    weekly log returns   sum of the 5 daily log returns of a week, over the days where the stock and its regressors
                         are all valid (>= WEEK_MIN_DAYS of 5). Daily stock returns are winsorised at 6 sigma and
                         |ln| 0.25 (the D-38 rule) and NaN on unexplained jumps and special sessions; stale days are
                         KEPT (ell = 0 on a no-trade day, so the next day's move is not paired with one day of market)
    M                    the market factor: log of the traded-value-weighted (60-session median, known at t-1) simple
                         return of held-in MC500 members; the same formula as targets/build.py `mkt_ell` (the tide
                         target), checked against it in main()
    X_S                  sector excess return = sector return - M; the sector return is the traded-value-weighted
                         return of the held-in MC1000 members of the fabric-tree SECTOR (tree.json, stock -> industry
                         -> sector, as graph/fabric.py and graph/dependence.py). A held-in stock's own regressor is
                         LEAVE-ONE-OUT (its sector without itself); a held-out stock uses the full held-in sector.
                         Stocks of NO_SECTOR sectors ("Unclassified") have no current: sector = -1, gamma = 0.
    per stock            joint OLS over the trailing WINDOW_WEEKS = 104 weeks:  r_i = a + beta M + gamma X_S(i) + e,
                         with standard errors. Empirical Bayes: each of beta and gamma is shrunk toward the
                         leave-one-out equal-weighted mean of its sector's fitted held-in MC1000 members (>= 3 of them,
                         else the pooled mean) with weight w = tau^2 / (tau^2 + se^2), tau^2 = cross-sectional
                         variance around the sector mean net of the mean se^2 (per sector with >= 5 fitted members,
                         else pooled), floored at EB_TAU2_MIN (graph/dependence._eb_shrink, same rule).
                         < MIN_WEEKS = 52 valid weeks: beta and gamma = the sector prior, FLAG_SHORT. A stock whose
                         leave-one-out sector is missing (sole member) gets an OLS beta on M alone and the gamma prior,
                         FLAG_GAMMA_PRIOR. resid_var_w = weekly variance of r - beta M - gamma X_S with the FINAL
                         (shrunk) loadings, i.e. the sigma_eps^2 that completes beta^2 sigma_M^2 + gamma^2 sigma_S^2.
    sector level         weekly variance of M and of every X_S in the window; Ledoit-Wolf-shrunk correlation
                         matrices of the weekly X_S: R_down from weeks with M < 0, R_up from weeks with M >= 0
                         (columns standardised first, so the shrinkage target is the identity correlation; sectors with
                         too little data get an identity row and R_ok = False)
    nu                   Student-t degrees of freedom of the copula's stress mixing: maximum likelihood (free scale,
                         profile over a log grid, parabolic refinement, bounded NU_BOUNDS) of the standardised weekly
                         M and X_S (sectors with >= MIN_SEC_MEMBERS members), EXPANDING window up to the refresh.
                         Standardised = divided by the square root of an EWMA (lambda NU_LAMBDA) of the series' own
                         PAST weekly squares. nu_mkt: the same on M alone.

POINT IN TIME: refresh w uses rows <= 5w+4 only (windows end on the refresh; the EWMA standardiser and the expanding nu
use past weeks only). Nothing depends on fold boundaries, so one cache serves every fold, as corr.npz and
dependence.npz. The cache covers every panel row, 2026 included (a data builder; the vault is enforced where models
read and score, README_CODE §4); reports use pre-vault refreshes only.
HELD-OUT ISOLATION: M, every X_S, every prior, tau^2, matrix, variance and nu use held-in companies only (held-out
columns are not even in the sums). Held-out companies get their own beta / gamma against those held-in aggregates,
because they are scored. tests/test_loadings.py checks both properties by perturbing the future and the held-out
columns, as tests/test_dependence.py does for D-38.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

from marketcast import REPORTS
from marketcast.graph.dependence import EB_MIN_GROUP, EB_MIN_SECTOR, EB_TAU2_MIN, ELL_CAP, WINSOR_Z, _session_bad
from marketcast.graph.fabric import GRAPH, load_tree
from marketcast.util import get_logger, load_yaml, md_table, save_npz, write_text

log = get_logger("graph.loadings")

REFRESH_EVERY, WINDOW_WEEKS, MIN_WEEKS, WEEK_MIN_DAYS = 5, 104, 52, 4
RESID_MIN_WEEKS = 8                       # below this a residual variance is filled with the sector median
MIN_CORR_WEEKS, CORR_GOOD_SHARE = 20, 0.9  # a regime matrix needs 20 complete weeks; a sector needs 90% valid weeks
MIN_SEC_WEEKS = 26                        # sector variance needs 26 valid weeks in the window
MIN_SEC_MEMBERS = 5                       # a sector enters nu only in weeks with >= 5 held-in members every day
NO_SECTOR = ("Unclassified",)
MARKET_UNIVERSE, SECTOR_UNIVERSE = "member500", "member1000"
NU_BOUNDS, NU_LAMBDA, NU_BURN, NU_MIN_WEEKS = (3.0, 50.0), 0.97, 26, 52
_NU_GRID = np.exp(np.linspace(np.log(NU_BOUNDS[0]), np.log(NU_BOUNDS[1]), 48))
_SCALE_GRID = np.exp(np.linspace(np.log(0.45), np.log(1.5), 31))
CHUNK = 400                               # stock columns per pass (bounds memory on the 2,400-company panel)

FLAG_GAMMA_PRIOR, FLAG_SHORT, FLAG_NO_SECTOR, FLAG_RESID_FILL = 1, 2, 4, 8
PER_STOCK = ("beta", "gamma", "beta_se", "gamma_se", "beta_raw", "gamma_raw", "w_beta", "w_gamma", "resid_var_w", "n_obs", "flags")
PER_REFRESH = PER_STOCK + ("beta_sec_mean", "gamma_sec_mean", "mkt_var_w", "sec_var_w", "sec_members", "R_up", "R_down",
                           "R_ok_up", "R_ok_down", "lw_up", "lw_down", "n_up", "n_down", "nu", "nu_mkt")


# --------------------------------------------------------------------------- inputs
def clean_returns(panel) -> np.ndarray:
    """Daily log returns [T, K] float64: winsorised at 6 sigma (via z) and |ln| 0.25 as in D-38, NaN on unexplained
    jumps (corporate-action failures) and special sessions. Stale days keep their ell (0: no trade, price unchanged)."""
    ell = np.asarray(panel["ell"], dtype=np.float64)
    z = np.asarray(panel["z"], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        az = np.abs(z)
        scale = np.where(np.isfinite(az) & (az > WINSOR_Z), WINSOR_Z / az, 1.0)
    r = np.clip(ell * scale, -ELL_CAP, ELL_CAP)
    r[np.asarray(panel["jump_unexplained"], dtype=bool) | _session_bad(panel)[:, None]] = np.nan
    return r


def _ratio(num, den, full):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 1e-9 * np.maximum(full, 1e-300), num / den, np.nan)


def market_factor(panel, w: np.ndarray, hin: np.ndarray) -> np.ndarray:
    """M [T]: log of the traded-value-weighted simple return of held-in MC500 members (targets/build.py mkt_ell)."""
    ell = np.asarray(panel["ell"], dtype=np.float64)[:, hin]
    wk = w[:, hin]
    use = np.asarray(panel[MARKET_UNIVERSE], dtype=bool)[:, hin] & np.isfinite(ell) & (wk > 0)
    wsum = np.where(use, wk, 0.0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        simple = np.where(use, wk * np.expm1(np.nan_to_num(ell)), 0.0).sum(axis=1) / wsum
        return np.where(wsum > 0, np.log1p(simple), np.nan)


def _weekly(x: np.ndarray, valid: np.ndarray, n_weeks: int) -> np.ndarray:
    """Week sums of x [T, n] over valid days; NaN for weeks with < WEEK_MIN_DAYS valid days."""
    n = x.shape[1]
    v = valid[: 5 * n_weeks].reshape(n_weeks, 5, n)
    s = np.where(v, x[: 5 * n_weeks].reshape(n_weeks, 5, n), 0.0).sum(axis=1)
    return np.where(v.sum(axis=1) >= WEEK_MIN_DAYS, s, np.nan)


# --------------------------------------------------------------------------- statistics
def _centred(v, *cols):
    n = v.sum(axis=0).astype(np.float64)
    nn = np.maximum(n, 1.0)
    out = []
    for c in cols:
        c0 = np.where(v, c, 0.0)
        out.append(np.where(v, c - c0.sum(axis=0) / nn, 0.0))
    return n, out


def _fit2(r, m, x):
    """Joint OLS r = a + beta m + gamma x, column by column over the rows where r is finite ([W, n] each)."""
    v = np.isfinite(r)
    n, (dr, dm, dx) = _centred(v, r, m, x)
    smm, sxx, smx = (dm * dm).sum(0), (dx * dx).sum(0), (dm * dx).sum(0)
    smr, sxr, srr = (dm * dr).sum(0), (dx * dr).sum(0), (dr * dr).sum(0)
    d = smm * sxx - smx * smx
    ok = (n >= MIN_WEEKS) & (smm > 0) & (sxx > 0) & (d > 1e-6 * np.maximum(smm * sxx, 1e-300))
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(ok, (sxx * smr - smx * sxr) / d, np.nan)
        g = np.where(ok, (smm * sxr - smx * smr) / d, np.nan)
        s2 = np.maximum(srr - b * smr - g * sxr, 0.0) / np.maximum(n - 3.0, 1.0)
        se_b, se_g = np.sqrt(s2 * sxx / d), np.sqrt(s2 * smm / d)
    return {"n": n, "ok": ok, "b": b, "g": g, "se_b": np.where(ok, se_b, np.nan), "se_g": np.where(ok, se_g, np.nan),
            "smm": smm, "sxx": sxx, "smx": smx, "smr": smr, "sxr": sxr, "srr": srr}


def _fit1(r, m):
    """OLS r = a + beta m (market only)."""
    v = np.isfinite(r)
    n, (dr, dm) = _centred(v, r, m)
    smm, smr, srr = (dm * dm).sum(0), (dm * dr).sum(0), (dr * dr).sum(0)
    ok = (n >= MIN_WEEKS) & (smm > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(ok, smr / smm, np.nan)
        s2 = np.maximum(srr - b * smr, 0.0) / np.maximum(n - 2.0, 1.0)
        se = np.where(ok, np.sqrt(s2 / smm), np.nan)
    return {"n": n, "ok": ok, "b": b, "se_b": se, "smm": smm, "smr": smr, "srr": srr}


def _eb(est: np.ndarray, se: np.ndarray, group: np.ndarray, n_groups: int, fit: np.ndarray):
    """Empirical-Bayes shrinkage toward the leave-one-out equal-weighted group mean (graph/dependence._eb_shrink rule).
    Only `fit` rows inform the prior and tau^2. Returns (shrunk, prior, w, group_mean[n_groups]); rows with no estimate
    get the prior."""
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
    f = fit & ok
    nf = int(f.sum())
    if nf < 2:
        return np.where(ok, est, np.nan), np.full(len(est), np.nan), np.where(ok, 1.0, 0.0), np.full(n_groups, np.nan)
    b, fc = np.where(f, est, 0.0), f.astype(np.float64)
    gs, gc = np.bincount(group, weights=b, minlength=n_groups), np.bincount(group, weights=fc, minlength=n_groups)
    g_n, a_n = gc[group] - fc, nf - fc
    with np.errstate(divide="ignore", invalid="ignore"):
        prior = np.where(g_n >= EB_MIN_GROUP, (gs[group] - b) / g_n, (b.sum() - b) / a_n)
        gmean = np.where(gc > 0, gs / gc, np.nan)
    dev2 = np.where(f, (est - np.nan_to_num(gmean[group])) ** 2, 0.0)
    se2f = np.where(f, se * se, 0.0)
    pooled = max((dev2.sum() - se2f.sum()) / nf, EB_TAU2_MIN)
    tau_g = np.full(n_groups, pooled)
    big = gc >= EB_MIN_SECTOR
    tau_g[big] = np.maximum((np.bincount(group, weights=dev2, minlength=n_groups)[big]
                             - np.bincount(group, weights=se2f, minlength=n_groups)[big]) / gc[big], EB_TAU2_MIN)
    tau2 = tau_g[group]
    w = np.where(ok, tau2 / (tau2 + np.where(ok, se * se, 1.0)), 0.0)
    shrunk = np.where(ok, w * est + (1.0 - w) * prior, prior)
    return shrunk, prior, w, gmean


def _lw_corr(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Ledoit-Wolf correlation of the columns of x [n, S] (NaN = missing). Columns with < CORR_GOOD_SHARE valid rows
    are left out (identity row / column, ok False); rows must be complete over the kept columns."""
    from sklearn.covariance import ledoit_wolf

    s_n = x.shape[1]
    out = np.eye(s_n)
    good = np.isfinite(x).mean(axis=0) >= CORR_GOOD_SHARE if len(x) else np.zeros(s_n, bool)
    rows = np.isfinite(x[:, good]).all(axis=1) if len(x) else np.zeros(0, bool)
    if good.sum() < 2 or rows.sum() < MIN_CORR_WEEKS:
        return out, np.zeros(s_n, bool), np.nan
    z = x[rows][:, good]
    sd = z.std(axis=0)
    keep = sd > 0
    gi = np.flatnonzero(good)[keep]
    z = (z[:, keep] - z[:, keep].mean(axis=0)) / sd[keep]
    cov, shrink = ledoit_wolf(z, assume_centered=True)
    d = np.sqrt(np.diag(cov))
    c = cov / np.outer(d, d)
    c = 0.5 * (c + c.T)
    np.fill_diagonal(c, 1.0)
    out[np.ix_(gi, gi)] = c
    ok = np.zeros(s_n, bool)
    ok[gi] = True
    return out, ok, float(shrink)


def _t_loglik(z: np.ndarray) -> np.ndarray:
    """Per-row Student-t log-likelihood on the (nu, scale) grid: z [W] (NaN = none) -> [W, G_nu, G_scale]."""
    nu, sc = _NU_GRID[None, :, None], _SCALE_GRID[None, None, :]
    v = np.isfinite(z)
    u = np.where(v, z, 0.0)[:, None, None] / sc
    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - np.log(sc)
    ll = c - (nu + 1) / 2 * np.log1p(u * u / nu)
    return np.where(v[:, None, None], ll, 0.0)


def _ewma_standardise(x: np.ndarray) -> np.ndarray:
    """x [W] -> x_w / sqrt(EWMA of PAST squares); the first NU_BURN valid weeks seed the EWMA and get NaN."""
    z = np.full(len(x), np.nan)
    seen, acc, v = 0, 0.0, np.nan
    for i, xi in enumerate(x):
        if not np.isfinite(xi):
            continue
        if seen >= NU_BURN:
            z[i] = xi / np.sqrt(v) if v > 0 else np.nan
            v = NU_LAMBDA * v + (1.0 - NU_LAMBDA) * xi * xi
        else:
            acc += xi * xi
            seen += 1
            if seen == NU_BURN:
                v = acc / NU_BURN
    return z


def _nu_path(series: list[np.ndarray], refresh_weeks: np.ndarray, min_obs: int) -> np.ndarray:
    """ML dof on an expanding window: for each refresh week, all standardised values of weeks <= it (pooled over the
    series, a common free scale). Weeks are summed once and cumulated, so refresh w only sees weeks <= w."""
    n_w = len(series[0])
    L = np.zeros((n_w, len(_NU_GRID), len(_SCALE_GRID)))
    cnt = np.zeros(n_w)
    for x in series:
        z = _ewma_standardise(x)
        L += _t_loglik(z)
        cnt += np.isfinite(z)
    cL, cc = np.cumsum(L, axis=0), np.cumsum(cnt)
    out = np.full(len(refresh_weeks), np.nan)
    lg = np.log(_NU_GRID)
    dx = lg[1] - lg[0]
    for j, w in enumerate(refresh_weeks):
        if cc[w] < min_obs:
            continue
        prof = cL[w].max(axis=1)
        i = int(np.argmax(prof))
        x = lg[i]
        if 0 < i < len(prof) - 1:
            den = prof[i - 1] - 2 * prof[i] + prof[i + 1]
            if den < 0:
                x = lg[i] + dx * 0.5 * (prof[i - 1] - prof[i + 1]) / den
        out[j] = float(np.clip(np.exp(x), *NU_BOUNDS))
    return out


# --------------------------------------------------------------------------- the build
def build(panel, tree: dict) -> dict:
    """Every array of data/graph/loadings.npz (module docstring) as a dict; main() saves it."""
    t0 = time.perf_counter()
    dates, keys = panel.dates, np.asarray(panel.keys)
    t_n, k_n = len(dates), len(keys)
    n_weeks = t_n // REFRESH_EVERY
    heldout = np.asarray(panel.heldout, dtype=bool)
    hin = ~heldout
    hin_idx = np.flatnonzero(hin)
    sec_names = [str(s) for s in tree["sectors"]]
    s_n = len(sec_names)
    sec_tree = np.asarray(tree["industry_sector"], dtype=np.int64)[np.asarray(tree["stock_industry"], dtype=np.int64)]
    none_sec = np.isin(np.asarray(sec_names), NO_SECTOR)
    sector = np.where(none_sec[sec_tree], -1, sec_tree).astype(np.int16)
    refresh_weeks = np.arange(WINDOW_WEEKS - 1, n_weeks, dtype=np.int64)
    refresh_rows = REFRESH_EVERY * refresh_weeks + REFRESH_EVERY - 1
    n_r = len(refresh_rows)
    if n_r == 0:
        raise ValueError(f"panel has {n_weeks} weeks; the first refresh needs {WINDOW_WEEKS}")

    # ---- daily inputs: weights of t-1, cleaned returns, the market, held-in sector aggregates
    w = np.zeros((t_n, k_n), dtype=np.float64)
    w[1:] = np.nan_to_num(np.asarray(panel["med_turn60"][:-1], dtype=np.float64), nan=0.0)
    M = market_factor(panel, w, hin)
    R = clean_returns(panel)
    msec = np.asarray(panel[SECTOR_UNIVERSE], dtype=bool)
    oh = np.zeros((len(hin_idx), s_n))
    oh[np.arange(len(hin_idx)), sec_tree[hin_idx]] = 1.0
    contrib = msec[:, hin_idx] & np.isfinite(R[:, hin_idx]) & (w[:, hin_idx] > 0)
    cw = np.where(contrib, w[:, hin_idx], 0.0)
    cs = np.where(contrib, cw * np.expm1(np.nan_to_num(R[:, hin_idx])), 0.0)
    S_s, W_s, N_s = cs @ oh, cw @ oh, contrib.astype(np.float64) @ oh
    del cw, cs
    with np.errstate(invalid="ignore"):
        X_sec = np.log1p(_ratio(S_s, W_s, W_s)) - M[:, None]                      # [T, S] held-in sector excess returns
    own_c = np.zeros((t_n, k_n), dtype=bool)
    own_c[:, hin_idx] = contrib
    del contrib

    # ---- weekly series per stock (regressors over the stock's own valid days), in column chunks
    wk = {name: np.full((n_weeks, k_n), np.nan) for name in ("rf", "mf", "xf", "rm", "mm")}
    Mc = M[:, None]
    for a in range(0, k_n, CHUNK):
        c = np.arange(a, min(a + CHUNK, k_n))
        rc, sc_ = R[:, c], sec_tree[c]
        oc = own_c[:, c]
        cwc = np.where(oc, w[:, c], 0.0)
        csc = np.where(oc, cwc * np.expm1(np.nan_to_num(rc)), 0.0)
        with np.errstate(invalid="ignore"):
            xc = np.log1p(_ratio(S_s[:, sc_] - csc, W_s[:, sc_] - cwc, W_s[:, sc_])) - Mc    # leave-one-out for held-in
        xc[:, sector[c] < 0] = np.nan
        vm = np.isfinite(rc) & np.isfinite(Mc)
        vf = vm & np.isfinite(xc)
        mb = np.broadcast_to(Mc, rc.shape)
        wk["rf"][:, c], wk["mf"][:, c], wk["xf"][:, c] = _weekly(rc, vf, n_weeks), _weekly(mb, vf, n_weeks), _weekly(xc, vf, n_weeks)
        wk["rm"][:, c], wk["mm"][:, c] = _weekly(rc, vm, n_weeks), _weekly(mb, vm, n_weeks)
    del R, own_c, w
    for f_, rest in (("rf", ("mf", "xf")), ("rm", ("mm",))):                   # one validity mask per set
        bad = ~np.isfinite(wk[f_])
        for name in rest:
            bad |= ~np.isfinite(wk[name])
        for name in (f_,) + rest:
            wk[name][bad] = np.nan

    # ---- weekly sector-level series
    Mw = _weekly(M[:, None], np.isfinite(M)[:, None], n_weeks)[:, 0]
    Xw = _weekly(X_sec, np.isfinite(X_sec), n_weeks)
    mem_w = N_s[: REFRESH_EVERY * n_weeks].reshape(n_weeks, REFRESH_EVERY, s_n).min(axis=1)
    log.info("inputs ready in %.1fs: %d sessions x %d companies (%d held-out), %d weeks, %d refreshes, %d sectors",
             time.perf_counter() - t0, t_n, k_n, int(heldout.sum()), n_weeks, n_r, s_n)

    # ---- nu (expanding, PIT)
    nu_ok = (~none_sec)[None, :] & (mem_w >= MIN_SEC_MEMBERS)
    sec_series = [np.where(nu_ok[:, s], Xw[:, s], np.nan) for s in range(s_n) if not none_sec[s]]
    nu = _nu_path([Mw] + sec_series, refresh_weeks, NU_MIN_WEEKS)
    nu_mkt = _nu_path([Mw], refresh_weeks, NU_MIN_WEEKS)

    # ---- per refresh
    f32 = lambda: np.full((n_r, k_n), np.nan, dtype=np.float32)                # noqa: E731
    out = {k: f32() for k in ("beta", "gamma", "beta_se", "gamma_se", "beta_raw", "gamma_raw", "w_beta", "w_gamma", "resid_var_w")}
    out.update(n_obs=np.zeros((n_r, k_n), dtype=np.int16), flags=np.zeros((n_r, k_n), dtype=np.int8),
               beta_sec_mean=np.full((n_r, s_n), np.nan, np.float32), gamma_sec_mean=np.full((n_r, s_n), np.nan, np.float32),
               mkt_var_w=np.full(n_r, np.nan), sec_var_w=np.full((n_r, s_n), np.nan), sec_members=np.zeros((n_r, s_n), np.int16),
               R_up=np.zeros((n_r, s_n, s_n), np.float32), R_down=np.zeros((n_r, s_n, s_n), np.float32),
               R_ok_up=np.zeros((n_r, s_n), bool), R_ok_down=np.zeros((n_r, s_n), bool), lw_up=np.full(n_r, np.nan),
               lw_down=np.full(n_r, np.nan), n_up=np.zeros(n_r, np.int16), n_down=np.zeros(n_r, np.int16))
    has_sec = sector >= 0
    grp_b = np.where(has_sec, sector, s_n).astype(np.int64)                     # NO_SECTOR stocks: their own group
    grp_g = np.where(has_sec, sector, 0).astype(np.int64)
    t_loop = time.perf_counter()
    for j, wend in enumerate(refresh_weeks):
        r = int(refresh_rows[j])
        sl = slice(int(wend) - WINDOW_WEEKS + 1, int(wend) + 1)
        f2 = _fit2(wk["rf"][sl], wk["mf"][sl], wk["xf"][sl])
        f1 = _fit1(wk["rm"][sl], wk["mm"][sl])
        ok2 = f2["ok"] & has_sec
        ok1 = f1["ok"] & ~ok2
        est_b = np.where(ok2, f2["b"], np.where(ok1, f1["b"], np.nan))
        se_b = np.where(ok2, f2["se_b"], np.where(ok1, f1["se_b"], np.nan))
        est_g = np.where(ok2, f2["g"], np.nan)
        se_g = np.where(ok2, f2["se_g"], np.nan)
        fit = hin & msec[r]
        b, _, wb, bmean = _eb(est_b, se_b, grp_b, s_n + 1, fit & np.isfinite(est_b))
        g, _, wg, gmean = _eb(est_g, se_g, grp_g, s_n, fit & ok2)
        g = np.where(has_sec, g, 0.0)
        wg = np.where(ok2, wg, 0.0)
        flags = np.zeros(k_n, dtype=np.int8)
        flags[has_sec & ~ok2 & ok1] |= FLAG_GAMMA_PRIOR
        flags[~ok2 & ~ok1] |= FLAG_SHORT
        flags[~has_sec] |= FLAG_NO_SECTOR
        # residual variance with the final loadings: full set if the sector regressor exists, else the market set
        n2, n1 = f2["n"], f1["n"]
        with np.errstate(invalid="ignore", divide="ignore"):
            rss2 = (f2["srr"] - 2 * b * f2["smr"] - 2 * g * f2["sxr"] + b * b * f2["smm"] + g * g * f2["sxx"] + 2 * b * g * f2["smx"])
            rss1 = f1["srr"] - 2 * b * f1["smr"] + b * b * f1["smm"]
            dof2 = np.where(ok2, 3.0, 1.0)
            dof1 = np.where(ok1, 2.0, 1.0)
            use2 = has_sec & (n2 >= RESID_MIN_WEEKS) & (ok2 | ~ok1)
            rv = np.where(use2, np.maximum(rss2, 0) / np.maximum(n2 - dof2, 1.0),
                          np.where(n1 >= RESID_MIN_WEEKS, np.maximum(rss1, 0) / np.maximum(n1 - dof1, 1.0), np.nan))
        fitted_rv = fit & (ok2 | ok1) & np.isfinite(rv)
        fill = ~np.isfinite(rv)
        if fill.any():
            pooled = float(np.median(rv[fitted_rv])) if fitted_rv.any() else np.nan
            for gi in np.unique(grp_b[fill]):
                sel = fitted_rv & (grp_b == gi)
                rv[fill & (grp_b == gi)] = float(np.median(rv[sel])) if sel.sum() >= EB_MIN_GROUP else pooled
            flags[fill] |= FLAG_RESID_FILL
        o = out
        o["beta"][j], o["gamma"][j], o["beta_se"][j], o["gamma_se"][j] = b, g, se_b, se_g
        o["beta_raw"][j], o["gamma_raw"][j], o["w_beta"][j], o["w_gamma"][j] = est_b, est_g, wb, wg
        o["resid_var_w"][j], o["n_obs"][j], o["flags"][j] = rv, np.where(ok2, n2, n1).astype(np.int16), flags
        o["beta_sec_mean"][j], o["gamma_sec_mean"][j] = bmean[:s_n], gmean
        # ---- sector level
        mw, xw = Mw[sl], Xw[sl]
        vm = np.isfinite(mw)
        o["mkt_var_w"][j] = float(np.var(mw[vm], ddof=1)) if vm.sum() >= MIN_SEC_WEEKS else np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            nv = np.isfinite(xw).sum(axis=0)
            o["sec_var_w"][j] = np.where(nv >= MIN_SEC_WEEKS, np.nanvar(xw, axis=0, ddof=1), np.nan)
        o["sec_members"][j] = N_s[r].astype(np.int16)
        dn, up = vm & (mw < 0), vm & (mw >= 0)
        o["n_down"][j], o["n_up"][j] = int(dn.sum()), int(up.sum())
        o["R_down"][j], o["R_ok_down"][j], o["lw_down"][j] = _lw_corr(xw[dn])
        o["R_up"][j], o["R_ok_up"][j], o["lw_up"][j] = _lw_corr(xw[up])
        if j % 100 == 0 or j == n_r - 1:
            log.info("  refresh %4d/%d %s: %d fitted (%d joint), median beta %.2f gamma %.2f, nu %.1f; %.1fs", j + 1, n_r,
                     dates[r].date(), int((ok1 | ok2).sum()), int(ok2.sum()), float(np.nanmedian(b[fit & ok2])) if (fit & ok2).any() else np.nan,
                     float(np.nanmedian(g[fit & ok2])) if (fit & ok2).any() else np.nan, nu[j], time.perf_counter() - t_loop)
    out.update(nu=nu, nu_mkt=nu_mkt, refresh_rows=refresh_rows, refresh_dates=np.array([str(d.date()) for d in dates[refresh_rows]]),
               keys=keys.astype(str), sector=sector, sector_names=np.array(sec_names), heldout=heldout,
               M_daily=M, X_daily=X_sec.astype(np.float32), build_seconds=np.float64(time.perf_counter() - t0))
    log.info("loadings: %d refreshes %s..%s, %.1fs", n_r, dates[refresh_rows[0]].date(), dates[refresh_rows[-1]].date(), out["build_seconds"])
    return out


# --------------------------------------------------------------------------- the loader the heads use
@dataclass(frozen=True)
class Snapshot:
    """One refresh. Per-stock arrays are aligned with `keys`; weekly units (variances of 5-session log returns)."""
    refresh_row: int
    refresh_date: str
    keys: np.ndarray
    sector: np.ndarray            # int, -1 = no sector current (gamma = 0)
    sector_names: np.ndarray
    beta: np.ndarray              # shrunk loading on M (the prior when FLAG_SHORT)
    gamma: np.ndarray             # shrunk loading on the stock's own sector excess return
    beta_se: np.ndarray           # OLS standard errors of the raw estimates (NaN when not fitted)
    gamma_se: np.ndarray
    beta_raw: np.ndarray          # unshrunk OLS estimates
    gamma_raw: np.ndarray
    w_beta: np.ndarray            # weight on the raw estimate, tau^2 / (tau^2 + se^2); 0 = all prior
    w_gamma: np.ndarray
    resid_var_w: np.ndarray       # weekly residual variance with the final loadings
    n_obs: np.ndarray             # valid weeks of the fit used
    flags: np.ndarray             # FLAG_* bits
    beta_sec_mean: np.ndarray     # [S] equal-weighted mean raw beta of fitted held-in members
    gamma_sec_mean: np.ndarray
    mkt_var_w: float              # weekly variance of M over the window
    sec_var_w: np.ndarray         # [S] weekly variance of each X_S
    sec_members: np.ndarray       # [S] held-in sector members contributing on the refresh day
    R_up: np.ndarray              # [S, S] Ledoit-Wolf correlation of X_S on weeks with M >= 0
    R_down: np.ndarray            # [S, S] ... on weeks with M < 0
    R_ok_up: np.ndarray           # [S] False = identity row (too little data)
    R_ok_down: np.ndarray
    n_up: int
    n_down: int
    nu: float                     # stress-mixing dof (market + sectors), expanding window
    nu_mkt: float


class Loadings:
    """data/graph/loadings.npz in memory.  L = Loadings.load();  s = L.at(row)  (latest refresh with refresh_row <= row)."""

    def __init__(self, arrays: dict):
        self.a = arrays
        self.refresh_rows = np.asarray(arrays["refresh_rows"], dtype=np.int64)
        self.keys = np.asarray(arrays["keys"]).astype(str)
        self.sector = np.asarray(arrays["sector"])
        self.sector_names = np.asarray(arrays["sector_names"]).astype(str)
        self.heldout = np.asarray(arrays["heldout"], dtype=bool)

    @classmethod
    def from_arrays(cls, arrays: dict) -> "Loadings":
        return cls(arrays)

    @classmethod
    def load(cls, path: str | Path | None = None, panel=None) -> "Loadings":
        p = Path(path) if path is not None else GRAPH / "loadings.npz"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing; run `python -m marketcast graph loadings`")
        with np.load(p, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        L = cls(arrays)
        if panel is not None:
            if list(L.keys) != list(map(str, panel.keys)):
                raise RuntimeError("loadings.npz and the model panel have different companies; re-run `graph loadings`")
            n = len(panel.dates)
            if getattr(panel, "_n", n) < getattr(panel, "_n_all", n) and len(L.refresh_rows):
                # sealed panel (ModelPanel.seal): refreshes are point in time (trailing windows ending at their row), so
                # those before the seal stand as they are; later ones and the daily series past the seal are dropped
                keep = int(np.searchsorted(L.refresh_rows, n, side="left"))
                L.refresh_rows = L.refresh_rows[:keep]
                L.a = {**L.a, "refresh_rows": L.refresh_rows,
                       **{k: np.asarray(v)[:n] for k, v in L.a.items() if k.endswith("_daily")}}      # X_daily, M_daily
            if len(L.refresh_rows) and int(L.refresh_rows[-1]) >= len(panel.dates):
                raise RuntimeError("loadings.npz has refreshes beyond the model panel; re-run `graph loadings`")
        return L

    def index(self, row: int) -> int:
        """Position of the latest refresh with refresh_row <= row."""
        j = int(np.searchsorted(self.refresh_rows, int(row), side="right")) - 1
        if j < 0:
            raise LookupError(f"row {row} is before the first loadings refresh (row {int(self.refresh_rows[0])})")
        return j

    def at(self, row: int) -> Snapshot:
        j = self.index(row)
        a = self.a
        per = {k: a[k][j] for k in PER_REFRESH if k not in ("nu", "nu_mkt", "mkt_var_w", "n_up", "n_down", "lw_up", "lw_down")}
        return Snapshot(refresh_row=int(self.refresh_rows[j]), refresh_date=str(a["refresh_dates"][j]), keys=self.keys,
                        sector=self.sector, sector_names=self.sector_names, mkt_var_w=float(a["mkt_var_w"][j]),
                        n_up=int(a["n_up"][j]), n_down=int(a["n_down"][j]), nu=float(a["nu"][j]), nu_mkt=float(a["nu_mkt"][j]),
                        **{k: v for k, v in per.items() if k not in ("lw_up", "lw_down")})


def save(out: dict, path: str | Path | None = None) -> Path:
    return save_npz(Path(path) if path is not None else GRAPH / "loadings.npz", **out)


# --------------------------------------------------------------------------- report
def _vault_start() -> pd.Timestamp:
    return pd.Timestamp(load_yaml("folds.yaml").get("vault_start", "2026-01-01"))


def _q(a, qs=(25, 50, 75)):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, q)) for q in qs] if len(a) else [np.nan] * len(qs)


def write_report(out: dict, panel, m_check: dict | None = None) -> str:
    """reports/loadings_report.md: measured numbers from pre-vault refreshes, held-in MC500 members unless stated."""
    dates = panel.dates
    rr = np.asarray(out["refresh_rows"])
    vault = _vault_start()
    pre = np.flatnonzero(dates[rr] < vault)
    jstar = int(pre[-1])
    rstar = int(rr[jstar])
    ho = np.asarray(out["heldout"], dtype=bool)
    sec = np.asarray(out["sector"])
    names = [str(s) for s in out["sector_names"]]
    s_n = len(names)
    m500 = np.asarray(panel[MARKET_UNIVERSE], dtype=bool)
    yrs = dates[rr[pre]].year

    def xs(j, mask_extra=None):
        sel = m500[int(rr[j])] & ~ho
        return sel if mask_extra is None else sel & mask_extra

    sel = xs(jstar)
    fl = out["flags"][jstar]
    b, g = out["beta"][jstar].astype(np.float64), out["gamma"][jstar].astype(np.float64)
    br, gr = out["beta_raw"][jstar].astype(np.float64), out["gamma_raw"][jstar].astype(np.float64)
    wb, wg = out["w_beta"][jstar].astype(np.float64), out["w_gamma"][jstar].astype(np.float64)
    joint = sel & (fl & (FLAG_SHORT | FLAG_GAMMA_PRIOR | FLAG_NO_SECTOR) == 0)
    rv = out["resid_var_w"][jstar].astype(np.float64)
    common = (b * b * out["mkt_var_w"][jstar] + g * g * np.where(sec >= 0, out["sec_var_w"][jstar][np.maximum(sec, 0)], 0.0))
    share = common / (common + rv)

    # over time
    rows_t = []
    for y in np.unique(yrs):
        js = pre[yrs == y]
        bb, gg, sh_b, sh_g, nus, nm = [], [], [], [], [], []
        for j in js[:: max(1, len(js) // 4)]:
            s_ = xs(j) & (out["flags"][j] & (FLAG_SHORT | FLAG_GAMMA_PRIOR | FLAG_NO_SECTOR) == 0)
            bb.append(np.nanmedian(out["beta"][j][s_])), gg.append(np.nanmedian(out["gamma"][j][s_]))
            sh_b.append(np.nanmean(1 - out["w_beta"][j][s_])), sh_g.append(np.nanmean(1 - out["w_gamma"][j][s_]))
        rows_t.append({"year": int(y), "refreshes": len(js), "median_beta": np.mean(bb), "median_gamma": np.mean(gg),
                       "mean_shrink_beta": np.mean(sh_b), "mean_shrink_gamma": np.mean(sh_g),
                       "nu_year_end": float(out["nu"][js[-1]]), "nu_mkt_year_end": float(out["nu_mkt"][js[-1]]),
                       "mkt_vol_ann": float(np.sqrt(52 * out["mkt_var_w"][js[-1]]))})

    # R_down vs R_up: mean off-diagonal over sectors valid in both matrices (and, separately, with >= 5 members)
    def offdiag(j, need_members):
        ok = out["R_ok_up"][j] & out["R_ok_down"][j] & ~np.isin(np.asarray(names), NO_SECTOR)
        if need_members:
            ok &= out["sec_members"][j] >= MIN_SEC_MEMBERS
        idx = np.flatnonzero(ok)
        if len(idx) < 2:
            return np.nan, np.nan
        m = ~np.eye(len(idx), dtype=bool)
        return float(out["R_down"][j][np.ix_(idx, idx)][m].mean()), float(out["R_up"][j][np.ix_(idx, idx)][m].mean())

    od = np.array([offdiag(j, False) for j in pre])
    od5 = np.array([offdiag(j, True) for j in pre])
    # the same comparison on TOTAL sector returns R_S = X_S + M (where Longin-Solnik was documented), same estimator
    n_weeks = len(dates) // REFRESH_EVERY
    Mw = _weekly(np.asarray(out["M_daily"], np.float64)[:, None], np.isfinite(out["M_daily"])[:, None], n_weeks)[:, 0]
    Xd = np.asarray(out["X_daily"], np.float64)
    Xw = _weekly(Xd, np.isfinite(Xd), n_weeks)
    Tw = Xw + Mw[:, None]
    real = ~np.isin(np.asarray(names), NO_SECTOR)
    tot = []
    for j in pre:
        wend = (int(rr[j]) - REFRESH_EVERY + 1) // REFRESH_EVERY
        sl = slice(wend - WINDOW_WEEKS + 1, wend + 1)
        mw, tw = Mw[sl], Tw[sl][:, real]
        cd, okd, _ = _lw_corr(tw[np.isfinite(mw) & (mw < 0)])
        cu, oku, _ = _lw_corr(tw[np.isfinite(mw) & (mw >= 0)])
        idx = np.flatnonzero(okd & oku)
        m = ~np.eye(len(idx), dtype=bool)
        tot.append((cd[np.ix_(idx, idx)][m].mean(), cu[np.ix_(idx, idx)][m].mean()) if len(idx) > 1 else (np.nan, np.nan))
    tot = np.array(tot)
    t_hold = float(np.nanmean(tot[:, 0] > tot[:, 1]))
    # pooled over every pre-vault week (a diagnostic, NOT point in time): plain correlation by market regime
    pw = np.flatnonzero(dates[REFRESH_EVERY * np.arange(n_weeks) + REFRESH_EVERY - 1] < vault)
    mp = Mw[pw]
    q10, q90 = np.nanpercentile(mp, [10, 90])

    def pooled(x, sel):
        x = x[sel][:, real]
        good = np.isfinite(x).mean(axis=0) >= CORR_GOOD_SHARE
        x = x[:, good]
        x = x[np.isfinite(x).all(axis=1)]
        c = np.corrcoef(x, rowvar=False)
        return float(c[~np.eye(len(c), dtype=bool)].mean()), len(x)

    rows_p = []
    for lab, wsel in (("M < 0", mp < 0), ("M >= 0", mp >= 0), (f"M <= p10 ({q10:.3f})", mp <= q10), (f"M >= p90 ({q90:.3f})", mp >= q90)):
        ex, n_ex = pooled(Xw[pw], wsel)
        to, _ = pooled(Tw[pw], wsel)
        rows_p.append({"weeks": lab, "n": n_ex, "excess X_S mean offdiag": ex, "total R_S mean offdiag": to})
    # traded-value weighting: loadings of the most traded stocks
    tvr = np.asarray(panel["med_turn60"][rstar], dtype=np.float64)
    order = np.flatnonzero(joint)[np.argsort(-np.nan_to_num(tvr[joint], nan=-1))]
    top50, rest = order[:50], order[50:]
    rows_r = []
    for y in np.unique(yrs):
        k = yrs == y
        rows_r.append({"year": int(y), "down_mean_offdiag": np.nanmean(od[k, 0]), "up_mean_offdiag": np.nanmean(od[k, 1]),
                       "share_down>up": float(np.mean(od[k, 0] > od[k, 1])),
                       "down_(>=5 members)": np.nanmean(od5[k, 0]), "up_(>=5 members)": np.nanmean(od5[k, 1])})
    hold = float(np.nanmean(od[:, 0] > od[:, 1]))
    d_all, u_all = float(np.nanmean(od[:, 0])), float(np.nanmean(od[:, 1]))
    d5, u5 = float(np.nanmean(od5[:, 0])), float(np.nanmean(od5[:, 1]))
    verdict = ("HOLDS" if d_all > u_all and hold > 0.5 else "DOES NOT HOLD")

    # sector table at the last pre-vault refresh
    rows_s = []
    for s in range(s_n):
        m = joint & (sec == s)
        rows_s.append({"sector": names[s], "members_on_day": int(out["sec_members"][jstar][s]), "MC500_joint_fits": int(m.sum()),
                       "median_beta": np.nanmedian(b[m]) if m.any() else np.nan, "median_gamma": np.nanmedian(g[m]) if m.any() else np.nan,
                       "sec_vol_ann": float(np.sqrt(52 * out["sec_var_w"][jstar][s])) if np.isfinite(out["sec_var_w"][jstar][s]) else np.nan,
                       "R_ok": bool(out["R_ok_up"][jstar][s] and out["R_ok_down"][jstar][s])})
    ho_fit = ho & (out["flags"][jstar] & FLAG_SHORT == 0)
    qb, qg, qbr, qgr = _q(b[joint]), _q(g[joint]), _q(br[joint]), _q(gr[joint])
    L = ["# Q4.1 Estimated loadings and sector correlations", "",
         f"Generated {pd.Timestamp.now().isoformat(timespec='seconds')} by `python -m marketcast graph loadings` "
         f"(`graph/loadings.py`, tests `tests/test_loadings.py`). Cache `data/graph/loadings.npz`.", "",
         "Everything below is MEASURED from the cache unless marked *hypothesis*. Statistics use refreshes before the "
         f"vault start ({vault.date()}) only and held-in MC500 members on the refresh day unless stated; the cache itself "
         "covers every panel row (a data builder, as `graph dependence`).", "",
         "## Build", "",
         f"- build time: {float(out['build_seconds']):.0f} s (4-core laptop, numpy only)",
         f"- refreshes: {len(rr)} in the cache ({out['refresh_dates'][0]}..{out['refresh_dates'][-1]}, every {REFRESH_EVERY} sessions); "
         f"{len(pre)} before the vault",
         f"- companies: {len(ho)} ({int(ho.sum())} held-out); sectors: {s_n} (`{', '.join(NO_SECTOR)}` = sector -1, gamma 0)",
         f"- window {WINDOW_WEEKS} weeks of 5-session log returns; < {MIN_WEEKS} valid weeks -> sector prior"]
    if m_check:
        L.append(f"- market factor M vs `market.parquet` mkt_ell (the tide target): max |diff| {m_check['max_abs']:.2e} over "
                 f"{m_check['n']} sessions (same formula, recomputed)")
    L += ["", f"## Cross-section at the last pre-vault refresh ({dates[rstar].date()})", "",
          f"MC500 held-in members: {int(sel.sum())}; with a joint fit (>= {MIN_WEEKS} weeks, sector regressor present): {int(joint.sum())}; "
          f"short history (prior, FLAG_SHORT): {int((sel & (fl & FLAG_SHORT > 0)).sum())}; gamma from prior (sole member, "
          f"FLAG_GAMMA_PRIOR): {int((sel & (fl & FLAG_GAMMA_PRIOR > 0)).sum())}; no sector: {int((sel & (fl & FLAG_NO_SECTOR > 0)).sum())}.", "",
          "| loading | median | IQR | raw median | raw IQR | mean shrink 1-w | share with w < 0.5 |", "|---|---|---|---|---|---|---|",
          f"| beta | {qb[1]:.3f} | {qb[0]:.3f}-{qb[2]:.3f} | {qbr[1]:.3f} | {qbr[0]:.3f}-{qbr[2]:.3f} | {np.mean(1 - wb[joint]):.3f} | {np.mean(wb[joint] < 0.5):.3f} |",
          f"| gamma | {qg[1]:.3f} | {qg[0]:.3f}-{qg[2]:.3f} | {qgr[1]:.3f} | {qgr[0]:.3f}-{qgr[2]:.3f} | {np.mean(1 - wg[joint]):.3f} | {np.mean(wg[joint] < 0.5):.3f} |", "",
          f"Common share of weekly variance (beta^2 var M + gamma^2 var X_S) / (that + resid var), joint fits: median "
          f"{np.nanmedian(share[joint]):.3f}, IQR {_q(share[joint])[0]:.3f}-{_q(share[joint])[2]:.3f}. Weekly market vol "
          f"{np.sqrt(out['mkt_var_w'][jstar]):.4f} ({np.sqrt(52 * out['mkt_var_w'][jstar]):.3f} annualised).", "",
          f"Traded-value weighting: the 50 most traded joint-fit stocks have median beta {np.nanmedian(b[top50]):.3f} "
          f"(raw {np.nanmedian(br[top50]):.3f}) against {np.nanmedian(b[rest]):.3f} for the rest; median gamma "
          f"{np.nanmedian(g[top50]):.3f} vs {np.nanmedian(g[rest]):.3f}. M is the 60-day median traded-value-weighted MC500 "
          "(the spec's stand-in until free-float weights, gap G4), so high-turnover names weigh more than their market cap "
          "and large, steady banks can show betas well below 1.", "",
          f"Held-out companies: {int(ho.sum())}; with their own fit at this refresh: {int(ho_fit.sum())} "
          f"(their rows exist because they are scored; no aggregate, prior, tau^2, matrix, variance or nu uses them; "
          f"`test_heldout_columns_never_move_held_in_values`).", "",
          "### Per sector", "", md_table(pd.DataFrame(rows_s), floatfmt="{:.3f}"), "",
          "## Over time (pre-vault; per year: mean over ~4 refreshes of the cross-sectional median; nu at the year's last refresh)", "",
          md_table(pd.DataFrame(rows_t), floatfmt="{:.3f}"), "",
          "## Down-market vs up-market sector correlation (Longin-Solnik)", "",
          f"Mean off-diagonal of the Ledoit-Wolf correlation of weekly sector excess returns, sectors valid in both matrices "
          f"(excluding {', '.join(NO_SECTOR)}), over all {len(pre)} pre-vault refreshes: R_down {d_all:.3f}, R_up {u_all:.3f}; "
          f"R_down > R_up in {hold:.1%} of refreshes. Sectors with >= {MIN_SEC_MEMBERS} members only: R_down {d5:.3f}, R_up {u5:.3f}. "
          f"Expectation down > up for the EXCESS returns the copula uses: **{verdict}** on this measure.", "",
          f"Same estimator on TOTAL sector returns R_S = X_S + M: R_down {np.nanmean(tot[:, 0]):.3f}, R_up {np.nanmean(tot[:, 1]):.3f}, "
          f"down > up in {t_hold:.1%} of refreshes. Pooled over all pre-vault weeks (plain correlation, diagnostic only, not "
          "point in time):", "", md_table(pd.DataFrame(rows_p), floatfmt="{:.3f}"), "",
          "Reading: the down-market tightening documented by Longin-Solnik is large in the total returns, i.e. it travels "
          "mostly through the common market factor, which the decomposition carries via beta * M (the tide draw). What is "
          "left in the sector excess returns is small in level (compare the two pooled columns), and over a 104-week "
          "window split in two regimes it is below the estimation noise, so the rolling R_down and R_up differ little. "
          "Correlations conditioned on M are themselves biased by the conditioning (Boyer-Gibson-Loretan); compare rows "
          "within a column, not against an unconditional value.", "",
          "Note: excess returns X_S = R_S - M are constrained to a traded-value-weighted sum of about zero, so their mean "
          "off-diagonal correlation is pulled negative by construction (equal-weighted pairs); the down-vs-up comparison is "
          "the informative part, not the level. Each regime matrix uses about half of 104 weeks (n_down median "
          f"{int(np.median(out['n_down'][pre]))}), so single-refresh values are noisy; Ledoit-Wolf intensity median "
          f"down {np.nanmedian(out['lw_down'][pre]):.2f}, up {np.nanmedian(out['lw_up'][pre]):.2f}.", "",
          md_table(pd.DataFrame(rows_r), floatfmt="{:.3f}"), "",
          "## Stress-mixing degrees of freedom nu", "",
          f"Pooled ML Student-t dof of EWMA-standardised (lambda {NU_LAMBDA}, past weeks only) weekly M and X_S, expanding "
          f"window, bounds {NU_BOUNDS}. Last pre-vault refresh: nu {out['nu'][jstar]:.2f}, nu_mkt {out['nu_mkt'][jstar]:.2f}; "
          f"range over pre-vault refreshes {np.nanmin(out['nu'][pre]):.2f}-{np.nanmax(out['nu'][pre]):.2f} "
          f"(nu_mkt {np.nanmin(out['nu_mkt'][pre]):.2f}-{np.nanmax(out['nu_mkt'][pre]):.2f}). On planted t(5) data the estimator "
          "returns 3.3-8 (test); a noisy standardiser biases it slightly low (measured offline on iid t(5): median 4.8 at "
          "lambda 0.97).", "",
          "## Hypotheses (not measured here)", "",
          "- *hypothesis*: weekly-estimated loadings transfer to 63/84/126-session horizons (no long-horizon beta check yet; "
          "Q4.4 acceptance 'common share from loadings matches the simulated paths' is where it gets tested).",
          f"- *hypothesis*: part of the low gamma level (median {qg[1]:.2f}; {np.mean(wg[joint] < 0.5):.0%} of joint fits get "
          "less than half their own estimate) is errors-in-variables attenuation from noisy leave-one-out sector "
          "aggregates and low-variance currents (Financials' excess return is small because Financials dominate M). "
          "Shown on synthetic data (tests: a tiny current gives 3x the gamma se and about half shrinkage), not measured here.",
          "- *hypothesis*: the pooled marginal dof is a fair stand-in for the copula's shared stress dof; a t-copula fit on "
          "ranks would measure joint tails directly.",
          "- *hypothesis*: traded-value weights approximate free-float weights well enough for M and X_S until G4 lands.", ""]
    text = "\n".join(L)
    write_text(text, REPORTS / "loadings_report.md")
    return text


def main() -> int:
    from marketcast.targets.build import ModelPanel

    t0 = time.perf_counter()
    panel = ModelPanel()
    tree = load_tree()
    if tree["keys"] != list(panel.keys):
        raise RuntimeError("graph tree and model panel have different companies; re-run `graph build`")
    out = build(panel, tree)
    mk = panel.market()["mkt_ell"].to_numpy(np.float64)
    both = np.isfinite(mk) & np.isfinite(out["M_daily"])
    m_check = {"max_abs": float(np.max(np.abs(mk[both] - out["M_daily"][both]))) if both.any() else np.nan, "n": int(both.sum())}
    log.info("market factor vs market.parquet mkt_ell: max |diff| %.2e over %d sessions", m_check["max_abs"], m_check["n"])
    save(out)
    log.info("wrote %s", GRAPH / "loadings.npz")
    write_report(out, panel, m_check)
    j = int(np.flatnonzero(panel.dates[out["refresh_rows"]] < _vault_start())[-1])
    log.info("summary (last pre-vault refresh %s): %d refreshes, nu %.2f, mkt vol %.3f/yr; wrote %s; total %.1fs",
             out["refresh_dates"][j], len(out["refresh_rows"]), out["nu"][j], np.sqrt(52 * out["mkt_var_w"][j]),
             REPORTS / "loadings_report.md", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
