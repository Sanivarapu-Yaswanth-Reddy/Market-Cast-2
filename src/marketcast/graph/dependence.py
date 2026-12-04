"""D-38  Data-driven dependence values of the sector web (plan section 5).   python -m marketcast graph dependence

WHY: an edge of the fabric (graph/fabric.py) used to carry only a traded-value share and, on `corr` edges, one shrunk
correlation. This module measures, from prices already on disk, HOW STRONGLY each node actually moves with each of
its parents, peers and global drivers, so the model can tell a stock that tracks its industry (or oil) closely from
one that barely does. The numbers become edge features when `Fabric(..., edge_features=True)` (off by default).

WHAT IS MEASURED (one row per refresh; returns are winsorised daily log returns, see _returns)
    tree edges  stock -> industry, industry -> sector, sector -> macro sector, macro sector -> market
                The parent is LEAVE-ONE-OUT: the traded-value-weighted return of the parent's OTHER children, so a
                big stock is never correlated with itself.
        beta            OLS beta of the child on its parent, 250 sessions; stocks: empirical-Bayes shrunk toward the
                        (leave-one-out) industry mean (beta_raw keeps the unshrunk value)
        r2              share of the child's daily variance its parent explains (corr^2, same window)
        beta_down       downside beta (parent < 0 days only; Ang-Chen-Xing conditional moments), shrunk like beta
        cocrash         P(child in its worst 5% | parent in its worst 5%) over 500 sessions (0.05 = independent)
        ll_parent_leads corr(parent_{t-1}, child_t): the child follows its parent with a one-day lag
        ll_child_leads  corr(child_{t-1}, parent_t)
        beta21          beta on non-overlapping 21-session returns over 3 years (36 blocks), shrunk like beta
    corr edges  the existing top-10 peers of data/graph/corr.npz, row for row in the same order
        rho_d (unshrunk daily corr, 250 sessions; the 120-session shrunk value stays column 0 of the model feature),
        rho_21 (21-session returns, 3 years), ll_peer_leads = corr(peer_{t-1}, receiver_t), ll_recv_leads, tail
        (P(receiver in worst 5% | peer in worst 5%), 500 sessions)
    global -> sector  per driver series (DRIVERS) and sector: beta (driver units), corr, r2, t, and t_excess = the
        t-stat of the driver in  sector ~ 1 + market_ex_sector + driver  (exposure beyond the market's own).
        Daily drivers use 1-session changes over 250 sessions. Monthly drivers (metals, agri, IIP, repo, FPI flows)
        move once a month in their as-of form, so they use non-overlapping 21-session changes over 3 years.
        Also per stock: glob_stock_t [R, K, G] (the t-stat), for a later optional `glob_stock` edge type.
    sector -> sector  sec_ll[a, b] = corr(sector a at t-1, sector b at t); sec_ll_partial = the same after removing
        the market's and sector b's own previous day; sec_pcorr = contemporaneous partial correlation. A candidate
        `sec` edge type: a data-driven stand-in for input-output tables (not wired into the processor yet).

POINT IN TIME AND FOLD INDEPENDENCE (the contract of corr.npz)
    * refreshes are the corr.npz `month_rows` (last session of each month), so peer values line up with the
      correlation edges one to one; every statistic of refresh r uses rows <= r only (windows END ON r);
    * aggregate weights on day t are the 60-session median traded value of day t-1; membership is MC1000 on day t;
    * nothing depends on fold boundaries, so one cache serves every fold (as corr.npz and the feature store).
HELD-OUT ISOLATION (the two-block idea of corr.npz)
    * every aggregate (industry / sector / macro / market return, the empirical-Bayes prior and its variance) is
      built from held-in MC1000 members only;
    * a held-out stock's own values (its beta on the held-in industry, its peer values against held-in peers in the
      `ho` block) are computed but sit in rows / blocks that training graphs never read.
    tests/test_dependence.py checks both properties by perturbing the future and the held-out columns.
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from marketcast import REPORTS
from marketcast.features.global_nodes import NODES as GLOBAL_NODES
from marketcast.graph.fabric import CORR_WINDOW, GRAPH, N_EDGE_FEAT, load_tree
from marketcast.util import get_logger, load_yaml, md_table, save_npz, write_text

log = get_logger("graph.dependence")

BETA_WINDOW, BETA_MIN_OBS = 250, 120
TAIL_WINDOW, TAIL_MIN_OBS, TAIL_Q, TAIL_MIN_HITS = 500, 250, 0.05, 10
BLOCK, N_BLOCKS, BLOCK_MIN_DAYS, LONG_MIN_BLOCKS = 21, 36, 15, 24        # 3 years of non-overlapping 21-session returns
WINSOR_Z, ELL_CAP = 6.0, 0.25                                            # daily return clip: 6 sigma, and |ln| <= 0.25
EB_TAU2_MIN, EB_MIN_GROUP, EB_MIN_SECTOR = 0.01, 3, 5

TREE_COLS = ["beta", "r2", "beta_down", "cocrash", "ll_parent_leads", "ll_child_leads", "beta21",
             "beta_raw", "beta_down_raw", "beta21_raw", "se_beta", "se_down", "se21", "n_obs"]
PEER_COLS = ["rho_d", "rho_21", "ll_peer_leads", "ll_recv_leads", "tail"]
GLOB_COLS = ["beta", "corr", "r2", "t", "t_excess", "n_obs"]
# driver series per global node: (channels of data/features/global.npy, kind)
#   d1     channel is already a 1-session change             -> daily regressions
#   diff   1-session difference of a level channel           -> daily regressions
#   bdiff  21-session difference of a monthly level          -> 21-session block regressions
#   b21    mean of channels that are 21-session log changes  -> block regressions (value at the block end)
#   blevel the level itself is the shock (a monthly flow)    -> block regressions (value at the block end)
DRIVERS = {"MARKET": (["z"], "d1"), "VIX_IN": (["dln1"], "d1"), "USDINR": (["dln1"], "d1"), "OIL": (["brent_dln1"], "d1"),
           "US_RATES": (["d_dgs10_1"], "d1"), "USD": (["twex_dln1"], "d1"), "US_EQ": (["sp500_dln1"], "d1"),
           "ASIA_EQ": (["nikkei_dln1"], "d1"), "GLOBAL_VOL": (["dln1"], "d1"), "CREDIT": (["hy"], "diff"),
           "INDIA_RATES": (["repo"], "bdiff"), "INDIA_MACRO": (["iip_yoy"], "bdiff"), "FLOWS": (["fpi_last_month"], "blevel"),
           "METALS": (["copper_dln21", "alu_dln21", "iron_dln21", "coal_dln21"], "b21"),
           "AGRI": (["wheat_dln21", "rice_dln21", "sugar_dln21", "cotton_dln21", "rubber_dln21"], "b21"),
           "POLICY_UNC": (["ln_epu_us"], "diff")}
# model edge features (N_EDGE_FEAT columns; column 0 is the scalar the edge carried before D-38, so its meaning is kept)
TREE_FEATS = ["scalar0", "beta-1", "r2", "beta_down-1", "cocrash", "5*ll_parent_leads", "5*ll_child_leads", "beta21-1", "has"]
PEER_FEATS = ["rho_shrunk_120d", "rho_d", "rho_21", "5*ll_peer_leads", "5*ll_recv_leads", "tail", "has", "pad", "pad"]
GLOB_FEATS = ["scalar0", "corr", "r2", "t/5", "t_excess/5", "has", "pad", "pad", "pad"]
_TC = {n: i for i, n in enumerate(TREE_COLS)}


# --------------------------------------------------------------------------- small statistics on column-aligned windows
def _pair_reg(x: np.ndarray, y: np.ndarray, min_obs: int):
    """OLS of y on x, column by column ([W, n] each, NaN = missing, pairwise complete). Returns n, beta, corr, se(beta)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    v = np.isfinite(x) & np.isfinite(y)
    n = v.sum(axis=0).astype(np.float64)
    nn = np.maximum(n, 1.0)
    mx, my = np.where(v, x, 0.0).sum(axis=0) / nn, np.where(v, y, 0.0).sum(axis=0) / nn
    dx, dy = np.where(v, x - mx, 0.0), np.where(v, y - my, 0.0)
    sxx, syy, sxy = (dx * dx).sum(axis=0), (dy * dy).sum(axis=0), (dx * dy).sum(axis=0)
    ok = (n >= min_obs) & (sxx > 0) & (syy > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = np.where(ok, sxy / sxx, np.nan)
        corr = np.where(ok, sxy / np.sqrt(sxx * syy), np.nan)
        rv = np.maximum(syy - beta * sxy, 0.0) / np.maximum(n - 2.0, 1.0)
        se = np.where(ok, np.sqrt(rv / sxx), np.nan)
    return n, beta, corr, se


def _cross_reg(y: np.ndarray, x: np.ndarray, min_obs: int) -> dict:
    """Univariate OLS of every column of y [W, m] on every column of x [W, g] (pairwise complete rows).
    Returns {n, beta, corr, r2, t}, each [m, g]."""
    y, x = np.asarray(y, dtype=np.float64), np.asarray(x, dtype=np.float64)
    vy, vx = np.isfinite(y), np.isfinite(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        y = y - np.nan_to_num(np.nanmean(y, axis=0))              # centring keeps the one-pass sums accurate
        x = x - np.nan_to_num(np.nanmean(x, axis=0))
    y0, x0 = np.where(vy, y, 0.0), np.where(vx, x, 0.0)
    fy, fx = vy.astype(np.float64), vx.astype(np.float64)
    n = fy.T @ fx
    sy, sx = y0.T @ fx, fy.T @ x0
    syy, sxx, sxy = (y0 * y0).T @ fx, fy.T @ (x0 * x0), y0.T @ x0
    nn = np.maximum(n, 1.0)
    cxy, cxx, cyy = sxy - sx * sy / nn, sxx - sx * sx / nn, syy - sy * sy / nn
    ok = (n >= min_obs) & (cxx > 1e-10 * np.maximum(sxx, 1e-300)) & (cyy > 1e-10 * np.maximum(syy, 1e-300))
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = np.where(ok, cxy / cxx, np.nan)
        corr = np.clip(np.where(ok, cxy / np.sqrt(cxx * cyy), np.nan), -1.0, 1.0)
        t = corr * np.sqrt(np.maximum(n - 2.0, 0.0) / np.maximum(1.0 - corr * corr, 1e-12))
    return {"n": n, "beta": beta, "corr": corr, "r2": corr * corr, "t": t}


def _excess_t(y: np.ndarray, m: np.ndarray, x: np.ndarray, min_obs: int) -> np.ndarray:
    """t-stat of x in  y_s ~ 1 + m_s + x_g  for every column pair: y, m [W, S] (m = control of column s), x [W, G] -> [S, G]."""
    s_n, g_n = y.shape[1], x.shape[1]
    out = np.full((s_n, g_n), np.nan)
    for s in range(s_n):
        vs = np.isfinite(y[:, s]) & np.isfinite(m[:, s])
        for g in range(g_n):
            v = vs & np.isfinite(x[:, g])
            n = int(v.sum())
            if n < min_obs:
                continue
            z = np.column_stack([np.ones(n), m[v, s], x[v, g]])
            zz = z.T @ z
            if np.linalg.cond(zz) > 1e12:
                continue
            inv = np.linalg.inv(zz)
            coef = inv @ (z.T @ y[v, s])
            res = y[v, s] - z @ coef
            s2 = res @ res / (n - 3)
            if s2 > 0 and inv[2, 2] > 0:
                out[s, g] = coef[2] / np.sqrt(s2 * inv[2, 2])
    return out


def _quantile(a: np.ndarray, q: float) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanquantile(np.asarray(a, dtype=np.float64), q, axis=0)


def _cocrash(c: np.ndarray, p: np.ndarray, qc: np.ndarray | None = None, qp: np.ndarray | None = None) -> np.ndarray:
    """P(c in its worst TAIL_Q | p in its worst TAIL_Q), column by column. Thresholds are each series' own quantile."""
    qc = _quantile(c, TAIL_Q) if qc is None else qc
    qp = _quantile(p, TAIL_Q) if qp is None else qp
    v = np.isfinite(c) & np.isfinite(p)
    hit_p = v & (p <= qp)
    both = hit_p & (c <= qc)
    n_v, n_p = v.sum(axis=0), hit_p.sum(axis=0)
    return np.where((n_v >= TAIL_MIN_OBS) & (n_p >= TAIL_MIN_HITS), both.sum(axis=0) / np.maximum(n_p, 1), np.nan)


def _block_window(r: int) -> tuple[int, int]:
    """First row and count of the complete 21-session blocks ending on r, r-21, ... (at most N_BLOCKS)."""
    nb = min(N_BLOCKS, (r + 1) // BLOCK)
    return r + 1 - nb * BLOCK, nb


def _block_pair(c: np.ndarray, p: np.ndarray, nb: int) -> tuple[np.ndarray, np.ndarray]:
    """Block sums of two column-aligned windows [nb*BLOCK, n] over their COMMON valid days (>= BLOCK_MIN_DAYS)."""
    c = np.asarray(c, dtype=np.float64).reshape(nb, BLOCK, -1)
    p = np.asarray(p, dtype=np.float64).reshape(nb, BLOCK, -1)
    v = np.isfinite(c) & np.isfinite(p)
    ok = v.sum(axis=1) >= BLOCK_MIN_DAYS
    return np.where(ok, np.where(v, c, 0.0).sum(axis=1), np.nan), np.where(ok, np.where(v, p, 0.0).sum(axis=1), np.nan)


def _block_one(x: np.ndarray, nb: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(nb, BLOCK, -1)
    v = np.isfinite(x)
    return np.where(v.sum(axis=1) >= BLOCK_MIN_DAYS, np.where(v, x, 0.0).sum(axis=1), np.nan)


def _tree_level(C: np.ndarray, P: np.ndarray, r: int, qc: np.ndarray | None = None) -> np.ndarray:
    """Dependence of every child column of C [T, n] on its leave-one-out parent column of P [T, n] at refresh row r."""
    lo = max(0, r - BETA_WINDOW + 1)
    c, p = np.asarray(C[lo: r + 1], dtype=np.float64), np.asarray(P[lo: r + 1], dtype=np.float64)
    n_obs, beta, corr, se = _pair_reg(p, c, BETA_MIN_OBS)
    _, b_dn, _, se_dn = _pair_reg(np.where(p < 0, p, np.nan), c, BETA_MIN_OBS // 2)
    ll_pc = _pair_reg(p[:-1], c[1:], BETA_MIN_OBS)[2]
    ll_cp = _pair_reg(c[:-1], p[1:], BETA_MIN_OBS)[2]
    lo_t = max(0, r - TAIL_WINDOW + 1)
    cc = _cocrash(np.asarray(C[lo_t: r + 1], dtype=np.float64), np.asarray(P[lo_t: r + 1], dtype=np.float64), qc)
    start, nb = _block_window(r)
    cb, pb = _block_pair(C[start: r + 1], P[start: r + 1], nb)
    _, b21, _, se21 = _pair_reg(pb, cb, LONG_MIN_BLOCKS)
    cols = {"beta": beta, "r2": corr * corr, "beta_down": b_dn, "cocrash": cc, "ll_parent_leads": ll_pc, "ll_child_leads": ll_cp,
            "beta21": b21, "beta_raw": beta, "beta_down_raw": b_dn, "beta21_raw": b21, "se_beta": se, "se_down": se_dn, "se21": se21,
            "n_obs": n_obs}
    return np.stack([cols[k] for k in TREE_COLS], axis=1)


def _eb_shrink(beta: np.ndarray, se: np.ndarray, group: np.ndarray, sector: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Empirical-Bayes shrinkage of beta toward the leave-one-out mean of its industry (`group`).

    prior mean: the mean beta of the OTHER fitted members of the industry (>= EB_MIN_GROUP of them), else of the
    sector, else of all fitted stocks. prior variance tau^2: dispersion of fitted betas around their industry mean
    minus the mean sampling variance, per sector (>= EB_MIN_SECTOR fitted stocks) else pooled; floored at EB_TAU2_MIN.
    Only `fit` rows (held-in members) inform the prior, so a held-out stock never moves a held-in value."""
    ok = np.isfinite(beta) & np.isfinite(se) & (se > 0)
    f = fit & ok
    if f.sum() < 2:
        return beta.copy()
    ng, ns = int(group.max()) + 1, int(sector.max()) + 1
    b = np.where(f, beta, 0.0)
    gs, gc = np.bincount(group, weights=b, minlength=ng), np.bincount(group, weights=f.astype(float), minlength=ng)
    ss, sc = np.bincount(sector, weights=b, minlength=ns), np.bincount(sector, weights=f.astype(float), minlength=ns)
    self_c = f.astype(float)
    g_n, s_n, a_n = gc[group] - self_c, sc[sector] - self_c, f.sum() - self_c
    with np.errstate(divide="ignore", invalid="ignore"):
        g_m, s_m, a_m = (gs[group] - b) / g_n, (ss[sector] - b) / s_n, (b[f].sum() - b) / a_n
        prior = np.where(g_n >= EB_MIN_GROUP, g_m, np.where(s_n >= EB_MIN_GROUP, s_m, a_m))
        dev2 = np.where(f, (beta - gs[group] / np.maximum(gc[group], 1)) ** 2, 0.0)
    se2f = np.where(f, se * se, 0.0)
    pooled = max(dev2.sum() / f.sum() - se2f.sum() / f.sum(), EB_TAU2_MIN)
    sec_tau = np.full(ns, pooled)
    big = sc >= EB_MIN_SECTOR
    sec_tau[big] = np.maximum((np.bincount(sector, weights=dev2, minlength=ns)[big] - np.bincount(sector, weights=se2f, minlength=ns)[big])
                              / sc[big], EB_TAU2_MIN)
    tau2 = sec_tau[sector]
    w = 1.0 / np.where(ok, se * se, np.inf)
    out = np.where(ok & np.isfinite(prior), (w * beta + prior / tau2) / (w + 1.0 / tau2), beta)
    return out


# --------------------------------------------------------------------------- inputs
def _session_bad(panel) -> np.ndarray:
    try:
        return panel.market()["session_bad"].to_numpy(bool)
    except (AttributeError, FileNotFoundError, KeyError):
        return np.zeros(len(panel.dates), dtype=bool)


def returns_for_dependence(panel) -> np.ndarray:
    """Daily log returns [T, K] float32, winsorised at 6 sigma (via z = ell / sigma_{t-1}) and at |ln| 0.25; NaN on
    stale days (no trade), unexplained jumps (corporate-action failures) and special sessions. Circuit days are KEPT:
    they are real (if truncated) moves and exactly the days tail dependence is about."""
    ell = np.asarray(panel["ell"], dtype=np.float64)
    z = np.asarray(panel["z"], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        az = np.abs(z)
        scale = np.where(np.isfinite(az) & (az > WINSOR_Z), WINSOR_Z / az, 1.0)
    r = np.clip(ell * scale, -ELL_CAP, ELL_CAP)
    bad = np.asarray(panel["stale"], dtype=bool) | np.asarray(panel["jump_unexplained"], dtype=bool) | _session_bad(panel)[:, None]
    r[bad] = np.nan
    return r.astype(np.float32)


def driver_series(glob: np.ndarray, names: list[list[str]]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Per global node: daily change series d [T, G] (NaN for monthly kinds), block series bx [T, G] (value of the
    21-session block ending on row t; NaN for daily kinds) and the kind ('d' or 'b'). Everything is a trailing
    transform of the as-of series of data/features/global.npy (already PIT, features/global_nodes.py)."""
    t_n, g_n = glob.shape[0], len(GLOBAL_NODES)
    d, bx = np.full((t_n, g_n), np.nan), np.full((t_n, g_n), np.nan)
    kinds = []
    for j, node in enumerate(GLOBAL_NODES):
        chans, kind = DRIVERS[node]
        idx = [names[j].index(c) for c in chans]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lvl = np.nanmean(np.asarray(glob[:, j, idx], dtype=np.float64), axis=1)
        if kind == "d1":
            d[:, j] = lvl
        elif kind == "diff":
            d[1:, j] = lvl[1:] - lvl[:-1]
        elif kind == "bdiff":
            bx[BLOCK:, j] = lvl[BLOCK:] - lvl[:-BLOCK]
        elif kind in ("b21", "blevel"):
            bx[:, j] = lvl
        else:
            raise ValueError(f"unknown driver kind {kind}")
        kinds.append("d" if kind in ("d1", "diff") else "b")
    return d, bx, kinds


def month_rows_for(dates: pd.DatetimeIndex, first_date: str = "2007-06-01") -> np.ndarray:
    """The refresh rows of corr.npz (graph/fabric.build_corr_edges): last session of each month."""
    s = pd.Series(np.arange(len(dates)), index=dates)
    mr = s.groupby([dates.year, dates.month]).last().to_numpy()
    return mr[(mr >= CORR_WINDOW) & (dates[mr] >= pd.Timestamp(first_date))].astype(np.int64)


# --------------------------------------------------------------------------- the build
def _peer_stats(R: np.ndarray, src: np.ndarray, dst: np.ndarray, r: int, q: np.ndarray) -> np.ndarray:
    out = np.full((len(src), len(PEER_COLS)), np.nan, dtype=np.float32)
    if not len(src):
        return out
    lo = max(0, r - BETA_WINDOW + 1)
    w = R[lo: r + 1]
    pe, rc = w[:, src].astype(np.float64), w[:, dst].astype(np.float64)
    rho_d = _pair_reg(pe, rc, BETA_MIN_OBS)[2]
    ll_pl = _pair_reg(pe[:-1], rc[1:], BETA_MIN_OBS)[2]
    ll_rl = _pair_reg(rc[:-1], pe[1:], BETA_MIN_OBS)[2]
    lo_t = max(0, r - TAIL_WINDOW + 1)
    wt = R[lo_t: r + 1]
    tail = _cocrash(wt[:, dst], wt[:, src], q[dst], q[src])
    start, nb = _block_window(r)
    wb = R[start: r + 1]
    cb, pb = _block_pair(wb[:, dst], wb[:, src], nb)
    rho_21 = _pair_reg(pb, cb, LONG_MIN_BLOCKS)[2]
    cols = {"rho_d": rho_d, "rho_21": rho_21, "ll_peer_leads": ll_pl, "ll_recv_leads": ll_rl, "tail": tail}
    return np.stack([cols[k] for k in PEER_COLS], axis=1).astype(np.float32)


def _sector_matrices(R: np.ndarray, mkt: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sec_ll[a, b] = corr(R_a,t-1, R_b,t); partial version given (market_{t-1}, R_b,t-1); contemporaneous partial corr."""
    lo = max(0, r - BETA_WINDOW + 1)
    x = np.asarray(R[lo: r + 1], dtype=np.float64)
    m = np.asarray(mkt[lo: r + 1], dtype=np.float64)
    s_n = x.shape[1]
    y, xl, ml = x[1:], x[:-1], m[:-1]
    ll = _cross_reg(y, xl, BETA_MIN_OBS)["corr"].T                       # [m=b, g=a] -> [a, b]
    pll = np.full((s_n, s_n), np.nan)
    for b in range(s_n):
        vb = np.isfinite(y[:, b]) & np.isfinite(ml) & np.isfinite(xl[:, b])
        for a in range(s_n):
            if a == b:
                continue
            v = vb & np.isfinite(xl[:, a])
            n = int(v.sum())
            if n < BETA_MIN_OBS:
                continue
            z = np.column_stack([np.ones(n), ml[v], xl[v, b]])
            yy = np.column_stack([y[v, b], xl[v, a]])
            coef, *_ = np.linalg.lstsq(z, yy, rcond=None)
            e = yy - z @ coef
            den = np.sqrt((e[:, 0] ** 2).sum() * (e[:, 1] ** 2).sum())
            if den > 0:
                pll[a, b] = (e[:, 0] * e[:, 1]).sum() / den
    pc = np.full((s_n, s_n), np.nan)
    good = np.isfinite(x).mean(axis=0) >= 0.8
    rows = np.isfinite(x[:, good]).all(axis=1)
    if good.sum() >= 3 and rows.sum() >= BETA_MIN_OBS:
        c = np.corrcoef(x[rows][:, good], rowvar=False)
        if np.isfinite(c).all():
            prec = np.linalg.pinv(c + 1e-3 * np.eye(len(c)))
            dg = np.sqrt(np.maximum(np.diag(prec), 1e-12))
            sub = -prec / np.outer(dg, dg)
            np.fill_diagonal(sub, np.nan)
            pc[np.ix_(good, good)] = sub
    return ll, pll, pc


def build_dependence(panel, tree: dict, glob: np.ndarray, glob_names: list[list[str]], corr: dict | None = None,
                     first_date: str = "2007-06-01") -> dict:
    """All dependence values (module docstring) as a dict of arrays; main() saves them to data/graph/dependence.npz."""
    t0 = time.perf_counter()
    dates, keys = panel.dates, np.asarray(panel.keys)
    t_n, k_n = len(dates), len(keys)
    if glob.shape[0] != t_n:
        raise ValueError("global-node array and model panel have different sessions; re-run `features build`")
    heldout = np.asarray(panel.heldout, dtype=bool)
    m1000 = np.asarray(panel["member1000"], dtype=bool)
    month_rows = month_rows_for(dates, first_date)
    if corr is not None and not np.array_equal(month_rows, np.asarray(corr["month_rows"])):
        raise RuntimeError("corr.npz refresh rows differ from this panel's month ends; re-run `graph build`")
    ind_of = np.asarray(tree["stock_industry"], dtype=np.int64)
    sec_of_ind = np.asarray(tree["industry_sector"], dtype=np.int64)
    mac_of_sec = np.asarray(tree["sector_macro"], dtype=np.int64)
    n_ind, n_sec, n_mac = len(sec_of_ind), len(mac_of_sec), len(tree["macros"])
    sec_of = sec_of_ind[ind_of]

    # ---- daily child returns and held-in, traded-value-weighted parent aggregates (weights of t-1, members on t)
    R = returns_for_dependence(panel)
    w = np.zeros((t_n, k_n), dtype=np.float64)
    w[1:] = np.nan_to_num(np.asarray(panel["med_turn60"][:-1], dtype=np.float64), nan=0.0)
    contrib = np.isfinite(R) & m1000 & ~heldout[None, :] & (w > 0)
    cw = np.where(contrib, w, 0.0)
    cwr = np.where(contrib, w * np.nan_to_num(R.astype(np.float64)), 0.0)
    del w, contrib
    oh_ki = np.zeros((k_n, n_ind))
    oh_ki[np.arange(k_n), ind_of] = 1.0
    oh_is = np.zeros((n_ind, n_sec))
    oh_is[np.arange(n_ind), sec_of_ind] = 1.0
    oh_sm = np.zeros((n_sec, n_mac))
    oh_sm[np.arange(n_sec), mac_of_sec] = 1.0
    S_i, W_i = cwr @ oh_ki, cw @ oh_ki
    S_s, W_s = S_i @ oh_is, W_i @ oh_is
    S_m, W_m = S_s @ oh_sm, W_s @ oh_sm
    S_k, W_k = S_m.sum(axis=1), W_m.sum(axis=1)

    def ratio(num, den, full):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den > 1e-9 * np.maximum(full, 1e-300), num / den, np.nan)

    P_stk = ratio(S_i[:, ind_of] - cwr, W_i[:, ind_of] - cw, W_i[:, ind_of]).astype(np.float32)   # leave-one-out industry
    del cw, cwr
    R_ind, R_sec, R_mac, R_mkt = ratio(S_i, W_i, W_i), ratio(S_s, W_s, W_s), ratio(S_m, W_m, W_m), ratio(S_k, W_k, W_k)
    P_ind = ratio(S_s[:, sec_of_ind] - S_i, W_s[:, sec_of_ind] - W_i, W_s[:, sec_of_ind])
    P_sec = ratio(S_m[:, mac_of_sec] - S_s, W_m[:, mac_of_sec] - W_s, W_m[:, mac_of_sec])
    P_mac = ratio(S_k[:, None] - S_m, W_k[:, None] - W_m, W_k[:, None])
    M_ex = ratio(S_k[:, None] - S_s, W_k[:, None] - W_s, W_k[:, None])                         # market without the sector
    d, bx, kinds = driver_series(glob, glob_names)
    di = np.array([j for j, k in enumerate(kinds) if k == "d"])
    bi = np.array([j for j, k in enumerate(kinds) if k == "b"])
    no_excess = np.array([GLOBAL_NODES.index("MARKET")])                                          # collinear with the control
    log.info("inputs ready in %.1fs: %d sessions x %d companies, %d refreshes; %d industries, %d sectors, %d macro sectors",
             time.perf_counter() - t0, t_n, k_n, len(month_rows), n_ind, n_sec, n_mac)

    n_r, g_n, c_n = len(month_rows), len(GLOBAL_NODES), len(TREE_COLS)
    out = {"stock_tree": np.full((n_r, k_n, c_n), np.nan, dtype=np.float32), "ind_tree": np.full((n_r, n_ind, c_n), np.nan, dtype=np.float32),
           "sec_tree": np.full((n_r, n_sec, c_n), np.nan, dtype=np.float32), "mac_tree": np.full((n_r, n_mac, c_n), np.nan, dtype=np.float32),
           "glob_sec": np.full((n_r, g_n, n_sec, len(GLOB_COLS)), np.nan, dtype=np.float32),
           "glob_mkt": np.full((n_r, g_n, len(GLOB_COLS)), np.nan, dtype=np.float32),
           "glob_stock_t": np.full((n_r, k_n, g_n), np.nan, dtype=np.float16),
           "sec_ll": np.full((n_r, n_sec, n_sec), np.nan, dtype=np.float32), "sec_ll_partial": np.full((n_r, n_sec, n_sec), np.nan, dtype=np.float32),
           "sec_pcorr": np.full((n_r, n_sec, n_sec), np.nan, dtype=np.float32)}
    peers = {"in": [], "ho": []}
    b_i, se_i = _TC["beta_raw"], _TC["se_beta"]
    t_loop = time.perf_counter()
    for mi, r in enumerate(month_rows):
        r = int(r)
        lo_t = max(0, r - TAIL_WINDOW + 1)
        q_stock = _quantile(R[lo_t: r + 1], TAIL_Q)
        # ---- tree edges
        st = _tree_level(R, P_stk, r, q_stock)
        st[~m1000[r]] = np.nan
        fit = m1000[r] & ~heldout & np.isfinite(st[:, b_i])
        for shr, raw, se in (("beta", "beta_raw", "se_beta"), ("beta_down", "beta_down_raw", "se_down"), ("beta21", "beta21_raw", "se21")):
            st[:, _TC[shr]] = _eb_shrink(st[:, _TC[raw]], st[:, _TC[se]], ind_of, sec_of, fit & np.isfinite(st[:, _TC[se]]))
        out["stock_tree"][mi] = st
        out["ind_tree"][mi] = _tree_level(R_ind, P_ind, r)
        out["sec_tree"][mi] = _tree_level(R_sec, P_sec, r)
        out["mac_tree"][mi] = _tree_level(R_mac, P_mac, r)
        # ---- correlation peers (same rows and order as corr.npz)
        if corr is not None:
            for name in ("in", "ho"):
                a, b = int(corr[f"ptr_{name}"][mi]), int(corr[f"ptr_{name}"][mi + 1])
                peers[name].append(_peer_stats(R, np.asarray(corr[f"src_{name}"][a:b], dtype=np.int64),
                                               np.asarray(corr[f"dst_{name}"][a:b], dtype=np.int64), r, q_stock))
        # ---- global drivers -> sectors, market and stocks
        lo = max(0, r - BETA_WINDOW + 1)
        start, nb = _block_window(r)
        ends = start + BLOCK * np.arange(1, nb + 1) - 1
        ys, ms, ym, xs = R_sec[lo: r + 1], M_ex[lo: r + 1], R_mkt[lo: r + 1, None], d[lo: r + 1][:, di]
        ysb, msb, ymb = _block_one(R_sec[start: r + 1], nb), _block_one(M_ex[start: r + 1], nb), _block_one(R_mkt[start: r + 1, None], nb)
        xb = bx[ends][:, bi]
        for idx, yy, mm, ymk, xx, mo in ((di, ys, ms, ym, xs, BETA_MIN_OBS), (bi, ysb, msb, ymb, xb, LONG_MIN_BLOCKS)):
            if not len(idx):
                continue
            cr, crm = _cross_reg(yy, xx, mo), _cross_reg(ymk, xx, mo)
            tx = _excess_t(yy, mm, xx, mo)
            tx[:, np.isin(idx, no_excess)] = np.nan
            for c, key in enumerate(GLOB_COLS):
                src_key = "n" if key == "n_obs" else key
                val = tx if key == "t_excess" else cr[src_key]
                out["glob_sec"][mi][idx, :, c] = val.T
                out["glob_mkt"][mi][idx, c] = np.nan if key == "t_excess" else crm[src_key][0]
        gst = np.full((k_n, g_n), np.nan)
        if len(di):
            gst[:, di] = _cross_reg(R[lo: r + 1], xs, BETA_MIN_OBS)["t"]
        if len(bi):
            gst[:, bi] = _cross_reg(_block_one(R[start: r + 1], nb), xb, LONG_MIN_BLOCKS)["t"]
        gst[~m1000[r]] = np.nan
        out["glob_stock_t"][mi] = np.clip(gst, -60000, 60000).astype(np.float16)
        # ---- sector -> sector
        ll, pll, pc = _sector_matrices(R_sec, R_mkt, r)
        out["sec_ll"][mi], out["sec_ll_partial"][mi], out["sec_pcorr"][mi] = ll, pll, pc
        if mi % 24 == 0 or mi == n_r - 1:
            log.info("  refresh %3d/%d %s: %d stocks with a beta, %d peer edges; %.1fs", mi + 1, n_r, dates[r].date(),
                     int(np.isfinite(st[:, b_i]).sum()), sum(len(p[-1]) for p in peers.values() if p), time.perf_counter() - t_loop)
    for name in ("in", "ho"):
        out[f"peer_{name}"] = np.concatenate(peers[name]) if peers[name] else np.zeros((0, len(PEER_COLS)), dtype=np.float32)
    out.update(month_rows=month_rows, keys=keys.astype(str), tree_cols=np.array(TREE_COLS), peer_cols=np.array(PEER_COLS),
               glob_cols=np.array(GLOB_COLS), drivers=np.array(GLOBAL_NODES), driver_kind=np.array(kinds),
               n_peer_in=np.int64(len(out["peer_in"])), n_peer_ho=np.int64(len(out["peer_ho"])),
               build_seconds=np.float64(time.perf_counter() - t0))
    log.info("dependence values: %d refreshes %s..%s, %d + %d peer rows, %.1fs", n_r, dates[month_rows[0]].date(),
             dates[month_rows[-1]].date(), len(out["peer_in"]), len(out["peer_ho"]), out["build_seconds"])
    return out


# --------------------------------------------------------------------------- reading the cache, model features
FABRIC_KEYS = ("month_rows", "keys", "stock_tree", "ind_tree", "sec_tree", "mac_tree", "peer_in", "peer_ho", "glob_sec")


def load_dependence(panel=None, corr: dict | None = None) -> dict:
    """Arrays the fabric needs from data/graph/dependence.npz, checked against the panel and corr.npz."""
    p = GRAPH / "dependence.npz"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run `python -m marketcast graph dependence`")
    with np.load(p) as z:
        dep = {k: z[k] for k in FABRIC_KEYS}
        cols = [str(c) for c in z["tree_cols"]], [str(c) for c in z["peer_cols"]], [str(c) for c in z["glob_cols"]]
    if cols != (TREE_COLS, PEER_COLS, GLOB_COLS):
        raise RuntimeError("dependence.npz was built with other columns; re-run `graph dependence`")
    if panel is not None and list(dep["keys"]) != list(panel.keys):
        raise RuntimeError("dependence.npz and the model panel have different companies; re-run `graph dependence`")
    if corr is not None and (not np.array_equal(dep["month_rows"], corr["month_rows"]) or len(dep["peer_in"]) != len(corr["src_in"])
                             or len(dep["peer_ho"]) != len(corr["src_ho"])):
        raise RuntimeError("dependence.npz does not match corr.npz; re-run `graph dependence` after `graph build`")
    return dep


def _clip(a, lo, hi):
    return np.clip(a, lo, hi)


def tree_features(s: np.ndarray) -> np.ndarray:
    """Tree statistics [E, len(TREE_COLS)] -> model features [E, N_EDGE_FEAT - 1] (columns TREE_FEATS[1:]). NaN -> 0,
    with the last column flagging that the statistic exists. Fixed transforms only (nothing fitted on a fold)."""
    c = {k: s[:, i].astype(np.float64) for i, k in enumerate(TREE_COLS)}
    f = np.stack([_clip(c["beta"] - 1, -2, 2), c["r2"], _clip(c["beta_down"] - 1, -2, 2), c["cocrash"],
                  _clip(5 * c["ll_parent_leads"], -2, 2), _clip(5 * c["ll_child_leads"], -2, 2), _clip(c["beta21"] - 1, -2, 2),
                  np.isfinite(c["beta"]).astype(np.float64)], axis=1)
    return _pad(np.nan_to_num(f, nan=0.0))


def peer_features(s: np.ndarray) -> np.ndarray:
    c = {k: s[:, i].astype(np.float64) for i, k in enumerate(PEER_COLS)}
    f = np.stack([c["rho_d"], c["rho_21"], _clip(5 * c["ll_peer_leads"], -2, 2), _clip(5 * c["ll_recv_leads"], -2, 2), c["tail"],
                  np.isfinite(c["rho_d"]).astype(np.float64)], axis=1)
    return _pad(np.nan_to_num(f, nan=0.0))


def glob_features(s: np.ndarray) -> np.ndarray:
    c = {k: s[:, i].astype(np.float64) for i, k in enumerate(GLOB_COLS)}
    f = np.stack([c["corr"], c["r2"], _clip(c["t"] / 5, -3, 3), _clip(c["t_excess"] / 5, -3, 3), np.isfinite(c["t"]).astype(np.float64)], axis=1)
    return _pad(np.nan_to_num(f, nan=0.0))


def _pad(f: np.ndarray) -> np.ndarray:
    out = np.zeros((len(f), N_EDGE_FEAT - 1), dtype=np.float32)
    out[:, : f.shape[1]] = f
    return out


def sector_edges(dep: dict, m: int, t_min: float = 3.0, n_obs: int = BETA_WINDOW - 1) -> np.ndarray:
    """Candidate `sec` edges (a -> b) of refresh m: partial lead-lag with |t| >= t_min. Returns [E, 2] (not wired yet)."""
    p = np.asarray(dep["sec_ll_partial"][m], dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = p * np.sqrt((n_obs - 4) / np.maximum(1 - p * p, 1e-12))
    a, b = np.nonzero(np.nan_to_num(np.abs(t)) >= t_min)
    return np.stack([a, b], axis=1)


# --------------------------------------------------------------------------- report
def _vault_start() -> pd.Timestamp:
    return pd.Timestamp(load_yaml("folds.yaml").get("vault_start", "2026-01-01"))


def _fmt(x, nd=2):
    return "" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def write_report(dep: dict, panel, tree: dict) -> str:
    """reports/sector_web_dependence.md. Uses refreshes BEFORE the vault start only (00 rule 6), held-in stocks only."""
    from marketcast.data.sector_map import load_sector_map

    dates = panel.dates
    mr = np.asarray(dep["month_rows"])
    vault = _vault_start()
    pre = np.flatnonzero(dates[mr] < vault)
    mstar = int(pre[-1])
    rstar = int(mr[mstar])
    since = pre[dates[mr[pre]] >= pd.Timestamp("2010-01-01")]
    last3 = pre[dates[mr[pre]] > dates[rstar] - pd.DateOffset(years=3)]
    keys = np.asarray(dep["keys"])
    sm = load_sector_map().drop_duplicates("key").set_index("key").reindex(keys)
    sym = sm["symbol"].fillna(pd.Series(keys, index=sm.index)).to_numpy()
    inds, secs, macs = tree["industries"], tree["sectors"], tree["macros"]
    ind_of = np.asarray(tree["stock_industry"])
    heldout = panel.heldout
    m500 = np.asarray(panel["member500"][rstar], dtype=bool) & ~heldout
    st = dep["stock_tree"][mstar].astype(np.float64)
    TC = _TC
    L = ["# Sector-web dependence values (D-38)", "",
         f"Generated {pd.Timestamp.now().isoformat(timespec='seconds')} by `python -m marketcast graph dependence` "
         f"(build {float(dep['build_seconds']):.0f} s). Cache: `data/graph/dependence.npz`, {len(mr)} monthly refreshes "
         f"{dates[mr[0]].date()}..{dates[mr[-1]].date()}.", "",
         f"Everything below uses refreshes before the vault start ({vault.date()}) only, and held-in companies only. The "
         f"cross-section is the refresh of **{dates[rstar].date()}** (trailing windows ending that day); time averages use "
         f"refreshes from 2010 on.", "",
         "Method (graph/dependence.py): winsorised daily log returns; each parent is the traded-value-weighted return of its "
         "OTHER held-in MC1000 children (leave-one-out); 250-session beta and R2, downside beta, 500-session tail co-crash "
         "P(child worst 5% | parent worst 5%) (0.05 = independent), 1-day lead-lag, 3-year beta on 21-session returns. "
         "Stock betas are empirical-Bayes shrunk toward the leave-one-out industry mean. Point in time: refresh r uses rows <= r.", ""]

    # ---- A. most / least sector-dependent stocks
    r2 = st[:, TC["r2"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        avg_r2 = np.nanmean(dep["stock_tree"][last3][:, :, TC["r2"]].astype(np.float64), axis=0) if len(last3) else r2
    ok = m500 & np.isfinite(r2)
    def stock_rows(idx):                                                                    # noqa: E306
        return pd.DataFrame({"symbol": sym[idx], "industry": [inds[ind_of[i]].split(" | ")[-1] for i in idx],
                             "R2": r2[idx], "R2_3y_avg": avg_r2[idx], "beta": st[idx, TC["beta"]], "beta_raw": st[idx, TC["beta_raw"]],
                             "beta_down": st[idx, TC["beta_down"]], "cocrash": st[idx, TC["cocrash"]],
                             "ll_parent_leads": st[idx, TC["ll_parent_leads"]], "beta21_3y": st[idx, TC["beta21"]]})
    order = np.flatnonzero(ok)[np.argsort(-r2[ok])]
    L += ["## A. Most and least industry-dependent stocks (MC500, held-in)", "",
          f"R2 = share of the stock's daily variance explained by its leave-one-out industry ({int(ok.sum())} MC500 stocks "
          f"with a value). Median R2 {np.nanmedian(r2[ok]):.2f}, interquartile {np.nanpercentile(r2[ok], 25):.2f}-"
          f"{np.nanpercentile(r2[ok], 75):.2f}; median shrunk beta {np.nanmedian(st[ok, TC['beta']]):.2f}; median co-crash "
          f"{np.nanmedian(st[ok, TC['cocrash']]):.2f}.", "", "### Most dependent (top 20 by R2)", "",
          md_table(stock_rows(order[:20]), floatfmt="{:.2f}"), "", "### Least dependent (bottom 20 by R2)", "",
          md_table(stock_rows(order[::-1][:20]), floatfmt="{:.2f}"), ""]
    by_sec = []
    sec_of = np.asarray(tree["industry_sector"])[ind_of]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for s, name in enumerate(secs):
            sel = ok & (sec_of == s)
            if sel.sum():
                by_sec.append({"sector": name, "n": int(sel.sum()), "median_R2": np.nanmedian(r2[sel]),
                               "median_beta": np.nanmedian(st[sel, TC["beta"]]), "median_cocrash": np.nanmedian(st[sel, TC["cocrash"]]),
                               "median_ll_parent_leads": np.nanmedian(st[sel, TC["ll_parent_leads"]])})
    L += ["### Per sector (median over its MC500 stocks)", "", md_table(pd.DataFrame(by_sec).sort_values("median_R2", ascending=False), floatfmt="{:.2f}"), ""]

    # ---- B. up the tree
    def level_rows(arr, names, parent_names, parent_of):                                    # noqa: E306
        a = arr[mstar].astype(np.float64)
        avg = np.nanmean(arr[since].astype(np.float64), axis=0)
        rows = [{"child": n, "parent": parent_names[parent_of[i]] if parent_of is not None else "MARKET", "beta": a[i, TC["beta"]],
                 "R2": a[i, TC["r2"]], "R2_avg_2010+": avg[i, TC["r2"]], "beta_down": a[i, TC["beta_down"]], "cocrash": a[i, TC["cocrash"]],
                 "beta21_3y": a[i, TC["beta21"]]} for i, n in enumerate(names)]
        df = pd.DataFrame(rows)
        return df[np.isfinite(df["R2"]) | np.isfinite(df["R2_avg_2010+"])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ind_df = level_rows(dep["ind_tree"], [i.split(" | ")[-1] for i in inds], secs, np.asarray(tree["industry_sector"]))
        sec_df = level_rows(dep["sec_tree"], secs, macs, np.asarray(tree["sector_macro"]))
        mac_df = level_rows(dep["mac_tree"], macs, None, None)
    L += ["## B. Up the tree (leave-one-out parents)", "",
          "Industries, sectors or macro sectors that are their parent's only child have no leave-one-out parent and are "
          "left out (most industries equal their sector: the NSE basic-industry level is gap G3).", "",
          "### Industry -> sector", "", md_table(ind_df, floatfmt="{:.2f}"), "", "### Sector -> macro sector", "",
          md_table(sec_df.sort_values("R2", ascending=False), floatfmt="{:.2f}"), "", "### Macro sector -> market", "",
          md_table(mac_df.sort_values("R2", ascending=False), floatfmt="{:.2f}"), ""]

    # ---- C. sector lead-lag
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ll = np.nanmean(dep["sec_ll"][since].astype(np.float64), axis=0)
        pll = np.nanmean(dep["sec_ll_partial"][since].astype(np.float64), axis=0)
        pcr = np.nanmean(dep["sec_pcorr"][since].astype(np.float64), axis=0)
        n_w = BETA_WINDOW - 1
        tt = dep["sec_ll_partial"][since].astype(np.float64) * np.sqrt((n_w - 4) / np.maximum(1 - dep["sec_ll_partial"][since].astype(np.float64) ** 2, 1e-12))
        sig_share = np.nanmean(np.where(np.isfinite(tt), (np.abs(tt) >= 2) & (np.sign(tt) == np.sign(pll)[None]), np.nan), axis=0)
    short = [s.replace("Automobile and Auto Components", "Auto").replace("Fast Moving Consumer Goods", "FMCG").replace("Information Technology", "IT")
             .replace("Oil Gas & Consumable Fuels", "Oil&Gas").replace("Media Entertainment & Publication", "Media").replace("Construction Materials", "ConstrMat")
             .replace("Financial Services", "Financials").replace("Consumer Durables", "ConsDur").replace("Consumer Services", "ConsSvc")
             .replace("Telecommunication", "Telecom").replace("Metals & Mining", "Metals").replace("Capital Goods", "CapGoods")
             .replace("Forest Materials", "Forest").replace("Unclassified", "Unclass").replace("Construction", "Constr") for s in secs]
    mat = pd.DataFrame(np.round(100 * ll).astype("float"), index=short, columns=short)
    mat = mat.map(lambda v: "" if not np.isfinite(v) else f"{v:.0f}")
    mat.index.name = "lead (t-1) \\ follow (t)"
    links = []
    for a in range(len(secs)):
        for b in range(len(secs)):
            if a != b and np.isfinite(pll[a, b]):
                links.append({"leader (t-1)": secs[a], "follower (t)": secs[b], "ll": ll[a, b], "partial_ll": pll[a, b],
                              "share_|t|>=2_same_sign": sig_share[a, b]})
    links = pd.DataFrame(links)
    pairs = []
    for a in range(len(secs)):
        for b in range(a + 1, len(secs)):
            if np.isfinite(pcr[a, b]):
                pairs.append({"sector_a": secs[a], "sector_b": secs[b], "partial_corr": pcr[a, b]})
    pairs = pd.DataFrame(pairs)
    L += ["## C. Sector lead-lag matrix", "",
          "Cell [row a, column b] = 100 x corr(sector a return on day t-1, sector b return on day t), averaged over the monthly "
          "250-session estimates from 2010 (about the full-sample value). With 250 days one estimate has a standard error of "
          "about 6 (in these units), so single cells below ~10 are noise. The diagonal is each sector's own first-order "
          "autocorrelation. Columns of thin, illiquid aggregates (Unclassified, Forest Materials, Textiles) \"follow\" "
          "everything: their prices update late (non-synchronous trading), which is a stale-price effect, not an "
          "economic link. The same effect makes Unclassified look tied to other sectors in the partial correlations below.",
          "", md_table(mat, index=True), "",
          "### Strongest lead-lag links after removing the market's and the follower's own previous day", "",
          "`partial_ll` = mean partial correlation; `share` = fraction of monthly refreshes where |t| >= 2 with the same sign "
          "(a stable link shows a high share; ~5% is what chance gives). These are the candidates for a data-driven `sec` edge "
          "type (`dependence.sector_edges`).", "",
          md_table(links.reindex(links["partial_ll"].abs().sort_values(ascending=False).index).head(15), floatfmt="{:.3f}") if len(links) else "(none)", "",
          "### Strongest contemporaneous partial correlations (same day, all other sectors held fixed)", "",
          md_table(pairs.reindex(pairs["partial_corr"].abs().sort_values(ascending=False).index).head(15), floatfmt="{:.3f}") if len(pairs) else "(none)", ""]

    # ---- D. global exposures vs the curated table
    cur = load_yaml("edges_global.yaml")
    curated = {(g, s) for g, ss in (cur.get("exposures") or {}).items() for s in ss}
    gs = dep["glob_sec"][since].astype(np.float64)                                          # [R, G, S, C]
    gi = {c: i for i, c in enumerate(GLOB_COLS)}
    kinds = [str(k) for k in dep["driver_kind"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tx_med = np.nanmedian(gs[..., gi["t_excess"]], axis=0)
        t_med = np.nanmedian(gs[..., gi["t"]], axis=0)
        corr_med = np.nanmedian(gs[..., gi["corr"]], axis=0)
        tx_share = np.nanmean(np.where(np.isfinite(gs[..., gi["t_excess"]]), np.abs(gs[..., gi["t_excess"]]) >= 2, np.nan), axis=0)
    rows, flags = [], []
    for g, node in enumerate(GLOBAL_NODES):
        if node == "MARKET":
            continue
        for s, sname in enumerate(secs):
            if sname == "Unclassified" or not np.isfinite(t_med[g, s]):
                continue
            strong = abs(tx_med[g, s]) >= 2 or tx_share[g, s] >= 0.5
            weak = abs(tx_med[g, s]) < 1 and tx_share[g, s] < 0.25
            c = (node, sname) in curated
            verdict = ("curated, supported" if c and strong else "curated, NO evidence (review)" if c and weak else
                       "curated, weak" if c else "NOT curated, strong evidence (review)" if strong else "")
            rows.append({"driver": node, "sector": sname, "curated": "yes" if c else "", "corr_median": corr_med[g, s], "t_median": t_med[g, s],
                         "t_excess_median": tx_med[g, s], "share_|t_excess|>=2": tx_share[g, s], "verdict": verdict})
            if "review" in verdict:
                flags.append(rows[-1])
    allrows = pd.DataFrame(rows)
    per_driver = []
    for node in GLOBAL_NODES:
        if node == "MARKET":
            continue
        sub = allrows[allrows["driver"] == node]
        if not len(sub):
            continue
        top = sub.reindex(sub["t_excess_median"].abs().sort_values(ascending=False).index).head(4)
        per_driver.append({"driver": node, "data": "daily, 1-session changes" if kinds[GLOBAL_NODES.index(node)] == "d" else "monthly, 21-session blocks",
                           "strongest sectors (t_excess median)": "; ".join(f"{r.sector} {r.t_excess_median:+.1f}{'*' if r.curated else ''}" for r in top.itertuples()),
                           "curated sectors": ", ".join(sub[sub["curated"] == "yes"]["sector"]) or "-"})
    gm = dep["glob_mkt"][since].astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mk = pd.DataFrame({"driver": GLOBAL_NODES, "corr_median": np.nanmedian(gm[..., gi["corr"]], axis=0),
                           "t_median": np.nanmedian(gm[..., gi["t"]], axis=0), "R2_median": np.nanmedian(gm[..., gi["r2"]], axis=0)})
    L += ["## D. Global drivers: estimated vs curated exposures (`configs/edges_global.yaml`, reviewed: false)", "",
          "Per driver and sector over the monthly refreshes from 2010: `t_median` = median t-stat of the sector return on the "
          "driver alone; `t_excess_median` = median t-stat of the driver in  sector ~ 1 + market_without_sector + driver, i.e. "
          "exposure BEYOND what the market itself carries (the relevant number for a sector-specific edge). Drivers are the "
          "as-of series the model sees (data/global_align.py): a US or commodity move of day d enters Indian session d+1, so "
          "these are overnight effects. Monthly drivers have about 36 points per estimate and little power.", "",
          "Verdict rules: strong = |t_excess median| >= 2 or |t_excess| >= 2 in at least half the refreshes; weak = |t_excess "
          "median| < 1 and |t_excess| >= 2 in under a quarter of them.", "",
          "### Flagged for owner review", "",
          md_table(pd.DataFrame(flags).sort_values(["verdict", "driver"]), floatfmt="{:.2f}") if flags else "(no disagreements)", "",
          "### Per driver (`*` = curated edge)", "", md_table(pd.DataFrame(per_driver)), "",
          "### Market (held-in MC1000 aggregate) on each driver", "", md_table(mk, floatfmt="{:.3f}"), ""]

    # ---- E. most driver-sensitive stocks
    gst = dep.get("glob_stock_t")
    if gst is not None:
        tsx = np.asarray(gst[mstar], dtype=np.float64)
        rows = []
        for node in ("OIL", "USDINR", "US_EQ", "US_RATES", "METALS"):
            j = GLOBAL_NODES.index(node)
            v = np.where(m500, tsx[:, j], np.nan)
            o = np.argsort(-np.nan_to_num(np.abs(v), nan=-1))[:6]
            rows.append({"driver": node, "most sensitive MC500 stocks (t-stat, refresh " + str(dates[rstar].date()) + ")":
                         "; ".join(f"{sym[i]} {v[i]:+.1f}" for i in o if np.isfinite(v[i]))})
        L += ["## E. Most driver-sensitive stocks (univariate t-stat; candidates for per-company `glob_stock` edges, |t| > 3)", "",
              md_table(pd.DataFrame(rows)), ""]

    # ---- F. external sources not downloaded
    L += ["## F. External sources that would sharpen these values (NOT downloaded; ask the owner first)", "",
          "| source | what it adds | available_at rule (PIT) |", "|---|---|---|",
          "| MOSPI supply-use / input-output tables (India, 2015-16 base and later releases) | true inter-sector input shares, a structural `sec` edge weight to compare with section C | publication date of each table release (they appear years after the reference year); never back-filled before release |",
          "| Quarterly shareholding patterns (promoter, FPI, DII, public; NSE/BSE filings) | ownership concentration and FPI share: flow sensitivity per company | filing date (due 21 days after quarter end); use the exchange's dissemination timestamp |",
          "| Promoter pledge disclosures (SAST / Reg. 31 filings) | forced-selling tail risk; stocks whose co-crash with the sector should be higher | disclosure timestamp of each filing |",
          "| Segment reporting in quarterly / annual results (Ind AS 108) | revenue mix by business and geography: export (USD-INR) and commodity exposure per company | results filing timestamp (45 days after quarter end, 60 after year end) |",
          "| Annual-report export share and import intensity | per-company USD-INR and input-cost exposure | annual-report filing date (AGM notice) |",
          "| ALFRED vintages of FRED macro series (gap G16) | removes revision look-ahead from IIP / trade drivers | vintage date of each value |", "",
          "## G. How the model uses these values", "",
          f"`Fabric(panel, use, edge_features=True)` gives every edge a float32 feature row [E, {N_EDGE_FEAT}] (column 0 = the old "
          "scalar: shrunk correlation on `corr`, 0 elsewhere):", "",
          f"- tree edges (up and down, child's values): {', '.join(TREE_FEATS)}",
          f"- corr edges: {', '.join(PEER_FEATS)}",
          f"- glob edges (curated pairs only): {', '.join(GLOB_FEATS)}",
          "- global -> market rows of `up3`: zeros (sector-level statistics only).", "",
          "`EdgeAttention(n_edge_feat=9)` adds sum_f w[r, f, head] * feat_f to the attention score with w [n_rel, 9, heads] "
          "zero-initialised (an old [n_rel, heads] w loads into column 0), and `Processor(edge_gate=True)` adds a "
          "zero-initialised per-edge term to the down-pass sensitivity gate, so a warm-started model starts exactly where "
          "the old one was. Default: off; with n_edge_feat = 1 the layer keeps the old [n_rel, heads] layout, so default "
          "models, their checkpoints and their optimizer state are unchanged.", ""]
    text = "\n".join(L)
    write_text(text, REPORTS / "sector_web_dependence.md")
    return text


def main() -> int:
    from marketcast.features.build import FEATURES
    from marketcast.targets.build import ModelPanel

    t0 = time.perf_counter()
    panel = ModelPanel()
    tree = load_tree()
    if tree["keys"] != list(panel.keys):
        raise RuntimeError("graph tree and model panel have different companies; re-run `graph build`")
    corr = dict(np.load(GRAPH / "corr.npz"))
    meta = json.loads((FEATURES / "meta.json").read_text(encoding="utf-8"))
    if meta["dates"] != [str(d.date()) for d in panel.dates]:
        raise RuntimeError("feature store and model panel have different sessions; re-run `features build`")
    glob = np.asarray(np.load(FEATURES / "global.npy", mmap_mode="r"), dtype=np.float32)
    dep = build_dependence(panel, tree, glob, meta["global_channels"], corr)
    save_npz(GRAPH / "dependence.npz", **dep)
    log.info("wrote %s", GRAPH / "dependence.npz")
    write_report(dep, panel, tree)
    log.info("wrote %s; total %.1fs", REPORTS / "sector_web_dependence.md", time.perf_counter() - t0)
    return 0
