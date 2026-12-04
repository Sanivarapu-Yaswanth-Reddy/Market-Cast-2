"""BHAR  HAR-IV stock-volatility benchmark (dev_plan/11 §Q3; Corsi 2009 HAR with implied volatility).

    target      y_{t,h} = ln(RV2_{t,h} / h), RV2_{t,h} = the Garman-Klass variance the scorer's QLIKE uses (sum over
                the window; every day valid for h <= 20, the D-37 long-window rule above 20)
    features    (row t, data up to and including t)
        lrv5, lrv21, lrv63   ln of the mean daily RV2 over the last 5 / 21 / 63 sessions (non-stale, finite days,
                             >= 60 % present; RV2 floored at 1e-6 like v)
        lvix                 ln((India VIX / 100)^2 / 252), the market's implied daily variance; VIX close of day t
                             (forward-filled at most 5 sessions). Before the index files start (2014-05 in this
                             panel) a PROXY is used: a linear map of ln(21-session mean Nifty RV2) fitted on
                             training rows where both exist (share reported as vix_proxy_share)
        anchor               the stock's trailing 252-session mean ln RV2 (the long-run level it reverts to)
                missing values fall back down the chain lrv5 <- lrv21 <- lrv63 <- anchor <- ln(sigma_hat^2 x vol
                offset), i.e. to the B0 level
    fit         OLS per horizon, pooled over held-in training cells (decision dates every `every` sessions, target
                window ending by the fold's training limit); Duan smearing for E RV2 = h exp(x beta) mean(exp(resid))
    variance    V_h = that forecast, made non-decreasing in h (running max over the horizons requested together
                with the short ones)
    returns     Z_h = c_h s_h eps, s_h^2 = V_h / (h sigma_hat^2), c_h and the Student-t nu_h (or Gaussian) fitted on
                training cells by maximum likelihood (V_h is a range-based variance, the return variance differs by
                a level the fit absorbs); zero mean like B0 (a volatility benchmark). Long h: eps through B0's
                Gaussian copula (Baseline._gauss_long). Short h: daily paths with B0's multivariate-t draws scaled
                so the 1/5/20-session sums have variance c_h^2 V_h (the cumulative return variance interpolated
                linearly between those knots), and the explicit V_h as the variance forecast
A horizon with fewer than MIN_CELLS training cells falls back to B0's level (counted in `info`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from marketcast.baselines.common import H, Baseline, Ctx
from marketcast.baselines.ewma import NU_GRID, EwmaRW
from marketcast.baselines.momentum_quantile import target_z, train_limit
from marketcast.targets.returns import RV2_FLOOR

FEATURES = ("lrv5", "lrv21", "lrv63", "lvix", "anchor")
WINDOWS, ANCHOR, MIN_SHARE = (5, 21, 63), 252, 0.6
FIT_EVERY, MIN_CELLS, VIX_FFILL = 5, 200, 5


def rv_window(rv2: np.ndarray, stale: np.ndarray, sig: np.ndarray, h: int, ell: np.ndarray, tmask: np.ndarray) -> np.ndarray:
    """RV2_{t,h} [n] by the scorer's rule from the h future rows (NaN = not scored)."""
    if h <= 20:
        ok = tmask.all(axis=0) & np.isfinite(sig)
        return np.where(ok, np.nan_to_num(rv2).sum(axis=0), np.nan)
    from marketcast.targets.long_horizon import window_from_arrays

    _, rv, _, okr, _ = window_from_arrays(ell, rv2, stale, np.zeros_like(stale), sig, h)
    return np.where(okr, rv, np.nan)


class HarIV(Baseline):
    model_id = "BHAR"

    def __init__(self, every: int = FIT_EVERY):
        self.every = every

    # ------------------------------------------------------------------ fit
    def fit(self, ctx: Ctx) -> None:
        from marketcast.horizons import LONG, SHORT

        super().fit(ctx)
        self.b0 = EwmaRW()
        self.b0.fit(ctx)
        self.off = float(np.exp(2.0 * self.mu_v + 2.0 * self.sd_v ** 2))
        self.coef: dict[int, np.ndarray | None] = {}
        self.smear: dict[int, float] = {}
        self.cal: dict[int, tuple[float, float]] = {}
        self.info: dict = {}
        self._vix(ctx)
        tr = ctx.split.train[:: self.every]
        tr = tr[tr >= ANCHOR - 1]
        self.info["vix_proxy_share"] = float(self.vix_is_proxy[tr].mean()) if len(tr) else 0.0     # of training dates
        for h in sorted({*SHORT, *LONG}):
            self._fit_h(h)

    def _vix(self, ctx: Ctx) -> None:
        """Point-in-time ln implied daily variance per session [T], proxied before VIX exists."""
        mkt = ctx.panel.market()
        idx = pd.DatetimeIndex(ctx.dates)
        vix = mkt["vix"].reindex(idx).ffill(limit=VIX_FFILL).to_numpy(dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            lv = np.log((vix / 100.0) ** 2 / 252.0)
        mrv = pd.Series(np.maximum(mkt["m_rv2"].reindex(idx).to_numpy(dtype=np.float64), RV2_FLOOR), index=idx)
        lm = np.log(mrv.rolling(21, min_periods=13).mean().to_numpy())            # trailing: rows <= t
        t_end = int(ctx.split.train[-1])
        both = np.isfinite(lv) & np.isfinite(lm)
        both[t_end + 1:] = False                                                    # proxy fitted on training rows only
        if both.sum() >= 60:
            c1, c0 = np.polyfit(lm[both], lv[both], 1)
        else:
            c1, c0 = 1.0, 0.0
        self.proxy = (float(c0), float(c1))
        self.vix_is_proxy = ~np.isfinite(lv)
        self.lvix = np.where(np.isfinite(lv), lv, c0 + c1 * lm)
        tr = self.lvix[: t_end + 1]
        self.lvix_fill = float(np.nanmean(tr)) if np.isfinite(tr).any() else float(np.log(0.16 ** 2 / 252.0))

    def features(self, row: int, cols: np.ndarray) -> np.ndarray:
        """[n, 5] HAR-IV regressors for decision row `row` (rows <= row only), order FEATURES."""
        c = self.ctx
        lo = max(0, row - ANCHOR + 1)
        rv = np.asarray(c.panel["rv2"][lo: row + 1][:, cols], dtype=np.float64)
        ok = np.isfinite(rv) & ~np.asarray(c.panel["stale"][lo: row + 1][:, cols]).astype(bool)
        rvf = np.where(ok, np.maximum(np.nan_to_num(rv), RV2_FLOOR), 0.0)
        out = {}
        with np.errstate(divide="ignore", invalid="ignore"):
            for w in WINDOWS:
                n = ok[-w:].sum(axis=0)
                out[w] = np.where(n >= np.ceil(MIN_SHARE * w), np.log(rvf[-w:].sum(axis=0) / np.maximum(n, 1)), np.nan)
            n = ok.sum(axis=0)
            anchor = np.where(n >= ANCHOR // 2, np.where(ok, np.log(np.where(ok, rvf, 1.0)), 0.0).sum(axis=0) / np.maximum(n, 1), np.nan)
            base = np.log(c.sigma[row, cols].astype(np.float64) ** 2 * self.off)
        anchor = np.where(np.isfinite(anchor), anchor, np.where(np.isfinite(out[63]), out[63], base))
        l63 = np.where(np.isfinite(out[63]), out[63], anchor)
        l21 = np.where(np.isfinite(out[21]), out[21], l63)
        l5 = np.where(np.isfinite(out[5]), out[5], l21)
        lv = self.lvix[row] if np.isfinite(self.lvix[row]) else self.lvix_fill
        return np.column_stack([l5, l21, l63, np.full(len(cols), lv), anchor])

    def _fit_h(self, h: int) -> None:
        c = self.ctx
        lim = train_limit(c)
        rows = c.split.train[:: self.every]
        rows = rows[(rows >= ANCHOR - 1) & (rows + h <= lim)]
        p = c.panel
        xs, ys, zs, sg = [], [], [], []
        for r in rows:
            r = int(r)
            cols = np.flatnonzero(c.member[r] & ~c.heldout & np.isfinite(c.sigma[r]))
            if not len(cols):
                continue
            sl = slice(r + 1, r + h + 1)
            sig = c.sigma[r, cols].astype(np.float64)
            ell = np.asarray(c.ell[sl][:, cols], dtype=np.float64)
            rv = rv_window(np.asarray(p["rv2"][sl][:, cols], dtype=np.float64), np.asarray(p["stale"][sl][:, cols]).astype(bool), sig, h,
                           ell, c.tmask[sl][:, cols])
            z, okz = target_z(c, r, cols, h)
            ok = np.isfinite(rv) & (rv > 0)
            if not ok.any():
                continue
            xs.append(self.features(r, cols)[ok])
            ys.append(np.log(rv[ok] / h))
            zs.append(np.where(okz, z, np.nan)[ok])
            sg.append(sig[ok])
        n = int(sum(len(v) for v in ys))
        self.info[f"cells_h{h}"] = n
        if n < MIN_CELLS:                                                            # B0's level
            self.coef[h], self.smear[h] = None, 1.0
            self.cal[h] = (self.b0.z_std / np.sqrt(self.off), np.inf)
            self.info[f"fallback_h{h}"] = n
            return
        x1 = np.column_stack([np.ones(n), np.concatenate(xs)])
        y = np.concatenate(ys)
        beta = np.linalg.lstsq(x1, y, rcond=None)[0]
        res = y - x1 @ beta
        self.coef[h] = beta
        self.smear[h] = float(np.mean(np.exp(res)))
        self.info[f"r2_h{h}"] = float(1.0 - res.var() / y.var())
        # return-scale calibration on the same cells: u = Z / s_h, s_h^2 = V_h / (h sigma^2)
        s = np.sqrt(np.exp(x1 @ beta) * self.smear[h] / np.concatenate(sg) ** 2)
        u = np.concatenate(zs) / s
        u = u[np.isfinite(u)]
        cs = float(np.sqrt(np.mean(u * u))) if len(u) > 10 else 1.0
        best, nu = float(stats.norm.logpdf(u, scale=cs).sum()), np.inf
        for v in NU_GRID:
            ll = float(stats.t.logpdf(u, v, scale=cs * np.sqrt((v - 2.0) / v)).sum())
            if ll > best:
                best, nu = ll, v
        self.cal[h] = (cs, nu)

    # ------------------------------------------------------------------ forecast
    def variance(self, row: int, cols: np.ndarray, horizons) -> dict:
        """{h: V_h [n]} forecast of the scored RV2 sum, non-decreasing in h, positive."""
        from marketcast.horizons import SHORT

        hs = sorted({*SHORT, *[int(h) for h in horizons]})
        for h in hs:
            if h not in self.coef:
                self._fit_h(h)
        x1 = np.column_stack([np.ones(len(cols)), self.features(row, cols)])
        sig = self.ctx.sigma[row, cols].astype(np.float64)
        v = np.empty((len(hs), len(cols)))
        for i, h in enumerate(hs):
            b = self.coef[h]
            v[i] = h * (np.exp(x1 @ b) * self.smear[h] if b is not None else sig ** 2 * self.off)
        v = np.maximum.accumulate(np.maximum(v, 1e-12), axis=0)
        return {h: v[i] for i, h in enumerate(hs) if h in set(int(x) for x in horizons)}

    def forecast(self, row: int, n_paths: int, rng: np.random.Generator):
        from marketcast.horizons import SHORT

        c = self.ctx
        cols = c.cols(row)
        n = len(cols)
        ks = sorted(SHORT)
        vh = self.variance(row, cols, ks)
        # cumulative return variance W(h) = c_h^2 V_h and GK variance V(h) at the knots, linear in between
        wk = np.maximum.accumulate(np.vstack([self.cal[h][0] ** 2 * vh[h] for h in ks]), axis=0)
        vk = np.vstack([vh[h] for h in ks])
        dw, dv = self._daily(ks, wk, n), self._daily(ks, vk, n)
        eps = self.b0.draw_z(row, cols, n_paths, rng) / self.b0.z_std               # unit-variance multivariate t
        ell = eps * np.sqrt(dw)[None]
        v = 0.5 * np.log(dv)[None] - self.sd_v ** 2 + self.sd_v * rng.standard_normal(ell.shape)
        fc = self._wrap(row, cols, ell, v)
        fc.var_h = {h: vh[h] for h in ks}
        return fc

    @staticmethod
    def _daily(knots, cum: np.ndarray, n: int) -> np.ndarray:
        """Per-day increments [H, n] of a cumulative quantity known at `knots` (cum [len(knots), n]), linear between
        knots from 0 at day 0, the last segment's rate beyond the last knot."""
        out = np.empty((H, n))
        prev_k, prev_c = 0, np.zeros(n)
        rate = None
        for k, cc in zip(knots, cum):
            rate = np.maximum(cc - prev_c, 0.0) / max(k - prev_k, 1)
            out[prev_k: min(k, H)] = rate[None]
            prev_k, prev_c = k, cc
            if k >= H:
                break
        if prev_k < H:
            out[prev_k:] = rate[None]
        return np.maximum(out, 1e-14)

    def long_forecast(self, row, cols, n_paths, rng, horizons):
        hs = [int(h) for h in horizons]
        vh = self.variance(row, cols, hs)
        sig = self.ctx.sigma[row, cols].astype(np.float64)
        g = self._gauss_long(row, cols, n_paths, rng, hs, {h: np.ones(len(cols)) for h in hs})
        zh = {}
        for h in hs:
            cs, nu = self.cal[h]
            s = np.sqrt(vh[h] / (h * sig ** 2))
            x = g[h]
            if np.isfinite(nu):
                x = stats.t.ppf(np.clip(stats.norm.cdf(x), 1e-7, 1 - 1e-7), nu) * np.sqrt((nu - 2.0) / nu)
            zh[h] = cs * s[None, :] * x
        return zh, vh

    def stability(self) -> dict:
        return {**self.info, "vix_proxy": [round(x, 4) for x in self.proxy]}
