"""B7  Historical mean + 12-1 momentum, as a linear quantile model (dev_plan/11 §Q3; §Q "Baselines").

The simplest return-predictability baseline from the long-horizon literature: if MarketCast-Q's return quantiles
cannot beat "a stock's own past drift and its cross-sectional momentum rank", the trunk adds nothing there.

    features (row t, data up to and including t)
        hist_mean   mean of the stock's daily scaled returns z over the last MEAN_WINDOW sessions (>= half valid,
                    else 0), clipped at +-HM_CLIP
        mom_rank    12-1 momentum = sum of log returns over sessions t-251 .. t-21 (>= 80 % traded, else missing),
                    rank-normalised across the date's stocks: Phi^-1((rank + 0.5) / n); missing = 0 (the median)
    target      Z_{t,h} = L_{t,h} / (sigma_hat_t sqrt h), with the scorer's validity rule (every day valid for
                h <= 20, the D-37 long-window rule above 20)
    fit         per horizon h (20 and every long h asked for): pooled linear quantile regressions (IRLS, see _qr)
                of Z_h on the two standardised features, one per level of the shared 11-quantile grid
                (model/horizon_heads.QUANTILES), on held-in training cells of decision dates sampled every
                FIT_EVERY sessions (overlapping windows) whose target ends by the fold's training limit
                (first validation row - E, the target_limits rule). A zero-variance feature is dropped, so no
                signal at all reproduces the unconditional sample quantiles exactly.
    forecast    predicted quantiles sorted (monotone), sampled through B0's Gaussian copula (Baseline._gauss_long,
                shrunk EWMA correlation) and lgbm_quantile.inverse_cdf (linear between quantiles, exponential tails)
    variance    B0's (h sigma_hat^2 exp(2 mu_v + 2 sd_v^2)): B7 is a return model, not a volatility model
    daily paths B0's (so h = 1, 5 are B0's); the 20-session marginal is replaced by B7's own

A horizon with fewer than MIN_CELLS training cells falls back to B0's Gaussian marginal (counted in `info`).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from marketcast.baselines.common import H, Baseline, Ctx
from marketcast.baselines.ewma import EwmaRW
from marketcast.baselines.lgbm_quantile import inverse_cdf
from marketcast.model.horizon_heads import QUANTILES

MEAN_WINDOW, MOM_LONG, MOM_SKIP, MOM_COVER = 252, 252, 21, 0.8
HM_CLIP = 0.5
FIT_EVERY, MIN_CELLS, MAX_CELLS, QR_ITERS = 21, 200, 60_000, 300


def train_limit(ctx: Ctx) -> int:
    """Last row a TRAINING target window may end on: the first validation decision row - E (folds.target_limits:
    t + h <= limit), and never past the data."""
    from marketcast.eval.folds import E

    end = len(ctx.dates) - 1
    return min(int(ctx.split.val[0]) - E, end) if len(ctx.split.val) else end


def target_z(ctx: Ctx, row: int, cols: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray]:
    """(Z_{row,h} [n], ok [n]) with the scorer's rule (eval/forecast.score_forecast)."""
    sig = ctx.sigma[row, cols].astype(np.float64)
    if h <= 20:
        ok = ctx.tmask[row + 1: row + h + 1][:, cols].all(axis=0) & np.isfinite(sig)
        el = np.nan_to_num(np.asarray(ctx.ell[row + 1: row + h + 1][:, cols], dtype=np.float64)).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(ok, el / (sig * np.sqrt(h)), np.nan), ok
    from marketcast.targets.long_horizon import window_from_arrays

    p = ctx.panel
    sl = slice(row + 1, row + h + 1)
    z, _, ok, _, _ = window_from_arrays(np.asarray(ctx.ell[sl][:, cols], dtype=np.float64), np.asarray(p["rv2"][sl][:, cols], dtype=np.float64),
                                        np.asarray(p["stale"][sl][:, cols]).astype(bool),
                                        np.asarray(p["jump_unexplained"][sl][:, cols]).astype(bool), sig, h)
    return z, ok


def rank_normal(x: np.ndarray) -> np.ndarray:
    """Phi^-1((rank + 0.5) / n) over the finite entries; missing -> 0."""
    out = np.zeros(len(x))
    ok = np.isfinite(x)
    n = int(ok.sum())
    if n:
        r = stats.rankdata(x[ok], method="average") - 1.0
        out[ok] = stats.norm.ppf((r + 0.5) / n)
    return out


def features(ctx: Ctx, row: int, cols: np.ndarray) -> np.ndarray:
    """[n, 2] = (hist_mean, mom_rank) for decision row `row` from rows <= row only."""
    zw = np.asarray(ctx.z[max(0, row - MEAN_WINDOW + 1): row + 1][:, cols], dtype=np.float64)
    cnt = np.isfinite(zw).sum(axis=0)
    with np.errstate(invalid="ignore"):
        hm = np.where(cnt >= MEAN_WINDOW // 2, np.nansum(zw, axis=0) / np.maximum(cnt, 1), 0.0)
    lo, hi = row - MOM_LONG + 1, row - MOM_SKIP + 1                   # sessions t-251 .. t-21
    if lo < 0:
        mom = np.full(len(cols), np.nan)
    else:
        el = np.asarray(ctx.ell[lo:hi][:, cols], dtype=np.float64)
        ok = np.isfinite(el).sum(axis=0) >= MOM_COVER * (hi - lo)
        mom = np.where(ok, np.nansum(el, axis=0), np.nan)
    return np.column_stack([np.clip(hm, -HM_CLIP, HM_CLIP), rank_normal(mom)])


# --------------------------------------------------------------------------- linear quantile regression
def _check_loss(r: np.ndarray, tau: float) -> float:
    return float(np.where(r > 0, tau * r, (tau - 1.0) * r).sum())


def _qr(x1: np.ndarray, y: np.ndarray, tau: float, iters: int = QR_ITERS, eps: float = 1e-7) -> np.ndarray:
    """argmin_beta sum rho_tau(y - x1 beta) by iteratively reweighted least squares (Schlossmacher), started at
    OLS slopes with the residuals' tau-quantile as intercept; the check loss never increases (a worse step stops
    the loop). On 20k synthetic cells its check loss matched the exact LP (HiGHS) optimum to ~1e-9 relative, at
    0.1-0.4 s per quantile against 7 s for HiGHS; an intercept-only design returns the exact sample quantile
    (np.quantile) immediately."""
    beta = np.linalg.lstsq(x1, y, rcond=None)[0]
    beta[0] = np.quantile(y - x1[:, 1:] @ beta[1:], tau)
    best = _check_loss(y - x1 @ beta, tau)
    for _ in range(iters):
        r = y - x1 @ beta
        w = np.where(r > 0, tau, 1.0 - tau) / np.maximum(np.abs(r), eps)
        xw = x1 * w[:, None]
        try:
            nb = np.linalg.solve(x1.T @ xw, xw.T @ y)
        except np.linalg.LinAlgError:
            break
        f = _check_loss(y - x1 @ nb, tau)
        if not f < best * (1.0 - 1e-10):
            if f < best:
                beta = nb
            break
        beta, best = nb, f
    return beta


def fit_quantiles(x: np.ndarray, y: np.ndarray, quantiles=QUANTILES) -> dict:
    """One linear quantile regression per level on standardised x [n, p] (zero-variance columns dropped)."""
    x = np.asarray(x, dtype=np.float64)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    keep = sd > 1e-12
    x1 = np.column_stack([np.ones(len(x)), (x[:, keep] - mu[keep]) / sd[keep]])
    beta = np.vstack([_qr(x1, np.asarray(y, dtype=np.float64), float(t)) for t in quantiles])
    return {"mu": mu, "sd": sd, "keep": keep, "beta": beta, "quantiles": tuple(quantiles), "n": int(len(y))}


def predict_quantiles(m: dict, x: np.ndarray) -> np.ndarray:
    """[n, Q] predicted quantiles, sorted along Q (monotone)."""
    x = np.asarray(x, dtype=np.float64)
    k = m["keep"]
    x1 = np.column_stack([np.ones(len(x)), (x[:, k] - m["mu"][k]) / m["sd"][k]])
    return np.sort(x1 @ m["beta"].T, axis=1)


# --------------------------------------------------------------------------- the baseline
class MomentumQuantile(Baseline):
    model_id = "B7"

    def __init__(self, every: int = FIT_EVERY):
        self.every = every

    def fit(self, ctx: Ctx) -> None:
        from marketcast.horizons import LONG

        super().fit(ctx)
        self.b0 = EwmaRW()
        self.b0.fit(ctx)
        self.models: dict[int, dict | None] = {}
        self.info: dict = {}
        for h in sorted({H, *LONG}):
            self._fit_h(h)

    def _fit_h(self, h: int) -> None:
        c = self.ctx
        lim = train_limit(c)
        rows = c.split.train[:: self.every]
        rows = rows[(rows >= MOM_LONG) & (rows + h <= lim)]
        xs, ys = [], []
        for r in rows:
            cols = np.flatnonzero(c.member[r] & ~c.heldout & np.isfinite(c.sigma[r]))
            if not len(cols):
                continue
            y, ok = target_z(c, int(r), cols, h)
            x = features(c, int(r), cols)                     # ranked among the held-in stocks of that date
            ok &= np.isfinite(y)
            xs.append(x[ok])
            ys.append(y[ok])
        n = int(sum(len(v) for v in ys))
        if n < MIN_CELLS:
            self.models[h] = None
            self.info[f"fallback_h{h}"] = n
            return
        x, y = np.concatenate(xs), np.concatenate(ys)
        if n > MAX_CELLS:
            sel = np.sort(np.random.default_rng(h).choice(n, MAX_CELLS, replace=False))
            x, y = x[sel], y[sel]
        self.models[h] = fit_quantiles(x, y)
        self.info[f"cells_h{h}"] = n

    def quantiles(self, row: int, cols: np.ndarray, h: int) -> np.ndarray:
        if h not in self.models:
            self._fit_h(h)
        m = self.models[h]
        if m is None:                                         # B0's Gaussian marginal
            return np.tile(self.b0.z_std * stats.norm.ppf(np.array(QUANTILES)), (len(cols), 1))
        return predict_quantiles(m, features(self.ctx, row, cols))

    def _draw(self, row, cols, n_paths, rng, horizons) -> dict:
        g = self._gauss_long(row, cols, n_paths, rng, horizons, {h: np.ones(len(cols)) for h in horizons})
        out = {}
        for h in horizons:
            u = np.clip(stats.norm.cdf(g[h]), 1e-6, 1 - 1e-6)
            out[h] = inverse_cdf(np.array(QUANTILES), self.quantiles(row, cols, h), u)
        return out

    def forecast(self, row: int, n_paths: int, rng: np.random.Generator):
        fc = self.b0.forecast(row, n_paths, rng)              # B0's daily paths and volatility
        fc.model_id = self.model_id
        cols = self.ctx.cols(row)
        fc.zh = self._draw(row, cols, n_paths, rng, [H])      # the 20-session marginal is B7's
        return fc

    def long_forecast(self, row, cols, n_paths, rng, horizons):
        hs = [int(h) for h in horizons]
        sig = self.ctx.sigma[row, cols].astype(np.float64)
        day = sig ** 2 * np.exp(2.0 * self.mu_v + 2.0 * self.sd_v ** 2)
        return self._draw(row, cols, n_paths, rng, hs), {h: h * day for h in hs}

    def stability(self) -> dict:
        return dict(self.info)
