"""B3  DCC(1,1)-GARCH on GJR marginals (05 §6; dev_plan/11 §Q3, required by the original G4).

    marginals    B2's GJR-GARCH(1,1,1) skew-t per stock, the SAME fitted parameters (Garch._params: last 1,000
                 valid returns, refit monthly, data up to the forecast date) and the same fallback stocks
    residuals    e_{i,s} = (x_{i,s} - mu_i) / sqrt(sigma2_{i,s}) from the GJR recursion re-run over the last
                 WINDOW sessions (vectorised across stocks; a missing day leaves sigma2 unchanged and e = 0 in the
                 DCC update); clipped at +-6 like every correlation input here. Fallback stocks use the panel z.
    dynamics     Q_{s+1} = (1 - a - b) Qbar + a e_s e_s' + b Q_s,   R_s = diag(Q_s)^-1/2 Q_s diag(Q_s)^-1/2
    estimation   (a, b) by the composite (all-pairs bivariate Gaussian) likelihood of Engle, Shephard & Sheppard
                 (2008), once per fold, on the GJR residuals of EST_STOCKS randomly chosen held-in stocks over the
                 last EST_WINDOW training sessions (parameters of those stocks fitted at the last training date).
                 Grid start + Nelder-Mead on a+b = 0.999 sigmoid(u0), a = (a+b) sigmoid(u1). If that fails, the
                 documented fallback (a, b) = FALLBACK_AB is used and reported by stability().
    Qbar         at the forecast date: Ledoit-Wolf-shrunk correlation of the trailing WINDOW residuals (correlation
                 targeting, point in time; PD by construction)
    forecast     E Q_{t+k} = Qbar + (a + b)^(k-1) (Q_{t+1} - Qbar)   (Engle & Sheppard 2001), R_{t+k} its
                 normalisation: PD (a convex combination of two PD matrices), unit diagonal, mean-reverting to Qbar
    short paths  per day k: correlated normals with R_{t+k} -> uniforms -> each stock's skew-t -> GJR recursion
                 (B2's simulation with the DCC correlation path instead of B0's constant shrunk EWMA correlation)
    long h       B2's long_forecast unchanged (GJR variance term structure, Gaussian CLT marginal), with the
                 h-day DCC correlation normalise(Qbar + m_h (Q_{t+1} - Qbar)), m_h = mean_{k<=h} (a+b)^(k-1)
                 (the correlation of an h-day sum when daily variances are similar) in the Gaussian copula.

CPU: B2's per-stock monthly GJR fits dominate (about 500 per month of forecast dates); the DCC part costs about
0.2 s per date (one Ledoit-Wolf on [WINDOW, N] and 20 Cholesky factors of [N, N]).
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, signal, stats

from marketcast.baselines.common import H, Ctx, chol, shrunk_corr
from marketcast.baselines.garch import SCALE, WINDOW, Garch

EST_STOCKS, EST_WINDOW, MIN_VALID = 60, 1000, 0.95
E_CLIP = 6.0
FALLBACK_AB = (0.01, 0.97)


# --------------------------------------------------------------------------- DCC algebra (pure functions)
def normalise(q: np.ndarray) -> np.ndarray:
    """diag(Q)^-1/2 Q diag(Q)^-1/2, symmetrised, exact unit diagonal."""
    d = np.sqrt(np.clip(np.diag(q), 1e-12, None))
    r = q / np.outer(d, d)
    r = 0.5 * (r + r.T)
    np.fill_diagonal(r, 1.0)
    return r


def _clean(e: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(np.asarray(e, dtype=np.float64), nan=0.0), -E_CLIP, E_CLIP)


def long_run(e: np.ndarray) -> np.ndarray:
    """Qbar: Ledoit-Wolf-shrunk equal-weight correlation of the residuals e [T, N] (NaN = 0). PD."""
    return normalise(shrunk_corr(np.asarray(e, dtype=np.float64), lam=1.0))


def dcc_filter(e0: np.ndarray, a: float, b: float, qbar: np.ndarray, q0: np.ndarray | None = None) -> np.ndarray:
    """Q_0 .. Q_T [T+1, N, N] for clean residuals e0 [T, N]: Q_{s+1} - Qbar = a (e_s e_s' - Qbar) + b (Q_s - Qbar).
    A linear filter in time, so scipy.signal.lfilter runs it for every matrix entry at once."""
    q0 = qbar if q0 is None else q0
    d = np.einsum("ti,tj->tij", e0, e0) - qbar[None]
    y, _ = signal.lfilter([a], [1.0, -b], d, axis=0, zi=(b * (q0 - qbar))[None])
    return np.concatenate([q0[None], qbar[None] + y], axis=0)


def q_next(e: np.ndarray, a: float, b: float, qbar: np.ndarray) -> np.ndarray:
    """Q_{t+1} after the residual window e [W, N] (oldest first, NaN = no news), started at Qbar:
    (1 - a sum w) Qbar + a E' diag(w) E with w_s = b^(W-1-s). PD whenever a + b < 1 and Qbar is PD."""
    e0 = _clean(e)
    w = b ** np.arange(len(e0) - 1, -1, -1, dtype=np.float64)
    q = (1.0 - a * w.sum()) * qbar + a * (e0 * w[:, None]).T @ e0
    return 0.5 * (q + q.T)


def forecast_corr(q1: np.ndarray, qbar: np.ndarray, a: float, b: float, steps: int) -> np.ndarray:
    """R_{t+1} .. R_{t+steps} [steps, N, N] from E Q_{t+k} = Qbar + (a+b)^(k-1) (Q_{t+1} - Qbar)."""
    phi = a + b
    return np.stack([normalise(qbar + phi ** (k - 1) * (q1 - qbar)) for k in range(1, steps + 1)])


def horizon_corr(q1: np.ndarray, qbar: np.ndarray, a: float, b: float, h: int) -> np.ndarray:
    """Correlation of h-day sums: normalise(mean_{k<=h} E Q_{t+k})."""
    phi = a + b
    m = float(np.mean(phi ** np.arange(h, dtype=np.float64))) if phi > 0 else 1.0 / h
    return normalise(qbar + m * (q1 - qbar))


def composite_nll(a: float, b: float, e0: np.ndarray, valid: np.ndarray, qbar: np.ndarray) -> float:
    """Minus the all-pairs bivariate Gaussian composite log-likelihood (terms free of a, b dropped); a pair-day
    counts only when both residuals exist."""
    q = dcc_filter(e0, a, b, qbar)[:-1]                                           # Q_t conditions e_t
    i, j = np.triu_indices(e0.shape[1], 1)
    rho = np.clip(q[:, i, j] / np.sqrt(q[:, i, i] * q[:, j, j]), -0.999, 0.999)
    ei, ej = e0[:, i], e0[:, j]
    one = 1.0 - rho * rho
    ll = -0.5 * (np.log(one) + (ei * ei - 2.0 * rho * ei * ej + ej * ej) / one)
    m = valid[:, i] & valid[:, j]
    return float(-(ll * m).sum() / max(int(m.sum()), 1))


def _ab(u) -> tuple[float, float]:
    pers = 0.999 / (1.0 + np.exp(-u[0]))
    a = pers / (1.0 + np.exp(-u[1]))
    return float(a), float(pers - a)


def estimate(e: np.ndarray) -> tuple[float, float, dict]:
    """(a, b, info) for residuals e [T, N] (NaN allowed): composite likelihood, grid start, Nelder-Mead."""
    valid = np.isfinite(e)
    e0 = _clean(e)
    qbar = long_run(e)
    try:
        grid = [(a, p) for a in (0.003, 0.01, 0.02, 0.04, 0.08) for p in (0.8, 0.9, 0.95, 0.98, 0.99, 0.995) if a < p]
        vals = [composite_nll(a, p - a, e0, valid, qbar) for a, p in grid]
        a0, p0 = grid[int(np.argmin(vals))]
        u0 = np.array([np.log(p0 / 0.999 / (1 - p0 / 0.999)), np.log(a0 / p0 / (1 - a0 / p0))])
        f = lambda u: composite_nll(*_ab(u), e0, valid, qbar)                    # noqa: E731
        res = optimize.minimize(f, u0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 400})
        a, b = _ab(res.x)
        if not (np.isfinite(res.fun) and 0 <= a and 0 <= b and a + b < 1):
            raise ValueError("bad DCC optimum")
        return a, b, {"method": "composite_ml", "nll": float(res.fun), "nll_const_corr": composite_nll(0.0, 0.0, e0, valid, qbar),
                      "iters": int(res.nit), "n_stocks": int(e.shape[1]), "n_days": int(e.shape[0])}
    except Exception as exc:                                                     # documented robust fallback
        return FALLBACK_AB[0], FALLBACK_AB[1], {"method": "fallback", "error": repr(exc), "n_stocks": int(e.shape[1])}


# --------------------------------------------------------------------------- the baseline
class Dcc(Garch):
    model_id = "B3"

    def __init__(self):
        super().__init__(gjr=True)
        self.model_id = "B3"
        self._st_key, self._st = None, None

    def fit(self, ctx: Ctx) -> None:
        super().fit(ctx)
        t_end = int(ctx.split.train[-1])
        lo = max(0, t_end - EST_WINDOW + 1)
        okv = np.isfinite(ctx.ell[lo: t_end + 1]).mean(axis=0) >= MIN_VALID
        cand = np.flatnonzero(okv & ~ctx.heldout & ctx.member[t_end] & np.isfinite(ctx.sigma[t_end]))
        pick = np.sort(np.random.default_rng(0).choice(cand, min(EST_STOCKS, len(cand)), replace=False)) if len(cand) else cand
        e, _, gj, _ = self._resid(t_end, pick, EST_WINDOW)
        e = e[:, gj]
        if e.shape[1] >= 2:
            self.a, self.b, self.dcc_info = estimate(e)
        else:
            self.a, self.b = FALLBACK_AB
            self.dcc_info = {"method": "fallback", "error": "fewer than 2 GJR-fitted estimation stocks"}

    def _resid(self, row: int, cols: np.ndarray, window: int):
        """GJR-standardised residuals [W, n] over rows row-W+1..row, the conditional variance for row+1 [n]
        (% units squared), the GJR mask [n] and the parameter table [n, 7] (fallback rows: sigma_hat, Gaussian)."""
        c = self.ctx
        lo = max(0, row - window + 1)
        n = len(cols)
        par = np.zeros((n, 7))
        gj = np.zeros(n, dtype=bool)
        for j, k in enumerate(cols):
            p = self._params(int(k), row)
            if p is not None:
                par[j], gj[j] = p, True
        par[~gj, 1] = 1.0                                                        # placeholder omega (replaced below)
        x =np.asarray(c.ell[lo: row + 1][:, cols], dtype=np.float64) * SCALE
        valid = np.isfinite(x)
        mu, om, al, ga, be = (par[:, i] for i in range(5))
        e = np.where(valid, x - mu[None, :], 0.0)
        cnt = np.maximum(valid.sum(axis=0), 1)
        s2 = np.maximum((e * e).sum(axis=0) / cnt - (e.sum(axis=0) / cnt) ** 2, 1e-8)      # B2's start: var of e
        out = np.full(x.shape, np.nan)
        for s in range(len(x)):
            es, vs = e[s], valid[s]
            out[s] = np.where(vs, es / np.sqrt(s2), np.nan)
            s2 = np.where(vs, om + (al + ga * (es < 0.0)) * es * es + be * s2, s2)
        sig = c.sigma[row, cols].astype(np.float64)
        if (~gj).any():                                                          # fallback: EWMA-scaled z, sigma_hat level
            out[:, ~gj] = c.z[lo: row + 1][:, cols[~gj]]
            s2[~gj] = (sig[~gj] * SCALE) ** 2
            par[~gj] = [0.0, 0.0, 0.0, 0.0, 0.0, np.inf, 0.0]
            par[~gj, 1] = s2[~gj]                                                # omega = sigma^2, no dynamics
        return out, s2, gj, par

    def _state(self, row: int, cols: np.ndarray) -> dict:
        key = (int(row), cols.tobytes())
        if key != self._st_key:
            e, s2, gj, par = self._resid(row, cols, WINDOW)
            qbar = long_run(e)
            self._st = {"qbar": qbar, "q1": q_next(e, self.a, self.b, qbar), "s2": s2, "gj": gj, "par": par}
            self._st_key = key
        return self._st

    def corr_path(self, row: int, cols: np.ndarray, steps: int = H) -> np.ndarray:
        st = self._state(row, cols)
        return forecast_corr(st["q1"], st["qbar"], self.a, self.b, steps)

    def forecast(self, row: int, n_paths: int, rng: np.random.Generator):
        from arch.univariate import SkewStudent

        c = self.ctx
        cols = c.cols(row)
        n = len(cols)
        st = self._state(row, cols)
        g = np.empty((n_paths, H, n))
        for k, r in enumerate(forecast_corr(st["q1"], st["qbar"], self.a, self.b, H)):
            g[:, k] = rng.standard_normal((n_paths, n)) @ chol(r).T
        u = np.clip(stats.norm.cdf(g), 1e-6, 1 - 1e-6)
        e_std = g.copy()                                                         # fallback stocks: Gaussian
        dist = SkewStudent()
        par, gj = st["par"], st["gj"]
        for j in np.flatnonzero(gj):
            e_std[:, :, j] = dist.ppf(u[:, :, j], [par[j, 5], par[j, 6]])        # unit-variance skew-t
        mu, om, al, ga, be = (par[:, i][None, :] for i in range(5))
        s2 = np.tile(st["s2"], (n_paths, 1))
        ell = np.empty((n_paths, H, n))
        lnsig = np.empty((n_paths, H, n))
        for k in range(H):
            e = np.sqrt(s2) * e_std[:, k]
            ell[:, k] = (mu + e) / SCALE
            lnsig[:, k] = 0.5 * np.log(s2) - np.log(SCALE)
            s2 = om + (al + ga * (e < 0.0)) * e * e + be * s2
        v = lnsig + self.mu_v + self.sd_v * rng.standard_normal(lnsig.shape)
        return self._wrap(row, cols, ell, v)

    def _gauss_long(self, row, cols, n_paths, rng, horizons, scale, mean=None) -> dict:
        """Garch.long_forecast's copula, with the h-day DCC correlation instead of B0's shrunk EWMA correlation."""
        st = self._state(row, cols)
        out = {}
        for h in horizons:
            lmat = chol(horizon_corr(st["q1"], st["qbar"], self.a, self.b, int(h)))
            g = rng.standard_normal((n_paths, len(cols))) @ lmat.T
            out[h] = g * scale[h][None, :] + (0.0 if mean is None else mean[h][None, :])
        return out

    def stability(self) -> dict:
        return {**super().stability(), "dcc_a": round(self.a, 5), "dcc_b": round(self.b, 5),
                "dcc_method": self.dcc_info.get("method")}
