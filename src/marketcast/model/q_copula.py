"""MarketCast-Q Q4.5: the cross-horizon factor t-copula (build spec 11 §2 Q4 item 5; design: reports/"Multi month
market forecasting models.md", "The generative scenario layer and joint dependence").

The copula turns calibrated per-stock marginals into coherent multi-horizon scenario paths. Every dependence
parameter here (loadings beta / gamma, factor scales, sector correlations R_up / R_down, nu) is ESTIMATED elsewhere
(graph/loadings.py, Q4.1) and receives no gradients: this module is pure NumPy (float64) and never sees a loss.

MODEL, per scenario path m, on the horizon grid GRID = (20, 63, 84, 126) sessions (an argument everywhere):

    latents     W_M [H] tide, W_S [S, H] sector currents, W_E [N, H] stock residuals. Each is N(0, 1) at every
                anchor with Brownian cross-horizon correlation corr(h, h') = sqrt(min(h, h') / max(h, h')),
                built as B(h_k) = B(h_{k-1}) + sqrt(h_k - h_{k-1}) * increment, W(h) = B(h) / sqrt(h).
    sectors     increments correlated across sectors by R (unit diagonal), so cov(W_S) = R (x) brownian_corr.
                A path uses R_down if its tide score W_M / sqrt(stress) at regime_anchor (default 63) is below
                down_threshold (default 0.0), else R_up. Each W_S component is N(0, 1) whichever matrix is chosen
                and is drawn independently of (W_M, stress) given the choice, so every marginal stays exact.
                P(down) = CDF(down_threshold) (Student-t(nu) CDF, or Phi when nu is None).
    stress      stress ~ chi2(nu) / nu per path divides ALL latents by sqrt(stress) (factor t-copula); nu None
                means stress = 1 (Gaussian factor copula).
    composite   c_i,h = (beta_i s_m[h] W_M + gamma_i s_s[sec_i, h] W_S[sec_i] + s_e[i, h] W_E[i]) / tot_i,h,
                tot^2 = beta^2 s_m^2 + gamma^2 s_s^2 + s_e^2; stocks with sector -1 have no sector term.
                c is exactly N(0, 1) and independent of stress, so c / sqrt(stress) is exactly Student-t(nu).
    uniforms    u_stock = CDF(c / sqrt(stress)), u_tide = CDF(W_M / sqrt(stress)), u_sector = CDF(W_S / sqrt(stress)),
                each exactly U(0, 1) (clipped into [2^-53, 1 - 2^-53] so a normal score is always finite).
                The caller maps them through its own quantile functions, x = Q_i,h(u); map_uniforms does it for
                monotone quantile knots (the horizon_heads.quantile_at_np convention).

API (shapes: paths first, horizon LAST):

    brownian_corr(grid) -> [H, H]
    CopulaSpec(beta [N], gamma [N], sector [N] int in -1..S-1, s_m (scalar | [H]), s_s (scalar | [H] | [S, H]),
               s_e (scalar | [H] | [N, H]), R_up [S, S], R_down [S, S] | None, nu=None, regime_anchor=63,
               down_threshold=0.0, grid=GRID)       .common_share() -> [N, H]   .p_down() -> float
    sample(spec, n_paths, rng, given20=None) -> dict
        W_M [M, H], W_S [M, S, H], W_E [M, N, H]   Gaussian latents (BEFORE the stress division)
        stress [M], down [M] bool, c [M, N, H] composite latents (before stress)
        u_stock [M, N, H], u_tide [M, H], u_sector [M, S, H]
      given20: optional dict with any of "W_M" [M], "W_S" [M, S], "W_E" [M, N]: Gaussian latents at the FIRST
        anchor (20 sessions, e.g. Phi^-1 of the FGN rollout rank, ensemble copula coupling). They are returned
        unchanged at that anchor; later anchors are Brownian increments conditional on them,
        B(h) = sqrt(20) W20 + sqrt(h - 20) * increment chain, W(h) = B(h) / sqrt(h); sector increments still use
        the path's R. They are latents, so with nu set the h = 20 uniforms are CDF(W20 / sqrt(stress)).
    map_uniforms(u, knots_q, taus) -> x            u [...], knots_q broadcastable to u.shape + (Q,), taus [Q]
    map_scores(g, knots_q, taus) -> x              the same on normal scores g = Phi^-1(u)
    bridge(anchor_vals, anchor_steps, cum_var, rng, start=None) -> [M, N, K]   K = anchor_steps[-1]
    common_share(beta, gamma, s_m, s_s, s_e)       elementwise (beta^2 s_m^2 + gamma^2 s_s^2) / tot^2
    implied_corr(spec, i, j, k, k2=None) -> corr(c_i at anchor k, c_j at anchor k2); i, j, k may be arrays
        (e.g. i = arange(N)[:, None], j = arange(N)[None, :] gives the N x N matrix). This is the exact Pearson
        correlation of the composite latents c for any nu (regime mixing averages R: p R_down + (1 - p) R_up), and
        of the copula normal scores Phi^-1(u) in the Gaussian case.

UNITS for the daily fill: bridge works in the caller's sigma-scaled cumulative log-return space, e.g.
X_h = L_h / sigma_hat = sqrt(h) * Z_h when the heads forecast Z_h = L_h / (sigma_hat sqrt h); cum_var[k] is the
forecast variance of X at day k in the same units (k for a flat term structure).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special

GRID = (20, 63, 84, 126)
U_EPS = 2.0 ** -53                                        # uniforms live in [U_EPS, 1 - U_EPS]


def brownian_corr(grid=GRID) -> np.ndarray:
    """corr(W_h, W_h') = sqrt(min(h, h') / max(h, h')) for the normalised Brownian latent W_h = B(h) / sqrt(h)."""
    h = np.asarray(grid, dtype=np.float64)
    return np.sqrt(np.minimum.outer(h, h) / np.maximum.outer(h, h))


def chol(c: np.ndarray) -> np.ndarray:
    """Cholesky factor with the jitter ladder of baselines/common.py::chol. The rows are renormalised so that
    L L^T keeps an exact unit diagonal (marginals stay exact even when jitter was needed). A matrix that fails
    every rung is not a correlation matrix: raise rather than silently fall back to the identity."""
    c = np.asarray(c, dtype=np.float64)
    for eps in (0.0, 1e-8, 1e-6, 1e-4, 1e-2):
        try:
            L = np.linalg.cholesky(c + eps * np.eye(len(c)))
        except np.linalg.LinAlgError:
            continue
        return L / np.linalg.norm(L, axis=1, keepdims=True)
    raise ValueError("correlation matrix is not positive semi-definite (jitter ladder exhausted)")


def _cdf(x, nu):
    return special.ndtr(x) if nu is None else special.stdtr(nu, x)


def _as_hz(x, lead: int, H: int, name: str) -> np.ndarray:
    """Broadcast a scale to [lead, H]: scalar, [H] or [lead, H]."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 0 or (a.ndim == 1 and a.shape[0] == H):
        return np.ascontiguousarray(np.broadcast_to(a, (lead, H)))
    if a.shape == (lead, H):
        return a.copy()
    raise ValueError(f"{name} must be a scalar, [H={H}] or [{lead}, {H}], got shape {a.shape}")


def _check_corr(R, S, name):
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (S, S):
        raise ValueError(f"{name} must be [{S}, {S}], got {R.shape}")
    if not np.allclose(R, R.T, atol=1e-10) or not np.allclose(np.diag(R), 1.0, atol=1e-8):
        raise ValueError(f"{name} must be symmetric with a unit diagonal")
    return 0.5 * (R + R.T)


@dataclass
class CopulaSpec:
    beta: np.ndarray
    gamma: np.ndarray
    sector: np.ndarray
    s_m: np.ndarray
    s_s: np.ndarray
    s_e: np.ndarray
    R_up: np.ndarray
    R_down: np.ndarray | None = None
    nu: float | None = None
    regime_anchor: int = 63
    down_threshold: float = 0.0
    grid: tuple = GRID

    def __post_init__(self):
        self.grid = tuple(int(h) for h in self.grid)
        g = np.asarray(self.grid)
        if g.ndim != 1 or len(g) < 1 or g[0] <= 0 or np.any(np.diff(g) <= 0):
            raise ValueError("grid must be strictly increasing positive session counts")
        H = len(g)
        self.beta = np.asarray(self.beta, dtype=np.float64).ravel()
        N = self.beta.shape[0]
        self.gamma = np.asarray(self.gamma, dtype=np.float64).ravel()
        self.sector = np.asarray(self.sector).astype(np.int64).ravel()
        if self.gamma.shape != (N,) or self.sector.shape != (N,):
            raise ValueError("beta, gamma and sector must all be [N]")
        self.R_up = np.asarray(self.R_up, dtype=np.float64)
        S = self.R_up.shape[0] if self.R_up.ndim == 2 else -1
        self.R_up = _check_corr(self.R_up, S, "R_up")
        if self.R_down is not None:
            self.R_down = _check_corr(self.R_down, S, "R_down")
        if np.any(self.sector < -1) or np.any(self.sector >= S):
            raise ValueError(f"sector ids must lie in -1..{S - 1}")
        self.s_m = _as_hz(self.s_m, 1, H, "s_m")[0]
        self.s_s = _as_hz(self.s_s, S, H, "s_s")
        self.s_e = _as_hz(self.s_e, N, H, "s_e")
        if self.nu is not None:
            self.nu = float(self.nu)
            if not self.nu > 0:
                raise ValueError("nu must be positive or None")
        if self.regime_anchor not in self.grid:
            raise ValueError(f"regime_anchor {self.regime_anchor} is not on the grid {self.grid}")
        a, b, e = self._weights()
        if np.any(a * a + b * b + e * e <= 0):
            raise ValueError("a stock has zero total variance at some anchor")

    @property
    def shape(self):
        return self.beta.shape[0], self.R_up.shape[0], len(self.grid)      # N, S, H

    def _weights(self):
        """Unnormalised component weights a = beta s_m, b = gamma s_s[sector] (0 without a sector), e = s_e."""
        has = self.sector >= 0
        sec = np.where(has, self.sector, 0)
        a = self.beta[:, None] * self.s_m[None, :]
        b = np.where(has, self.gamma, 0.0)[:, None] * self.s_s[sec]
        return a, b, self.s_e

    def unit_weights(self):
        """Component weights normalised to unit total variance: each [N, H]."""
        a, b, e = self._weights()
        tot = np.sqrt(a * a + b * b + e * e)
        return a / tot, b / tot, e / tot

    def common_share(self) -> np.ndarray:
        a, b, _ = self.unit_weights()
        return a * a + b * b

    def p_down(self) -> float:
        return 0.0 if self.R_down is None else float(_cdf(self.down_threshold, self.nu))


def common_share(beta, gamma, s_m, s_s, s_e):
    """(beta^2 s_m^2 + gamma^2 s_s^2) / (beta^2 s_m^2 + gamma^2 s_s^2 + s_e^2), elementwise."""
    sys = np.square(beta) * np.square(s_m) + np.square(gamma) * np.square(s_s)
    return sys / (sys + np.square(s_e))


def implied_corr(spec: CopulaSpec, i, j, k, k2=None):
    """corr(c_i at anchor index k, c_j at anchor index k2) (k2 defaults to k), averaged over the regime state."""
    k2 = k if k2 is None else k2
    i, j, k, k2 = (np.asarray(x) for x in (i, j, k, k2))
    a, b, e = spec.unit_weights()
    p = spec.p_down()
    Rbar = spec.R_up if spec.R_down is None else p * spec.R_down + (1.0 - p) * spec.R_up
    sec = np.where(spec.sector >= 0, spec.sector, 0)
    rho_t = brownian_corr(spec.grid)[k, k2]
    cov = a[i, k] * a[j, k2] + b[i, k] * b[j, k2] * Rbar[sec[i], sec[j]] + e[i, k] * e[j, k2] * (i == j)
    return rho_t * cov


def sample(spec: CopulaSpec, n_paths: int, rng: np.random.Generator, given20: dict | None = None) -> dict:
    """Draw n_paths scenario paths of latents and uniforms on spec.grid (see the module docstring)."""
    M = int(n_paths)
    N, S, H = spec.shape
    grid = np.asarray(spec.grid, dtype=np.float64)
    sq_dt = np.sqrt(np.diff(np.concatenate([[0.0], grid])))          # [H] Brownian increment scales
    sq_h = np.sqrt(grid)
    given20 = {} if given20 is None else dict(given20)
    unknown = set(given20) - {"W_M", "W_S", "W_E"}
    if unknown:
        raise ValueError(f"unknown given20 keys {sorted(unknown)}")
    want = {"W_M": (M,), "W_S": (M, S), "W_E": (M, N)}
    for key, val in list(given20.items()):
        val = np.asarray(val, dtype=np.float64)
        if val.shape != want[key]:
            raise ValueError(f"given20[{key!r}] must have shape {want[key]}, got {val.shape}")
        given20[key] = val

    # draw order is fixed (stress, tide, sectors, residuals) so a seed reproduces a run exactly; the given values
    # replace the first-anchor draws, so the later increments are the same with and without conditioning
    stress = np.ones(M) if spec.nu is None else rng.chisquare(spec.nu, M) / spec.nu
    z_m = rng.standard_normal((M, H))
    z_s = rng.standard_normal((M, H, S))
    z_e = rng.standard_normal((M, N, H))
    sq_s = np.sqrt(stress)

    # tide: W(h_k) = (sum_{l<=k} sqrt(dt_l) z_l) / sqrt(h_k); W(h_0) = z_0, so a given W20 simply replaces z_0
    if "W_M" in given20:
        z_m[:, 0] = given20["W_M"]
    W_M = np.cumsum(z_m * sq_dt, axis=1) / sq_h
    if "W_M" in given20:
        W_M[:, 0] = given20["W_M"]

    # regime: the path's tide score at the regime anchor picks the sector correlation
    r = spec.grid.index(spec.regime_anchor)
    down = (W_M[:, r] / sq_s) < spec.down_threshold
    if spec.R_down is None:
        down[:] = False
    inc = z_s @ chol(spec.R_up).T                                      # [M, H, S] cross-sector increments
    if down.any():
        inc[down] = z_s[down] @ chol(spec.R_down).T
    if "W_S" in given20:
        inc[:, 0, :] = given20["W_S"]
    W_S = np.cumsum(inc * sq_dt[:, None], axis=1) / sq_h[:, None]
    W_S = np.ascontiguousarray(W_S.transpose(0, 2, 1))                # [M, S, H]
    if "W_S" in given20:
        W_S[:, :, 0] = given20["W_S"]

    if "W_E" in given20:
        z_e[:, :, 0] = given20["W_E"]
    z_e *= sq_dt
    W_E = np.cumsum(z_e, axis=2, out=z_e)
    W_E /= sq_h
    if "W_E" in given20:
        W_E[:, :, 0] = given20["W_E"]

    # composite stock latents and uniforms
    a, b, e = spec.unit_weights()                                       # [N, H]
    sec = np.where(spec.sector >= 0, spec.sector, 0)
    c = W_S[:, sec, :]                                                  # [M, N, H]
    c *= b
    c += a * W_M[:, None, :]
    c += e * W_E
    inv = (1.0 / sq_s)[:, None, None]
    u_stock = np.clip(_cdf(c * inv, spec.nu), U_EPS, 1.0 - U_EPS)
    u_tide = np.clip(_cdf(W_M * inv[:, :, 0], spec.nu), U_EPS, 1.0 - U_EPS)
    u_sector = np.clip(_cdf(W_S * inv, spec.nu), U_EPS, 1.0 - U_EPS)
    return {"W_M": W_M, "W_S": W_S, "W_E": W_E, "stress": stress, "down": down, "c": c,
            "u_stock": u_stock, "u_tide": u_tide, "u_sector": u_sector}


def map_scores(g, knots_q, taus) -> np.ndarray:
    """Evaluate monotone quantile curves at normal scores g: knots at Phi^-1(taus), linear between knots and
    extended linearly beyond the end knots (horizon_heads.quantile_at / quantile_at_np). knots_q has a trailing
    quantile axis and broadcasts against g (e.g. g [M, N] with knots_q [N, Q]; g [M, N, H] with [N, H, Q])."""
    g = np.asarray(g, dtype=np.float64)
    q = np.asarray(knots_q, dtype=np.float64)
    k = special.ndtri(np.asarray(taus, dtype=np.float64))
    if q.shape[-1] != k.shape[0] or np.any(np.diff(k) <= 0):
        raise ValueError("knots_q's last axis must match strictly increasing taus")
    idx = np.clip(np.searchsorted(k, g), 1, len(k) - 1)
    lo = idx - 1
    shape = np.broadcast_shapes(g.shape, q.shape[:-1])
    qb = np.broadcast_to(q, shape + (q.shape[-1],))
    idx_b = np.broadcast_to(idx, shape)[..., None]
    q_lo = np.take_along_axis(qb, idx_b - 1, axis=-1)[..., 0]
    q_hi = np.take_along_axis(qb, idx_b, axis=-1)[..., 0]
    t = (g - k[lo]) / (k[idx] - k[lo])
    return q_lo + t * (q_hi - q_lo)


def map_uniforms(u, knots_q, taus) -> np.ndarray:
    """x = Q(u) for monotone quantile knots knots_q at levels taus, by linear interpolation in normal-score space
    (u is clipped into [2^-53, 1 - 2^-53] first, so the result is always finite)."""
    u = np.clip(np.asarray(u, dtype=np.float64), U_EPS, 1.0 - U_EPS)
    return map_scores(special.ndtri(u), knots_q, taus)


def bridge(anchor_vals, anchor_steps, cum_var, rng: np.random.Generator, start=None, chunk_elems: int = 4_000_000):
    """Daily cumulative paths through the anchors by a Brownian bridge in cum_var time.

    anchor_vals [M, N, A] cumulative values (sigma-scaled log space) at anchor_steps (A strictly increasing day
    counts); cum_var [N, K] or [K] the forecast cumulative variance at days 1..K (non-decreasing, >= 0; only the
    first K = anchor_steps[-1] days are used); start optional [M, N, K0] rollout cumulative paths for days 1..K0,
    copied unchanged, the bridge then starting from day K0 at start[..., -1] (every anchor step must then be > K0).
    Without start the bridge starts at 0 on day 0. Returns [M, N, K] float64 with the anchors hit exactly.

    Between consecutive knots (a, X_a) and (b, X_b), with tau = cum_var, day k gets
        X_k = X_a + f (X_b - X_a) + (B_k - B_a) - f (B_b - B_a),  f = (tau_k - tau_a) / (tau_b - tau_a),
    B a Brownian motion in tau time, so the bridge variance is allocated in proportion to the cum_var increments
    (a high-variance month gets more of the wiggle; a zero-variance stretch does not move). If a whole window has
    tau_b == tau_a the move is spread linearly in days. When the anchors are themselves Brownian in tau time the
    filled path is exactly that Brownian motion."""
    X = np.asarray(anchor_vals, dtype=np.float64)
    steps = np.asarray(anchor_steps, dtype=np.int64).ravel()
    if X.ndim != 3 or X.shape[2] != len(steps):
        raise ValueError("anchor_vals must be [M, N, A] with A = len(anchor_steps)")
    if len(steps) == 0 or steps[0] < 1 or np.any(np.diff(steps) <= 0):
        raise ValueError("anchor_steps must be strictly increasing day counts >= 1")
    M, N, _ = X.shape
    K = int(steps[-1])
    cv = np.asarray(cum_var, dtype=np.float64)
    if cv.ndim == 1:
        cv = cv[None, :]
    if cv.shape[1] < K or cv.shape[0] not in (1, N):
        raise ValueError(f"cum_var must be [N, >= {K}] or [>= {K}]")
    cv = np.broadcast_to(cv[:, :K], (N, K))
    tau = np.concatenate([np.zeros((N, 1)), cv], axis=1)               # [N, K + 1], tau at day 0..K
    if not np.all(np.isfinite(tau)) or np.any(np.diff(tau, axis=1) < 0):
        raise ValueError("cum_var must be finite, >= 0 and non-decreasing in k")

    out = np.empty((M, N, K), dtype=np.float64)
    if start is None:
        k0, x0 = 0, np.zeros((M, N))
    else:
        start = np.asarray(start, dtype=np.float64)
        if start.ndim != 3 or start.shape[:2] != (M, N) or start.shape[2] < 1:
            raise ValueError("start must be [M, N, K0]")
        k0 = start.shape[2]
        if steps[0] <= k0:
            raise ValueError(f"every anchor step must lie after the rollout's last day {k0}")
        out[:, :, :k0] = start
        x0 = start[:, :, -1]

    knots = np.concatenate([[k0], steps])                              # [A + 1] knot days
    Xk = np.concatenate([x0[:, :, None], X], axis=2)                   # [M, N, A + 1]
    segs = []                                                          # per window: day slice, frac [N, L], sd [N, L]
    for w in range(len(steps)):
        a_day, b_day = int(knots[w]), int(knots[w + 1])
        ta, tb = tau[:, a_day:a_day + 1], tau[:, b_day:b_day + 1]
        tk = tau[:, a_day + 1:b_day + 1]
        den = tb - ta
        lin = np.arange(1, b_day - a_day + 1) / (b_day - a_day)
        frac = np.where(den > 0, (tk - ta) / np.where(den > 0, den, 1.0), lin[None, :])
        sd = np.sqrt(np.diff(tau[:, a_day:b_day + 1], axis=1))
        segs.append((a_day, b_day, frac, sd))

    D = K - k0
    step = max(1, int(chunk_elems // max(1, M * D)))
    for s0 in range(0, N, step):                                       # stock chunks cap the temporaries
        sl = slice(s0, min(N, s0 + step))
        n = sl.stop - s0
        for w, (a_day, b_day, frac, sd) in enumerate(segs):
            f = frac[sl]
            B = rng.standard_normal((M, n, b_day - a_day))             # B in tau time, 0 at the window's start
            B *= sd[sl]
            np.cumsum(B, axis=2, out=B)
            xa, xb = Xk[:, sl, w:w + 1], Xk[:, sl, w + 1:w + 2]
            B -= f * (B[:, :, -1:] - (xb - xa))                        # pin the end at xb - xa ...
            B += xa                                                    # ... and the start at xa
            out[:, sl, a_day:b_day] = B
    out[:, :, steps - 1] = X                                           # anchors exactly (round-off free)
    return out
