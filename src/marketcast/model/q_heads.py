"""MarketCast-Q heads (spec Q4.4; design: reports/"Multi month market forecasting models.md" §"Horizon heads").

Every stock's h-session return is split into three parts that are joined by ESTIMATED loadings (graph/loadings.py):
    tide     the MC500 market factor, forecast OUTSIDE the network (baselines/market_head.py): its quantiles arrive
             as an input `tide_q` [A, 11] (Z_M,h, sigma-scaled by the market's EWMA sigma)
    current  each sector's excess return over the market, read from the cached processed sector node
    swimmer  the stock's own residual, read from its cached stock state plus rank-normalised characteristics

    Z_i,h = L_i,h / (sigma_i sqrt(h))      (the targets every baseline is scored on)
    location_i,h = (beta_i sigma_M mu_M,h + gamma_i sigma_S mu_S,h) / sigma_i  +  lambda_h * mu_e,i,h
    variance:  the total window variance is a head of its own, built as increments over the horizon grid
               (V_1 = base_1 e^{d_1}, V_k = V_{k-1} + (base_k - base_{k-1}) e^{d_k}), so it never falls with h; the
               systematic part beta^2 sigma_M^2 var(Z_M) + gamma^2 sigma_S^2 var(Z_S) is COMPUTED, and each stock's
               common share min(systematic / total, 0.95) is what the copula receives
               (model/q_copula.py) instead of learning it (the hybrid's h63 common share collapsed 0.32 -> 0.13)
    shape:     a Tukey g-and-h transform per horizon from the market state (skew g, tail t >= 0, which keeps the
               quantile curve monotone for every g), standardised by its own Gauss-Hermite std, plus a small multiplicative
               correction of each quantile increment (direct correction, L2-penalised)
    volatility: log of the window's realised variance (QLIKE target), again increments over the grid

UNTRAINED = THE BASELINE (as D-32): every learned output is zero-initialised, so with the B0-market tide the model
returns B0 exactly: location 0, Z std = B0's pooled z_std, Gaussian shape, RV = h sigma^2 x B0's offset.
Residual medians pass through lambda_h = sigmoid(theta_h) (theta_0 = -3) AND start at zero, and are demeaned
across stocks: a stock can be forecast to beat its sector, never to lift the market. Sector medians are demeaned
with traded-value weights: the currents carry relative information, the tide alone carries market drift.
Dependence parameters receive no gradient here: loadings and correlations are estimated.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from marketcast.model.horizon_heads import KNOTS, QUANTILES

GRID = (20, 63, 84, 126)
I10, I50, I90 = QUANTILES.index(0.1), QUANTILES.index(0.5), QUANTILES.index(0.9)
Z90 = 1.2815515655446004
T_MIN = 0.0            # Tukey h >= 0 keeps the g-and-h curve monotone for any skew (negative h does not)
SHARE_MAX = 0.95
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(40)              # probabilists' Gauss-Hermite nodes


def _zero(lin: nn.Linear) -> nn.Linear:
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


def gh_transform(x: torch.Tensor, g: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Tukey g-and-h: ((e^{g x} - 1) / g) e^{t x^2 / 2}; g -> 0 gives x e^{t x^2/2}. Broadcasting."""
    small = g.abs() < 1e-4
    gs = torch.where(small, torch.ones_like(g), g)
    core = torch.where(small, x + 0.5 * g * x * x, torch.expm1(gs * x) / gs)
    return core * torch.exp(0.5 * t * x * x)


def gh_std(g: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Std of g-and-h(Z), Z ~ N(0, 1), by 40-node Gauss-Hermite quadrature (differentiable)."""
    x = torch.as_tensor(_GH_X, dtype=g.dtype, device=g.device)
    w = torch.as_tensor(_GH_W / _GH_W.sum(), dtype=g.dtype, device=g.device)
    y = gh_transform(x, g.unsqueeze(-1), t.unsqueeze(-1))
    m = (y * w).sum(-1)
    return torch.sqrt(((y - m.unsqueeze(-1)) ** 2 * w).sum(-1).clamp_min(1e-8))


def _increments(base: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """base [..., A] non-decreasing, d [..., A] -> cumulative V with V_1 = base_1 e^{d_1}, steps (base_k - base_{k-1}) e^{d_k}."""
    step = torch.cat([base[..., :1], base[..., 1:] - base[..., :-1]], dim=-1)
    return torch.cumsum(step.clamp_min(0.0) * torch.exp(d), dim=-1)


def _wmean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Weighted mean over the first axis of x [n, A] with weights w [n]."""
    w = w / w.sum().clamp_min(1e-12)
    return (x * w.unsqueeze(-1)).sum(0, keepdim=True)


class QHeads(nn.Module):
    def __init__(self, d: int, n_char: int, grid=GRID, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.grid = tuple(int(h) for h in grid)
        a = len(self.grid)
        self.register_buffer("h", torch.tensor(self.grid, dtype=torch.float32), persistent=False)
        self.register_buffer("knots", torch.tensor(KNOTS, dtype=torch.float32), persistent=False)
        # swimmers: stock state + characteristics + the hybrid's volatility view (aux) -> hidden
        self.stock = nn.Sequential(nn.LayerNorm(d + n_char + a), nn.Linear(d + n_char + a, hidden), nn.GELU(), nn.Dropout(dropout))
        self.dz = _zero(nn.Linear(hidden, a))                      # total return-variance increments
        self.dv = _zero(nn.Linear(hidden, a))                      # realised-variance increments
        self.mu_e = _zero(nn.Linear(hidden, a))                    # residual medians (Z units)
        self.eta = _zero(nn.Linear(hidden, a * (len(QUANTILES) - 1)))   # quantile-increment correction
        self.theta = nn.Parameter(torch.full((a,), -3.0))          # lambda_h = sigmoid(theta)
        # currents: processed sector node -> sector excess median and variance increments
        self.sector = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout))
        self.mu_s = _zero(nn.Linear(hidden, a))
        self.ds = _zero(nn.Linear(hidden, a))
        # shape: market state -> skew g and tail t per horizon (the regime gate of the report)
        self.shape = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU())
        self.gt = _zero(nn.Linear(hidden, 2 * a))

    def forward(self, x: dict) -> dict:
        h = self.h
        a = len(self.grid)
        n = x["E"].shape[0]
        sig, sig_m, sig_s = x["sigma"], x["sig_m"], x["sig_s"]
        sec = x["sector"].long()
        has_sec = sec >= 0
        sec0 = sec.clamp_min(0)
        zstd2 = x["b0_zstd"] ** 2
        # ---- swimmers
        hs = self.stock(torch.cat([x["E"], x["chars"], x["aux"]], dim=-1))
        v_tot = _increments(h.expand(n, a) * zstd2, self.dz(hs))                     # Z variance x h
        zsd = torch.sqrt(v_tot / h)
        rv_base = h.expand(n, a) * (sig ** 2).unsqueeze(-1) * x["b0_rvoff"]
        s = torch.log(_increments(rv_base, self.dv(hs)))
        lam = torch.sigmoid(self.theta)
        mu_e = self.mu_e(hs)
        mu_e = mu_e - _wmean(mu_e, x["stock_w"])
        # ---- currents
        hsec = self.sector(x["Es"])
        mu_s = self.mu_s(hsec)
        mu_s = mu_s - _wmean(mu_s, x["sec_w"])
        vs = _increments(h.expand(hsec.shape[0], a), self.ds(hsec)) / h               # var of sector excess Z
        # ---- tide (closed form, from the market head's quantiles)
        tq = x["tide_q"]
        mu_m = tq[:, I50]
        sd_m = ((tq[:, I90] - tq[:, I10]) / (2.0 * Z90)).clamp_min(1e-6)
        # ---- location (Z units of the stock)
        gamma = torch.where(has_sec, x["gamma"], torch.zeros_like(x["gamma"]))
        loc = (x["beta"].unsqueeze(-1) * sig_m * mu_m.unsqueeze(0)
               + (gamma * sig_s[sec0]).unsqueeze(-1) * mu_s[sec0]) / sig.unsqueeze(-1) + lam * mu_e
        # ---- decomposition for the copula, per-day standard deviations of the window components
        s_m = sig_m * sd_m                                                           # [A]
        s_s = sig_s.unsqueeze(-1) * torch.sqrt(vs)                                   # [S, A]
        tot_day = (zsd * sig.unsqueeze(-1)) ** 2                                     # [n, A]
        sys = (x["beta"].unsqueeze(-1) * s_m) ** 2 + (gamma.unsqueeze(-1) * s_s[sec0]) ** 2
        # the copula only uses each stock's common share; set the residual so that share = min(sys / total, 0.95)
        # exactly (when the factor part would exceed 95 % of a stock's own forecast variance, the residual is
        # raised instead of letting the factors overrule the stock's marginal)
        common = torch.minimum(sys / tot_day, torch.full_like(sys, SHARE_MAX))
        s_e = torch.sqrt(torch.where(common > 0, sys * (1.0 - common) / common.clamp_min(1e-12), tot_day))
        # ---- shape and quantiles
        gt = self.gt(self.shape(x["Em"])).view(2, a)
        g = gt[0]
        t = (nn.functional.softplus(gt[1]) - math.log(2.0)).clamp_min(T_MIN)     # t >= 0: monotone for every g
        k = self.knots
        base = gh_transform(k.unsqueeze(0), g.unsqueeze(-1), t.unsqueeze(-1)) / gh_std(g, t).unsqueeze(-1)   # [A, Q]
        inc = (base[:, 1:] - base[:, :-1]).unsqueeze(0) * torch.exp(self.eta(hs).view(n, a, -1))             # [n, A, Q-1]
        up = torch.cumsum(inc[..., I50:], dim=-1)
        dn = torch.flip(torch.cumsum(torch.flip(inc[..., :I50], dims=[-1]), dim=-1), dims=[-1])
        std_q = torch.cat([-dn, torch.zeros_like(up[..., :1]), up], dim=-1) + base[:, I50].view(1, a, 1)
        q = loc.unsqueeze(-1) + zsd.unsqueeze(-1) * std_q
        return {"q": q, "s": s, "loc": loc, "zsd": zsd, "mu_e": mu_e, "mu_s": mu_s, "vs": vs, "lambda": lam, "g": g, "t": t,
                "s_m": s_m, "s_s": s_s, "s_e": s_e, "common_share": common,
                "eta": self.eta(hs), "mu_m": mu_m, "sd_m": sd_m}


def _pinball(q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean pinball loss over the 11 quantiles (x 2 = CRPS approximation), q [..., Q], y [...]."""
    tau = torch.tensor(QUANTILES, dtype=q.dtype, device=q.device)
    d = y.unsqueeze(-1) - q
    return (torch.maximum(tau * d, (tau - 1.0) * d)).mean(-1) * 2.0


def q_loss(out: dict, tg: dict, x: dict, grid=GRID, weights: dict | None = None, w_rel: float = 0.5, w_qlike: float = 1.0,
           w_sector: float = 0.5, w_median: float = 1e-2, w_eta: float = 1e-2, w_smooth: float = 1e-2, w_tail: float = 1e-3) -> tuple[torch.Tensor, dict]:
    """The Q report's loss table, minus the copula-sampled basket terms (dependence is estimated, not learned):
        per h  w_h [ pinball(total Z) + w_rel pinball(Z - weighted mean) + w_qlike QLIKE(RV) + w_sector pinball(sector Z) ]
        + L2 on residual medians (Campbell-Thompson restraint), on the quantile correction, on second differences of
          the variance increments along the grid (84 as an honest interpolation), and a weak tail prior at 0.12 (D-34).
    tg: z [n, A], z_ok, rv [n, A], rv_ok, zs [S, A] sector excess Z, zs_ok, train_w [n] (0 for held-out companies)."""
    from marketcast.train.losses import horizon_weight

    parts, total = {}, 0.0
    w = tg["train_w"]
    q, s = out["q"], out["s"]
    locw = _wmean(out["loc"], x["stock_w"])
    for k, h in enumerate(grid):
        wh = horizon_weight(h, weights)
        m = tg["z_ok"][:, k] & (w > 0)
        if m.any():
            zk = tg["z"][:, k]
            pb = (_pinball(q[:, k], zk) * w)[m].sum() / w[m].sum()
            zbar = (zk[m] * x["stock_w"][m]).sum() / x["stock_w"][m].sum()
            rel = (_pinball(q[:, k] - locw[:, k:k + 1], zk - zbar) * w)[m].sum() / w[m].sum()
            parts[f"pinball_h{h}"], parts[f"rel_h{h}"] = pb.detach(), rel.detach()
            total = total + wh * (pb + w_rel * rel)
        mv = tg["rv_ok"][:, k] & (w > 0)
        if mv.any():
            r = tg["rv"][:, k][mv] / torch.exp(s[:, k][mv])
            ql = ((r - torch.log(r) - 1.0) * w[mv]).sum() / w[mv].sum()
            parts[f"qlike_h{h}"] = ql.detach()
            total = total + wh * w_qlike * ql
        ms = tg["zs_ok"][:, k]
        if ms.any():
            qs = out["mu_s"][:, k:k + 1] + torch.sqrt(out["vs"][:, k:k + 1]) * torch.tensor(KNOTS, dtype=q.dtype)
            sp = _pinball(qs[ms], tg["zs"][:, k][ms]).mean()
            parts[f"sector_h{h}"] = sp.detach()
            total = total + wh * w_sector * sp
    reg = w_median * (out["lambda"] * out["mu_e"]).pow(2).mean() + w_eta * out["eta"].pow(2).mean() + w_tail * (out["t"] - 0.12).pow(2).mean()
    if len(grid) >= 3:
        for key in ("zsd", "s"):
            v = out[key]
            reg = reg + w_smooth * (v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]).pow(2).mean()
    parts["reg"] = reg.detach() if torch.is_tensor(reg) else torch.tensor(reg)
    return total + reg, parts
