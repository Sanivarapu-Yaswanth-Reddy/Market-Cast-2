"""Hybrid long-horizon outputs (decision D-37, 2026-11-29): the long-memory input and the direct horizon heads.

WHY A HYBRID. B6 (a per-stock Temporal Fusion Transformer, D-36) showed that forecasting the h-day distribution
DIRECTLY beats compounding simulated daily steps at 20 days (return CRPS -7.4 % vs B5, -4.5 % vs p4-gen4 on F4
val 2019), while MarketCast's sector-web scenario model stays best on volatility and is the only model with real
joint scenarios. The hybrid keeps the fabric encoder and processor (the sector web) and adds, on one noise-free
processor pass, a direct head per horizon:

    quantiles   11 monotone quantiles of Z_{t,h} = L_{t,h} / (sigma_hat_t sqrt h)  (B6 grid, pinball loss)
    variance    s_h = 2 ln sigma_hat_t + ln h + delta_h                            (QLIKE, the Phase 3 quantity)
    dependence  loadings a_h = a0_h + A_h(y_i) on q factors and a common share rho_h = sigmoid(rho0_h + r_h(y_i))

JOINT SCENARIOS at horizon h (sample_joint): a Gaussian-factor copula through each stock's own quantile curve,

    f_i = <a_i, W eps> / ||W^T a_i||          one market-wide draw eps per scenario (W fixed and seeded)
    g_i = sqrt(1 - rho_i) u_i + sqrt(rho_i) f_i
    x_i = Q_i(g_i)                            Q_i = the predicted quantiles as a function of the NORMAL SCORE
                                              (knots at Phi^-1(tau)), linear between knots and beyond the ends

    corr(g_i, g_j) = sqrt(rho_i rho_j) cos(W^T a_i, W^T a_j). For h <= 20 the scorer can instead couple the
    direct marginals to the rollout paths' ranks (ensemble copula coupling, eval/score.py): marginals from the
    direct heads, dependence from the graph simulation.

UNTRAINED = THE BASELINE: quantiles start at standard-normal quantiles (so Q is the identity in normal-score
space), the variance head at the level-corrected EWMA (the trainer sets its bias), every stock loads on one shared
factor with rho 0.3. Training can only add skill over the EWMA random walk with equicorrelation 0.3.

LONG-MEMORY INPUT (LongContext): the 27-number yearly summary of targets/long_horizon.py through a small MLP whose
output layer starts at zero, added to each stock's encoded state before the hierarchy is built, so industries,
sectors and the market see it too and the processor carries it through the web. Zero at the start: a p4-gen4
checkpoint warm-starts unchanged.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import stats
from torch import nn
from torch.nn import functional as F

from marketcast.model.heads import RHO_INIT

QUANTILES = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99)      # same grid as B5 / B6
KNOTS = tuple(float(x) for x in stats.norm.ppf(np.array(QUANTILES)))
FACTOR_SEED = 20261129


class LongContext(nn.Module):
    def __init__(self, n_in: int, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, d))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HorizonHeads(nn.Module):
    def __init__(self, d: int, horizons, noise_dim: int = 16, n_factors: int = 8):
        super().__init__()
        self.horizons = tuple(int(h) for h in horizons)
        nh, nq = len(self.horizons), len(QUANTILES)
        self.trunk = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())
        self.q_head = nn.ModuleList(nn.Linear(d, nq) for _ in range(nh))
        self.v_head = nn.ModuleList(nn.Linear(d, 1) for _ in range(nh))
        self.load = nn.ModuleList(nn.Linear(d, n_factors, bias=False) for _ in range(nh))
        self.rho = nn.ModuleList(nn.Linear(d, 1) for _ in range(nh))
        z = np.array(KNOTS)
        bias = np.concatenate([[z[0]], np.log(np.expm1(np.diff(z)))])                   # softplus^-1 of the gaps
        for j in range(nh):
            for lin in (self.q_head[j], self.v_head[j], self.rho[j]):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
            nn.init.zeros_(self.load[j].weight)
            with torch.no_grad():
                self.q_head[j].bias.copy_(torch.tensor(bias, dtype=torch.float32))
        self.a0 = nn.Parameter(torch.full((nh, n_factors), n_factors ** -0.5))
        self.rho0 = nn.Parameter(torch.full((nh,), math.log(RHO_INIT / (1.0 - RHO_INIT))))
        g = torch.Generator().manual_seed(FACTOR_SEED)
        self.register_buffer("W", torch.randn(n_factors, noise_dim, generator=g) / math.sqrt(noise_dim))
        self.register_buffer("ln_h", torch.tensor([math.log(h) for h in self.horizons]), persistent=False)
        self.register_buffer("knots", torch.tensor(KNOTS), persistent=False)

    def forward(self, y: torch.Tensor, ln_sigma: torch.Tensor) -> dict:
        """y [N, d] processed stock states (one noise-free pass); ln_sigma [N]. Returns
        q {h: [N, 11]} monotone quantiles of Z_h, s [N, nH] log variance, a [N, nH, q] loadings, rho [N, nH]."""
        t = self.trunk(y.float())
        qs, deltas, loads, rhos = {}, [], [], []
        for j, h in enumerate(self.horizons):
            r = self.q_head[j](t)
            qs[h] = torch.cat([r[:, :1], r[:, :1] + torch.cumsum(F.softplus(r[:, 1:]), dim=-1)], dim=-1)
            deltas.append(self.v_head[j](t).squeeze(-1))
            loads.append(self.a0[j] + self.load[j](t))
            rhos.append(torch.sigmoid(self.rho0[j] + self.rho[j](t).squeeze(-1)))
        s = 2.0 * ln_sigma.float().unsqueeze(-1) + self.ln_h + torch.stack(deltas, -1)
        return {"q": qs, "s": s, "a": torch.stack(loads, 1), "rho": torch.stack(rhos, -1)}

    def sample_joint(self, out: dict, h: int, eps: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Joint scenarios of Z_h: eps [S, noise_dim] market draws, u [S, N] own draws -> [S, N] (differentiable)."""
        j = self.horizons.index(int(h))
        a = out["a"][:, j]                                                              # [N, q]
        aw = a @ self.W                                                                 # [N, noise]
        f = (eps.float() @ aw.T) / (aw.norm(dim=-1) + 1e-6)                             # [S, N] unit variance
        rho = out["rho"][:, j]
        g = torch.sqrt(1.0 - rho) * u.float() + torch.sqrt(rho) * f
        return quantile_at(out["q"][h], g, self.knots)

    def common_corr(self, out: dict, h: int) -> torch.Tensor:
        """Mean implied pairwise correlation of the copula scores g at horizon h (diagnostic / guard)."""
        j = self.horizons.index(int(h))
        aw = out["a"][:, j] @ self.W
        un = aw / (aw.norm(dim=-1, keepdim=True) + 1e-6)
        sr = torch.sqrt(out["rho"][:, j])
        c = (sr.unsqueeze(1) * sr.unsqueeze(0)) * (un @ un.T)
        n = c.shape[0]
        return (c.sum() - c.diagonal().sum()) / max(n * n - n, 1)


def quantile_at(q: torch.Tensor, g: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    """Evaluate each stock's quantile curve at normal scores g [S, N] (q [N, Q], knots [Q]): linear between the
    knots, extended linearly beyond the end knots. With q = knots it returns g itself."""
    k = knots.to(g.dtype)
    idx = torch.searchsorted(k, g.contiguous()).clamp(1, k.numel() - 1)                  # [S, N]
    lo = idx - 1
    qT = q.T.unsqueeze(0).expand(g.shape[0], -1, -1).to(g.dtype)                      # [S, Q, N]
    q_lo = qT.gather(1, lo.unsqueeze(1)).squeeze(1)
    q_hi = qT.gather(1, idx.unsqueeze(1)).squeeze(1)
    t = (g - k[lo]) / (k[idx] - k[lo])
    return q_lo + t * (q_hi - q_lo)


def quantile_at_np(q: np.ndarray, g: np.ndarray) -> np.ndarray:
    """NumPy mirror of quantile_at for the scorer: q [N, Q], g [M, N] -> [M, N]."""
    k = np.array(KNOTS)
    idx = np.clip(np.searchsorted(k, g), 1, len(k) - 1)
    lo = idx - 1
    cols = np.arange(q.shape[0])[None, :]
    q_lo, q_hi = q[cols, lo], q[cols, idx]
    t = (g - k[lo]) / (k[idx] - k[lo])
    return q_lo + t * (q_hi - q_lo)
