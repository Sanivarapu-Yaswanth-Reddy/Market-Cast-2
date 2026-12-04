"""L7  Output heads (04 §L7).

GENERATIVE (mode = "gen"; one SAMPLE per scenario, trained with fair CRPS + a joint energy score)

    Every stock's next-day scaled return is built from three parts (decision D-28, 2026-11-26):

        z_i = s_i * u_i                          idiosyncratic:  u_i = this stock's OWN noise (node noise)
            + <a(h_i), F(eps)>                    common:         factor loadings of the stock x market factor draws
            + g(h_i, u_i, c(eps))                 free-form correction (skew, fat tails, state-dependent shape)

      * u_i ~ N(0, I_k) is drawn independently per stock and scenario; eps ~ N(0, I_16) is the single market-wide
        draw of FGN (04 §L6). F(eps) = Linear(16 -> q) turns it into q factor draws; a(h_i) = Linear(d -> q) gives
        each stock its loadings from its current state (its learned "betas").
      * s_i = s * exp(r(h_i)): a learned per-stock idiosyncratic scale.
      * a, r and g start at ZERO and s at 1, so an untrained model is exactly the EWMA random walk with
        Gaussian marginals and independent stocks (B0 without correlation). Training starts from that baseline
        and can only add skill: common moves through the factor term, shape through g.

    WHY: the first CPU runs (2026-11-16) used only the shared 16-dimensional noise, exactly as the plan's FGN
    design says. Because the fair CRPS scores each stock separately, nothing penalised the model for moving all
    500 stocks together, and it learned to: the simulated cross-stock correlation was 0.999 against 0.175 in
    reality, which makes every portfolio, sector and drawdown number read from the paths wrong. Per-stock
    noise makes independent moves possible; the joint energy score in train/losses.py teaches the right amount
    of co-movement.

    v_i = ln(sigma_hat_i) + b + s_v * u_i[1] + g_v(h_i, u_i, c)          log realized vol (residual on today's)
    mkt_z = s * u_mkt + g_m(h_mkt, u_mkt, c)                              official market index, same idea
    trend [2, 3]  logits over {down, sideways, up} for h = 5 and 20 (cross-check head; averaged over scenarios)

    With node_noise_dim = 0 the heads fall back to the original pure-FGN form (outputs depend on eps only);
    kept for the ablation and for old checkpoints.

SCALE-FIRST GENERATIVE HEADS (head_style = "scale", decision D-33, 2026-11-27; the default of new configs)

    The D-28 form above has two flaws found on p4-gen2 (metric level with the untrained baseline after 2,000
    steps, return CRPS 0.6025 vs 0.6032):
      * HOW MUCH a stock moves and HOW MUCH IT MOVES WITH OTHERS are tangled: adding common moves raises the
        total variance unless the idiosyncratic part shrinks in step, so learning co-movement breaks calibration
        and the cheapest fix for one is to wreck the other (collapse to 0.99 or 0.0).
      * The volatility knowledge that Phase 3 proved (QLIKE -22 / -34 / -48 % vs EWMA on F4 val) is not used:
        the generative model has to rediscover it from scratch, and in 2,000 steps it had not.

    New form, for stock i in one scenario:

        delta_i = var(y_i)                           log-variance excess for h = 1, 5, 20 (SAME head and name as
                                                     Phase 3, so a P3 checkpoint loads into it directly)
        m_i     = exp(c + r(h_i))                    1-day RETURN scale relative to EWMA sigma_hat (own head)
        f_i     = <a_i, W eps> / ||W^T a_i||         unit-variance common factor; a_i = a_0 + loadings(h_i)
        rho_i   = sigmoid(rho_0 + rho(h_i))          share of the variance that is common (rho_0: logit 0.3)
        z_i     = m_i * ( sqrt(1 - rho_i) u_i + sqrt(rho_i) f_i )  +  g(h_i, u_i, c)
        v_i     = ln sigma_hat + delta_i[1] / 2 + b + s_v u_i[1] + g_v        log realized vol, on the P3 forecast
        s       = 2 ln sigma_hat + ln h + delta      the P3 variance forecast itself (QLIKE, weight w_qlike)

      * size (m_i) and co-movement (rho_i, direction of a_i) are separate knobs: changing one leaves the other
        intact. corr(z_i, z_j) = sqrt(rho_i rho_j) cos(W^T a_i, W^T a_j).
      * the P3 variance forecast drives the VOLATILITY outputs (v, s), not the return scale. Measured on F4
        (40 train / 40 val dates, Gaussian CRPS of z): EWMA scale 0.5737, P3 scale 0.5766, P3 fitted to returns
        on training dates 0.5817; corr(log|z|, delta/2) = 0.08. The P3 head forecasts Garman-Klass (range)
        variance and multi-day variance well, but next-day close-to-close size is barely predictable beyond
        EWMA, so tying z to it made returns worse (first attempt of this design, 2026-11-27).
      * untrained: m = 1, rho = 0.3 for every stock, one shared factor: EWMA random walk with equicorrelation
        0.3 (realised on the F4 validation dates: 0.303). Warm-started from P3: the P3 volatility forecast.

    FAT TAILS (fat_tails = True, D-34, 2026-11-28): u_i, f_i and the market draw pass through a unit-variance
    Tukey-h transform, h_i = 0.3 sigmoid(t_0 + t(h_i)) starting at 0.12. Daily z has kurtosis 8-15 (a normal: 3);
    on F4, h 0.12-0.15 lowers the return CRPS by 0.5-0.8 % vs Gaussian on train and val alike. The EWMA baseline
    B0 already draws Student-t noise, which is most of why p4-gen3 (Gaussian) trailed it by 1-3 % on returns.

DETERMINISTIC (mode = "det"; Phase 3; trained with the QLIKE-consistent loss RV2/exp(s) + s)
    s       [1, N, 3]  predicted LOG VARIANCE of the 1-, 5- and 20-day realized variance:
                       s_h = 2 ln(sigma_hat_t) + ln(h) + delta_h

Sector outputs have NO head: a sector's return in a scenario is the significance-weighted sum of its member
stocks' simulated returns (readout/sectors.py), so sector and stock scenarios can never disagree.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from marketcast.model.fgn import CondLN

DET_HORIZONS = (1, 5, 20)
TREND_HORIZONS = (5, 20)
V_NOISE_INIT = 0.45          # ~ training std of (v_{t+1} - ln sigma_t); measured 0.467 on fold F9
RHO_INIT = 0.30              # common share of variance at the start (realised cross-stock correlation 0.303, F4 val)
HEAD_STYLES = ("factor", "scale")
TAIL_INIT, TAIL_MAX = 0.12, 0.30   # Tukey h: start (best on F4 train 0.12-0.15) and cap (variance finite below 0.5)


def tukey_h(u: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Unit-variance Tukey-h transform of standard normal u: u exp(h u^2 / 2) (1 - 2h)^(3/4). h = 0 is Gaussian;
    larger h = fatter tails, same variance, so the scale and tail knobs stay separate."""
    return u * torch.exp(h * u * u / 2.0) * (1.0 - 2.0 * h) ** 0.75


def _mlp(d_in: int, d: int, out: int) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, out))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def _zero_linear(d_in: int, out: int, bias: bool = True) -> nn.Linear:
    lin = nn.Linear(d_in, out, bias=bias)
    nn.init.zeros_(lin.weight)
    if bias:
        nn.init.zeros_(lin.bias)
    return lin


class Heads(nn.Module):
    def __init__(self, d: int, cond_dim: int = 128, mode: str = "gen", noise_dim: int = 16, node_noise_dim: int = 4,
                 n_factors: int = 8, head_style: str = "factor", fat_tails: bool = False, g_shared: bool = True):
        super().__init__()
        self.g_shared = g_shared
        if mode not in ("gen", "det"):
            raise ValueError("mode must be 'gen' or 'det'")
        if head_style not in HEAD_STYLES:
            raise ValueError(f"head_style must be one of {HEAD_STYLES}")
        self.mode, self.k, self.q = mode, node_noise_dim, n_factors
        self.style = head_style if mode == "gen" and node_noise_dim else "factor"
        self.norm = CondLN(d, cond_dim)
        if mode == "gen":
            d_in = d + node_noise_dim + (cond_dim if node_noise_dim else 0)
            self.ret, self.vol, self.mkt = _mlp(d_in, d, 1), _mlp(d_in, d, 1), _mlp(d_in, d, 1)
            if node_noise_dim:
                if node_noise_dim < 2:
                    raise ValueError("node_noise_dim must be 0 or >= 2 (one channel for returns, one for volatility)")
                self.loadings = _zero_linear(d, n_factors, bias=False)     # a(h_i): stock -> factor loadings, start at 0
                self.factors = nn.Linear(noise_dim, n_factors, bias=False) # F(eps): market factor draws
                self.v_bias = nn.Parameter(torch.zeros(()))
                self.v_scale = nn.Parameter(torch.tensor(V_NOISE_INIT))
                if self.style == "factor":
                    self.log_s = nn.Parameter(torch.zeros(()))             # global idiosyncratic scale s = exp(log_s) = 1
                    self.idio_scale = _zero_linear(d, 1)                   # per-stock r(h_i), starts at 0
                else:
                    # fixed (seeded) factor map: every fresh model, including the untrained yardstick the training
                    # loop scores against, turns the same eps into the same factor draws (common random numbers),
                    # so skill comparisons are not swamped by which random direction each copy happened to get
                    g = torch.Generator().manual_seed(20261127)
                    with torch.no_grad():
                        self.factors.weight.copy_(torch.randn(n_factors, noise_dim, generator=g) / math.sqrt(noise_dim))
                    self.var = _mlp(d, d, len(DET_HORIZONS))               # same name/shape as Phase 3: warm-startable
                    self.register_buffer("ln_h", torch.tensor([math.log(h) for h in DET_HORIZONS]), persistent=False)
                    self.a0 = nn.Parameter(torch.full((n_factors,), n_factors ** -0.5))   # shared factor direction
                    self.rho0 = nn.Parameter(torch.tensor(math.log(RHO_INIT / (1.0 - RHO_INIT))))
                    self.rho = _zero_linear(d, 1)                          # per-stock common share, starts at rho_0
                    self.mkt_scale = _zero_linear(d, 1)                    # market index scale, starts at 1
                    # return scale: its OWN learned level c and per-stock r(h_i), both 0 = EWMA sigma_hat. NOT the
                    # variance head (measured 2026-11-27: see the module docstring)
                    self.z_shift = nn.Parameter(torch.zeros(()))
                    self.z_scale = _zero_linear(d, 1)
                    self.fat_tails = fat_tails
                    if fat_tails:                                          # D-34 learned tail weights, start at h = 0.12
                        t0 = math.log((TAIL_INIT / TAIL_MAX) / (1.0 - TAIL_INIT / TAIL_MAX))
                        self.tail0 = nn.Parameter(torch.tensor(t0))        # idiosyncratic, shared level
                        self.tail = _zero_linear(d, 1)                     # per-stock adjustment
                        self.tail_f = nn.Parameter(torch.tensor(t0))       # common factor
                        self.tail_m = nn.Parameter(torch.tensor(t0))       # market index
        else:
            self.var = _mlp(d, d, len(DET_HORIZONS))
            self.register_buffer("ln_h", torch.tensor([math.log(h) for h in DET_HORIZONS]), persistent=False)
        self.trend = _mlp(d, d, len(TREND_HORIZONS) * 3)

    def forward(self, h: torch.Tensor, c, node_type: torch.Tensor, n_stock: int, market_idx: int, ln_sigma: torch.Tensor,
                eps: torch.Tensor | None = None, node_noise: torch.Tensor | None = None, h_calm: torch.Tensor | None = None,
                c_calm: torch.Tensor | None = None, g_calm: torch.Tensor | None = None) -> dict:
        """h [S, N_total, d]; c [S, cond] or None; ln_sigma [N_stock] or [S, N_stock] (inside a rollout);
        eps [S, noise_dim]; node_noise [S, N_total, k] (required when node_noise_dim > 0 in gen mode).
        D-39 (scale heads): h_calm [1 or S, N_total, d] = the zero-noise processor state (c_calm its embedding): when
        given, the return scale, common share, loadings, tail weight and variance are read from it, so the scenario
        draw reaches z only through the factor term (and g). g_calm: when given (g_shared=False), the correction g
        sees the calm state and a zero noise embedding instead of the scenario state and c."""
        y = self.norm(h, c, node_type).float()
        hs, hm = y[:, :n_stock], y[:, market_idx]
        ls = ln_sigma if ln_sigma.dim() == 2 else ln_sigma.unsqueeze(0)
        out = {"trend": self.trend(hm).mean(0).view(len(TREND_HORIZONS), 3)}
        if self.mode == "det":
            out["s"] = 2.0 * ls.unsqueeze(-1) + self.ln_h + self.var(hs)
            return out
        if not self.k:                                              # original pure-FGN heads (ablation / old checkpoints)
            out["z"] = self.ret(hs).squeeze(-1)
            out["v"] = ls + self.vol(hs).squeeze(-1)
            out["mkt_z"] = self.mkt(hm).squeeze(-1)
            return out
        if node_noise is None or eps is None or c is None:
            raise ValueError("generative heads with node noise need eps, its embedding c and node_noise")
        u = node_noise.float()
        us, um = u[:, :n_stock], u[:, market_idx]
        cc = c.float()
        xs = torch.cat([hs, us, cc.unsqueeze(1).expand(-1, n_stock, -1)], dim=-1)
        xm = torch.cat([hm, um, cc], dim=-1)
        if self.style == "scale":
            hsc = None
            if h_calm is not None:
                hsc = self.norm(h_calm, c_calm, node_type).float()[:, :n_stock].expand(hs.shape[0], -1, -1)
            if g_calm is not None:                                  # same input width (a zero embedding): warm-startable
                gc = self.norm(g_calm, c_calm, node_type).float()[:, :n_stock].expand(hs.shape[0], -1, -1)
                xs = torch.cat([gc, us, torch.zeros_like(cc).unsqueeze(1).expand(-1, n_stock, -1)], dim=-1)
            return self._scale_heads(out, hs, hm, us, um, xs, xm, ls, eps.float(), hsc)
        s = torch.exp(self.log_s)
        idio = s * torch.exp(self.idio_scale(hs).squeeze(-1).clamp(-3.0, 3.0)) * us[..., 0]
        common = (self.loadings(hs) * self.factors(eps.float()).unsqueeze(1)).sum(-1)
        out["z"] = idio + common + self.ret(xs).squeeze(-1)
        out["v"] = ls + self.v_bias + self.v_scale * us[..., 1] + self.vol(xs).squeeze(-1)
        out["mkt_z"] = s * um[..., 0] + self.mkt(xm).squeeze(-1)
        out["common_share"] = (common.var(0) / (out["z"].var(0) + 1e-8)).mean().detach() if common.shape[0] > 1 else common.new_zeros(())
        return out

    def _scale_heads(self, out, hs, hm, us, um, xs, xm, ls, eps, hsc=None) -> dict:
        """D-33 scale-first form (see the module docstring). Shapes: hs [S, N, d], us [S, N, k], eps [S, noise].
        hsc (D-39): the calm stock states the scale / share / loadings / tail / variance are read from (default hs)."""
        if hsc is not None:
            hs = hsc
        delta = self.var(hs)                                           # [S, N, 3] log-variance excess over EWMA
        out["s"] = 2.0 * ls.unsqueeze(-1) + self.ln_h + delta          # same quantity as the Phase 3 head (QLIKE)
        d1 = delta[..., 0].clamp(-6.0, 6.0)
        m = torch.exp(self.z_shift + self.z_scale(hs).squeeze(-1).clamp(-2.0, 2.0))   # 1-day return scale / sigma_hat
        a = self.a0 + self.loadings(hs)                                # [S, N, q]
        w = self.factors.weight                                        # [q, noise]
        num = (a * (eps @ w.T).unsqueeze(1)).sum(-1)                   # <a_i, W eps>
        f = num / ((a @ w).norm(dim=-1) + 1e-6)                        # unit variance over eps for every stock
        rho = torch.sigmoid(self.rho0 + self.rho(hs).squeeze(-1))
        ui, umk = us[..., 0], um[..., 0]
        if self.fat_tails:
            h_i = TAIL_MAX * torch.sigmoid(self.tail0 + self.tail(hs).squeeze(-1))
            ui = tukey_h(ui, h_i)
            f = tukey_h(f, TAIL_MAX * torch.sigmoid(self.tail_f))
            umk = tukey_h(umk, TAIL_MAX * torch.sigmoid(self.tail_m))
            out["tail_h"] = h_i.mean().detach()
        out["z"] = m * (torch.sqrt(1.0 - rho) * ui + torch.sqrt(rho) * f) + self.ret(xs).squeeze(-1)
        out["v"] = ls + 0.5 * d1 + self.v_bias + self.v_scale * us[..., 1] + self.vol(xs).squeeze(-1)
        out["mkt_z"] = torch.exp(self.mkt_scale(hm).squeeze(-1).clamp(-3.0, 3.0)) * umk + self.mkt(xm).squeeze(-1)
        out["common_share"] = rho.mean().detach()
        return out
