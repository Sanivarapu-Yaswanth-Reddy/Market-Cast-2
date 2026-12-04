"""Q4.4 MarketCast-Q heads (written before model/q_heads.py). Spec acceptance: the untrained Q model equals B0;
monotone quantiles; variance non-decreasing in h; sector medians sum to ~0 (traded-value weighted); residual medians
demeaned and shrunk by lambda; the copula decomposition is consistent with the marginal variance."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from marketcast.model.horizon_heads import KNOTS, QUANTILES

GRID = (20, 63, 84, 126)


def _inputs(n=30, d=16, s=4, f=5, seed=0, tide_shift=0.0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *sh: torch.randn(*sh, generator=g)                       # noqa: E731
    zm = 1.1
    tide = torch.tensor(KNOTS).unsqueeze(0).repeat(len(GRID), 1) * zm + tide_shift      # B0-market: Gaussian, z_std 1.1
    return {"E": r(n, d), "chars": r(n, f), "aux": r(n, len(GRID)), "Es": r(s, d), "Em": r(d),
            "sector": torch.arange(n) % s, "sec_w": torch.rand(s, generator=g) + 0.5, "stock_w": torch.rand(n, generator=g) + 0.1,
            "beta": 0.8 + 0.4 * torch.rand(n, generator=g), "gamma": 0.5 + torch.rand(n, generator=g),
            "sigma": 0.01 + 0.02 * torch.rand(n, generator=g), "sig_m": torch.tensor(0.009), "sig_s": 0.004 + 0.004 * torch.rand(s, generator=g),
            "tide_q": tide, "b0_zstd": torch.tensor(1.05), "b0_rvoff": torch.tensor(1.3)}


def _heads(perturb=False):
    from marketcast.model.q_heads import QHeads

    torch.manual_seed(0)
    m = QHeads(d=16, n_char=5, grid=GRID)
    if perturb:
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.3 * torch.randn_like(p))
    return m


def test_untrained_q_equals_b0():
    m = _heads()
    x = _inputs()
    out = m(x)
    zstd, off = float(x["b0_zstd"]), float(x["b0_rvoff"])
    for k, h in enumerate(GRID):
        assert torch.allclose(out["q"][:, k], zstd * torch.tensor(KNOTS).expand(30, -1), atol=1e-5)        # B0 long marginal
        assert torch.allclose(out["s"][:, k], torch.log(h * x["sigma"] ** 2 * off), atol=1e-5)          # B0 variance
    assert torch.allclose(out["loc"], torch.zeros_like(out["loc"]), atol=1e-7)


def test_quantiles_monotone_and_variance_nondecreasing_in_h():
    m = _heads(perturb=True)
    out = m(_inputs(seed=3, tide_shift=0.2))
    q = out["q"]
    assert torch.all(q[..., 1:] > q[..., :-1])
    vtot = out["zsd"] ** 2 * torch.tensor(GRID, dtype=torch.float32)          # Z variance x h = window variance / sigma^2
    assert torch.all(vtot[:, 1:] >= vtot[:, :-1] - 1e-6)
    assert torch.all(out["s"][:, 1:] >= out["s"][:, :-1] - 1e-6)                # RV forecast never falls with h


def test_sector_medians_weighted_zero_and_residual_demeaned():
    m = _heads(perturb=True)
    x = _inputs(seed=4)
    out = m(x)
    w = x["sec_w"] / x["sec_w"].sum()
    assert torch.allclose((out["mu_s"] * w[:, None]).sum(0), torch.zeros(len(GRID)), atol=1e-6)
    ws = x["stock_w"] / x["stock_w"].sum()
    assert torch.allclose((out["mu_e"] * ws[:, None]).sum(0), torch.zeros(len(GRID)), atol=1e-6)
    lam = out["lambda"]
    assert torch.all((lam > 0) & (lam < 1))


def test_tide_moves_every_stock_through_its_beta():
    m = _heads()
    a, b = m(_inputs(seed=5, tide_shift=0.0)), m(_inputs(seed=5, tide_shift=0.5))
    x = _inputs(seed=5)
    expect = x["beta"] * x["sig_m"] / x["sigma"] * 0.5
    assert torch.allclose(b["loc"][:, 1] - a["loc"][:, 1], expect, atol=1e-5)


def test_copula_decomposition_consistent_with_marginal_variance():
    from marketcast.model.q_copula import common_share

    m = _heads(perturb=True)
    x = _inputs(seed=6)
    out = m(x)
    sm, ss, se = out["s_m"].detach().numpy(), out["s_s"].detach().numpy(), out["s_e"].detach().numpy()
    sec = x["sector"].numpy()
    beta, gamma = x["beta"].numpy(), x["gamma"].numpy()
    sys = (beta[:, None] * sm[None, :]) ** 2 + (gamma[:, None] * ss[sec]) ** 2
    tot = sys + se ** 2
    vt = (out["zsd"].detach().numpy() * x["sigma"].numpy()[:, None]) ** 2         # per-day variance of the window
    free = sys / vt < 0.95                                                         # below the cap the parts add up
    assert free.any() and np.allclose(tot[free], vt[free], rtol=1e-4)
    cs = common_share(beta[:, None], gamma[:, None], sm[None, :], ss[sec], se)
    assert np.allclose(cs, out["common_share"].detach().numpy(), atol=1e-5)
    assert np.allclose(cs, np.minimum(sys / vt, 0.95), atol=1e-5)
    assert np.all(cs <= 0.95 + 1e-6)


def test_gradients_reach_every_head():
    from marketcast.model.q_heads import q_loss

    m = _heads()
    x = _inputs(seed=7)
    out = m(x)
    n, a = 30, len(GRID)
    tg = {"z": torch.randn(n, a), "z_ok": torch.ones(n, a, dtype=torch.bool), "rv": (x["sigma"] ** 2)[:, None] * torch.tensor(GRID) * 1.4,
          "rv_ok": torch.ones(n, a, dtype=torch.bool), "zs": torch.randn(4, a), "zs_ok": torch.ones(4, a, dtype=torch.bool),
          "train_w": torch.ones(n)}
    loss, parts = q_loss(out, tg, x, GRID)
    loss.backward()
    assert torch.isfinite(loss) and {"pinball_h63", "qlike_h84", "sector_h126", "rel_h20"} <= set(parts)
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert m.dz.weight.grad.abs().sum() > 0 and m.dv.weight.grad.abs().sum() > 0
