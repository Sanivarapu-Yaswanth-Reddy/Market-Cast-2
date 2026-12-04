"""B6 Temporal Fusion Transformer (D-36): shapes, untrained = baseline, monotone quantiles, per-stock
independence, the multi-quantile loss. Data-free (synthetic graph from tests/synth.py)."""
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from marketcast.features.stock import CHANNELS                           # noqa: E402
from marketcast.model.tft import HORIZONS, QUANTILES, TFT, TFTConfig, pinball, tft_loss   # noqa: E402
from synth import F_F, F_G, N_GLOB, make_batch                           # noqa: E402


def _tft(seed=0, **kw):
    torch.manual_seed(seed)
    return TFT(TFTConfig(f_stock=len(CHANNELS), f_global=F_G, n_global=N_GLOB, f_forcing=F_F, n_ind=4, n_sec=2, d=16, heads=2,
                         **kw)).eval()


def _wake(m):
    torch.manual_seed(1)
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(std=0.1)
    return m


def test_shapes_and_monotone_quantiles():
    m, b = _wake(_tft()), make_batch(12)
    out = m(b)
    for h in HORIZONS:
        q = out["q"][h]
        assert q.shape == (12, len(QUANTILES))
        assert bool((q[:, 1:] >= q[:, :-1]).all())                       # never crossing, by construction
    assert out["s"].shape == (12, 3)
    assert out["w_past"].shape[-1] == len(m.past_sizes) and torch.allclose(out["w_past"].sum(-1), torch.ones(1), atol=1e-5)


def test_untrained_tft_is_the_gaussian_ewma_baseline():
    from scipy import stats

    m, b = _tft(), make_batch(10)
    out = m(b)
    want = torch.tensor(stats.norm.ppf(np.array(QUANTILES)), dtype=torch.float32)
    for h in HORIZONS:
        assert torch.allclose(out["q"][h], want.expand(10, -1), atol=1e-5)
    s_want = 2 * b.ln_sigma.unsqueeze(-1) + torch.log(torch.tensor([1.0, 5.0, 20.0]))
    assert torch.allclose(out["s"], s_want, atol=1e-5)


def test_stocks_are_independent_series():
    """No graph: changing one stock's history must not move another stock's forecast."""
    m, b = _wake(_tft()), make_batch(8)
    a = m(b)["q"][5][1:].clone()
    b.x_s[0] += 3.0
    assert torch.allclose(m(b)["q"][5][1:], a, atol=1e-5)


def test_future_targets_do_not_leak_into_the_forecast():
    m, b = _wake(_tft()), make_batch(8)
    a = m(b)["q"][20].clone()
    b.targets["z"] = b.targets["z"] * 10
    b.targets["rv2_h"] = b.targets["rv2_h"] * 10
    assert torch.allclose(m(b)["q"][20], a)


def test_pinball_is_minimised_at_the_true_quantiles():
    from scipy import stats

    y = torch.randn(200_000, generator=torch.Generator().manual_seed(0))
    true_q = torch.tensor(stats.norm.ppf(np.array(QUANTILES)), dtype=torch.float32).expand(len(y), -1)
    assert float(pinball(true_q, y).mean()) < float(pinball(true_q * 1.3, y).mean())
    assert float(pinball(true_q, y).mean()) < float(pinball(true_q + 0.2, y).mean())
    # probability-weighted: 2 x pinball approximates the CRPS of N(0, 1) against N(0, 1) data, 1 / sqrt(pi) = 0.564
    # (measured 0.546 with the 11-level grid; a plain mean over the tail-heavy grid gave 0.32)
    assert abs(float(pinball(true_q, y).mean()) - 1 / math.sqrt(math.pi)) < 0.03


def test_loss_backward_reaches_every_head():
    m, b = _tft(), make_batch(12)
    m.train()
    loss, parts = tft_loss(m(b), b.targets)
    loss.backward()
    assert {"pinball_h1", "pinball_h5", "pinball_h20", "qlike_h1", "qlike_h5", "qlike_h20"} <= set(parts)
    assert all(float(m.q_head[j].weight.grad.abs().sum()) > 0 for j in range(3))
    assert all(float(m.v_head[j].weight.grad.abs().sum()) > 0 for j in range(3))
