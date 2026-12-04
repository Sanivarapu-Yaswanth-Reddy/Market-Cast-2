"""D-33 scale-first generative heads and the relative validation metric. Data-free."""
import dataclasses
import math

import pytest

torch = pytest.importorskip("torch")

from marketcast.model.heads import RHO_INIT                              # noqa: E402
from marketcast.model.marketcast import MarketCast                       # noqa: E402
from marketcast.train import losses as LS                                # noqa: E402
from marketcast.train.guards import relative_metric                      # noqa: E402
from synth import make_batch, tiny_config                                # noqa: E402


def _scale(seed=0):
    torch.manual_seed(seed)
    return MarketCast(dataclasses.replace(tiny_config("gen"), head_style="scale")).eval()


def _offdiag(x):
    c = torch.corrcoef(x.T)
    n = c.shape[0]
    return float((c.sum() - c.diagonal().sum()) / (n * n - n))


def test_untrained_scale_heads_are_ewma_with_realistic_correlation():
    m, b = _scale(), make_batch(40)
    with torch.no_grad():
        out = m(b, torch.randn(2000, 16), generator=torch.Generator().manual_seed(0))
    z = out["z"]
    assert abs(float(z.std(0).mean()) - 1.0) < 0.05                     # unit scale = EWMA sigma
    assert abs(_offdiag(z) - RHO_INIT) < 0.05                           # equicorrelation 0.3, not 0 and not 1
    want = 2 * b.ln_sigma.unsqueeze(-1) + torch.log(torch.tensor([1.0, 5.0, 20.0]))
    assert torch.allclose(out["s"][0], want, atol=1e-5)                 # same variance forecast as Phase 3 at init


def test_scale_and_comovement_are_separate_knobs():
    m, b = _scale(), make_batch(40)
    with torch.no_grad():
        m.heads.z_shift.fill_(math.log(2.0))                                    # twice the 1-day return size
        out = m(b, torch.randn(2000, 16), generator=torch.Generator().manual_seed(0))
    assert abs(float(out["z"].std(0).mean()) - 2.0) < 0.1               # size doubles ...
    assert abs(_offdiag(out["z"]) - RHO_INIT) < 0.05                    # ... co-movement unchanged
    with torch.no_grad():
        m.heads.rho0.fill_(math.log(0.8 / 0.2))
        out = m(b, torch.randn(2000, 16), generator=torch.Generator().manual_seed(0))
    assert abs(_offdiag(out["z"]) - 0.8) < 0.05 and abs(float(out["z"].std(0).mean()) - 2.0) < 0.1


def test_phase3_checkpoint_loads_into_scale_heads():
    torch.manual_seed(3)
    det = MarketCast(tiny_config("det")).eval()
    with torch.no_grad():
        for p in det.heads.var.parameters():
            p.normal_(std=0.05)
    gen = _scale()
    sd = {k: v for k, v in det.state_dict().items() if not k.startswith("heads.trend.")}
    missing, unexpected = gen.load_state_dict(sd, strict=False)
    assert not unexpected
    b = make_batch(10)
    with torch.no_grad():
        s_det = det(b, None, 1)["s"][0]
        s_gen = gen(b, torch.randn(3, 16), generator=torch.Generator().manual_seed(0))["s"]
    assert torch.allclose(s_gen[0], s_det, atol=1e-4) and torch.allclose(s_gen[1], s_det, atol=1e-4)


def test_gen_loss_trains_the_volatility_forecast():
    m, b = _scale(), make_batch(12)
    out = m.train()(b, torch.randn(4, 16), generator=torch.Generator().manual_seed(0))
    loss, parts = LS.gen_loss(out, b.targets, w_qlike=1.0)
    assert {"qlike_h1", "qlike_h5", "qlike_h20"} <= set(parts)
    loss.backward()
    assert m.heads.var[-1].weight.grad is not None and m.heads.var[-1].weight.grad.abs().sum() > 0


def test_volatility_forecast_moves_v_not_return_size():
    """The P3 variance head drives the volatility outputs; return size has its own head (measured: P3 scale made
    return CRPS worse)."""
    m, b = _scale(), make_batch(40)
    e = torch.randn(500, 16)
    with torch.no_grad():
        before = m(b, e, generator=torch.Generator().manual_seed(0))
        m.heads.var[-1].bias.copy_(torch.tensor([math.log(4.0), 0.0, 0.0]))
        after = m(b, e, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(after["z"], before["z"])
    assert torch.allclose(after["v"] - before["v"], torch.full_like(after["v"], math.log(2.0)), atol=1e-5)


def test_relative_metric_counts_each_part_by_its_improvement():
    ref = {"crps_z": 0.6, "qlike_h1": 0.4, "energy": 0.75}
    assert relative_metric(ref, ref, ["crps_z", "qlike_h1", "energy"]) == pytest.approx(1.0)
    ev = {"crps_z": 0.6, "qlike_h1": 0.3, "energy": 0.75}               # 25 % better volatility only
    assert relative_metric(ev, ref, ["crps_z", "qlike_h1", "energy", "missing"]) == pytest.approx((1 + 0.75 + 1) / 3)
