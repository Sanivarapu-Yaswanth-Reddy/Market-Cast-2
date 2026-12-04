"""D-35 yardsticks: the baseline gets the right volatility level from training data, co-movement is compared
per date on both sides, and the score can weight parts. Data-free."""
import dataclasses
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from marketcast.model.marketcast import MarketCast                       # noqa: E402
from marketcast.train.guards import relative_metric                      # noqa: E402
from marketcast.train.loop import level_correct_baseline, pooled_moments, realised_xcorr   # noqa: E402
from synth import make_batch, tiny_config                                # noqa: E402


@pytest.mark.parametrize("mode", ["det", "gen"])
def test_baseline_takes_the_target_level_from_training_dates(mode):
    cfg = tiny_config(mode) if mode == "det" else dataclasses.replace(tiny_config("gen"), head_style="scale")
    torch.manual_seed(0)
    m = MarketCast(cfg).eval()
    ds = []
    for s in range(5):
        b = make_batch(30, seed=s)
        sig2 = b.targets["sigma"] ** 2
        b.targets["rv2_h"] = torch.stack([1.7 * h * sig2 for h in (1, 5, 20)], -1)     # target 1.7x the EWMA level
        b.targets["rv2_mask"] = torch.ones_like(b.targets["rv2_h"], dtype=torch.bool)
        ds.append(b)
    c = level_correct_baseline(m, ds)
    assert all(abs(c[h] - 1.7) < 1e-4 for h in (1, 5, 20))
    assert abs(c["v_log"] - 0.5 * math.log(1.7)) < 1e-4                  # constant ratio: log centre = half log level
    if mode == "gen":                                                  # v centred on the log level, not double-shifted
        with torch.no_grad():
            v = m(ds[0], torch.randn(2000, 16), generator=torch.Generator().manual_seed(1))["v"].mean(0)
        assert torch.allclose(v, ds[0].ln_sigma + 0.5 * math.log(1.7), atol=0.05)
    b = ds[0]
    with torch.no_grad():
        s = m(b, None, 1)["s"][0] if mode == "det" else m(b, torch.randn(2, 16), generator=torch.Generator().manual_seed(0))["s"][0]
    want = 2 * b.ln_sigma.unsqueeze(-1) + torch.log(torch.tensor([1.0, 5.0, 20.0])) + math.log(1.7)
    assert torch.allclose(s, want, atol=1e-4)


def _day(g, rho, d, scale, n=None):
    shape = (n, d) if n else (d,)
    common = g.standard_normal((n, 1) if n else 1)
    return torch.from_numpy(scale * (math.sqrt(rho) * common + math.sqrt(1 - rho) * g.standard_normal(shape)))


def test_same_estimator_on_both_sides_agrees_when_the_model_is_right():
    """A model that simulates exactly the process reality follows (incl. stress days with bigger moves) must get
    the same co-movement as reality from the check; a model with the wrong rho must not. Per-date ratios fail
    this (true 0.30 read as 0.22), which is why D-35 pools moments on both sides."""
    g = np.random.default_rng(0)
    d = 64
    real, good, bad = [], [], []
    for t in range(1500):
        scale = 3.0 if t % 10 == 0 else 1.0
        real.append(pooled_moments(_day(g, 0.3, d, scale)))
        good.append(pooled_moments(_day(g, 0.3, d, scale, n=16)))
        bad.append(pooled_moments(_day(g, 0.6, d, scale, n=16)))
    est = {k: realised_xcorr(np.mean([a for a, _ in v]), np.mean([q for _, q in v]), d) for k, v in
           (("real", real), ("good", good), ("bad", bad))}
    assert abs(est["real"] - est["good"]) < 0.04
    assert est["bad"] - est["real"] > 0.2


def test_weighted_relative_metric():
    ref = {"a": 1.0, "b": 1.0}
    ev = {"a": 0.8, "b": 1.0}
    assert relative_metric(ev, ref, ["a", "b"]) == pytest.approx(0.9)
    assert relative_metric(ev, ref, ["a", "b"], {"a": 0.5}) == pytest.approx((0.5 * 0.8 + 1.0) / 1.5)
