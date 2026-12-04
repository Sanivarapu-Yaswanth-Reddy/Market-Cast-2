"""D-34: fat-tailed noise keeps unit variance, the basket loss prefers the right co-movement, and a p4-gen3
checkpoint loads into the fat-tailed model. Data-free."""
import dataclasses
import math

import pytest

torch = pytest.importorskip("torch")

from marketcast.model.heads import TAIL_INIT, tukey_h                    # noqa: E402
from marketcast.model.marketcast import MarketCast                       # noqa: E402
from marketcast.train import losses as LS                                # noqa: E402
from synth import make_batch, tiny_config                                # noqa: E402


def _cfg(**kw):
    return dataclasses.replace(tiny_config("gen"), head_style="scale", **kw)


def test_tukey_h_keeps_variance_and_fattens_tails():
    u = torch.randn(400_000, generator=torch.Generator().manual_seed(0))
    for h in (0.0, 0.12, 0.25):
        x = tukey_h(u, torch.tensor(h))
        assert abs(float(x.var()) - 1.0) < 0.03
    kurt = lambda x: float(((x - x.mean()) ** 4).mean() / x.var() ** 2)          # noqa: E731
    assert kurt(u) < 3.1 < 4.0 < kurt(tukey_h(u, torch.tensor(TAIL_INIT)))


def test_fat_tailed_model_keeps_size_and_comovement():
    torch.manual_seed(0)
    m, b = MarketCast(_cfg(fat_tails=True)).eval(), make_batch(40)
    with torch.no_grad():
        z = m(b, torch.randn(4000, 16), generator=torch.Generator().manual_seed(0))["z"]
    assert abs(float(z.std(0).mean()) - 1.0) < 0.06
    k = float((((z - z.mean(0)) ** 4).mean(0) / z.var(0) ** 2).mean())
    assert k > 4.0                                                          # fatter than a normal (3)


def test_basket_crps_prefers_the_realised_comovement():
    g = torch.Generator().manual_seed(1)
    n, s, rho_true = 200, 64, 0.2

    def draw(rho, k):
        common = torch.randn(k, 1, generator=g)
        return math.sqrt(rho) * common + math.sqrt(1 - rho) * torch.randn(k, n, generator=g)

    obs = draw(rho_true, 60)                                                # 60 realised days
    mask = torch.ones(n, dtype=torch.bool)
    score = {}
    for rho in (0.2, 0.5, 0.9):
        tot = 0.0
        for d in range(60):
            tot += float(LS.basket_crps(draw(rho, s), obs[d], mask, generator=torch.Generator().manual_seed(d)))
        score[rho] = tot / 60
    assert score[0.2] < score[0.5] < score[0.9]


def test_gen3_checkpoint_loads_into_fat_tailed_model():
    torch.manual_seed(0)
    old = MarketCast(_cfg()).state_dict()
    new = MarketCast(_cfg(fat_tails=True))
    missing, unexpected = new.load_state_dict(old, strict=False)
    assert not unexpected and all(k.startswith("heads.tail") for k in missing)
