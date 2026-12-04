"""D-39 co-movement step 5: calm-state scales (variant A) and a noise-free correction term (variant B)."""
from __future__ import annotations

import torch

from marketcast.model.marketcast import MarketCast
from marketcast.model.fgn import CondLN
from synth import make_batch, tiny_config


def _model(scale_source="scenario", g_shared=True):
    torch.manual_seed(0)
    cfg = tiny_config("gen")
    cfg.node_noise_dim, cfg.head_style, cfg.fat_tails = 4, "scale", True
    cfg.scale_source, cfg.g_shared = scale_source, g_shared
    m = MarketCast(cfg).eval()
    with torch.no_grad():                                   # make the shared noise matter everywhere (trained-like)
        for mod in m.modules():
            if isinstance(mod, CondLN):
                mod.gamma.weight.normal_(0, 0.3)
        m.heads.z_scale.weight.normal_(0, 0.3)
        m.heads.rho.weight.normal_(0, 0.3)
        m.heads.ret[-1].weight.normal_(0, 0.3)
        m.heads.var[-1].weight.normal_(0, 0.3)
    return m


def _two_draws(m, b):
    g = torch.Generator().manual_seed(5)
    e1, e2 = torch.randn(6, 16, generator=g), torch.randn(6, 16, generator=g)
    nn = m.sample_node_noise(6, b.node_type.numel(), generator=g)
    with torch.no_grad():
        return m(b, e1, node_noise=nn), m(b, e2, node_noise=nn)


def test_default_is_unchanged_and_scales_follow_the_scenario():
    m = _model()
    b = make_batch()
    o1, o2 = _two_draws(m, b)
    assert not torch.allclose(o1["s"], o2["s"])             # p4-gen4 behaviour: scales move with the shared draw


def test_calm_scales_ignore_the_scenario_draw():
    m = _model("calm")
    b = make_batch()
    o1, o2 = _two_draws(m, b)
    assert torch.allclose(o1["s"], o2["s"], atol=1e-6)      # variance from the zero-noise pass
    assert torch.allclose(o1["common_share"], o2["common_share"], atol=1e-6)
    # every scenario of one draw has the same scales
    assert torch.allclose(o1["s"][0], o1["s"][-1], atol=1e-6)


def test_noise_free_correction_leaves_only_the_factor_and_own_noise():
    m = _model("calm", g_shared=False)
    b = make_batch()
    g = torch.Generator().manual_seed(7)
    nn = m.sample_node_noise(1, b.node_type.numel(), generator=g).expand(2, -1, -1)
    eps = torch.randn(2, 16, generator=g)
    with torch.no_grad():
        out = m(b, eps, node_noise=nn)
        # with the same own noise u and the factor term removed, z must not depend on the scenario draw at all
        m.heads.a0.zero_()
        m.heads.loadings.weight.zero_()
        out0 = m(b, eps, node_noise=nn)
    assert not torch.allclose(out["z"][0], out["z"][1])     # the factor term still moves stocks together
    assert torch.allclose(out0["z"][0], out0["z"][1], atol=1e-5)


def test_variants_load_a_p4_gen4_state_dict():
    src = _model().state_dict()
    for kw in ({"scale_source": "calm"}, {"scale_source": "calm", "g_shared": False}):
        missing, unexpected = _model(**kw).load_state_dict(src, strict=True), None
        assert missing is not None
