"""D-38 edge features in the model (model/fabric_attn.py, model/processor.py) and the fabric (graph/fabric.py).

    1  default layers keep the pre-D-38 layout (shapes, state-dict keys), so nothing changes while the switch is off;
    2  an old-format state dict loads into a wide layer: column 0 = the old weight, the other columns zero;
    3  zero-initialised edge-feature weights and the zero-initialised per-edge down gate leave outputs identical,
       and the new weights do receive gradient (the test cannot pass vacuously);
    4  the pre-D-38 smoke checkpoint loads strictly into today's MarketCast, its AdamW state resumes and steps,
       and it warm-starts a wide processor;
    5  (real caches) Fabric(edge_features=True) widens every edge to [E, N_EDGE_FEAT], column 0 = the default feat.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from marketcast import DATA, ROOT                                          # noqa: E402
from marketcast.graph import dependence as D                               # noqa: E402
from marketcast.graph.fabric import N_EDGE_FEAT                            # noqa: E402
from marketcast.model.fabric_attn import EdgeAttention                     # noqa: E402
from marketcast.model.processor import Processor                           # noqa: E402
from synth import make_batch                                               # noqa: E402

PROC = dict(d=32, n_layers=2, n_heads=4, d_ff=64, cond_dim=32, dropout=0.0)
SMOKE = ROOT / "runs" / "p4-gen4-F4-s0-smoke" / "ckpt_best.pt"


def _inputs(seed: int = 0):
    b = make_batch(n=12, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    n_total = len(b.node_type)
    return torch.randn(2, n_total, 32, generator=g), torch.randn(2, 32, generator=g), b.node_type, b.edges


def _widen(edges: dict, seed: int = 3) -> dict:
    """Edge features [E, N_EDGE_FEAT]: column 0 = the old scalar, the rest random (they must not matter at zero weight)."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for k, (s, d, lw, ft) in edges.items():
        f = torch.randn(len(s), N_EDGE_FEAT, generator=g)
        f[:, 0] = ft
        out[k] = (s, d, lw, f)
    return out


def _randomise(module: torch.nn.Module, seed: int = 5) -> None:
    """Zero-initialised output maps would make every attention pass a no-op; perturb all weights so they are live."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.add_(0.2 * torch.randn(p.shape, generator=g))


def test_default_layers_keep_the_old_layout():
    att = EdgeAttention(16, 4, n_rel=4)
    assert tuple(att.feat.shape) == (4, 4)
    keys = set(Processor(**PROC).state_dict())
    assert not any(k.endswith("down_gate_feat") for k in keys)
    wide = Processor(**PROC, n_edge_feat=N_EDGE_FEAT, edge_gate=True).state_dict()
    assert set(wide) - keys == {f"layers.{i}.down_gate_feat" for i in range(PROC["n_layers"])}
    assert tuple(wide["layers.0.up.feat"].shape) == (4, N_EDGE_FEAT, 4)


def test_old_state_dict_loads_into_a_wide_layer_and_back():
    torch.manual_seed(0)
    old = EdgeAttention(16, 4, n_rel=4)
    _randomise(old)
    wide = EdgeAttention(16, 4, n_rel=4, n_edge_feat=N_EDGE_FEAT)
    wide.load_state_dict(old.state_dict())                                # strict: the hook upgrades [n_rel, heads]
    assert torch.equal(wide.feat[:, 0], old.feat) and not wide.feat[:, 1:].any()
    back = EdgeAttention(16, 4, n_rel=4)
    back.load_state_dict({**old.state_dict(), "feat": old.feat.detach().unsqueeze(1)})   # [n_rel, 1, heads] squeezes
    assert torch.equal(back.feat, old.feat)
    # same output from the old layer on [E] and the wide layer on [E, F] with column 0 = that scalar
    h = torch.randn(2, 10, 16)
    src, dst = torch.tensor([0, 1, 2, 3, 4, 5]), torch.tensor([6, 6, 6, 7, 7, 8])
    lw, ft = torch.log(torch.rand(6)), torch.randn(6)
    f = torch.randn(6, N_EDGE_FEAT)
    f[:, 0] = ft
    with torch.no_grad():
        assert torch.equal(old(h, src, dst, lw, ft, rel=2), wide(h, src, dst, lw, f, rel=2))
        assert torch.equal(old(h, src, dst, lw, ft, rel=2), wide(h, src, dst, lw, ft, rel=2))
    with pytest.raises(ValueError):
        old(h, src, dst, lw, f, rel=2)                                    # a default layer refuses wide features


def test_zero_init_edge_features_and_gate_leave_outputs_identical():
    torch.manual_seed(0)
    old = Processor(**PROC).eval()
    _randomise(old)
    new = Processor(**PROC, n_edge_feat=N_EDGE_FEAT, edge_gate=True).eval()
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert not unexpected and missing and all(k.endswith("down_gate_feat") for k in missing)
    h, c, nt, edges = _inputs()
    wide = _widen(edges)
    with torch.no_grad():
        y0 = old(h, c, nt, edges)
        assert torch.equal(y0, new(h, c, nt, wide))                     # wide features, zero extra weights
        assert torch.equal(y0, new(h, c, nt, edges))                    # wide model fed the old scalar feats
        assert torch.equal(old(h, None, nt, edges), new(h, None, nt, wide))   # noise-free pass (c = None) too
    # the new weights are live: they get gradient, and non-zero values change the output
    new.train(False)
    out = new(h.requires_grad_(False), c, nt, wide)
    out.square().mean().backward()
    assert new.layers[0].up.feat.grad[:, 1:].abs().sum() > 0
    assert new.layers[0].across.feat.grad[:, 1:].abs().sum() > 0
    assert new.layers[0].down_gate_feat.grad.abs().sum() > 0
    with torch.no_grad():
        new.layers[0].down_gate_feat.fill_(0.3)
        assert not torch.equal(y0, new(h, c, nt, wide))
        new.layers[0].down_gate_feat.zero_()
        new.layers[1].across.feat[:, 1:].fill_(0.5)
        assert not torch.equal(y0, new(h, c, nt, wide))


@pytest.mark.skipif(not SMOKE.exists(), reason="pre-D-38 smoke checkpoint not on this machine")
def test_pre_d38_smoke_checkpoint_loads_resumes_and_warm_starts():
    from marketcast.model.marketcast import MarketCast, ModelConfig
    from marketcast.train.loop import param_groups

    ck = torch.load(SMOKE, map_location="cpu", weights_only=False)
    sd = ck["model"]
    fk = [k for k in sd if k.endswith(".feat")]
    assert fk and all(sd[k].dim() == 2 for k in fk)                      # really the old layout
    mc = dict(ck["model_cfg"])
    mc.setdefault("node_noise_dim", 0)
    model = MarketCast(ModelConfig(**mc))
    model.load_state_dict(sd)                                             # strict
    for k in fk:
        assert torch.equal(model.state_dict()[k], sd[k])
    # resume: train/loop.py rebuilds AdamW with param_groups and loads the saved moments; they must fit the params
    tc = (ck.get("cfg") or {}).get("train", {})
    opt = torch.optim.AdamW(param_groups(model, float(tc.get("weight_decay", 0.05)), float(tc.get("scalar_lr_mult", 1.0))),
                            lr=1e-4, betas=(0.9, 0.95))
    opt.load_state_dict(ck["opt"])
    g = torch.Generator().manual_seed(0)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = 1e-3 * torch.randn(p.shape, generator=g)
    opt.step()
    # warm start of a wide processor (what a p5 + edge-features run does with init_from): column 0 = old values
    proc_sd = {k[len("processor."):]: v for k, v in sd.items() if k.startswith("processor.")}
    wide = Processor(mc["d"], mc["proc_layers"], mc["proc_heads"], mc["proc_ff"], mc["cond_dim"], mc["dropout"], mc["hub_cap"],
                     n_edge_feat=N_EDGE_FEAT, edge_gate=True)
    missing, unexpected = wide.load_state_dict(proc_sd, strict=False)
    assert not unexpected and all(k.endswith("down_gate_feat") for k in missing)
    wsd = wide.state_dict()
    for k in fk:
        kk = k[len("processor."):]
        assert torch.equal(wsd[kk][:, 0], sd[k]) and not wsd[kk][:, 1:].any()


REAL = all((DATA / p).exists() for p in ("graph/dependence.npz", "graph/corr.npz", "graph/tree.json", "targets/meta.json"))


@pytest.mark.skipif(not REAL, reason="dependence cache not built (python -m marketcast graph dependence)")
def test_fabric_edge_features_on_real_caches():
    from marketcast.graph.fabric import Fabric
    from marketcast.targets.build import ModelPanel

    panel = ModelPanel()
    f0, f1 = Fabric(panel), Fabric(panel, edge_features=True)
    assert f0.n_edge_feat == 1 and f1.n_edge_feat == N_EDGE_FEAT
    row = int(panel.dates.searchsorted(pd.Timestamp("2019-06-28")))
    has = {"up0": D.TREE_FEATS.index("has"), "down0": D.TREE_FEATS.index("has"), "corr": D.PEER_FEATS.index("has"),
           "glob": D.GLOB_FEATS.index("has")}
    for train in (True, False):
        member = np.asarray(panel["member500"][row], dtype=bool)
        cols = np.flatnonzero(member & ~panel.heldout) if train else np.flatnonzero(member)
        g0 = f0.assemble(row, cols, include_heldout_edges=not train)
        g1 = f1.assemble(row, cols, include_heldout_edges=not train)
        for et, (s0, d0, w0, x0) in g0.edges.items():
            s1, d1, w1, x1 = g1.edges[et]
            np.testing.assert_array_equal(s0, s1)
            np.testing.assert_array_equal(d0, d1)
            np.testing.assert_array_equal(w0, w1)
            assert x0.ndim == 1 and x1.shape == (len(s0), N_EDGE_FEAT) and x1.dtype == np.float32
            np.testing.assert_array_equal(x1[:, 0], x0)
            assert np.isfinite(x1).all()
        for et, j in has.items():
            assert g1.edges[et][3][:, j].mean() > 0.8, et                 # values exist on most edges in 2019
        if not train:                                                     # held-out receivers get their own (ho-block) values
            ho_pos = np.flatnonzero(panel.heldout[cols])
            sel = np.isin(g1.edges["corr"][1], ho_pos)
            assert sel.any() and g1.edges["corr"][3][sel, has["corr"]].mean() > 0.8
