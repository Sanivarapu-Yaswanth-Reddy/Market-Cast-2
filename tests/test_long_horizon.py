"""D-37 long horizons and the hybrid: folds and leakage, long targets, direct heads, ECC, ACI, swing calls."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

from marketcast.eval import folds as F
from marketcast.horizons import ALL, LONG
from synth import make_batch, tiny_config

SESSIONS = pd.bdate_range("2005-01-03", "2026-11-13")


# --------------------------------------------------------------------------- folds and leakage
def test_every_horizon_respects_purge_and_vault():
    cfg = F.default_folds()
    assert F.check_boundaries(SESSIONS, cfg) == []
    for name in [f"F{i}" for i in range(1, 10)]:
        for h in ALL:
            s = F.split_rows(name, SESSIONS, cfg, horizon=h)
            if len(s.train) and len(s.val):
                assert s.train.max() + h <= s.val.min() - F.E
            if len(s.val) and len(s.test):
                assert s.val.max() + h <= s.test.min() - F.E
            if len(s.test):
                assert SESSIONS[s.test.max() + h] < F.VAULT_START
            for split in ("train", "val"):
                lim = F.target_limits(name, SESSIONS, split, [h], cfg)[h]
                nxt = s.val if split == "train" else s.test
                if len(nxt):
                    assert lim <= nxt.min() - F.E


def test_long_layout_uses_test_year_plus_two():
    cfg = F.default_folds()
    s20 = F.split_rows("F4", SESSIONS, cfg, horizon=20)
    s252 = F.split_rows("F4", SESSIONS, cfg, horizon=252)
    assert SESSIONS[s20.test.min()].year == 2020 and SESSIONS[s252.test.min()].year == 2021
    assert SESSIONS[s252.val.max()].year == 2019                       # validation still the 2019 year
    # F9's long test year would be 2026 (the vault): it has none, and asking for it does not open the vault
    assert len(F.split_rows("F9", SESSIONS, cfg, horizon=252).test) == 0


def test_84_horizon_layout_tier_and_weight():
    """Q2 / D-41: 84 is a long horizon (long test year = validation year + 2), provisional tier, weight 0.75,
    purged per D-37 on every fold, and never a model-selection part."""
    from marketcast.horizons import LABEL, LOSS_WEIGHT, tier
    from marketcast.train.loop import _check_metric_parts

    assert 84 in LONG and 84 in ALL and LABEL[84] == "four months"
    assert tier(84) == "provisional" and tier(63) == "primary" and tier(126) == "outlook"
    assert LOSS_WEIGHT[63] > LOSS_WEIGHT[84] > LOSS_WEIGHT[126]
    cfg = F.default_folds()
    s84 = F.split_rows("F5", SESSIONS, cfg, horizon=84)
    assert SESSIONS[s84.test.min()].year == 2022 and SESSIONS[s84.val.max()].year == 2020
    for name in [f"F{i}" for i in range(1, 10)]:
        s = F.split_rows(name, SESSIONS, cfg, horizon=84)
        if len(s.train) and len(s.val):
            assert s.train.max() + 84 <= s.val.min() - F.E
        if len(s.test):
            assert SESSIONS[s.test.max() + 84] < F.VAULT_START
    with pytest.raises(ValueError):
        _check_metric_parts({"metric_parts": ["pinball_h84"]}, (84,))


def test_84_target_matches_hand_computation():
    from marketcast.targets.long_horizon import window_from_arrays

    h, n = 84, 3
    rng = np.random.default_rng(2)
    ell = 0.012 * rng.standard_normal((h, n))
    rv2 = np.abs(0.0002 * rng.standard_normal((h, n))) + 1e-5
    ell[5:12, 1] = np.nan                                             # 7 untraded days of 84: still >= 80 % covered
    sig = np.array([0.01, 0.02, 0.015])
    z, rv, okz, okr, n_exit = window_from_arrays(ell, rv2, np.zeros((h, n), bool), np.zeros((h, n), bool), sig, h)
    assert okz.tolist() == [True, True, True] and n_exit == 0
    assert z[0] == pytest.approx(ell[:, 0].sum() / (0.01 * math.sqrt(84)))
    assert z[1] == pytest.approx(np.nansum(ell[:, 1]) / (0.02 * math.sqrt(84)))
    assert rv[2] == pytest.approx(rv2[:, 2].sum())


def test_old_hybrid_config_keeps_its_parameter_layout():
    """Existing configs list horizon_heads explicitly, so adding 84 to horizons.LONG changes no trained model: the
    p5-hybrid layout (6 horizons) still loads strictly into a model built from the same list."""
    from marketcast.model.horizon_heads import HorizonHeads

    old = HorizonHeads(16, (1, 5, 20, 63, 126, 252))
    new = HorizonHeads(16, (1, 5, 20, 63, 126, 252))
    new.load_state_dict(old.state_dict(), strict=True)
    assert new.a0.shape[0] == 6
    wide = HorizonHeads(16, (1, 5, 20, 63, 84, 126, 252))
    with pytest.raises(RuntimeError):                                  # a different list cannot load silently
        wide.load_state_dict(old.state_dict(), strict=False)


def test_outlook_parts_refused_for_model_selection():
    from marketcast.train.loop import _check_metric_parts

    _check_metric_parts({"metric_parts": ["pinball_h20", "pinball_h63", "qlike_h63"]}, (20, 63))
    with pytest.raises(ValueError):
        _check_metric_parts({"metric_parts": ["pinball_h126"]}, (126,))


# --------------------------------------------------------------------------- long targets
def test_long_window_rule():
    from marketcast.targets.long_horizon import window_from_arrays

    h, n = 63, 4
    rng = np.random.default_rng(0)
    ell = 0.01 * rng.standard_normal((h, n))
    rv2 = np.full((h, n), 1e-4)
    stale = np.zeros((h, n), bool)
    jump = np.zeros((h, n), bool)
    ell[:10, 1] = np.nan                                              # col 1: 10 untraded days -> still >= 80 % covered
    ell[-6:, 2] = np.nan                                              # col 2: stopped trading before the end = exit
    jump[30, 3] = True                                                # col 3: unexplained jump inside the window
    sig = np.full(n, 0.01)
    z, rv, okz, okr, n_exit = window_from_arrays(ell, rv2, stale, jump, sig, h)
    assert okz.tolist() == [True, True, False, False] and n_exit == 1
    assert z[0] == pytest.approx(ell[:, 0].sum() / (0.01 * math.sqrt(h)))
    assert z[1] == pytest.approx(np.nansum(ell[:, 1]) / (0.01 * math.sqrt(h)))
    assert rv[0] == pytest.approx(1e-4 * h)


# --------------------------------------------------------------------------- hybrid heads
def _hybrid():
    torch.manual_seed(0)
    cfg = tiny_config("gen")
    cfg.node_noise_dim, cfg.head_style, cfg.long_context, cfg.horizon_heads = 4, "scale", True, list(ALL)
    from marketcast.model.marketcast import MarketCast
    from marketcast.targets.long_horizon import N_LONG

    m = MarketCast(cfg).eval()                                         # no dropout: deterministic comparisons
    b = make_batch()
    b.x_long = torch.randn(b.n_stock, N_LONG)
    return m, b


def test_untrained_hybrid_is_the_gaussian_baseline():
    from marketcast.model.horizon_heads import KNOTS

    m, b = _hybrid()
    out = m.horizon(m.encode(b), b)
    for h in ALL:
        q = out["q"][h]
        assert torch.all(q[:, 1:] > q[:, :-1])                         # monotone
        assert torch.allclose(q, torch.tensor(KNOTS).expand_as(q), atol=1e-5)   # standard-normal quantiles
    assert torch.allclose(out["rho"], torch.full_like(out["rho"], 0.3), atol=1e-6)
    # zero-initialised long context: the same states with or without the long-memory input
    h_with = m.encode(b)
    b.x_long = torch.zeros_like(b.x_long) + 5.0
    assert torch.allclose(h_with, m.encode(b), atol=1e-6)


def test_copula_correlation_and_marginals():
    from marketcast.model.horizon_heads import HorizonHeads

    hh = HorizonHeads(16, (63,), noise_dim=16, n_factors=8)
    y = torch.randn(30, 16)
    with torch.no_grad():
        hh.load[0].weight.normal_(0, 0.5)                              # stock-specific directions
        hh.rho[0].weight.normal_(0, 0.5)
    out = hh(y, torch.full((30,), math.log(0.01)))
    g = torch.Generator().manual_seed(1)
    x = hh.sample_joint(out, 63, torch.randn(20000, 16, generator=g), torch.randn(20000, 30, generator=g))
    c = np.corrcoef(x.detach().numpy().T)
    imp = float(hh.common_corr(out, 63))
    assert abs((c.sum() - 30) / (30 * 29) - imp) < 0.02                # simulated = sqrt(rho_i rho_j) cos(...)
    assert abs(float(x.std(0).mean()) - 1.0) < 0.03                    # untrained quantiles: unit marginals


def test_hybrid_loss_and_scoring_path():
    from marketcast.train import losses as LS

    m, b = _hybrid()
    n = b.n_stock
    b.targets["zL"] = torch.randn(n, len(ALL))
    b.targets["maskL"] = torch.ones(n, len(ALL), dtype=torch.bool)
    b.targets["rvL"] = (b.targets["sigma"] ** 2).unsqueeze(-1) * torch.tensor([float(h) for h in ALL])
    b.targets["rvL_mask"] = torch.ones(n, len(ALL), dtype=torch.bool)
    loss, parts = LS.horizon_loss(m.horizon(m.encode(b), b), b.targets, m.hheads, basket_size=8, n_baskets=2)
    assert torch.isfinite(loss) and "pinball_h63" in parts and "qlike_h252" in parts and "dqlike_h20" in parts
    loss.backward()
    assert m.hheads.q_head[3].weight.grad is not None


def test_ensemble_copula_coupling_keeps_ranks_and_marginal():
    from marketcast.model.horizon_heads import KNOTS, quantile_at_np

    rng = np.random.default_rng(0)
    zp = rng.standard_normal((400, 5)) * 3.0                           # path scenarios with the wrong scale
    q = np.tile(np.array(KNOTS) * 0.5, (5, 1))                         # direct head: N(0, 0.5^2)
    r = np.argsort(np.argsort(zp, axis=0), axis=0)
    x = quantile_at_np(q, stats.norm.ppf((r + 0.5) / 400))
    assert (np.argsort(x, axis=0) == np.argsort(zp, axis=0)).all()     # same scenario order (dependence kept)
    assert abs(x.std(0).mean() - 0.5) < 0.03                           # the direct head's marginal


# --------------------------------------------------------------------------- adaptive conformal
def test_aci_restores_coverage_without_lookahead():
    from marketcast.eval.conformal import aci_path

    rng = np.random.default_rng(0)
    # a forecast whose bands are too narrow from date 100 on (PIT piles up in the tails)
    pits = [rng.uniform(size=200) if t < 100 else stats.norm.cdf(rng.standard_normal(200) * 1.8) for t in range(600)]
    r = aci_path(pits, 0.8, lag=4, gamma=0.02)
    late_raw = np.mean([((p >= 0.1) & (p <= 0.9)).mean() for p in pits[300:]])
    assert late_raw < 0.62 and abs(r["aci"] - 0.8) < 0.06
    # the band on date t uses only misses resolved by then: changing the LAST dates leaves earlier levels alone
    r2 = aci_path(pits[:-50] + [np.full(200, 0.5)] * 50, 0.8, lag=4, gamma=0.02)
    assert r["a"][:551] == r2["a"][:551]


# --------------------------------------------------------------------------- swing calls
def test_swing_probabilities_and_withheld_calls():
    from marketcast.readout import swing as S

    row = pd.Series({"h": 20, "version": "absolute", "p_down": 0.1, "p_sideways": 0.25, "p_up": 0.65})
    bt = pd.DataFrame({"h": 20, "version": "absolute", "call": 2, "p_call": np.full(40, 0.65), "realised": [2] * 15 + [1] * 25})
    dec = S.decide(row, bt)
    assert not dec["issued"] and dec["call"] == "no clear swing"       # 15 of 40 right: below the bar
    bt["realised"] = [2] * 28 + [1] * 12
    dec = S.decide(row, bt)
    assert dec["issued"] and dec["call"] == "up" and dec["track_n"] == 40


def test_swing_sentence_passes_number_validator():
    from marketcast.explain.validate_numbers import validate
    from marketcast.readout import swing as S

    dec = {"call": "up", "class": 2, "p": 0.65, "track_n": 40, "track_hit_rate": 0.7, "issued": True}
    from marketcast.explain.evidence import DRIVERS

    label = DRIVERS[("METALS", "copper_dln21")][0]
    ev = [{"kind": "exposure", "name": label, "source": "PCOPPUSDM", "available_at": "2019-10-01",
           "beta": 0.62, "t": 3.1, "latest": 0.081, "push": 0.05},
          {"kind": "attribution", "name": "momentum", "value": 0.3, "share": 0.37, "direction": "up"}]
    s = S.template_sentence("Metals & Mining", 20, "absolute", dec, ev)
    ok, bad = validate(s, {"p": dec["p"], "n": dec["track_n"], "hit": dec["track_hit_rate"], "ev": [{k: v for k, v in e.items()
                                                                                                     if k != "available_at"} for e in ev]})
    assert ok, bad
    assert label in s
    for (_, _), (lab, _) in DRIVERS.items():                           # no driver label may smuggle in a number
        assert validate(lab, {})[0], lab


def test_sector_probabilities_sum_to_one():
    from marketcast.readout.swing import sector_probabilities

    class P:                                                           # a minimal panel
        dates = pd.bdate_range("2018-01-01", periods=400)

        def __init__(self):
            rng = np.random.default_rng(0)
            self.a = {"ell": 0.01 * rng.standard_normal((400, 6))}

        def __getitem__(self, k):
            return self.a[k]

    rng = np.random.default_rng(1)
    zh = {20: rng.standard_normal((64, 6)), 63: rng.standard_normal((64, 6))}
    pr = sector_probabilities(zh, np.full(6, 0.01), np.ones(6), np.array([0, 0, 0, 1, 1, 1]), P(), 350, np.arange(6))
    assert len(pr) == 8
    assert np.allclose(pr[["p_down", "p_sideways", "p_up"]].sum(1), 1.0)
    assert set(LONG) & set(pr["h"]) == {63}
