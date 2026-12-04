"""D-32 guards: the run must beat its untrained start, must not collapse, and side heads must not overfit. Data-free."""
import math

import numpy as np
import torch

from marketcast.train.guards import UNIFORM_TREND_CE, Watchdog, train_metric
from marketcast.train.loop import mean_offdiag_corr, realised_xcorr

TC = {"alpha_v": 1.0, "w_joint": 0.5, "w_rel": 1.0}


def _ev(metric, xcorr=0.3, real=0.25, cov=0.78, trend=1.05):
    return {"metric": metric, "xcorr": xcorr, "xcorr_real": real, "cov80": cov, "trend_ce": trend}


def test_skill_is_measured_against_the_untrained_start():
    w = Watchdog({"metric": 2.0}, "gen", TC)
    act = w.check(e := _ev(1.8))
    assert act["eligible"] and not act["flags"] and abs(e["skill"] - 0.1) < 1e-9


def test_collapsed_checkpoint_is_never_best():
    w = Watchdog({"metric": 2.0}, "gen", TC)
    act = w.check(_ev(1.5, xcorr=0.99, real=0.25))       # lowest loss, but every stock moves as one
    assert not act["eligible"] and "collapsed" in act["flags"]
    assert w.check(_ev(1.6, xcorr=0.45, real=0.25))["eligible"]


def test_run_without_skill_is_stopped():
    w = Watchdog({"metric": 2.0}, "gen", {**TC, "guard_stop_no_skill": 4})
    acts = [w.check(_ev(2.1)) for _ in range(4)]
    assert "no_skill" in acts[2]["flags"] and not acts[2]["stop"] and acts[3]["stop"]
    assert w.verdict(None)["verdict"].startswith("check:")


def test_overfitting_trend_head_is_frozen_once():
    w = Watchdog({"metric": 2.0}, "det", TC)
    assert not w.check(_ev(1.8, trend=UNIFORM_TREND_CE + 0.2))["freeze_trend"]
    assert w.check(_ev(1.8, trend=UNIFORM_TREND_CE + 0.3))["freeze_trend"]
    assert not w.check(_ev(1.8, trend=UNIFORM_TREND_CE + 0.3))["freeze_trend"]


def test_overfitting_flag_needs_falling_train_and_stale_val():
    w = Watchdog({"metric": 2.0}, "gen", TC)
    w.check(_ev(1.7), 1.70)
    w.check(_ev(1.72), 1.60)
    assert "overfitting" in w.check(_ev(1.75), 1.50)["flags"]


def test_state_round_trip_for_resume():
    w = Watchdog({"metric": 2.0}, "gen", TC)
    w.check(_ev(1.8, xcorr=0.99))
    w2 = Watchdog({"metric": 2.0}, "gen", TC)
    w2.load(w.state())
    assert w2.n_evals == 1 and "collapsed" in w2.flags and math.isclose(w2.best_skill, 0.1)


def test_train_metric_matches_validation_formula():
    p = {"crps_z": 0.6, "crps_v": 0.2, "energy": 0.8, "crps_rel": 0.5}
    assert math.isclose(train_metric(p, "gen", TC), 0.6 + 0.2 + 0.4 + 0.5)
    assert math.isclose(train_metric({"qlike_h1": 0.3, "qlike_h5": 0.2, "qlike_h20": 0.1}, "det", TC), 0.2)


def test_realised_xcorr_recovers_true_correlation():
    rng = np.random.default_rng(0)
    rho, d, t = 0.3, 64, 4000
    z = np.sqrt(rho) * rng.standard_normal((t, 1)) + np.sqrt(1 - rho) * rng.standard_normal((t, d))
    a, q = float(np.mean(d * z.mean(1) ** 2)), float(np.mean((z ** 2).mean(1)))
    assert abs(realised_xcorr(a, q, d) - rho) < 0.03
    assert abs(mean_offdiag_corr(torch.from_numpy(z).float()) - rho) < 0.03
