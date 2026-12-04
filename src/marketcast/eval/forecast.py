"""The forecast object every model and baseline emits, the realised "truth" it is scored against, and the
scorer (05 §4, §7). One scorer for everything is the point of MarketBench: a model cannot look good by
being scored differently.

FORECAST FORMS
    path form      ell [M, H, N] daily log returns and v [M, H, N] daily log realized vol  (MarketCast, B0, B1, B2)
    marginal form  zh {h: [M, N]} samples of the h-day scaled return and var_h {h: [N]} variance forecasts
                   (B5 LightGBM, the deterministic Phase 3 model: no day-by-day paths)
    A path forecast is converted to the marginal form inside the scorer, so both are scored identically.

SCORED QUANTITIES per (date, stock, horizon h in horizons.ALL = 1/5/20 and, D-37, 63/126/252)
    Z_{t,h} = sum_{k<=h} l_{t+k} / (sigma_hat_t sqrt(h))      -> fair CRPS, PIT, interval hits (50/80/90/95), VaR hits
    RV2_{t,h} = sum_{k<=h} RV2_{t+k}                           -> QLIKE against the ensemble-mean variance
    crps_rel                                                   -> CRPS of the stock's Z minus the same-scenario
                                                                  liquidity-weighted mean of the scored stocks
                                                                  (relative-to-market skill; joint forecasts only)
    plus per date: fair energy score and variogram score of the 50 most significant valid stocks (joint skill)
A short stock-horizon (h <= 20) is scored only if every day of the window is a valid target (no partial
windows). Long horizons use the rule of targets/long_horizon.py (the price change counts across circuit and stale
days; exits are not scored and counted in exit_share_h{h}, a survivorship note). `tier` is the confidence tier.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from marketcast.eval import metrics as MT
from marketcast.horizons import ALL, MAX_H, tier

HORIZONS = ALL
LEVELS = (0.5, 0.8, 0.9, 0.95)
BASKET = 50


@dataclass
class Forecast:
    model_id: str
    fold: str
    date: pd.Timestamp
    keys: np.ndarray                                   # [N] company keys (never tickers)
    ell: np.ndarray | None = None                      # [M, H, N] float32 sampled daily log returns
    v: np.ndarray | None = None                        # [M, H, N] float32 sampled daily log realized vol
    zh: dict[int, np.ndarray] | None = None            # marginal form: h -> [M, N]
    var_h: dict[int, np.ndarray] | None = None         # marginal form: h -> [N] forecast of sum RV2 over h days
    index_ell: dict[str, np.ndarray] = field(default_factory=dict)   # optional official-index paths [M, H]
    meta: dict = field(default_factory=dict)           # config hash, git commit, data snapshot hash, seeds


@dataclass
class Truth:
    """What actually happened after decision date t for the forecast's stocks."""
    ell: np.ndarray        # [H, N] realised daily log returns t+1..t+H (NaN = none)
    rv2: np.ndarray        # [H, N]
    mask: np.ndarray       # [H, N] bool: day is a valid target
    sigma: np.ndarray      # [N] sigma_hat_t
    weight: np.ndarray     # [N] liquidity weight (03 §6)
    heldout: np.ndarray    # [N] bool
    stale: np.ndarray | None = None     # [H, N] bool (long-horizon rule, D-37)
    jump: np.ndarray | None = None      # [H, N] bool unexplained jumps


def truth_for(panel, row: int, cols: np.ndarray, horizon: int = MAX_H) -> Truth:
    """Realised outcomes for decision row `row`. The only place evaluation code reads the future."""
    t_len = len(panel.dates)
    end = min(row + horizon, t_len - 1)
    n, got = len(cols), end - row

    def fut(name, fill, dtype):
        a = np.full((horizon, n), fill, dtype=dtype)
        if got > 0:
            a[:got] = np.asarray(panel[name][row + 1: end + 1][:, cols])
        return a

    w = np.sqrt(np.nan_to_num(np.asarray(panel["med_turn60"][row, cols], dtype=np.float64), nan=0.0))
    w = np.minimum(w / max(w.mean(), 1e-12), 5.0) if n else w
    return Truth(fut("ell", np.nan, np.float64), fut("rv2", np.nan, np.float64), fut("target_mask", False, bool),
                 np.asarray(panel["sigma"][row, cols], dtype=np.float64), w, np.asarray(panel.heldout[cols], dtype=bool),
                 fut("stale", False, bool), fut("jump_unexplained", False, bool))


def to_marginals(fc: Forecast, sigma: np.ndarray) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """(zh, var_h) for the standard horizons, from whichever form the forecast carries. A forecast may carry both
    (D-37 hybrid / long-horizon baselines): horizons covered by the paths come from the paths, and explicit
    marginals add or replace horizons."""
    if fc.ell is None:
        return dict(fc.zh or {}), dict(fc.var_h or {})
    cum = np.cumsum(fc.ell.astype(np.float64), axis=1)                       # [M, H, N]
    zh = {h: cum[:, h - 1] / (sigma[None, :] * np.sqrt(h)) for h in HORIZONS if h <= cum.shape[1]}
    zh.update(fc.zh or {})
    var_h = dict(fc.var_h or {})                                             # a model's own variance forecast wins
    if fc.v is not None:
        cv = np.cumsum(np.exp(2.0 * fc.v.astype(np.float64)), axis=1).mean(axis=0)     # ensemble-mean variance, [H, N]
        for h in HORIZONS:
            if h <= cv.shape[0] and h not in var_h:
                var_h[h] = cv[h - 1]
    return zh, var_h


def score_forecast(fc: Forecast, tr: Truth, rng: np.random.Generator | None = None) -> tuple[pd.DataFrame, dict]:
    """Per-(stock, horizon) score rows and a per-date dict of joint scores."""
    rng = rng or np.random.default_rng(0)
    zh, var_h = to_marginals(fc, tr.sigma)
    rows, joint = [], {}
    cum_ok = np.cumsum(~tr.mask, axis=0) == 0                                  # [H, N]: all days up to k are valid
    cum_ell = np.cumsum(np.nan_to_num(tr.ell), axis=0)
    cum_rv2 = np.cumsum(np.nan_to_num(tr.rv2), axis=0)
    for h in HORIZONS:
        if h > tr.ell.shape[0] or (h not in zh and h not in var_h):
            continue
        if h <= 20:
            ok = cum_ok[h - 1] & np.isfinite(tr.sigma)
            ok_rv = ok
            obs_all = cum_ell[h - 1] / (tr.sigma * np.sqrt(h))
            rv_all = cum_rv2[h - 1]
        else:                                                                  # D-37 long-horizon rule
            from marketcast.targets.long_horizon import window_from_arrays

            stale = tr.stale if tr.stale is not None else np.zeros_like(tr.mask)
            jump = tr.jump if tr.jump is not None else np.zeros_like(tr.mask)
            obs_all, rv_all, ok, ok_rv, n_exit = window_from_arrays(tr.ell, tr.rv2, stale, jump, tr.sigma, h)
            alive = int(np.isfinite(tr.sigma).sum())
            joint[f"exit_share_h{h}"] = float(n_exit / max(alive, 1))
        if not ok.any():
            continue
        df = pd.DataFrame({"key": fc.keys[ok], "h": h, "tier": tier(h), "weight": tr.weight[ok], "heldout": tr.heldout[ok]})
        obs = obs_all[ok]
        df["z_obs"] = obs
        if h in zh:
            x = np.asarray(zh[h], dtype=np.float64)[:, ok].T                   # [n, M] (member axis last for the metric library)
            df["crps"] = MT.crps_fair(x, obs)
            df["pit"] = MT.pit_values(x, obs, rng)
            for lv in LEVELS:
                lo, hi = np.quantile(x, [(1 - lv) / 2, 1 - (1 - lv) / 2], axis=1)
                df[f"in{int(lv * 100)}"] = (obs >= lo) & (obs <= hi)
            for q in (0.05, 0.01):                                             # VaR violation = outcome below the q-quantile
                df[f"hit{int(q * 100):02d}"] = obs < np.quantile(x, q, axis=1)
            df["spread"] = x.std(axis=1)
            df["abs_err_mean"] = np.abs(x.mean(axis=1) - obs)
            # D-37 relative-to-market skill: stock minus the same scenario's liquidity-weighted mean of scored stocks
            wn = tr.weight[ok] / max(float(tr.weight[ok].sum()), 1e-12)
            df["crps_rel"] = MT.crps_fair(x - (wn[:, None] * x).sum(0, keepdims=True), obs - float((wn * obs).sum()))
            # joint skill on the most significant valid names (same basket for every model on this date)
            top = np.argsort(-tr.weight[ok])[:BASKET]
            if len(top) >= 5 and x.shape[1] >= 2:
                xs = x[top].T                                                  # [M, D]
                joint[f"energy_h{h}"] = float(MT.energy_score_fair(xs, obs[top]))
                joint[f"variogram_h{h}"] = float(MT.variogram_score(xs, obs[top], p=0.5))
                joint[f"basket_n_h{h}"] = int(len(top))
        if h in var_h:
            vf = np.asarray(var_h[h], dtype=np.float64)[ok]
            rv = np.where(ok_rv[ok], rv_all[ok], np.nan)
            good = (vf > 0) & (rv > 0)
            df["qlike"] = np.where(good, MT.qlike(np.where(good, rv, 1.0), np.where(good, vf, 1.0)), np.nan)
            # log(realised / forecast): its mean is the forecast's LEVEL bias, which QLIKE alone cannot reveal
            # (workforce audit B3: is a QLIKE gap skill, or one model's systematic level error?)
            df["lvr"] = np.where(good, np.log(np.where(good, rv, 1.0) / np.where(good, vf, 1.0)), np.nan)
        rows.append(df)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(out):
        out.insert(0, "date", fc.date)
    return out, joint


def save_scores(model_id: str, fold: str, split: str, per_stock: list[pd.DataFrame], per_date: list[dict]) -> tuple:
    """reports/scores/<model>/<fold>_<split>.parquet (+ _dates.parquet). Idempotent: overwrites the same run."""
    from marketcast import REPORTS
    from marketcast.util import write_parquet

    d = REPORTS / "scores" / model_id
    a = write_parquet(pd.concat(per_stock, ignore_index=True) if per_stock else pd.DataFrame(), d / f"{fold}_{split}.parquet")
    b = write_parquet(pd.DataFrame(per_date), d / f"{fold}_{split}_dates.parquet")
    return a, b
