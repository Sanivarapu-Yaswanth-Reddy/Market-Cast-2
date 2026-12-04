"""Adaptive conformal calibration of forecast bands (decision D-37, 2026-11-29): regime-shift robustness.

WHY: news, policy shocks, crashes and technological or social shifts can make yesterday's well-calibrated bands
too narrow (or too wide) for a while. Adaptive conformal inference (ACI; Gibbs & Candes 2021) watches the
model's recent misses and moves the band level to restore the promised coverage over time, with no
distributional assumption. It needs only the PIT value of each scored outcome (eval/forecast.py stores it):

    the central (1 - a) band of a forecast contains the outcome  <=>  a / 2 <= PIT <= 1 - a / 2
    a_{t+1} = a_t + gamma (a_target - miss_t)         miss_t = share of stocks outside the band on date t

NO LOOK-AHEAD: a forecast of horizon h made on date t is resolved only at t + h, so the update on date t uses
the misses of decision dates <= t - h (in sessions; decision dates are scored every `every` sessions, so the
lag in scored dates is ceil(h / every)). Backtests apply this walk-forward exactly as it would run live.

OUTLOOK TIER (126 / 252 sessions) starts from a wider band (a_0 = a_target / 2) because one surprise there is
resolved only months later; the primary tier starts at the target.

Output: per horizon, raw coverage vs adaptive coverage for each target level, and the final band level (what
the live dashboard would use for the next forecast).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from marketcast.horizons import OUTLOOK

GAMMA = 0.01
LEVELS = (0.8, 0.9)


def aci_path(pit_by_date: list[np.ndarray], target: float, lag: int, gamma: float = GAMMA, a0: float | None = None) -> dict:
    """pit_by_date: list (date order) of PIT arrays, one per decision date. Returns
    {"raw": raw coverage, "aci": adaptive coverage, "a_final": last band level, "a": [a_t per date]}."""
    alpha = 1.0 - target
    a = alpha if a0 is None else a0
    hits_raw, hits_aci, path, misses = [], [], [], []
    for t, p in enumerate(pit_by_date):
        p = p[np.isfinite(p)]
        if t - lag >= 0 and t - lag < len(misses) and misses[t - lag] is not None:
            a = float(np.clip(a + gamma * (alpha - misses[t - lag]), 1e-4, 0.999))
        path.append(a)
        if not len(p):
            misses.append(None)
            continue
        inside_raw = (p >= alpha / 2) & (p <= 1 - alpha / 2)
        inside = (p >= a / 2) & (p <= 1 - a / 2)
        hits_raw.append(inside_raw.mean())
        hits_aci.append(inside.mean())
        misses.append(1.0 - float(inside.mean()))                  # resolved h sessions later (applied with the lag)
    return {"raw": float(np.mean(hits_raw)) if hits_raw else math.nan, "aci": float(np.mean(hits_aci)) if hits_aci else math.nan,
            "a_final": path[-1] if path else alpha, "a": path}


def calibrate(scores: pd.DataFrame, every: int = 5, gamma: float = GAMMA) -> pd.DataFrame:
    """Per (horizon, level): raw vs adaptive coverage from a score table with columns date, h, pit."""
    rows = []
    for h, g in scores.dropna(subset=["pit"]).groupby("h"):
        by_date = [d["pit"].to_numpy(float) for _, d in g.sort_values("date").groupby("date")]
        lag = max(1, math.ceil(int(h) / max(every, 1)))
        for lv in LEVELS:
            a0 = (1 - lv) / 2 if int(h) in OUTLOOK else None
            r = aci_path(by_date, lv, lag, gamma, a0)
            rows.append({"h": int(h), "level": lv, "dates": len(by_date), "lag_dates": lag, "raw_coverage": r["raw"],
                         "aci_coverage": r["aci"], "band_level_next": 1 - r["a_final"]})
    return pd.DataFrame(rows)


def main(model: str, fold: str, split: str = "val", every: int = 5, out: str | None = None) -> int:
    from marketcast import REPORTS
    from marketcast.util import md_table, write_text

    p = REPORTS / "scores" / model / f"{fold}_{split}.parquet"
    df = pd.read_parquet(p)
    tab = calibrate(df, every)
    txt = "\n".join([f"# Adaptive conformal calibration: {model} {fold} {split}", "",
                     f"Generated {pd.Timestamp.now().isoformat(timespec='seconds')} by `python -m marketcast eval calibrate`. "
                     "Coverage of the central band before (raw) and after walk-forward ACI (eval/conformal.py, lagged by the horizon).",
                     "", md_table(tab.round(4)), ""])
    path = REPORTS / (out or f"calibration_{model}_{fold}_{split}.md")
    write_text(txt, path)
    print(tab.round(4).to_string(index=False))
    return 0
