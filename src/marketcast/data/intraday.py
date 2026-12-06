"""Daily intraday summaries from Angel One 15-minute bars, aligned to the model panel (D-45).

    python -m marketcast intraday build      # -> DATA/features/intraday/{feats.npy, meta.json}

One value per (session, stock), computed from bars dated ON OR BEFORE the session (the decision is taken at its
close, like every panel input), then rolled over trailing sessions:

    rvi5, rvi22    ln(mean intraday realised variance over 5 / 22 sessions / sigma_t^2)  - intraday vol vs the EWMA
    gap_share22    overnight-gap variance / (gap + intraday) over 22 sessions             - news arriving off-hours
    down_share22   downside semivariance / intraday variance                              - asymmetry of the moves
    jump_share22   max(0, 1 - bipower / realised) over 22 sessions                         - jumps vs diffusion
    close_vol22    volume in the last hour (14:30-15:30) / day volume                     - closing-auction pressure
    cover22        share of the last 22 sessions with bars (stored; NOT a model input - it would leak survival)

Intraday history starts 2016-10-03 and delisted stocks are absent (survivorship), so every feature is OPTIONAL and
missingness is hidden from the model (intraday_chars): see its docstring for why and how.
Bars are not corporate-action adjusted, so an overnight gap larger than GAP_MAX (a split, a bonus) is dropped.
The raw bars are licensed for own use and never leave the data folder; only these derived summaries are used.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from marketcast import DATA, RAW
from marketcast.util import get_logger

log = get_logger("data.intraday")
BARS = RAW / "intraday_angel"
OUT = DATA / "features" / "intraday"
FEATS = ("rvi5", "rvi22", "gap_share22", "down_share22", "jump_share22", "close_vol22")
N_INTRA = len(FEATS) + 1
GAP_MAX = 0.25                       # |ln open / previous close| beyond this is treated as a corporate action
LAST_HOUR = pd.Timestamp("14:30").time()
MIN5, MIN22 = 3, 11                  # sessions with bars needed in each window


def day_stats(bars: pd.DataFrame) -> pd.DataFrame:
    """bars (ts naive IST, open, close, volume) of one stock -> one row per day: rvi, down, bv, gap, close_vol."""
    b = bars.sort_values("ts")
    day = pd.to_datetime(b.ts.dt.date)
    lo, lc = np.log(b.open.to_numpy(float)), np.log(b.close.to_numpy(float))
    first = day.ne(day.shift()).to_numpy()
    prev_c = np.r_[np.nan, lc[:-1]]
    r = np.where(first, lc - lo, lc - prev_c)                            # first bar: its own open -> close
    r_prev = np.where(first, np.nan, np.r_[np.nan, r[:-1]])
    vol = b.volume.to_numpy(float)
    late = (b.ts.dt.time >= LAST_HOUR).to_numpy()
    df = pd.DataFrame({"day": day.to_numpy(), "r2": r ** 2, "down": np.where(r < 0, r ** 2, 0.0),
                       "bv": np.abs(r) * np.abs(r_prev), "vol": vol, "vol_late": np.where(late, vol, 0.0)})
    g = df.groupby("day")
    s = pd.DataFrame({"rvi": g.r2.sum(), "down": g.down.sum(), "bv": np.pi / 2 * g.bv.sum(min_count=1).fillna(0.0)})
    tot = g.vol.sum()
    s["close_vol"] = np.where(tot > 0, g.vol_late.sum() / tot.where(tot > 0, 1.0), np.nan)
    gap = pd.Series(lo[first] - prev_c[first], index=day[first].to_numpy())
    gap = gap.where(gap.abs() <= GAP_MAX)
    s["gap"] = (gap ** 2).reindex(s.index).to_numpy()
    s.index.name = None
    return s


def rolling_features(stats: pd.DataFrame, dates: pd.DatetimeIndex, sigma: np.ndarray) -> np.ndarray:
    """Per-day stats -> [T, N_INTRA] on the panel's sessions; uses only rows <= t at row t."""
    s = stats.reindex(dates)
    have = s.rvi.notna() & (s.rvi > 0)
    s = s.where(have)
    cnt5 = have.rolling(5, min_periods=1).sum().to_numpy()
    cnt22 = have.rolling(22, min_periods=1).sum().to_numpy()
    sm = lambda col, w: s[col].rolling(w, min_periods=1).sum().to_numpy()     # noqa: E731  (NaN-skipping sum)
    rv5, rv22 = sm("rvi", 5), sm("rvi", 22)
    gap_ok = s.gap.notna() & have
    rv22_g = s.rvi.where(gap_ok).rolling(22, min_periods=1).sum().to_numpy()
    gap22 = s.gap.where(gap_ok).rolling(22, min_periods=1).sum().to_numpy()
    sig2 = np.where(np.isfinite(sigma) & (sigma > 0), sigma, np.nan) ** 2
    out = np.full((len(dates), N_INTRA), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[:, 0] = np.where(cnt5 >= MIN5, np.log(rv5 / np.maximum(cnt5, 1) / sig2), np.nan)
        ok = cnt22 >= MIN22
        out[:, 1] = np.where(ok, np.log(rv22 / np.maximum(cnt22, 1) / sig2), np.nan)
        out[:, 2] = np.where(ok & (gap_ok.rolling(22, min_periods=1).sum().to_numpy() >= MIN22), gap22 / (gap22 + rv22_g), np.nan)
        out[:, 3] = np.where(ok, sm("down", 22) / rv22, np.nan)
        out[:, 4] = np.where(ok, np.clip(1.0 - sm("bv", 22) / rv22, 0.0, 1.0), np.nan)
        cv = s.close_vol.rolling(22, min_periods=1).mean().to_numpy()
        out[:, 5] = np.where(ok, cv, np.nan)
    out[:, -1] = cnt22 / 22.0
    out[:, :-1][~np.isfinite(out[:, :-1])] = np.nan
    return out


def daily_proxy(rv2_win: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """[22, n] daily Garman-Klass variances (oldest first) and sigma_t [n] -> [n, 2] the rvi5 / rvi22 stand-ins."""
    import warnings

    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m5, m22 = np.nanmean(rv2_win[-5:], axis=0), np.nanmean(rv2_win, axis=0)
        sig2 = np.where(np.isfinite(sigma) & (sigma > 0), sigma, np.nan) ** 2
        return np.stack([np.log(m5 / sig2), np.log(m22 / sig2)], axis=1)


def intraday_chars(arr: np.ndarray, row: int, cols: np.ndarray, match: np.ndarray | None = None, era: bool = True) -> np.ndarray:
    """[T, K, N_INTRA] -> [n, N_INTRA] model inputs, built so that HAVING bars reveals nothing about a stock.

    Angel One has no delisted stocks, so per-stock availability would leak survival (in 2017 the 15 % of MC500
    members without bars are mostly later delistings). Therefore a stock without bars on this date copies the whole
    feature row of its nearest barred neighbour in `match` [n, m] (daily-data characteristics, ranked: the
    daily_proxy vol stand-ins, the 27 long-context columns, turnover), so no per-stock mask exists and its row is a
    real row consistent with its own daily history. The last column is a DATE-level flag (+0.5 inside the intraday era; -0.5 before it, all features 0).
    Measured check: reports/progress_log.md 2026-12-05 (classifier AUC for "has bars" from these inputs)."""
    from marketcast.train.q_data import rank_normalise

    n = len(cols)
    out = np.zeros((n, N_INTRA), dtype=np.float32)
    if not era:
        out[:, -1] = -0.5
        return out
    x = np.asarray(arr[row, cols], dtype=np.float64)
    have = (np.nan_to_num(x[:, -1], nan=0.0) >= 0.5) & np.isfinite(x[:, :-1]).all(axis=1)
    feats = np.where(have[:, None], x[:, :-1], np.nan)
    miss = np.where(~have)[0]
    donors = np.where(have)[0]
    if len(miss) and len(donors):
        # hot-deck: each stock without bars copies the WHOLE feature row of the barred stock whose daily
        # Garman-Klass vol (the same measure on both sides) is nearest, so its row is a real, internally
        # consistent row that also agrees with its own daily volatility; ties broken by the row-seeded rng
        rng = np.random.default_rng([45, int(row)])
        if match is not None:
            mz = np.nan_to_num(rank_normalise(np.asarray(match, dtype=np.float64)), nan=0.0)
            mz = mz + rng.uniform(-1e-4, 1e-4, mz.shape)
            pick = np.empty(len(miss), dtype=np.int64)
            for k in range(0, len(miss), 256):                  # nearest barred neighbour in daily-characteristic ranks
                dd = ((mz[miss[k:k + 256], None, :] - mz[None, donors, :]) ** 2).sum(-1)
                pick[k:k + 256] = donors[dd.argmin(axis=1)]
        else:
            pick = rng.choice(donors, size=len(miss))
        feats[miss] = feats[pick]
    out[:, :-1] = np.nan_to_num(rank_normalise(feats), nan=0.0)
    out[:, -1] = 0.5
    return out


ERA_START = pd.Timestamp("2016-11-03")        # 22 sessions after the first Angel One bar (2016-10-03)


class IntradayFeatures:
    def __init__(self, root: Path = OUT):
        meta = json.loads((root / "meta.json").read_text())
        self.keys = np.array(meta["keys"], dtype=str)
        self.dates = pd.DatetimeIndex(meta["dates"])
        self.arr = np.load(root / "feats.npy", mmap_mode="r")

    def aligned(self, panel) -> np.ndarray:
        n = len(panel.dates)
        if list(self.keys) != [str(k) for k in panel.keys] or n > len(self.dates) or not self.dates[:n].equals(panel.dates):
            raise ValueError("intraday features are out of date for this panel: rerun `python -m marketcast intraday build`")
        return self.arr[:n]                       # a panel cut at the vault (D-47) sees only its own rows


def build(panel=None) -> Path:
    from marketcast.targets.build import ModelPanel

    p = panel or ModelPanel()
    dates, keys = p.dates, [str(k) for k in p.keys]
    kidx = {k: i for i, k in enumerate(keys)}
    ell, sigma = p["ell"], p["sigma"]
    m = pd.read_parquet(BARS / "_token_map.parquet").dropna(subset=["token"])
    T, K = len(dates), len(keys)
    arr = np.full((T, K, N_INTRA), np.nan, dtype=np.float32)
    arr[..., -1] = 0.0
    done, cache = 0, {}
    for r in m.itertuples(index=False):
        j = kidx.get(str(r.key))
        f = BARS / f"tok_{r.token}.parquet"
        if j is None or not f.exists():
            continue
        if r.token not in cache:
            b = pd.read_parquet(f)
            b["ts"] = pd.to_datetime(b.ts)
            if b.ts.dt.tz is not None:
                b["ts"] = b.ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
            cache = {r.token: day_stats(b)}                              # tokens repeat only consecutively, if at all
        st = cache[r.token]
        traded = np.isfinite(np.asarray(ell[:, j], dtype=np.float64))
        st = st[st.index.isin(dates[traded])]                            # only sessions this key actually traded
        f_ = rolling_features(st, dates, np.asarray(sigma[:, j], dtype=np.float64))
        arr[:, j] = f_.astype(np.float32)
        done += 1
        if done % 200 == 0:
            log.info("intraday features: %d stocks", done)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "feats.npy", arr)
    (OUT / "meta.json").write_text(json.dumps({"keys": keys, "dates": [str(d.date()) for d in dates], "feats": list(FEATS) + ["cover22"],
                                               "source": "Angel One 15-minute bars (own use)"}))
    cov = arr[..., -1]
    yrs = pd.Series(np.nanmean(np.where(np.isfinite(ell) & (np.asarray(p["member500"], bool)), cov > 0.5, np.nan), axis=1), index=dates)
    log.info("intraday features: %d stocks; share of MC500 members with cover22 > 0.5 by year: %s", done,
             yrs.groupby(yrs.index.year).mean().round(2).to_dict())
    return OUT
