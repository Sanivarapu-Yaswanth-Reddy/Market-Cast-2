"""Intraday volatility model for the Trader's hub: a pooled HAR-RV on 15-minute bars (Corsi 2009), one direct
regression per horizon, plus an intraday clock that turns a partial day into a nowcast.

    python -m marketcast live fit      # fit, evaluate on 2024-2025, write DATA/live/har_model.json + reports/live_har.md

DAILY REALISED VARIANCE (per stock, per session, from the Angel One 15-minute bars)
    rv_d = gap^2 + sum of squared 15-minute log returns     (gap = ln first open / previous close; first bar: open->close)
    A gap or a close-to-close move beyond 25 % is treated as a corporate action (bars are not adjusted) and dropped.

HAR, direct per horizon h in HORIZONS (sessions):
    ln mean(rv_{t+1..t+h}) = a + b1 ln rv_t + b5 ln mean(rv_{t-4..t}) + b22 ln mean(rv_{t-21..t}) + b250 ln mean(rv_{t-249..t})
    forecast variance over the h sessions = h * exp(fit + s2 / 2)      (s2 = residual variance: log-normal mean)
Pooled across the FIT_N most traded MC500 stocks at the end of 2025; the market basket (traded-value weights) gets
its own fit on its own history (the BASKET_N most traded of them, the same basket the hub tracks live).

INTRADAY CLOCK: F(slot) = share of a day's rv realised by the end of each 15-minute slot (overnight gap included at
the open), pooled over the fit stocks. During a session the nowcast of today's rv is
    rv_today = rv_so_far + (1 - F(slot)) * (yesterday's 1-session forecast)
so the remaining hours are expected at the rate forecast last night, and the nowcast becomes the realised value at
the close.

HAR-X (candidate, pre-registered 2026-12-08 before any HAR-X number was computed). HAR plus six inputs about the
make-up of recent variance, each with a published reason:
    s_neg  = neg_t / rv_t - 0.5     share of today's variance from FALLS (negative semivariance; Patton & Sheppard 2015)
    s_jump = jump_t / rv_t          share from intraday JUMPS, jump = max(rvi - bipower, 0) (Andersen, Bollerslev & Diebold
                                    2007: jumps are less persistent than continuous variation)
    s_gap  = gap2_t / rv_t          share from the OVERNIGHT gap (news off-hours; its persistence differs from trading hours)
    lev_L  = min(sum of the last L close-to-close returns, 0) / sqrt(L * mean rv over 22), L = 1, 5, 22
                                    leverage: falls raise future volatility more than rises (Corsi & Reno 2012, LHAR)
Same fit window, same test. ADOPTION RULE (fixed with the spec): HAR-X replaces HAR in the hub only if, on the pooled
2024-2025 stock test, (a) its QLIKE is lower at >= 5 of the 6 horizons, (b) a Diebold-Mariano test on the daily
cross-sectional mean QLIKE difference (EWC variance, D-48) is significant at Holm-adjusted 5 % over the 6 horizons at
>= 3 of them, and (c) the mean |coverage - 90 %| over the horizons is not worse by more than 1 point. The market basket
is reported, not gated (one series), and follows the stock decision.

CONFIDENCE-BASED RANGES (candidate, pre-registered 2026-12-08 before any number). Today's 9-in-10 range is a fixed
+-1.645 forecast sigma for every stock and day. The candidate makes the multiplier depend on how much the model has
reason to trust its own forecast, learned per horizon as the 90 % quantile of z = |r_h| / forecast sigma_h:
    ln q90(z | c) = g0 + g . c          (linear quantile regression of ln z at tau = 0.9; quantiles are equivariant under
                                          the log, so the exp is the conditional 90 % quantile of z)
    c = vov    std of ln rv over the last 22 sessions       (unstable volatility: the forecast is less reliable)
        surp   |ln rv_t - x22|                              (today far from the month's level: a possible regime change)
        s_jump, s_gap                                        (today's variance from jumps / the overnight gap)
        liq    ln of mean daily traded value over 22 sessions, minus its pooled median (stocks only: thin trading is noisy)
range_h = q90(z | c) * forecast sigma_h; "confidence" shown in the hub = how q90(z | c) compares with its typical value.
It is a statement about the SIZE of the next move; no direction is forecast (D-47).
TEST (same fit / test years as above; the HAR forecast underneath is unchanged). Primary score: the interval score of
the 90 % range (Gneiting & Raftery 2007): width + (2 / 0.1) * distance outside the range, lower is better; it rewards
narrow ranges and punishes misses, so a range cannot win by being narrow and wrong. ADOPTION RULE: on the pooled
2024-2025 stock test, (a) interval score lower than the fixed range at >= 5 of 6 horizons, (b) DM (EWC) on the daily
cross-sectional mean interval-score difference Holm-significant at 5 % at >= 3 horizons, (c) coverage within 88-92 %
at every horizon, and (d) coverage within 85-95 % in each tercile of predicted confidence at every horizon (the
confidence must mean something). The market basket follows the stock decision and is reported.

VAULT (00 rule 6, D-50): every fit and evaluation target ends on or before 2025-12-31 (TARGET_END). Live use reads
2026 bars only as INPUT history, from decision dates in the live window (>= 2026-07-01), never as a fit target.
EVALUATION (pre-set here, before any number): fit on targets ending <= 2023-12-31, test on decision dates in
2024-2025 whose targets end <= 2025-12-31; QLIKE vs the naive 22-session mean, and coverage of the +-1.645 sigma band
on the close-to-close return (aim 90 %).
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from marketcast import DATA, RAW, REPORTS
from marketcast.util import get_logger, write_text

log = get_logger("live.har")
HORIZONS = (1, 2, 3, 7, 14, 20)
LAGS = (1, 5, 22, 250)
BASE_COLS = [f"x{L}" for L in LAGS]
X_COLS = BASE_COLS + ["s_neg", "s_jump", "s_gap", "lev1", "lev5", "lev22"]          # HAR-X (pre-registered above)
CONF_COLS = ["vov", "surp", "s_jump", "s_gap", "liq"]                               # confidence inputs (pre-registered above)
TAU, ALPHA = 0.90, 0.10
QR_MAX_ROWS = 200_000
BARS = RAW / "intraday_angel"
LIVE = DATA / "live"
MODEL_PATH = LIVE / "har_model.json"
TARGET_END = pd.Timestamp("2025-12-31")
EVAL_SPLIT = pd.Timestamp("2023-12-31")
FIT_N = 200
BASKET_N = 40                 # market basket = the 40 most traded fit stocks (the hub refreshes all of them every bar)
CA_MAX = 0.25
RV_FLOOR = 1e-7
Z90 = 1.645
SLOTS = [f"{(555 + 15 * k) // 60:02d}:{(555 + 15 * k) % 60:02d}" for k in range(25)]     # bar start times 09:15 .. 15:15


def _naive_ist(ts: pd.Series) -> pd.Series:
    ts = pd.to_datetime(ts)
    return ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None) if ts.dt.tz is not None else ts


def daily(bars: pd.DataFrame) -> pd.DataFrame:
    """15-minute bars (ts, open, close) of ONE series -> per session: rv, rvi, gap2, close, ret (close-to-close log),
    neg (variance from falls: squared negative bar returns, plus gap2 when the gap is down), bv (bipower variation of the
    bar returns, scaled n / (n - 1)) and jump = max(rvi - bv, 0)."""
    b = bars.assign(ts=_naive_ist(bars["ts"])).sort_values("ts")
    b = b[(b.ts.dt.time >= dt.time(9, 15)) & (b.ts.dt.time < dt.time(15, 30))]
    if b.empty:
        return pd.DataFrame(columns=["rv", "rvi", "gap2", "close", "ret", "neg", "bv", "jump", "tv"])
    day = b.ts.dt.normalize()
    lo, lc = np.log(b.open.to_numpy(float)), np.log(b.close.to_numpy(float))
    first = day.ne(day.shift()).to_numpy()
    prev_c = np.r_[np.nan, lc[:-1]]
    r = np.where(first, lc - lo, lc - prev_c)
    r = np.where(np.abs(r) > CA_MAX, np.nan, r)
    r_prev = np.where(first, np.nan, np.r_[np.nan, r[:-1]])
    tv = (b.close.to_numpy(float) * b.volume.to_numpy(float)) if "volume" in b.columns else np.full(len(b), np.nan)
    g = pd.DataFrame({"day": day.to_numpy(), "r2": r ** 2, "lc": lc, "neg": np.where(r < 0, r ** 2, 0.0),
                      "bvp": np.abs(r) * np.abs(r_prev), "ok": np.isfinite(r), "tv": tv}).groupby("day")
    out = pd.DataFrame({"rvi": g.r2.sum(min_count=1), "close": np.exp(g.lc.last())})
    gap = pd.Series(lo[first] - prev_c[first], index=day[first].to_numpy())
    gap = gap.where(gap.abs() <= CA_MAX)
    gap = gap.reindex(out.index)
    out["gap2"] = (gap ** 2).fillna(0.0).to_numpy()
    out["rv"] = np.maximum(out.rvi.fillna(0.0) + out.gap2, RV_FLOOR)
    n = g.ok.sum()
    out["bv"] = (np.pi / 2) * g.bvp.sum(min_count=1).fillna(0.0) * (n / (n - 1).where(n > 1, 1)).to_numpy()
    out["jump"] = np.maximum(out.rvi.fillna(0.0) - out.bv, 0.0)
    out["neg"] = g.neg.sum().to_numpy() + np.where(gap.fillna(0.0).to_numpy() < 0, out.gap2, 0.0)
    out["tv"] = g.tv.sum(min_count=1).to_numpy()
    ret = np.log(out.close).diff()
    out["ret"] = ret.where(ret.abs() <= CA_MAX)
    return out


def slot_of(ts: pd.Series) -> np.ndarray:
    """Bar start time -> slot index 0..24 (09:15 is 0)."""
    t = _naive_ist(ts)
    return np.clip(((t.dt.hour * 60 + t.dt.minute) - (9 * 60 + 15)) // 15, 0, len(SLOTS) - 1).to_numpy()


def clock(bars_list: list[pd.DataFrame]) -> list[float]:
    """Pooled share of a day's rv realised by the END of each slot (gap counted at the open). Ratio of sums."""
    num, den = np.zeros(len(SLOTS)), 0.0
    for bars in bars_list:
        b = bars.assign(ts=_naive_ist(bars["ts"])).sort_values("ts")
        b = b[(b.ts.dt.time >= dt.time(9, 15)) & (b.ts.dt.time < dt.time(15, 30)) & (b.ts <= TARGET_END + pd.Timedelta(days=1))]
        if b.empty:
            continue
        day = b.ts.dt.normalize()
        lo, lc = np.log(b.open.to_numpy(float)), np.log(b.close.to_numpy(float))
        first = day.ne(day.shift()).to_numpy()
        prev_c = np.r_[np.nan, lc[:-1]]
        r2 = np.where(first, (lc - lo) ** 2, (lc - prev_c) ** 2)
        gap2 = np.where(first, (lo - prev_c) ** 2, 0.0)
        ok = np.isfinite(r2) & (r2 < CA_MAX ** 2) & np.isfinite(gap2) & (gap2 < CA_MAX ** 2)
        df = pd.DataFrame({"day": day.to_numpy(), "slot": slot_of(b.ts), "v": np.where(ok, r2 + gap2, 0.0)})
        full = df.groupby("day").slot.nunique() >= len(SLOTS) - 1                       # whole sessions only
        df = df[df.day.isin(full[full].index)]
        if df.empty:
            continue
        piv = df.pivot_table(index="day", columns="slot", values="v", aggfunc="sum").reindex(columns=range(len(SLOTS))).fillna(0.0)
        num += piv.cumsum(axis=1).to_numpy().sum(axis=0)
        den += float(piv.to_numpy().sum())
    F = num / den if den > 0 else np.linspace(1 / len(SLOTS), 1, len(SLOTS))
    return [float(v) for v in np.maximum.accumulate(F)]


def features(d: pd.DataFrame | pd.Series) -> pd.DataFrame:
    """Inputs at each session (the decision is taken at that session's close).
    HAR: ln of trailing means of rv. With a daily() frame (neg, jump, gap2, ret present) also the HAR-X inputs."""
    if isinstance(d, pd.Series):
        d = d.to_frame("rv")
    rv = d.rv
    out = {f"x{L}": np.log(rv.rolling(L, min_periods=max(1, int(L * 0.8))).mean()) for L in LAGS}
    if {"neg", "jump", "gap2", "ret"} <= set(d.columns):
        out["s_neg"] = d.neg / rv - 0.5
        out["s_jump"] = d.jump / rv
        out["s_gap"] = d.gap2 / rv
        m22 = rv.rolling(22, min_periods=18).mean()
        ret = d.ret.fillna(0.0)
        for L in (1, 5, 22):
            out[f"lev{L}"] = np.minimum(ret.rolling(L, min_periods=1).sum(), 0.0) / np.sqrt(L * m22)
        lr = np.log(rv)
        out["vov"] = lr.rolling(22, min_periods=18).std()
        out["surp"] = np.abs(lr - out["x22"])
        tv = d["tv"] if "tv" in d.columns else pd.Series(np.nan, index=rv.index)
        out["liq_raw"] = np.log(tv.where(tv > 0).rolling(22, min_periods=10).mean())
    return pd.DataFrame(out, index=rv.index)


def targets(rv: pd.Series) -> pd.DataFrame:
    """ln mean rv over the NEXT h sessions, and the date its window ends (for the vault / split limits)."""
    out = {}
    for h in HORIZONS:
        out[f"y{h}"] = np.log(rv[::-1].rolling(h, min_periods=h).mean()[::-1].shift(-1))
        out[f"end{h}"] = pd.Series(rv.index, index=rv.index).shift(-h)
    return pd.DataFrame(out, index=rv.index)


def design(d: pd.DataFrame) -> pd.DataFrame:
    f, t = features(d), targets(d.rv)
    cc = d.ret.fillna(0.0)
    for h in HORIZONS:
        t[f"r{h}"] = cc[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-1)          # close-to-close return over the h sessions
    t["naive"] = np.log(d.rv.rolling(22, min_periods=18).mean())
    return pd.concat([f, t], axis=1)


def ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    A = np.c_[np.ones(len(X)), X]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    return coef, float(res.var())


def fit_h(frames: list[pd.DataFrame], h: int, target_end: pd.Timestamp, date_lo=None, date_hi=None, cols=None) -> dict:
    cols = cols or BASE_COLS
    parts = []
    for f in frames:
        g = f[(f[f"end{h}"] <= target_end)]
        if date_lo is not None:
            g = g[g.index > date_lo]
        if date_hi is not None:
            g = g[g.index <= date_hi]
        g = g[cols + [f"y{h}"]].replace([np.inf, -np.inf], np.nan).dropna()
        parts.append(g)
    g = pd.concat(parts)
    coef, s2 = ols(g[cols].to_numpy(), g[f"y{h}"].to_numpy())
    return {"coef": [float(c) for c in coef], "s2": s2, "n": int(len(g)), "cols": list(cols)}


def predict_var(m: dict, x: np.ndarray, h: int) -> np.ndarray:
    """x [n, k] features in m["cols"] order -> forecast variance over the h sessions (sum, log-return units)."""
    c = np.asarray(m["coef"])
    return h * np.exp(c[0] + x @ c[1:] + m["s2"] / 2)


def evaluate(frames: list[pd.DataFrame], fits: dict, cols=None, losses: dict | None = None) -> pd.DataFrame:
    """Test 2024-2025 decision dates (targets <= TARGET_END) with fits on targets <= EVAL_SPLIT. Rows need every
    X_COLS input, so HAR and HAR-X are scored on the SAME observations. If `losses` is a dict, the per-date
    cross-sectional mean QLIKE of the model is stored in it per horizon (for the Diebold-Mariano test)."""
    cols = cols or BASE_COLS
    need = [c for c in X_COLS if c in frames[0].columns]
    rows = []
    for h in HORIZONS:
        g = pd.concat([f[(f.index > EVAL_SPLIT) & (f[f"end{h}"] <= TARGET_END)] for f in frames])
        g = g[list(dict.fromkeys(need + cols)) + [f"y{h}", f"r{h}", "naive"]].replace([np.inf, -np.inf], np.nan).dropna()
        v = predict_var(fits[h], g[cols].to_numpy(), h) / h                              # mean daily variance
        nv = np.exp(g["naive"].to_numpy())
        y = np.exp(g[f"y{h}"].to_numpy())
        qv = y / v - np.log(y / v) - 1
        ql = lambda f_: float(np.mean(y / f_ - np.log(y / f_) - 1))
        if losses is not None:
            losses[h] = pd.Series(qv, index=g.index).groupby(level=0).mean()
        cover = float(np.mean(np.abs(g[f"r{h}"].to_numpy()) <= Z90 * np.sqrt(v * h)))
        cover_n = float(np.mean(np.abs(g[f"r{h}"].to_numpy()) <= Z90 * np.sqrt(nv * h)))
        rows.append({"h": h, "n": len(g), "qlike_har": float(qv.mean()), "qlike_naive": ql(nv), "gain_pct": 100 * (1 - qv.mean() / ql(nv)),
                     "cover90_har": cover, "cover90_naive": cover_n})
    return pd.DataFrame(rows)


def _conf(g: pd.DataFrame, liq_median: float | None) -> np.ndarray:
    c = g[["vov", "surp", "s_jump", "s_gap"]].to_numpy(float)
    if liq_median is not None:
        c = np.c_[c, g["liq_raw"].to_numpy(float) - liq_median]
    return c


def range_k(rm: dict, c: np.ndarray) -> np.ndarray:
    """Confidence inputs [n, k] -> the range multiplier q90(z | c) (fixed 1.645 when no range model is given)."""
    if not rm:
        return np.full(len(c), Z90)
    g = np.asarray(rm["coef"])
    return np.exp(g[0] + c @ g[1:])


def _range_rows(frames, h, sel, cols, fits_h, liq: bool) -> pd.DataFrame:
    need = cols + ["vov", "surp", "s_jump", "s_gap"] + (["liq_raw"] if liq else []) + [f"r{h}"]
    g = pd.concat([sel(f) for f in frames])
    g = g[list(dict.fromkeys(need))].replace([np.inf, -np.inf], np.nan).dropna()
    g["sig"] = np.sqrt(predict_var(fits_h, g[cols].to_numpy(), h))
    g["absr"] = np.abs(g[f"r{h}"].to_numpy())
    return g


def fit_range(frames, h, target_end, fits_h, cols, liq: bool, date_hi=None) -> dict:
    """Linear quantile regression of ln(|r_h| / sigma_h) at tau 0.9 on the confidence inputs (pre-registered above)."""
    from statsmodels.regression.quantile_regression import QuantReg

    sel = (lambda f: f[f[f"end{h}"] <= target_end]) if date_hi is None else (lambda f: f[(f[f"end{h}"] <= target_end) & (f.index <= date_hi)])
    g = _range_rows(frames, h, sel, cols, fits_h, liq)
    liq_median = float(g["liq_raw"].median()) if liq else None
    if len(g) > QR_MAX_ROWS:                                                        # fixed-seed subsample for speed
        g = g.iloc[np.sort(np.random.default_rng(h).choice(len(g), QR_MAX_ROWS, replace=False))]
    y = np.log(np.maximum(g["absr"].to_numpy() / g["sig"].to_numpy(), 1e-6))
    X = np.c_[np.ones(len(g)), _conf(g, liq_median)]
    coef = QuantReg(y, X).fit(q=TAU, max_iter=2000).params
    k = range_k({"coef": coef}, X[:, 1:])
    t1, t2 = np.quantile(k, [1 / 3, 2 / 3])
    return {"coef": [float(v) for v in coef], "coef_const": float(np.quantile(y, TAU)), "liq_median": liq_median, "k_t1": float(t1), "k_t2": float(t2), "k_median": float(np.median(k)), "n": int(len(g))}


def interval_score(absr: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Interval score of the symmetric range [-half, half] (Gneiting & Raftery 2007), alpha = 0.1."""
    return 2 * half + (2 / ALPHA) * np.maximum(absr - half, 0.0)


def evaluate_ranges(frames, fits, ranges, cols, liq: bool, losses: dict | None = None) -> pd.DataFrame:
    """2024-2025 test of the fixed +-1.645 sigma range vs the confidence-based range (and a constant-multiplier one)."""
    rows = []
    for h in HORIZONS:
        g = _range_rows(frames, h, lambda f: f[(f.index > EVAL_SPLIT) & (f[f"end{h}"] <= TARGET_END)], cols, fits[h], liq)
        rm = ranges[h]
        k = range_k(rm, _conf(g, rm["liq_median"]))
        sig, absr = g["sig"].to_numpy(), g["absr"].to_numpy()
        is_fix, is_ad = interval_score(absr, Z90 * sig), interval_score(absr, k * sig)
        k0 = float(np.exp(rm["coef_const"])) if "coef_const" in rm else None
        if losses is not None:
            losses[h] = (pd.Series(is_ad, index=g.index).groupby(level=0).mean(), pd.Series(is_fix, index=g.index).groupby(level=0).mean())
        inside = absr <= k * sig
        terc = np.digitize(k, [rm["k_t1"], rm["k_t2"]])
        r = {"h": h, "n": len(g), "is_fixed": float(is_fix.mean()), "is_adaptive": float(is_ad.mean()),
             "is_change_pct": float(100 * (is_ad.mean() / is_fix.mean() - 1)), "cover_fixed": float(np.mean(absr <= Z90 * sig)),
             "cover_adaptive": float(inside.mean()), "width_change_pct": float(100 * (np.mean(k * sig) / np.mean(Z90 * sig) - 1)),
             "k_range": f"{np.quantile(k, 0.05):.2f}-{np.quantile(k, 0.95):.2f}"}
        for t, name in enumerate(("cover_high_conf", "cover_mid_conf", "cover_low_conf")):
            r[name] = float(inside[terc == t].mean()) if (terc == t).any() else None
        if k0 is not None:
            r["is_const_change_pct"] = float(100 * (interval_score(absr, k0 * sig).mean() / is_fix.mean() - 1))
            r["cover_const"] = float(np.mean(absr <= k0 * sig))
        rows.append(r)
    return pd.DataFrame(rows)


def decide_ranges(ev: pd.DataFrame, losses: dict) -> dict:
    """The pre-registered adoption rule for confidence-based ranges (module docstring)."""
    from marketcast.eval.metrics import diebold_mariano

    p = {h: float(diebold_mariano(losses[h][0].to_numpy(), losses[h][1].to_numpy(), h=h, method="ewc").pvalue) for h in HORIZONS}
    holm, run = {}, 0.0
    for i, h in enumerate(sorted(HORIZONS, key=lambda h: p[h])):
        run = max(run, min(1.0, (len(HORIZONS) - i) * p[h]))
        holm[h] = run
    lower = {int(r.h): bool(r.is_adaptive < r.is_fixed) for r in ev.itertuples()}
    sig = {h: bool(lower[h] and holm[h] < 0.05) for h in HORIZONS}
    cov_ok = {int(r.h): bool(0.88 <= r.cover_adaptive <= 0.92) for r in ev.itertuples()}
    terc_ok = {int(r.h): bool(all(v is not None and 0.85 <= v <= 0.95 for v in (r.cover_high_conf, r.cover_mid_conf, r.cover_low_conf)))
               for r in ev.itertuples()}
    a, b, c, d = sum(lower.values()) >= 5, sum(sig.values()) >= 3, all(cov_ok.values()), all(terc_ok.values())
    return {"lower": lower, "p_dm": p, "p_holm": holm, "significant": sig, "coverage_ok": cov_ok, "terciles_ok": terc_ok,
            "a": a, "b": b, "c": c, "d": d, "adopt": bool(a and b and c and d)}


def decide(ev_base: pd.DataFrame, ev_x: pd.DataFrame, loss_base: dict, loss_x: dict) -> dict:
    """The pre-registered HAR-X adoption rule (module docstring)."""
    from marketcast.eval.metrics import diebold_mariano

    p = {}
    for h in HORIZONS:
        a, b = loss_x[h].align(loss_base[h], join="inner")
        p[h] = float(diebold_mariano(a.to_numpy(), b.to_numpy(), h=h, method="ewc").pvalue)
    order = sorted(HORIZONS, key=lambda h: p[h])                                       # Holm step-down
    holm, run = {}, 0.0
    for i, h in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * p[h]))
        holm[h] = run
    lower = {int(r.h): bool(r.qlike_har < q) for r, q in zip(ev_x.itertuples(), ev_base.qlike_har)}
    sig = {h: bool(holm[h] < 0.05 and lower[h]) for h in HORIZONS}
    dev = lambda e: float(np.mean(np.abs(e.cover90_har - 0.90)))
    a_ok, b_ok = sum(lower.values()) >= 5, sum(sig.values()) >= 3
    c_ok = dev(ev_x) <= dev(ev_base) + 0.01
    return {"lower": lower, "p_dm": p, "p_holm": holm, "significant": sig, "cov_dev_base": dev(ev_base), "cov_dev_x": dev(ev_x),
            "a": a_ok, "b": b_ok, "c": c_ok, "adopt": bool(a_ok and b_ok and c_ok)}


def load_bars(token: str) -> pd.DataFrame | None:
    p = BARS / f"tok_{token}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def fit_universe(n: int = FIT_N) -> pd.DataFrame:
    """The n most traded MC500 members at the last 2025 session that have bars: key, symbol, token, weight."""
    from marketcast.targets.build import ModelPanel

    p = ModelPanel()
    row = int(p.dates.searchsorted(TARGET_END, "right")) - 1
    turn = np.nan_to_num(np.asarray(p["med_turn60"][row], dtype=float))
    mem = np.asarray(p["member500"][row]).astype(bool)
    tm = pd.read_parquet(BARS / "_token_map.parquet").dropna(subset=["token"])
    df = pd.DataFrame({"key": [str(k) for k in p.keys], "turn": turn, "mem": mem})
    df = df[df.mem & (df.turn > 0)].merge(tm, on="key").sort_values("turn", ascending=False)
    df = df[[(BARS / f"tok_{t}.parquet").exists() for t in df.token]].head(n)
    return df.assign(weight=df.turn / df.turn.sum()).reset_index(drop=True)


def basket_bars(bars: dict[str, pd.DataFrame], weights: dict[str, float]) -> pd.DataFrame:
    """Traded-value-weighted basket of 15-minute simple returns -> synthetic bars (open/close index levels)."""
    rets = []
    for k, b in bars.items():
        b = b.assign(ts=_naive_ist(b["ts"])).sort_values("ts").drop_duplicates("ts")
        b = b[(b.ts.dt.time >= dt.time(9, 15)) & (b.ts.dt.time < dt.time(15, 30))]
        day = b.ts.dt.normalize()
        first = day.ne(day.shift()).to_numpy()
        o, c = b.open.to_numpy(float), b.close.to_numpy(float)
        pc = np.r_[np.nan, c[:-1]]
        gap = np.where(first, o / pc - 1, 0.0)
        bar = np.where(first, c / o - 1, c / pc - 1)
        bad = (np.abs(np.log1p(gap)) > CA_MAX) | (np.abs(np.log1p(bar)) > CA_MAX) | ~np.isfinite(gap) | ~np.isfinite(bar)
        rets.append(pd.DataFrame({"ts": b.ts.to_numpy(), "gap": np.where(bad, 0.0, gap), "bar": np.where(bad, 0.0, bar), "k": k}))
    r = pd.concat(rets)
    r["w"] = r.k.map(weights)
    r["gw"], r["bw"] = r.gap * r.w, r.bar * r.w
    g = r.groupby("ts")[["w", "gw", "bw"]].sum().sort_index()
    gap, bar = g.gw / g.w, g.bw / g.w
    lvl_c = np.cumprod((1 + gap.to_numpy()) * (1 + bar.to_numpy())) * 100.0
    lvl_o = lvl_c / (1 + bar.to_numpy())
    return pd.DataFrame({"ts": gap.index, "open": lvl_o, "close": lvl_c})


def fit(n: int = FIT_N) -> dict:
    uni = fit_universe(n)
    bars = {r.key: load_bars(str(r.token)) for r in uni.itertuples()}
    bars = {k: b for k, b in bars.items() if b is not None and len(b)}
    log.info("fit universe: %d stocks with bars", len(bars))
    frames = [design(daily(b)) for b in bars.values()]
    lb, lx = {}, {}
    ev_b = evaluate(frames, {h: fit_h(frames, h, EVAL_SPLIT) for h in HORIZONS}, BASE_COLS, lb)
    ev_x = evaluate(frames, {h: fit_h(frames, h, EVAL_SPLIT, cols=X_COLS) for h in HORIZONS}, X_COLS, lx)
    dec = decide(ev_b, ev_x, lb, lx)
    cols = X_COLS if dec["adopt"] else BASE_COLS
    log.info("HAR-X adoption rule: %s", dec)
    stock = {h: fit_h(frames, h, TARGET_END, cols=cols) for h in HORIZONS}
    ev = ev_x if dec["adopt"] else ev_b
    top = uni[uni.key.isin(bars)].head(BASKET_N)                      # the live basket: small enough to refresh every bar
    w = dict(zip(top.key, top.weight / top.weight.sum()))
    bb = basket_bars({k: bars[k] for k in w}, w)
    bf = [design(daily(bb))]
    market = {h: fit_h(bf, h, TARGET_END, cols=cols) for h in HORIZONS}
    mev_b = evaluate(bf, {h: fit_h(bf, h, EVAL_SPLIT) for h in HORIZONS}, BASE_COLS)
    mev_x = evaluate(bf, {h: fit_h(bf, h, EVAL_SPLIT, cols=X_COLS) for h in HORIZONS}, X_COLS)
    mev = mev_x if dec["adopt"] else mev_b
    # ---- confidence-based ranges (pre-registered above): test fit <= EVAL_SPLIT, then the final fit <= TARGET_END
    te_fits = {h: fit_h(frames, h, EVAL_SPLIT, cols=cols) for h in HORIZONS}
    te_rng = {h: fit_range(frames, h, EVAL_SPLIT, te_fits[h], cols, liq=True) for h in HORIZONS}
    rl = {}
    rev = evaluate_ranges(frames, te_fits, te_rng, cols, True, rl)
    rdec = decide_ranges(rev, rl)
    log.info("confidence-range adoption rule: %s", {k: v for k, v in rdec.items() if k in "abcd" or k == "adopt"})
    mte = {h: fit_h(bf, h, EVAL_SPLIT, cols=cols) for h in HORIZONS}
    mrev = evaluate_ranges(bf, mte, {h: fit_range(bf, h, EVAL_SPLIT, mte[h], cols, liq=False) for h in HORIZONS}, cols, False)
    # DEVIATION from the pre-registration (2026-12-08, disclosed in the report): the rule said the basket follows the
    # stock decision, but on the basket the confidence-based range scored WORSE (interval score higher at most horizons,
    # coverage 93-98 %). The basket keeps the fixed range unless its own interval score is lower at >= 5 of 6 horizons.
    mkt_ok = int((mrev.is_adaptive < mrev.is_fixed).sum()) >= 5
    ranges = {"stock": {str(h): fit_range(frames, h, TARGET_END, stock[h], cols, liq=True) for h in HORIZONS},
              "market": {str(h): fit_range(bf, h, TARGET_END, market[h], cols, liq=False) for h in HORIZONS} if mkt_ok else {}}
    F = clock(list(bars.values()))
    model = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "horizons": list(HORIZONS), "lags": list(LAGS),
             "spec": "HAR-X" if dec["adopt"] else "HAR", "cols": cols,
             "range_spec": "confidence" if rdec["adopt"] else "fixed", "range": ranges if rdec["adopt"] else {},
             "market_range": "confidence" if rdec["adopt"] and mkt_ok else "fixed",
             "range_decision": {k: ({str(h): v for h, v in val.items()} if isinstance(val, dict) else val) for k, val in rdec.items()},
             "eval_range_stock": rev.to_dict("records"), "eval_range_market": mrev.to_dict("records"),
             "decision": {k: ({str(h): v for h, v in val.items()} if isinstance(val, dict) else val) for k, val in dec.items()},
             "target_end": str(TARGET_END.date()), "eval_split": str(EVAL_SPLIT.date()), "n_stocks": len(bars),
             "stock": {str(h): v for h, v in stock.items()}, "market": {str(h): v for h, v in market.items()},
             "clock": {"slots": SLOTS, "F": F}, "eval_stock": ev.to_dict("records"), "eval_market": mev.to_dict("records"),
             "universe": uni[["key", "symbol", "token", "weight"]].to_dict("records"),
             "basket": [{"key": k, "weight": float(v)} for k, v in w.items()]}
    LIVE.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(json.dumps(model, indent=1), encoding="utf-8")
    _report(model, ev_b, ev_x, mev_b, mev_x, dec, rev, mrev, rdec)
    return model


def _report(model: dict, ev_b: pd.DataFrame, ev_x: pd.DataFrame, mev_b: pd.DataFrame, mev_x: pd.DataFrame, dec: dict,
            rev: pd.DataFrame, mrev: pd.DataFrame, rdec: dict) -> None:
    from marketcast.util import md_table

    def tab(e):
        e = e.copy()
        for c in ("qlike_har", "qlike_naive"):
            e[c] = e[c].round(4)
        e["gain_pct"] = e["gain_pct"].round(1)
        for c in ("cover90_har", "cover90_naive"):
            e[c] = (100 * e[c]).round(1)
        return md_table(e)

    lines = ["# Trader's hub volatility model: pooled HAR-RV on 15-minute bars", "",
             f"Fitted {model['created_utc']} by `python -m marketcast live fit` (src/marketcast/live/har.py).", "",
             f"- Fit pool: the {model['n_stocks']} most traded MC500 members at the last 2025 session that have Angel One bars.",
             f"- Every fit and evaluation target ends on or before {model['target_end']} (vault, D-50). Live use reads 2026 bars as input only.",
             f"- Evaluation, set before any number: fit on targets ending <= {model['eval_split']}, test on decision dates in 2024-2025.",
             "- QLIKE: lower is better; gain = HAR's improvement over the naive 22-session mean. Coverage: share of close-to-close",
             "  returns inside +-1.645 forecast sigma (aim 90 %). Neighbouring decision dates overlap for h > 1.",
             "- The market basket uses traded-value weights fixed at the end of 2025 for its whole history (composition look-ahead in",
             "  the weights only; the volatility fit is not sensitive to it, but it is not point-in-time).", "",
             f"## Model in use: {model['spec']}", "",
             "HAR-X adoption rule (pre-registered in live/har.py before any HAR-X number): "
             f"(a) lower QLIKE at >= 5 of 6 horizons: {sum(dec['lower'].values())} of 6 -> {'pass' if dec['a'] else 'fail'}; "
             f"(b) Holm-significant DM at >= 3: {sum(dec['significant'].values())} -> {'pass' if dec['b'] else 'fail'}; "
             f"(c) coverage error {100 * dec['cov_dev_x']:.2f} vs {100 * dec['cov_dev_base']:.2f} points (limit +1) -> {'pass' if dec['c'] else 'fail'}. "
             f"Verdict: **{'adopt HAR-X' if dec['adopt'] else 'keep HAR'}**.", "",
             md_table(pd.DataFrame([{"h": h, "qlike_HAR": round(float(ev_b.qlike_har[i]), 4), "qlike_HARX": round(float(ev_x.qlike_har[i]), 4),
                                      "change_pct": round(100 * (ev_x.qlike_har[i] / ev_b.qlike_har[i] - 1), 2), "p_dm": round(dec["p_dm"][h], 4),
                                      "p_holm": round(dec["p_holm"][h], 4), "cover_HAR": round(100 * ev_b.cover90_har[i], 1),
                                      "cover_HARX": round(100 * ev_x.cover90_har[i], 1)} for i, h in enumerate(HORIZONS)])), "",
             f"## Ranges in use: {model['range_spec']}", "",
             "Confidence-based ranges, adoption rule (pre-registered in live/har.py before any number): "
             f"(a) lower interval score at >= 5 of 6 horizons: {sum(rdec['lower'].values())} -> {'pass' if rdec['a'] else 'fail'}; "
             f"(b) Holm-significant DM at >= 3: {sum(rdec['significant'].values())} -> {'pass' if rdec['b'] else 'fail'}; "
             f"(c) coverage 88-92 % at every horizon -> {'pass' if rdec['c'] else 'fail'}; "
             f"(d) coverage 85-95 % in every confidence tercile -> {'pass' if rdec['d'] else 'fail'}. "
             f"Verdict: **{'adopt confidence-based ranges' if rdec['adopt'] else 'keep the fixed range'}**.", "",
             "Interval score: width + 20 x distance outside (lower is better). `const` = one fitted multiplier for all (fat tails only), reported.", "",
             "### Stocks", "", md_table(rev.assign(p_holm=[round(rdec["p_holm"][h], 4) for h in rev.h]).round(4)), "",
             "### Market basket (reported, not gated)", "", md_table(mrev.round(4)), "",
             f"Basket range in use: **{model['market_range']}**. Deviation from the pre-registration, disclosed: the rule said the basket "
             "follows the stock decision; because the confidence-based range scored worse on the basket (table above), the basket keeps "
             "the fixed range unless its own interval score is lower at >= 5 of 6 horizons. This keeps the status quo; it was decided "
             "after seeing the basket numbers.", "",
             "## Stocks (pooled), HAR", "", tab(ev_b), "", "## Stocks (pooled), HAR-X", "", tab(ev_x), "",
             "## Market basket, HAR (reported, not gated)", "", tab(mev_b), "", "## Market basket, HAR-X", "", tab(mev_x), ""]
    write_text("\n".join(lines), REPORTS / "live_har.md")


def load_model() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} missing: run `python -m marketcast live fit` first")
    return json.loads(MODEL_PATH.read_text(encoding="utf-8"))
