"""Q4.3  Market head ("the tide"): a deliberately tiny, shrunk, mostly closed-form model of the MC500 market factor.
It is also a stand-alone baseline (dev_plan/11_MARKETCAST_Q_BUILD_SPEC.md §2 Q4 item 3; design in
reports/"Multi month market forecasting models.md", "Horizon heads" and "Realistic accuracy expectations").

TARGETS (decision row t, horizon h; one implementation used for fitting and scoring)
    Z_M,h(t)  = sum of the market log returns of rows t+1 .. t+h / (sigma_M,t sqrt h)
    RV_M,h(t) = sum of the market's daily RV2 over rows t+1 .. t+h          (NaN if any day lacks an OHLC RV2)
    * the RETURN series is the traded-value-weighted MC500 aggregate, held-out companies excluded: column
      `mkt_ell` of data/targets/market.parquet (weights = 60-session median traded value known at t-1). NOTE:
      the frame's `m_ell` is NOT that series: it is the official Nifty 50 from 2012-07 and the aggregate only
      before. The spec (and Q4.4's beta on the MC500 factor) asks for the aggregate, so `mkt_ell` is used, with
      sigma_M recomputed by the very recipe build.py applies to m_ell (EWMA 0.94, D-23 update cap, 60-obs
      validity, 0.4% floor). `series="m"` switches to the spliced m_ell / m_sigma.
    * the VARIANCE series is `m_rv2` where rv_method == "ohlc" (Nifty 50 overnight^2 + Garman-Klass, 2012-07 on);
      the close-only rows before 2012-07 (aggregate l^2) are a different estimator and are treated as missing.

LOCATION (Rapach-Strauss-Zhou 2010 combination, Campbell-Thompson 2008 sign restriction)
    For each predictor p and each tau of the 11-quantile grid: a univariate linear quantile regression
    Q_tau(Z | x_p) = a_p,tau + b_p,tau x_p, fitted by exact LP on the fold's training anchors (every 21st purged
    training decision date; overlapping windows). If sign(b_p,tau) contradicts the pre-declared sign (SIGNS,
    declared before any validation result was seen) the coefficient is set to 0 and that predictor contributes
    the unconditional tau-quantile of the training targets. The combination is the equal-weighted mean of the
    P predictor quantiles, then sorted (rearrangement). A predictor value is clipped to its training range and a
    missing value falls back to the unconditional quantile.
    Shrinkage: q = w_h q_comb + (1 - w_h) q_B0, w_h in {0, 0.1, ..., 1} minimising the mean CRPS on the fold's
    VALIDATION decision dates (ties -> the smaller w).

B0-MARKET (the reference; same definition for fitting w and for scoring)
    the EWMA random walk of baselines/ewma.py applied to the market: Z_M,h ~ N(0, s^2), s = std of the daily
    market z_{t+1} = l_{t+1} / sigma_M,t over the training rows (B0.long_forecast: the CLT limit of h unit-variance
    t days); variance h sigma_m,t^2 exp(2 mu_v + 2 sd_v^2), mu_v / sd_v = mean / std of v_{t+1} - ln sigma_m,t on
    training rows with an OHLC RV2 (the Ctx.vol_offset logic; sigma_m = EWMA sigma of m_ell, the series whose
    RV2 is scored).

VARIANCE (HAR-IV with a long-run anchor)
    A_t = expanding mean of ln RV21_t (ln of the mean daily RV2 over the last 21 sessions), rows <= t.
    ln(RV_M,h / h) - A_t = c + b5 (ln RV5 - A) + b21 (ln RV21 - A) + b63 (ln RV63 - A) + bIV (ln IV_t - A) + e
    IV_t = (India VIX_t / 100)^2 / 252. The anchor enters as the centre of the regression (its coefficient is
    1 - sum b): with ~50 training anchors a free anchor coefficient is collinear with the intercept, and this form
    makes the forecast revert to the long-run level, the point of the anchor (the +0.32 level bias at 126).
    OLS on training anchors with all regressors and the target finite. logvar = ln h + A_t + fit + s^2 / 2
    (log of the conditional MEAN window RV, the QLIKE-optimal level).

PREDICTORS (all values used at row t are known at the decision cutoff t 15:30 IST; NSE end-of-day values of
session t are the EOD exception of pit/lags.py; external series go through `pit_asof`, i.e. the latest
data/pit/global_long.parquet row with available_at <= cutoff(t), the PITStore.asof rule; FRED daily prints of
calendar day d are available at d+1 06:00 IST, so a US close of day d enters session d+1)
    vrp               (India VIX_t/100)^2/252 - mean RV2 over t-20..t, x 1e4    NSE EOD (VIX from 2014-05)     +
    tsmom_12_1        sum of market l over t-251..t-21                          panel                          +
    tsmom_3m          sum of market l over t-62..t                              panel                          +
    us_ret_21         21-session change of ln NASDAQCOM (as of cutoff)          FRED, d+1 06:00                +
    brent_inr_21      21-session change of ln(DCOILBRENTEU x DEXINUS)           FRED, d+1 06:00                -
    usdinr_21         21-session change of ln DEXINUS                           FRED, d+1 06:00                -
    us10y_chg_21      21-session change of DGS10                                FRED, d+1 06:00                -
    in_term_spread    INDIRLTLT01STM - IRSTCI01INM156N (10y G-sec - call rate)  FRED monthly, month end + 35d  +
    fpi_3m            3-month sum of FPI_EQUITY_NET / (sqrt3 x 36-month std)    NSDL monthly, next month 1st   +
    dispersion_21     21-session mean of the cross-sectional std of z           panel (MC500 ex-held-out)      -
    connectedness_63  average pairwise correlation of z over 63 sessions        panel (MC500 ex-held-out)      +
    drawdown_252      ln market level - its 252-session high (<= 0)             panel                          -
    (S&P 500 and DJIA exist on FRED only from 2016-11, so NASDAQ is the US equity series.)

API
    MarketHead(horizons).fit(fold) -> self
    .predict(row)    -> {h: {"q": float[11] quantiles of Z_M,h, "logvar": float, "w": w_h}}
    .predict_b0(row) -> {h: {"q": ..., "logvar": ...}}
    main(folds="F4,F5,F6,F7") writes reports/market_head_report.md
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.optimize import linprog

from marketcast.eval.folds import assert_not_vault, load_folds, split_rows, target_limits
from marketcast.pit.lags import cutoffs
from marketcast.targets import returns as R

try:                                      # the one quantile grid of the project (B5 / B6 / horizon heads)
    from marketcast.model.horizon_heads import QUANTILES as _Q
except Exception:                         # pragma: no cover - torch missing; same numbers
    _Q = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99)

QUANTILES = np.asarray(_Q, dtype=float)
KNOTS = stats.norm.ppf(QUANTILES)
DEFAULT_HORIZONS = (20, 63, 84, 126)
EVERY = 21
W_GRID = tuple(round(0.1 * i, 1) for i in range(11))
MIN_N = 24                    # fewest anchors a univariate regression is fitted on (else: unconditional quantile)
DAILY_MAX_AGE, MONTHLY_MAX_AGE = 10, 100      # days a PIT value may be old before it counts as missing
CRPS_M = 1000

# Expected signs of each predictor's slope, declared BEFORE any validation result (Campbell-Thompson restriction).
SIGNS: dict[str, tuple[int, str]] = {
    "vrp": (+1, "implied above realised variance is a risk premium that predicts higher returns at 1-6 months (Bollerslev-Tauchen-Zhou 2009)"),
    "tsmom_12_1": (+1, "a positive 12-1 month trend persists for up to a year in equity indices (Moskowitz-Ooi-Pedersen 2012)"),
    "tsmom_3m": (+1, "the same time-series momentum at a quarterly lookback (Moskowitz-Ooi-Pedersen 2012)"),
    "us_ret_21": (+1, "lagged US returns lead non-US markets, not the reverse (Rapach-Strauss-Zhou 2013)"),
    "brent_inr_21": (-1, "oil price rises predict lower returns at a monthly lag; India is a net oil importer (Driesprong-Jacobsen-Maat 2008)"),
    "usdinr_21": (-1, "rupee depreciation marks global-dollar tightening and FPI risk-off, which persists (Miranda-Agrippino-Rey 2020)"),
    "us10y_chg_21": (-1, "rising US yields tighten global financial conditions and pull flows out of EM (Miranda-Agrippino-Rey 2020)"),
    "in_term_spread": (+1, "a steep term spread signals high expected returns over the business cycle (Campbell 1987; Fama-French 1989)"),
    "fpi_3m": (+1, "net foreign buying is price pressure in an inelastic market (Gabaix-Koijen 2021); weak since 2015"),
    "dispersion_21": (-1, "high cross-sectional return dispersion predicts lower market returns (Maio 2016)"),
    "connectedness_63": (+1, "high average correlation is high systematic risk and predicts higher market returns (Pollet-Wilson 2010)"),
    "drawdown_252": (-1, "a deeper drawdown (more negative) precedes higher returns: time-varying risk premium / valuation reversion"),
}
PREDICTORS = tuple(SIGNS)
SOURCES = {
    "vrp": ("NSE EOD India VIX (market.parquet `vix`) and Nifty 50 OHLC RV2", "session t close (EOD exception)"),
    "tsmom_12_1": ("MC500 aggregate `mkt_ell`", "rows t-251..t-21"),
    "tsmom_3m": ("MC500 aggregate `mkt_ell`", "rows t-62..t"),
    "us_ret_21": ("FRED NASDAQCOM", "as of t 15:30 IST: US close of calendar day <= t-1"),
    "brent_inr_21": ("FRED DCOILBRENTEU x DEXINUS", "as of t 15:30 IST: prints of day <= t-1"),
    "usdinr_21": ("FRED DEXINUS", "as of t 15:30 IST: prints of day <= t-1"),
    "us10y_chg_21": ("FRED DGS10", "as of t 15:30 IST: prints of day <= t-1"),
    "in_term_spread": ("FRED INDIRLTLT01STM - IRSTCI01INM156N (monthly)", "month end + 35 days"),
    "fpi_3m": ("NSDL FPI_EQUITY_NET (monthly)", "first day of the next month 09:00 IST"),
    "dispersion_21": ("panel z, MC500 ex-held-out", "rows t-20..t"),
    "connectedness_63": ("panel z, MC500 ex-held-out", "rows t-62..t"),
    "drawdown_252": ("MC500 aggregate `mkt_ell`", "rows t-251..t"),
}


# =========================================================================== point-in-time helpers
def pit_asof(pit_long: pd.DataFrame, series: str, dates, use_valid_date: bool = False, max_age_days: int | None = None) -> np.ndarray:
    """Value of `series` usable at the cutoff (t 15:30 IST) of every session in `dates`: the latest row with
    available_at <= cutoff(t), ties on available_at going to the newest valid_date (the PITStore.asof rule).
    `use_valid_date=True` is the NAIVE as-of on valid_date <= t that this module must never use (kept only so a
    test can show the leak it prevents). `max_age_days`: a value whose valid_date is older than that is missing."""
    dates = pd.DatetimeIndex(dates)
    g = pit_long[(pit_long["series"] == series) & np.isfinite(pit_long["value"].to_numpy(float))]
    out = np.full(len(dates), np.nan)
    if g.empty:
        return out
    vd = pd.DatetimeIndex(g["valid_date"]).as_unit("ns")
    av = pd.DatetimeIndex(g["available_at"])
    if av.tz is None:
        raise ValueError("available_at must be timezone-aware (Asia/Kolkata); naive availability timestamps are a bug")
    av = av.as_unit("ns")
    if use_valid_date:
        key, at = vd.asi8, dates.normalize().as_unit("ns").asi8
        order = np.lexsort((av.asi8, key))
    else:
        key, at = av.asi8, cutoffs(dates).as_unit("ns").asi8
        order = np.lexsort((vd.asi8, key))
    key, vals, vds = key[order], g["value"].to_numpy(float)[order], vd.asi8[order]
    idx = np.searchsorted(key, at, side="right") - 1
    ok = idx >= 0
    out[ok] = vals[idx[ok]]
    if max_age_days is not None:
        age = (dates.normalize().as_unit("ns").asi8 - np.where(ok, vds[np.maximum(idx, 0)], 0)) / 86_400e9
        out[ok & (age > max_age_days)] = np.nan
    return out


def cross_section_stats(z: np.ndarray, use: np.ndarray) -> pd.DataFrame:
    """Per-session cross-sectional statistics of scaled returns z [T, K] over the cells `use` [T, K]:
    n, sum z, sum z^2, std z (z clipped at +-6 as in baselines.common.shrunk_corr). EOD values of session t."""
    x = np.where(use & np.isfinite(z), np.clip(np.nan_to_num(z, nan=0.0), -6.0, 6.0), np.nan)
    ok = np.isfinite(x)
    n = ok.sum(axis=1).astype(float)
    s1 = np.where(ok, x, 0.0).sum(axis=1)
    s2 = np.where(ok, x * x, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0))
    sd[n < 10] = np.nan
    return pd.DataFrame({"n": n, "s1": s1, "s2": s2, "sd": sd})


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    out[k:] = x[:-k]
    return out


def _roll(x, w: int, minp: int, how: str = "mean") -> np.ndarray:
    return getattr(pd.Series(np.asarray(x, float)).rolling(w, min_periods=minp), how)().to_numpy()


def ewma_sigma(ell: np.ndarray) -> np.ndarray:
    """sigma_hat of a single series by the recipe build.py applies to the market's m_ell."""
    s2, n = R.ewma_var(np.asarray(ell, dtype=np.float64))
    sig = np.sqrt(s2)
    sig[n < R.EWMA_VALID_N] = np.nan
    return np.maximum(sig, R.SIGMA_ABS_FLOOR)


def build_predictors(dates, ell, rv2, vix, pit_long: pd.DataFrame, xs: pd.DataFrame | None = None) -> pd.DataFrame:
    """[T, P] predictor table; row t uses EOD data of sessions <= t and external facts available by cutoff(t)."""
    dates = pd.DatetimeIndex(dates)
    T = len(dates)
    ell = np.asarray(ell, float)
    P: dict[str, np.ndarray] = {}
    # variance risk premium (daily variance units x 1e4)
    iv = (np.asarray(vix, float) / 100.0) ** 2 / 252.0
    P["vrp"] = 1e4 * (iv - _roll(rv2, 21, 17))
    # market time-series momentum and drawdown
    fin = np.isfinite(ell)
    c = np.cumsum(np.where(fin, ell, 0.0))
    nobs = np.cumsum(fin)
    tm = _lag(c, 21) - _lag(c, 252)
    tm[~(nobs >= 252)] = np.nan
    P["tsmom_12_1"] = tm
    t3 = c - _lag(c, 63)
    t3[~(nobs >= 64)] = np.nan
    P["tsmom_3m"] = t3
    # external series: 21-session changes of as-of values
    ln_nas = np.log(pit_asof(pit_long, "NASDAQCOM", dates, max_age_days=DAILY_MAX_AGE))
    brent = pit_asof(pit_long, "DCOILBRENTEU", dates, max_age_days=DAILY_MAX_AGE)
    inr = pit_asof(pit_long, "DEXINUS", dates, max_age_days=DAILY_MAX_AGE)
    us10 = pit_asof(pit_long, "DGS10", dates, max_age_days=DAILY_MAX_AGE)
    with np.errstate(invalid="ignore", divide="ignore"):
        lbi, linr = np.log(brent * inr), np.log(inr)
    P["us_ret_21"] = ln_nas - _lag(ln_nas, 21)
    P["brent_inr_21"] = lbi - _lag(lbi, 21)
    P["usdinr_21"] = linr - _lag(linr, 21)
    P["us10y_chg_21"] = us10 - _lag(us10, 21)
    P["in_term_spread"] = (pit_asof(pit_long, "INDIRLTLT01STM", dates, max_age_days=MONTHLY_MAX_AGE)
                           - pit_asof(pit_long, "IRSTCI01INM156N", dates, max_age_days=MONTHLY_MAX_AGE))
    # FPI: 3-month sum standardised by the trailing 36-month std; each derived value is available when its newest month is
    fpi = pit_long[pit_long["series"] == "FPI_EQUITY_NET"].sort_values("valid_date")
    if len(fpi):
        v = fpi["value"].astype(float)
        s3 = v.rolling(3, min_periods=3).sum()
        sd = v.rolling(36, min_periods=12).std()
        der = pd.DataFrame({"series": "FPI_3M", "valid_date": pd.DatetimeIndex(fpi["valid_date"]),
                            "value": (s3 / (np.sqrt(3.0) * sd)).to_numpy(), "available_at": pd.DatetimeIndex(fpi["available_at"])})
        P["fpi_3m"] = pit_asof(der, "FPI_3M", dates, max_age_days=MONTHLY_MAX_AGE)
    else:
        P["fpi_3m"] = np.full(T, np.nan)
    # cross-section: dispersion and connectedness (average pairwise correlation of z)
    if xs is not None:
        n, s1, s2 = (xs[k].to_numpy(float) for k in ("n", "s1", "s2"))
        P["dispersion_21"] = _roll(xs["sd"].to_numpy(float), 21, 15)
        with np.errstate(invalid="ignore", divide="ignore"):
            cross = np.where(n >= 10, (s1 * s1 - s2) / (n * (n - 1)), np.nan)      # mean z_i z_j, i != j
            var = np.where(n >= 10, s2 / n, np.nan)                                 # mean z_i^2
            P["connectedness_63"] = _roll(cross, 63, 50, "sum") / _roll(var, 63, 50, "sum")
    else:
        P["dispersion_21"] = np.full(T, np.nan)
        P["connectedness_63"] = np.full(T, np.nan)
    hi = _roll(c, 252, 252, "max")
    dd = c - hi
    dd[~(nobs >= 252)] = np.nan
    P["drawdown_252"] = dd
    df = pd.DataFrame({k: P[k] for k in PREDICTORS}, index=dates)
    return df.replace([np.inf, -np.inf], np.nan)


def har_features(rv2, vix) -> tuple[np.ndarray, np.ndarray]:
    """(F [T, 4] = (ln RV5, ln RV21, ln RV63, ln IV) - A, A [T] long-run anchor); rows <= t only."""
    rv2 = np.asarray(rv2, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        l5, l21, l63 = (np.log(_roll(rv2, w, int(np.ceil(0.8 * w)))) for w in (5, 21, 63))
        liv = np.log((np.asarray(vix, float) / 100.0) ** 2 / 252.0)
    A = pd.Series(l21).expanding(min_periods=63).mean().to_numpy()
    F = np.column_stack([l5 - A, l21 - A, l63 - A, liv - A])
    F[~np.isfinite(F)] = np.nan
    return F, A


# =========================================================================== the data
@dataclass
class MarketData:
    dates: pd.DatetimeIndex
    ell: np.ndarray          # market log return of session t (the return target series)
    sigma: np.ndarray        # EWMA sigma of ell at t (the Z scale)
    rv2: np.ndarray          # market daily RV2 (NaN = no OHLC estimate)
    m_sigma: np.ndarray      # EWMA sigma of the series whose RV2 is scored (B0 variance)
    vix: np.ndarray
    X: np.ndarray            # [T, P] predictors
    names: list
    pit_long: pd.DataFrame
    har_F: np.ndarray
    har_A: np.ndarray
    series: str = "synthetic"
    _tcache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def build(cls, dates, ell, rv2, vix, pit_long, xs=None, m_ell=None, series: str = "synthetic") -> "MarketData":
        dates = pd.DatetimeIndex(dates)
        ell = np.asarray(ell, float)
        rv2 = np.asarray(rv2, float)
        vix = np.asarray(vix, float)
        X = build_predictors(dates, ell, rv2, vix, pit_long, xs)
        F, A = har_features(rv2, vix)
        m_sig = ewma_sigma(ell if m_ell is None else np.asarray(m_ell, float))
        out = cls(dates, ell, ewma_sigma(ell), rv2, m_sig, vix, X.to_numpy(float), list(X.columns), pit_long, F, A, series)
        out._raw = {"xs": xs, "m_ell": m_ell}
        return out

    def truncated(self, row: int) -> "MarketData":
        """The same data as it existed at the cutoff of `row`: sessions <= row, PIT rows with available_at <= cutoff."""
        n = row + 1
        cut = cutoffs(self.dates[row: row + 1])[0]
        pit = self.pit_long[pd.DatetimeIndex(self.pit_long["available_at"]) <= cut]
        xs, m_ell = self._raw["xs"], self._raw["m_ell"]
        return MarketData.build(self.dates[:n], self.ell[:n], self.rv2[:n], self.vix[:n], pit,
                                xs=None if xs is None else xs.iloc[:n].reset_index(drop=True),
                                m_ell=None if m_ell is None else np.asarray(m_ell, float)[:n], series=self.series)

    @classmethod
    def load(cls, series: str = "mc500") -> "MarketData":
        from marketcast import PIT
        from marketcast.targets.build import ModelPanel

        p = ModelPanel()
        mk = p.market().reindex(p.dates)
        ell = mk["mkt_ell"] if series == "mc500" else mk["m_ell"]
        rv2 = mk["m_rv2"].where(mk["rv_method"] == "ohlc")
        z = np.asarray(p["z"], dtype=np.float32)
        use = np.asarray(p["member500"], dtype=bool) & ~p.heldout[None, :] & np.isfinite(z)
        xs = cross_section_stats(z, use)
        pit = pd.read_parquet(PIT / "global_long.parquet")
        return cls.build(p.dates, ell.to_numpy(float), rv2.to_numpy(float), mk["vix"].to_numpy(float), pit, xs=xs,
                         m_ell=mk["m_ell"].to_numpy(float), series=series)

    def targets(self, h: int) -> tuple[np.ndarray, np.ndarray]:
        """(Z_M,h [T], RV_M,h [T]) of decision rows t (windows t+1 .. t+h; NaN past the data end)."""
        if h not in self._tcache:
            with np.errstate(invalid="ignore", divide="ignore"):
                Z = R.forward_sum(self.ell, h) / (self.sigma * np.sqrt(h))
            self._tcache[h] = (Z, R.forward_sum(self.rv2, h))
        return self._tcache[h]


# =========================================================================== the regressions
def qr_fit(x: np.ndarray, y: np.ndarray, tau: float) -> tuple[float, float]:
    """Exact linear quantile regression Q_tau(y | x) = a + b x (LP, HiGHS). x is standardised internally."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(y)
    m, s = x.mean(), x.std()
    if not s > 0:
        return float(np.quantile(y, tau)), 0.0
    xs = (x - m) / s
    A = sparse.hstack([sparse.csr_matrix(np.column_stack([np.ones(n), xs])), sparse.identity(n), -sparse.identity(n)], format="csr")
    cost = np.r_[0.0, 0.0, np.full(n, tau), np.full(n, 1.0 - tau)]
    res = linprog(cost, A_eq=A, b_eq=y, bounds=[(None, None)] * 2 + [(0, None)] * (2 * n), method="highs")
    if not res.success:                                    # pragma: no cover
        return float(np.quantile(y, tau)), 0.0
    a_s, b_s = res.x[:2]
    return float(a_s - b_s * m / s), float(b_s / s)


class LocationModel:
    """Equal-weighted combination of sign-restricted univariate quantile regressions."""

    def __init__(self, names, signs: dict, taus=QUANTILES):
        self.names = list(names)
        self.signs = np.array([int(signs[n]) for n in self.names])
        self.taus = np.asarray(taus, float)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LocationModel":
        X, y = np.asarray(X, float), np.asarray(y, float)
        P, Q = X.shape[1], len(self.taus)
        self.q0 = np.quantile(y, self.taus)
        self.a = np.tile(self.q0, (P, 1))
        self.b = np.zeros((P, Q))
        self.b_raw = np.full((P, Q), np.nan)
        self.keep = np.zeros((P, Q), dtype=bool)
        self.lo, self.hi = np.full(P, -np.inf), np.full(P, np.inf)
        self.n = np.zeros(P, dtype=int)
        self.sd = np.full(P, np.nan)
        for p in range(P):
            ok = np.isfinite(X[:, p]) & np.isfinite(y)
            self.n[p] = int(ok.sum())
            if ok.sum() < MIN_N or np.std(X[ok, p]) == 0:
                continue
            x = X[ok, p]
            self.lo[p], self.hi[p], self.sd[p] = x.min(), x.max(), x.std()
            for k, tau in enumerate(self.taus):
                a, b = qr_fit(x, y[ok], tau)
                self.b_raw[p, k] = b
                if self.signs[p] * b > 0:
                    self.a[p, k], self.b[p, k], self.keep[p, k] = a, b, True
        return self

    def component(self, X: np.ndarray) -> np.ndarray:
        """[m, P, Q] quantiles each predictor implies (unconditional where zeroed or missing)."""
        X = np.atleast_2d(np.asarray(X, float))
        x = np.clip(X, self.lo[None, :], self.hi[None, :])
        use = self.keep[None, :, :] & np.isfinite(x)[:, :, None]
        cond = self.a[None] + self.b[None] * np.nan_to_num(x)[:, :, None]
        return np.where(use, cond, self.q0[None, None, :])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.sort(self.component(X).mean(axis=1), axis=1)

    def unconditional(self, m: int) -> np.ndarray:
        return np.tile(self.q0, (m, 1))


class HAR:
    """OLS y = c + F b + e (F already in anchor-deviation form). nonneg=True: b >= 0 (persistence slopes are
    economically non-negative; a sensitivity variant, see the report)."""

    def fit(self, F: np.ndarray, y: np.ndarray, nonneg: bool = False) -> "HAR":
        F, y = np.asarray(F, float), np.asarray(y, float)
        Xd = np.column_stack([np.ones(len(y)), F])
        if nonneg:
            from scipy.optimize import lsq_linear

            lb = np.r_[-np.inf, np.zeros(F.shape[1])]
            self.coef = lsq_linear(Xd, y, bounds=(lb, np.full(Xd.shape[1], np.inf))).x
        else:
            self.coef, *_ = np.linalg.lstsq(Xd, y, rcond=None)
        resid = y - Xd @ self.coef
        self.s2 = float(resid @ resid / max(len(y) - Xd.shape[1], 1))
        self.n = len(y)
        return self

    def predict(self, F: np.ndarray) -> np.ndarray:
        F = np.atleast_2d(np.asarray(F, float))
        return self.coef[0] + F @ self.coef[1:]


# =========================================================================== scoring helpers
def quantile_fn(q: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Evaluate the 11-knot quantile curves q [n, Q] at normal scores g [M]: linear between the knots in
    normal-score space and extended linearly beyond the end knots (the horizon_heads.quantile_at rule)."""
    k = KNOTS
    seg = np.clip(np.searchsorted(k, g) - 1, 0, len(k) - 2)
    w = (g - k[seg]) / (k[seg + 1] - k[seg])
    return q[:, seg] + w[None, :] * (q[:, seg + 1] - q[:, seg])


def crps_quantiles(q: np.ndarray, y: np.ndarray, m: int = CRPS_M) -> np.ndarray:
    """CRPS of the distribution whose quantile function interpolates q [n, Q]: 2 * integral of the pinball loss
    over tau, by the midpoint rule on m levels. Exact up to quadrature; the same rule scores every model."""
    taus = (np.arange(m) + 0.5) / m
    qf = quantile_fn(np.atleast_2d(q), stats.norm.ppf(taus))
    d = np.asarray(y, float)[:, None] - qf
    return 2.0 * np.mean(np.where(d >= 0, taus[None, :] * d, (taus[None, :] - 1.0) * d), axis=1)


def qlike(rv: np.ndarray, var_f: np.ndarray) -> np.ndarray:
    r = np.asarray(rv, float) / np.asarray(var_f, float)
    return r - np.log(r) - 1.0


def nw_var_mean(d: np.ndarray, lags: int) -> float:
    from marketcast.eval.metrics import newey_west_var

    return float(newey_west_var(np.asarray(d, float), min(int(lags), max(len(d) - 1, 0))))


def clark_west(y, f_bench, f_model, lags: int = 0) -> tuple[float, float]:
    """Clark-West (2007) MSPE-adjusted test of a model against the nested historical-mean benchmark.
    Returns (t, one-sided p); H1: the model beats the benchmark. HAC (Newey-West) variance with `lags`."""
    y, f1, f2 = (np.asarray(a, float) for a in (y, f_bench, f_model))
    adj = (y - f1) ** 2 - ((y - f2) ** 2 - (f1 - f2) ** 2)
    if len(adj) < 3:
        return np.nan, np.nan
    v = nw_var_mean(adj, lags) if lags > 0 else float(adj.var(ddof=1) / len(adj))
    if not v > 0:
        return np.nan, np.nan
    t = float(adj.mean() / np.sqrt(v))
    return t, float(1.0 - stats.norm.cdf(t))


def oos_r2(y, f_model, f_bench) -> float:
    y, f, b = (np.asarray(a, float) for a in (y, f_model, f_bench))
    den = np.sum((y - b) ** 2)
    return float(1.0 - np.sum((y - f) ** 2) / den) if den > 0 else np.nan


# =========================================================================== the head
@dataclass
class HeadH:
    h: int
    split: object
    train_rows: np.ndarray
    anchors: np.ndarray
    loc: LocationModel
    z_std: float
    hm: float
    mu_v: float
    sd_v: float
    har: HAR | None
    w: float = 0.0
    w_curve: dict = field(default_factory=dict)
    n_har: int = 0
    n_val: int = 0
    zh_std: float = np.nan        # training std of Z_M,h (B0 assumes z_std)


_DATA_CACHE: dict = {}


class MarketHead:
    def __init__(self, horizons=DEFAULT_HORIZONS, data: MarketData | None = None, cfg: dict | None = None,
                 every: int = EVERY, w_grid=W_GRID, series: str = "mc500", har_nonneg: bool = False):
        self.horizons = tuple(int(h) for h in horizons)
        self.data, self.cfg, self.every, self.w_grid, self.series = data, cfg, int(every), tuple(w_grid), series
        self.har_nonneg = bool(har_nonneg)
        self.heads: dict[int, HeadH] = {}

    # ------------------------------------------------------------------ fit
    def _md(self) -> MarketData:
        if self.data is None:
            if self.series not in _DATA_CACHE:
                _DATA_CACHE[self.series] = MarketData.load(self.series)
            self.data = _DATA_CACHE[self.series]
        return self.data

    def fit(self, fold: str) -> "MarketHead":
        md = self._md()
        cfg = self.cfg or load_folds()
        e = int(cfg.get("embargo", 20))
        self.fold = fold
        for h in self.horizons:
            sp = split_rows(fold, md.dates, cfg=cfg, horizon=h)          # vault guard lives here (PermissionError)
            for part in (sp.train, sp.val, sp.test):
                if len(part):
                    assert_not_vault(md.dates[part], who=f"market_head({fold})")
            Z, RVh = md.targets(h)
            lim = target_limits(fold, md.dates, "train", [h], cfg)[h]
            first_val = int(sp.val[0]) if len(sp.val) else len(md.dates)
            tr = sp.train[(sp.train + h <= lim) & (sp.train + h <= first_val - e)]
            tr = tr[np.isfinite(Z[tr])]
            anchors = tr[:: self.every]
            # B0-market scale and variance offset (training rows only; t + 1 <= the last admissible row)
            zd = md.ell[tr + 1] / md.sigma[tr]
            zd = zd[np.isfinite(zd)]
            z_std = float(zd.std())
            with np.errstate(invalid="ignore", divide="ignore"):
                dv = R.log_rv(md.rv2[tr + 1]) - np.log(md.m_sigma[tr])
            dv = dv[np.isfinite(md.rv2[tr + 1]) & np.isfinite(dv)]
            mu_v, sd_v = (float(dv.mean()), float(dv.std())) if len(dv) > 30 else (0.0, 0.0)
            loc = LocationModel(md.names, {n: SIGNS[n][0] for n in md.names}).fit(md.X[anchors], Z[anchors])
            # HAR-IV on anchors
            with np.errstate(invalid="ignore", divide="ignore"):
                yv = np.log(RVh[anchors] / h) - md.har_A[anchors]
            F = md.har_F[anchors]
            okv = np.isfinite(yv) & np.isfinite(F).all(axis=1)
            har = HAR().fit(F[okv], yv[okv], nonneg=self.har_nonneg) if okv.sum() >= 3 * (F.shape[1] + 1) else None
            hh = HeadH(h, sp, tr, anchors, loc, z_std, float(Z[tr].mean()), mu_v, sd_v, har, n_har=int(okv.sum()),
                       zh_std=float(Z[tr].std()))
            self.heads[h] = hh
            # shrinkage weight on the validation decision dates
            va = sp.val[np.isfinite(Z[sp.val])] if len(sp.val) else sp.val
            hh.n_val = len(va)
            if len(va):
                qc, qb = loc.predict(md.X[va]), self._b0_q(hh, len(va))
                curve = {w: float(crps_quantiles(self._shrink(qc, qb, w), Z[va]).mean()) for w in self.w_grid}
                hh.w = min(curve, key=lambda w: (curve[w], w))
                hh.w_curve = curve
        return self

    # ------------------------------------------------------------------ predict
    @staticmethod
    def _shrink(qc: np.ndarray, qb: np.ndarray, w: float) -> np.ndarray:
        if w == 0.0:
            return qb.copy()
        if w == 1.0:
            return qc.copy()
        return np.sort(w * qc + (1.0 - w) * qb, axis=-1)

    @staticmethod
    def _b0_q(hh: HeadH, m: int) -> np.ndarray:
        return np.tile(hh.z_std * KNOTS, (m, 1))

    def _b0_logvar(self, hh: HeadH, rows: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.log(hh.h) + 2.0 * np.log(self.data.m_sigma[rows]) + 2.0 * hh.mu_v + 2.0 * hh.sd_v ** 2

    def _har_logvar(self, hh: HeadH, rows: np.ndarray) -> np.ndarray:
        b0 = self._b0_logvar(hh, rows)
        if hh.har is None:
            return b0
        md = self.data
        lv = np.log(hh.h) + md.har_A[rows] + hh.har.predict(md.har_F[rows]) + 0.5 * hh.har.s2
        return np.where(np.isfinite(lv), lv, b0)

    def predict_rows(self, rows, h: int) -> dict:
        """Vectorised forecasts for decision rows: q (tide), q_comb (w = 1), q_unc (unconditional QR quantiles),
        q_b0, logvar (HAR-IV), logvar_b0."""
        md, hh = self.data, self.heads[h]
        rows = np.asarray(rows, dtype=int)
        assert_not_vault(md.dates[rows], who="market_head.predict")
        qc, qb = hh.loc.predict(md.X[rows]), self._b0_q(hh, len(rows))
        return {"q": self._shrink(qc, qb, hh.w), "q_comb": qc, "q_unc": hh.loc.unconditional(len(rows)), "q_b0": qb,
                "logvar": self._har_logvar(hh, rows), "logvar_b0": self._b0_logvar(hh, rows)}

    def predict(self, row: int) -> dict:
        out = {}
        for h in self.horizons:
            p = self.predict_rows([row], h)
            out[h] = {"q": p["q"][0], "logvar": float(p["logvar"][0]), "w": self.heads[h].w}
        return out

    def predict_b0(self, row: int) -> dict:
        out = {}
        for h in self.horizons:
            p = self.predict_rows([row], h)
            out[h] = {"q": p["q_b0"][0], "logvar": float(p["logvar_b0"][0])}
        return out

    def with_data(self, md: MarketData) -> "MarketHead":
        """Same fitted parameters, different data (tests: what a forecast would read)."""
        other = copy.copy(self)
        other.data = md
        return other


# =========================================================================== evaluation and report
def evaluate(head: MarketHead) -> list[dict]:
    md = head.data
    rows_out = []
    for h, hh in head.heads.items():
        Z, RVh = md.targets(h)
        for split in ("val", "test"):
            rr = getattr(hh.split, split)
            rr = rr[np.isfinite(Z[rr])]
            if len(rr) == 0:
                continue
            p = head.predict_rows(rr, h)
            y = Z[rr]
            c_t, c_b, c_c, c_u = (crps_quantiles(p[k], y) for k in ("q", "q_b0", "q_comb", "q_unc"))
            med, med_c = p["q"][:, 5], p["q_comb"][:, 5]
            no = np.arange(0, len(rr), h)
            hm = np.full(len(rr), hh.hm)
            um = p["q_unc"][:, 5]                       # unconditional training median: isolates the predictors
            okv = np.isfinite(RVh[rr])
            ql_h = qlike(RVh[rr][okv], np.exp(p["logvar"][okv]))
            ql_b = qlike(RVh[rr][okv], np.exp(p["logvar_b0"][okv]))
            d = c_t - c_b
            rows_out.append({
                "fold": head.fold, "h": h, "split": split, "n": len(rr), "n_nonov": len(no), "n_eff": len(rr) / h,
                "y": y, "med": med, "med_c": med_c, "hm": hm, "um": um, "c_t": c_t,
                "r2_vs_unc": oos_r2(y[no], med_c[no], um[no]), "cw_p_vs_unc": clark_west(y, um, med_c, lags=h)[1],
                "z_std": hh.z_std, "zh_std": hh.zh_std, "c_b": c_b, "c_c": c_c, "c_u": c_u,
                "ql_h": ql_h, "ql_b": ql_b, "dates": md.dates[rr],
                "crps_tide": c_t.mean(), "crps_b0": c_b.mean(), "crps_comb": c_c.mean(), "crps_unc": c_u.mean(),
                "rel_tide": c_t.mean() / c_b.mean() - 1.0, "rel_comb": c_c.mean() / c_b.mean() - 1.0, "rel_unc": c_u.mean() / c_b.mean() - 1.0,
                "dm_t": float(d.mean() / np.sqrt(nw_var_mean(d, h))) if len(d) > h and nw_var_mean(d, h) > 0 else np.nan,
                "r2": oos_r2(y[no], med[no], hm[no]), "r2_comb": oos_r2(y[no], med_c[no], hm[no]),
                "r2_daily_comb": oos_r2(y, med_c, hm),
                "cw_p": clark_west(y, hm, med, lags=h)[1], "cw_p_comb": clark_west(y, hm, med_c, lags=h)[1],
                "qlike_har": ql_h.mean() if okv.any() else np.nan, "qlike_b0": ql_b.mean() if okv.any() else np.nan,
                "rel_qlike": ql_h.mean() / ql_b.mean() - 1.0 if okv.any() else np.nan, "n_rv": int(okv.sum()),
                "w": hh.w, "n_anchor": len(hh.anchors), "n_anchor_eff": len(hh.anchors) * head.every / h, "n_har": hh.n_har,
            })
    return rows_out


def _pool(recs: list[dict], h: int, split: str) -> dict:
    rs = [r for r in recs if r["h"] == h and r["split"] == split]
    if not rs:
        return {}
    cat = lambda k: np.concatenate([r[k] for r in rs])                       # noqa: E731
    noi = lambda r: np.arange(0, r["n"], h)                                  # noqa: E731
    yn = np.concatenate([r["y"][noi(r)] for r in rs])
    mn = np.concatenate([r["med"][noi(r)] for r in rs])
    mcn = np.concatenate([r["med_c"][noi(r)] for r in rs])
    hn = np.concatenate([r["hm"][noi(r)] for r in rs])
    un = np.concatenate([r["um"][noi(r)] for r in rs])
    d = cat("c_t") - cat("c_b")
    qh, qb = cat("ql_h"), cat("ql_b")
    return {"n": len(d), "n_nonov": len(yn), "rel_tide": cat("c_t").mean() / cat("c_b").mean() - 1.0,
            "rel_comb": cat("c_c").mean() / cat("c_b").mean() - 1.0, "rel_unc": cat("c_u").mean() / cat("c_b").mean() - 1.0,
            "dm_t": float(d.mean() / np.sqrt(nw_var_mean(d, h))) if nw_var_mean(d, h) > 0 else np.nan,
            "r2": oos_r2(yn, mn, hn), "r2_comb": oos_r2(yn, mcn, hn), "r2_vs_unc": oos_r2(yn, mcn, un),
            "cw_p": clark_west(yn, hn, mn)[1], "cw_p_comb": clark_west(yn, hn, mcn)[1], "cw_p_vs_unc": clark_west(yn, un, mcn)[1],
            "w_mean": float(np.mean([r["w"] for r in rs])),
            "cw_p_daily_comb": clark_west(cat("y"), cat("hm"), cat("med_c"), lags=h)[1],
            "rel_qlike": qh.mean() / qb.mean() - 1.0 if len(qh) else np.nan}


def _f(x, fmt="{:+.1%}") -> str:
    return "n/a" if x is None or not np.isfinite(x) else fmt.format(x)


def survivors(head: MarketHead) -> dict:
    """{h: {predictor: (n kept of 11, standardised median slope b50 x sd(x) or nan)}}"""
    out = {}
    for h, hh in head.heads.items():
        L = hh.loc
        out[h] = {n: (int(L.keep[p].sum()), float(L.b_raw[p, 5] * L.sd[p]) if np.isfinite(L.b_raw[p, 5]) else np.nan, int(L.n[p]))
                  for p, n in enumerate(L.names)}
    return out


def leak_checks(heads: dict, recs: list[dict], n_dates: int = 8) -> list[str]:
    """Automated leak diagnostics. (1) Point-in-time: predictors and HAR inputs at row r rebuilt from data truncated
    at r (sessions <= r, PIT rows available by cutoff(r)) must equal the full build exactly. (2) For every cell with
    R^2 > 10%: the R^2 when the same model is fed predictors 21 sessions staler (a timing leak would collapse), the
    spread of the combination median across dates, and the gap between the unconditional median and the mean."""
    any_head = next(iter(heads.values()))
    md = any_head.data
    rows = sorted({int(r) for hd in heads.values() for hh in hd.heads.values() for r in
                   np.r_[hh.split.val[:: max(len(hh.split.val) // 2, 1)], hh.split.test[:: max(len(hh.split.test) // 2, 1)]]})
    rows = rows[:: max(len(rows) // n_dates, 1)][:n_dates]
    worst, nan_ok = 0.0, True
    for r in rows:
        mt = md.truncated(r)
        a, b = np.r_[mt.X[r], mt.har_F[r], mt.har_A[r]], np.r_[md.X[r], md.har_F[r], md.har_A[r]]
        nan_ok &= bool(np.array_equal(np.isfinite(a), np.isfinite(b)))
        if np.isfinite(a).any():
            worst = max(worst, float(np.nanmax(np.abs(a - b))))
    L = ["## Leak checks (automated)", "",
         f"- Point-in-time rebuild on {len(rows)} validation / test dates ({', '.join(str(md.dates[r].date()) for r in rows)}): "
         f"max |difference| of the predictors and HAR inputs = {worst:.3g}; missing-value pattern identical: {nan_ok}."]
    flagged = [r for r in recs if max(np.nan_to_num(r["r2"], nan=-9), np.nan_to_num(r["r2_comb"], nan=-9)) > 0.10]
    for r in flagged:
        hd = heads[r["fold"]]
        hh = hd.heads[r["h"]]
        h = r["h"]
        Z, _ = md.targets(h)
        rr = getattr(hh.split, r["split"])
        rr = rr[np.isfinite(Z[rr])][::h]
        y = Z[rr]
        fresh, stale = hh.loc.predict(md.X[rr])[:, 5], hh.loc.predict(md.X[rr - 21])[:, 5]
        hm = np.full(len(rr), hh.hm)
        L.append(f"- {r['fold']} h={h} {r['split']} (R2 tide {_f(r['r2'])}, comb {_f(r['r2_comb'])}, {len(rr)} non-overlapping dates): "
                 f"comb median R2 with X[t-21] {_f(oos_r2(y, stale, hm))} vs {_f(oos_r2(y, fresh, hm))} fresh; comb median ranges "
                 f"{fresh.min():+.2f}..{fresh.max():+.2f} (sd {fresh.std():.3f}); unconditional median {hh.loc.q0[5]:+.2f} vs training mean "
                 f"{hh.hm:+.2f}; realised mean of y {y.mean():+.2f}; R2 comb vs the unconditional median {_f(r['r2_vs_unc'])}.")
    if not flagged:
        L.append("- no cell has R^2 > 10%.")
    return L + [""]


def write_report(recs: list[dict], surv: dict, folds: list[str], horizons, extra: list[str] | None = None, path=None,
                 tail: list[str] | None = None) -> str:
    from marketcast import REPORTS
    from marketcast.util import write_text

    L = ["# Q4.3 Market head (the tide): evaluation", "",
         f"Generated {pd.Timestamp.now().isoformat(timespec='seconds')} by `python -m marketcast.baselines.market_head` "
         f"(src/marketcast/baselines/market_head.py). Folds {', '.join(folds)}; horizons {', '.join(map(str, horizons))}.", "",
         "Target: Z_M,h = sum of the next h daily log returns of the traded-value-weighted MC500 aggregate (`mkt_ell`, held-out "
         "companies excluded) / (EWMA sigma_M,t sqrt h). Variance target: the h-window sum of the Nifty 50 OHLC RV2 (`m_rv2`, "
         "rv_method = ohlc). B0-market: Z ~ N(0, s^2), s = training std of daily market z; variance h sigma^2 exp(2 mu_v + 2 sd_v^2). "
         "Tide = w_h x (equal-weighted sign-restricted univariate QR combination) + (1 - w_h) x B0, w_h chosen on the fold's "
         "validation dates. Layout (D-37): h <= 63 test = validation year + 1; h = 84, 126 test = validation year + 2.", "",
         "Columns: CRPS is the quantile-integral CRPS (2 x mean pinball over 1,000 levels of the 11-knot quantile function, the "
         "same rule for every model) relative to B0-market on identical dates (negative = better); `comb` = the unshrunk "
         "combination (w = 1), `unc` = its unconditional quantiles (every slope zeroed); DM t = Newey-West (lag h) t of the daily "
         "CRPS difference tide - B0. R2 = out-of-sample R^2 of the median vs the training historical mean on NON-overlapping "
         "dates (every h-th date; n_nonov of them); CW p = one-sided Clark-West p (daily dates, Newey-West lag h). QLIKE: "
         "HAR-IV vs B0-market variance. n_eff = dates / h (independent windows).", ""]
    if extra:
        L += extra + [""]
    for split in ("val", "test"):
        L += [f"## {'Validation (w_h is chosen here: in-sample for w)' if split == 'val' else 'Test (out of sample)'}", "",
              "| fold | h | n | n_eff | w_h | CRPS tide | DM t | CRPS comb | CRPS unc | R2 tide | R2 comb | R2 comb vs unc | n_nonov | CW p tide | CW p comb | QLIKE HAR vs B0 | anchors (eff) | HAR n |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in recs:
            if r["split"] != split:
                continue
            L.append(f"| {r['fold']} | {r['h']} | {r['n']} | {r['n_eff']:.1f} | {r['w']:.1f} | {_f(r['rel_tide'])} | {_f(r['dm_t'], '{:+.2f}')} | "
                     f"{_f(r['rel_comb'])} | {_f(r['rel_unc'])} | {_f(r['r2'])} | {_f(r['r2_comb'])} | {_f(r['r2_vs_unc'])} | {r['n_nonov']} | "
                     f"{_f(r['cw_p'], '{:.2f}')} | {_f(r['cw_p_comb'], '{:.2f}')} | {_f(r['rel_qlike'])} | {r['n_anchor']} ({r['n_anchor_eff']:.0f}) | {r['n_har']} |")
        L += ["", f"### Pooled over folds ({split})", "",
              "| h | n | n_nonov | mean w_h | CRPS tide | DM t | CRPS comb | CRPS unc | R2 tide | R2 comb | R2 comb vs unc | CW p tide | CW p comb | CW p comb vs unc | CW p comb (daily, NW) | QLIKE HAR vs B0 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for h in horizons:
            p = _pool(recs, h, split)
            if p:
                L.append(f"| {h} | {p['n']} | {p['n_nonov']} | {p['w_mean']:.2f} | {_f(p['rel_tide'])} | {_f(p['dm_t'], '{:+.2f}')} | {_f(p['rel_comb'])} | "
                         f"{_f(p['rel_unc'])} | {_f(p['r2'])} | {_f(p['r2_comb'])} | {_f(p['r2_vs_unc'])} | {_f(p['cw_p'], '{:.2f}')} | "
                         f"{_f(p['cw_p_comb'], '{:.2f}')} | {_f(p['cw_p_vs_unc'], '{:.2f}')} | {_f(p['cw_p_daily_comb'], '{:.2f}')} | {_f(p['rel_qlike'])} |")
        if split == "test":
            L += ["", "Dispersion check (why `unc` beats B0): training std of Z_M,h vs the B0 scale s (mean over folds): " + ", ".join(
                f"h={h}: {np.mean([r['zh_std'] for r in recs if r['h'] == h and r['split'] == 'test']):.2f} vs "
                f"{np.mean([r['z_std'] for r in recs if r['h'] == h and r['split'] == 'test']):.2f}" for h in horizons) + "."]
        L.append("")
    if tail:
        L += tail
    L += ["## Predictors that survived the sign restriction", "",
          "Cell: quantiles (of 11) whose slope kept its declared sign / standardised median slope (b_0.5 x sd(x), Z units per "
          "1 sd, before restriction) / training anchors with the predictor. Sign column = the declared sign.", ""]
    for h in horizons:
        L += [f"### h = {h}", "", "| predictor | sign | " + " | ".join(folds) + " |", "|---|---|" + "---|" * len(folds)]
        for n in PREDICTORS:
            cells = []
            for f in folds:
                k, b, nn = surv.get(f, {}).get(h, {}).get(n, (0, np.nan, 0))
                cells.append(f"{k}/11 {_f(b, '{:+.2f}')} n={nn}")
            L.append(f"| {n} | {'+' if SIGNS[n][0] > 0 else '-'} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Predictor definitions (source, lag, declared sign and reason)", "",
          "| predictor | source | point-in-time lag | sign | reason |", "|---|---|---|---|---|"]
    for n in PREDICTORS:
        L.append(f"| {n} | {SOURCES[n][0]} | {SOURCES[n][1]} | {'+' if SIGNS[n][0] > 0 else '-'} | {SIGNS[n][1]} |")
    text = "\n".join(L) + "\n"
    write_text(text, path or (REPORTS / "market_head_report.md"))
    return text


def expanding_pooled_w(heads: dict, folds: list[str]) -> None:
    """Spec wording "w_h chosen on pooled validation", kept walk-forward: fold k uses the validation CRPS curves of
    folds 1..k (each scored by its own fold's head; every one of those years precedes fold k's test year)."""
    for k, f in enumerate(folds):
        for h, hh in heads[f].heads.items():
            tot = {}
            for g in folds[: k + 1]:
                gh = heads[g].heads[h]
                for w, c in gh.w_curve.items():
                    tot[w] = tot.get(w, 0.0) + gh.n_val * c
            if tot:
                hh.w = min(tot, key=lambda w: (tot[w], w))


def run(folds="F4,F5,F6,F7", horizons=DEFAULT_HORIZONS, series: str = "mc500", every: int = EVERY, har_nonneg: bool = False,
        w_mode: str = "fold"):
    fl = [f.strip() for f in (folds.split(",") if isinstance(folds, str) else folds) if f.strip()]
    heads = {f: MarketHead(horizons, series=series, every=every, har_nonneg=har_nonneg).fit(f) for f in fl}
    if w_mode == "expanding":
        expanding_pooled_w(heads, fl)
    recs, surv = [], {}
    for f in fl:
        recs += evaluate(heads[f])
        surv[f] = survivors(heads[f])
    return recs, surv, heads, fl


VARIANTS = {   # name: (run kwargs, description); the first is the specified head
    "spec": ({}, "as specified: anchors every 21, w_h on the fold's validation year, OLS HAR"),
    "w_expanding": ({"w_mode": "expanding"}, "w_h on the pooled validation years of folds <= k (walk-forward pooled validation)"),
    "har_nonneg": ({"har_nonneg": True}, "HAR slopes constrained >= 0"),
    "every5": ({"every": 5}, "anchors every 5 sessions (QR and HAR)"),
}


def variant_lines(results: dict, horizons) -> list[str]:
    L = ["## Sensitivity variants (pooled over folds)", "",
         "The specified head is `spec`. The other rows change one choice each; they were added AFTER the first run "
         "(F4 validation QLIKE of the OLS HAR at h = 20 / 63 was +79% / +194% on ~30-37 HAR anchors; per-fold w_h flips "
         "between 0 and 1). Any switch must be justified by the VALIDATION columns only.", "",
         "| variant | what | h | val CRPS tide | val QLIKE | val mean w | test CRPS tide | test R2 tide | test R2 vs unc | test QLIKE |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, (recs, desc) in results.items():
        for h in horizons:
            pv, pt = _pool(recs, h, "val"), _pool(recs, h, "test")
            if not pv or not pt:
                continue
            L.append(f"| {name} | {desc} | {h} | {_f(pv['rel_tide'])} | {_f(pv['rel_qlike'])} | {pv['w_mean']:.2f} | {_f(pt['rel_tide'])} | "
                     f"{_f(pt['r2'])} | {_f(pt['r2_vs_unc'])} | {_f(pt['rel_qlike'])} |")
    return L + [""]


def main(folds: str = "F4,F5,F6,F7", horizons=DEFAULT_HORIZONS, series: str = "mc500", variants: bool = True,
         extra: list[str] | None = None) -> int:
    recs, surv, heads, fl = run(folds, horizons, series)
    tail = leak_checks(heads, recs)
    if variants:
        res = {"spec": (recs, VARIANTS["spec"][1])}
        for name, (kw, desc) in list(VARIANTS.items())[1:]:
            res[name] = (run(folds, horizons, series, **kw)[0], desc)
        tail += variant_lines(res, horizons)
    write_report(recs, surv, fl, horizons, extra=extra, tail=tail)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Q4.3 market head (the tide): fit, evaluate, write reports/market_head_report.md")
    ap.add_argument("--folds", default="F4,F5,F6,F7")
    ap.add_argument("--horizons", default=",".join(map(str, DEFAULT_HORIZONS)))
    ap.add_argument("--series", default="mc500", choices=["mc500", "m"])
    ap.add_argument("--no-variants", action="store_true")
    a = ap.parse_args()
    raise SystemExit(main(a.folds, tuple(int(x) for x in a.horizons.split(",")), a.series, variants=not a.no_variants))
