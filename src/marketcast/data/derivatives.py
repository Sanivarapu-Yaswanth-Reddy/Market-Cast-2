"""P1.7  Derivatives features per (date, company) and per index underlying.

INPUT   processed/fo_daily/year=*/part.parquet (built by build_panel.parse_fo_year): per (date, underlying)
        futures OI, near-month settle/expiry, option OI by side, and the at-the-money call/put settle prices
        on the near-month expiry.
OUTPUT  processed/fo_features/stocks.parquet   (date, key, fut_oi, fut_chg_oi, pcr_oi, basis_ann, atm_iv, dte)
        processed/fo_features/index.parquet    same for NIFTY / BANKNIFTY (underlying instead of key)

DEFINITIONS (03 §7 "Derivatives")
    dte        calendar days from date to the near-month expiry
    basis_ann  (fut_near_settle / spot_close - 1) * 365 / dte           (NaN on expiry day)
    atm_iv     Black-76 implied volatility of the near-month ATM option pair, forward = near future settle,
               rate = RBI repo as of the date; mean of the call and put IVs; skipped when the nearest strike
               is more than 5% from the forward or dte < 2
    A stock "has F&O" on a date iff it has a row here; has_fo = 0 is the mask for all derivative channels.

Underlying tickers are mapped to company keys through the SAME-DAY cash symbol (never a bare ticker join
across time, 00 rule 2). OI units changed with the 2024 UDiFF format, which is why features use log
changes and trailing z-scores rather than OI levels across that date.

KNOWN GAP: the F&O ban list (fo_secban archive) is not downloaded; `fo_ban` is absent from the feature set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from marketcast import PROCESSED, RAW
from marketcast.data.build_panel import read_equity, read_fo
from marketcast.util import get_logger, write_parquet

log = get_logger("data.derivatives")
OUT_DIR = PROCESSED / "fo_features"
INDEX_UNDERLYINGS = {"NIFTY": "Nifty 50", "BANKNIFTY": "Nifty Bank"}


def black76_price(f, k, t, sigma, r, call: bool):
    """Black-76 price of a European option on a forward/future. Vectorised."""
    with np.errstate(divide="ignore", invalid="ignore"):
        sd = sigma * np.sqrt(t)
        d1 = (np.log(f / k) + 0.5 * sd * sd) / sd
        d2 = d1 - sd
        df = np.exp(-r * t)
        return df * (f * norm.cdf(d1) - k * norm.cdf(d2)) if call else df * (k * norm.cdf(-d2) - f * norm.cdf(-d1))


def black76_iv(price, f, k, t, r, call: bool, lo: float = 0.01, hi: float = 5.0, iters: int = 60) -> np.ndarray:
    """Implied vol by bisection (the price is monotone in sigma). NaN when the price is outside no-arbitrage
    bounds, inputs are missing, or the root is not inside [lo, hi]."""
    price, f, k, t, r = (np.asarray(x, dtype=float) for x in np.broadcast_arrays(price, f, k, t, r))
    ok = np.isfinite(price) & np.isfinite(f) & np.isfinite(k) & (t > 0) & (price > 0) & (f > 0) & (k > 0)
    ok &= (black76_price(f, k, t, lo, r, call) < price) & (black76_price(f, k, t, hi, r, call) > price)
    a, b = np.full(price.shape, lo), np.full(price.shape, hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        below = black76_price(f, k, t, mid, r, call) < price
        a, b = np.where(below, mid, a), np.where(below, b, mid)
    return np.where(ok, 0.5 * (a + b), np.nan)


def _repo_asof(dates: pd.Series) -> np.ndarray:
    """RBI repo (decimal) known on each date; 6.5% when the file is missing (the IV is barely rate-sensitive)."""
    p = RAW / "macro" / "rbi" / "rbi_policy_rate_changes.csv"
    if not p.exists():
        return np.full(len(dates), 0.065)
    r = pd.read_csv(p, parse_dates=["effective_date"]).dropna(subset=["repo"]).sort_values("effective_date")
    # merge_asof needs identical key dtypes; parquet gives microseconds, read_csv nanoseconds -> force ns on both
    left = pd.DataFrame({"date": pd.to_datetime(dates).to_numpy().astype("datetime64[ns]")}).reset_index().sort_values("date")
    right = r[["effective_date", "repo"]].copy()
    right["effective_date"] = right["effective_date"].to_numpy().astype("datetime64[ns]")
    m = pd.merge_asof(left, right, left_on="date", right_on="effective_date")
    return (m.sort_values("index")["repo"].fillna(6.5) / 100.0).to_numpy()


def add_features(fo: pd.DataFrame, spot: pd.Series) -> pd.DataFrame:
    """Add dte, basis_ann and atm_iv to fo_daily rows. `spot` = cash close aligned to fo rows."""
    fo = fo.copy()
    fo["dte"] = (fo["fut_near_expiry"] - fo["date"]).dt.days.astype(float)
    t = fo["dte"] / 365.0
    with np.errstate(divide="ignore", invalid="ignore"):
        fo["basis_ann"] = np.where(fo["dte"] >= 1, (fo["fut_near_settle"] / spot - 1.0) * 365.0 / fo["dte"], np.nan)
    f, k = fo["fut_near_settle"].to_numpy(float), fo["atm_strike"].to_numpy(float)
    r = _repo_asof(fo["date"])
    usable = (fo["dte"].to_numpy() >= 2) & (np.abs(k / f - 1.0) <= 0.05)
    iv_c = black76_iv(fo["atm_call"].to_numpy(float), f, k, t.to_numpy(), r, call=True)
    iv_p = black76_iv(fo["atm_put"].to_numpy(float), f, k, t.to_numpy(), r, call=False)
    with np.errstate(invalid="ignore"):
        iv = np.nanmean(np.vstack([iv_c, iv_p]), axis=0) if len(fo) else np.array([])
    fo["atm_iv"] = np.where(usable, iv, np.nan)
    return fo


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    fo = read_fo()
    fo["date"] = pd.to_datetime(fo["date"])
    is_idx = fo["is_index"].fillna(False).astype(bool)
    # ---- stocks: map ticker -> key via the same-day cash row
    eq = read_equity(["date", "key", "symbol", "close"], shares_only=True)
    st = fo[~is_idx].merge(eq.rename(columns={"symbol": "underlying"}), on=["date", "underlying"], how="inner")
    unmatched = (~is_idx).sum() - len(st)
    st = add_features(st, st["close"])
    st = st.drop_duplicates(["date", "key"])
    cols = ["date", "key", "fut_oi", "fut_chg_oi", "call_oi", "put_oi", "pcr_oi", "basis_ann", "atm_iv", "dte"]
    write_parquet(st[cols], OUT_DIR / "stocks.parquet")
    # ---- indices: spot from the F&O file itself when present (UDiFF), else the official index close
    ix = fo[is_idx & fo["underlying"].isin(INDEX_UNDERLYINGS)].copy()
    try:
        from marketcast.data.calendar import canonical_indices

        ic = canonical_indices(["close"]).rename(columns={"close": "ix_close"})
        ix["index"] = ix["underlying"].map(INDEX_UNDERLYINGS)
        ix = ix.merge(ic, on=["date", "index"], how="left")
        spot = ix["underlying_px"].where(ix["underlying_px"] > 0, ix["ix_close"])
    except Exception as e:
        log.warning("index spot from indices_daily unavailable (%s); using F&O underlying price only", e)
        spot = ix["underlying_px"]
    ix = add_features(ix, spot)
    write_parquet(ix[["date", "underlying", "fut_oi", "fut_chg_oi", "call_oi", "put_oi", "pcr_oi", "basis_ann", "atm_iv", "dte"]],
                  OUT_DIR / "index.parquet")
    log.info("fo features: %d stock rows (%d underlying-days had no same-day cash symbol), %d index rows; "
             "stock ATM IV coverage %.1f%%", len(st), unmatched, len(ix), 100 * st["atm_iv"].notna().mean())
    _vix_check(ix)
    return st, ix


def _vix_check(ix: pd.DataFrame) -> None:
    """Acceptance (06 P1.7): NIFTY ATM IV should correlate >= 0.9 with India VIX."""
    try:
        from marketcast.data.calendar import canonical_indices

        vix = canonical_indices(["close"])
        vix = vix[vix["index"] == "India VIX"].set_index("date")["close"] / 100.0
        iv = ix[ix["underlying"] == "NIFTY"].set_index("date")["atm_iv"]
        j = pd.concat([iv, vix], axis=1, keys=["iv", "vix"]).dropna()
        j = j[(j.index >= "2013-01-01") & (j.index <= "2025-12-31")]      # vault year excluded from the check
        if len(j) > 100:
            log.info("NIFTY ATM IV vs India VIX %s..%s: corr %.3f on %d days (target >= 0.9); mean IV %.3f vs VIX %.3f",
                     j.index.min().date(), j.index.max().date(), j["iv"].corr(j["vix"]), len(j), j["iv"].mean(), j["vix"].mean())
    except Exception as e:
        log.warning("VIX check skipped: %s", e)


def load_stock_features() -> pd.DataFrame:
    p = OUT_DIR / "stocks.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run `python -m marketcast data derivatives`")
    return pd.read_parquet(p)


def main() -> int:
    build()
    return 0
