"""P1.8  Global and macro series: long PIT table and as-of alignment to the India session calendar.

OUTPUTS
    data/pit/global_long.parquet            (series, valid_date, available_at [IST], value)  - the PIT fact table
    data/processed/global_daily_pit/levels.parquet   [session x series] as-of LEVELS: for session t the latest value
                                            with available_at <= cutoff(t) = t 15:30 IST, NaN when older than
                                            the series' max_stale_days

SOURCES AND RULES (02 §2; configs/pit_lags.yaml)
    FRED daily (US rates, FX, oil, VIX, US/Japan equity, credit, EPU)   US date d -> usable from d+1 06:00 IST
    FRED monthly India macro, IMF commodity prices                      month end + conservative lag
    NSDL monthly FPI equity net investment                              month end + 1 day
    RBI repo rate                                                       announcement day 12:00 IST

Feature construction (differences, yoy, z-scores) lives in features/global_nodes.py and runs on the as-of
levels, so a feature can never see a value before it was public.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from marketcast import PIT, PROCESSED, RAW
from marketcast.pit.lags import available_at, cutoffs, load_lags, rule_for
from marketcast.util import IST, get_logger, write_parquet

log = get_logger("data.global_align")
LONG_PATH = PIT / "global_long.parquet"
LEVELS_PATH = PROCESSED / "global_daily_pit" / "levels.parquet"
_MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                       "September", "October", "November", "December"], start=1)}


def _fred_long(lags: dict) -> list[pd.DataFrame]:
    wide = pd.read_parquet(PROCESSED / "fred_global.parquet")
    out = []
    for s in [c for c in wide.columns if c != "date"]:
        v = wide[["date", s]].dropna()
        if v.empty:
            continue
        rule = rule_for(s, pd.DatetimeIndex(v["date"]), lags)
        out.append(pd.DataFrame({"series": s, "valid_date": v["date"].to_numpy(), "value": v[s].to_numpy(dtype=float),
                                 "available_at": available_at(pd.DatetimeIndex(v["date"]), rule)}))
    return out


def _fpi_long(lags: dict) -> list[pd.DataFrame]:
    p = RAW / "flows" / "nsdl_fpi" / "fpi_monthly_net_investment_2002_2026.csv"
    if not p.exists():
        log.warning("FPI file missing: FLOWS node will be empty")
        return []
    f = pd.read_csv(p)
    f = f[f["category"].astype(str).str.strip() == "Equity"].copy()
    f["value"] = pd.to_numeric(f["net_investment_inr_crore"], errors="coerce")
    f["valid_date"] = pd.to_datetime(dict(year=f["year"], month=f["month"].map(_MONTHS), day=1), errors="coerce")
    f = f.dropna(subset=["valid_date", "value"])
    rule = lags["series"]["FPI_EQUITY_NET"]
    return [pd.DataFrame({"series": "FPI_EQUITY_NET", "valid_date": f["valid_date"].to_numpy(), "value": f["value"].to_numpy(),
                          "available_at": available_at(pd.DatetimeIndex(f["valid_date"]), rule)})]


def _rbi_long(lags: dict) -> list[pd.DataFrame]:
    p = RAW / "macro" / "rbi" / "rbi_policy_rate_changes.csv"
    if not p.exists():
        log.warning("RBI file missing: INDIA_RATES repo channels will be empty")
        return []
    r = pd.read_csv(p, parse_dates=["effective_date"]).dropna(subset=["repo"])
    rule = lags["series"]["RBI_REPO"]
    return [pd.DataFrame({"series": "RBI_REPO", "valid_date": r["effective_date"].to_numpy(), "value": r["repo"].to_numpy(dtype=float),
                          "available_at": available_at(pd.DatetimeIndex(r["effective_date"]), rule)})]


def build_long() -> pd.DataFrame:
    lags = load_lags()
    long = pd.concat(_fred_long(lags) + _fpi_long(lags) + _rbi_long(lags), ignore_index=True)
    long = long.sort_values(["series", "available_at", "valid_date"], ignore_index=True)
    write_parquet(long, LONG_PATH)
    log.info("global_long: %d rows, %d series", len(long), long["series"].nunique())
    return long


def asof_levels(long: pd.DataFrame, sessions: pd.DatetimeIndex, lags: dict | None = None) -> pd.DataFrame:
    """[session x series] latest value with available_at <= cutoff(session); NaN when stale beyond the limit.

    Pure function of (long table, sessions): truncating `long` at any timestamp cannot change the rows of
    earlier sessions (the truncation-invariance leakage test relies on this).
    """
    lags = lags or load_lags()
    tz_ns = f"datetime64[ns, {IST}]"                       # merge_asof needs identical key dtypes on both sides
    cuts = pd.DataFrame({"cut": pd.Series(cutoffs(sessions)).astype(tz_ns)})
    long = long.assign(available_at=long["available_at"].astype(tz_ns), valid_date=long["valid_date"].astype("datetime64[ns]"))
    out = {}
    for s, g in long.groupby("series"):
        g = g.sort_values("available_at")
        m = pd.merge_asof(cuts, g[["available_at", "value", "valid_date"]], left_on="cut", right_on="available_at")
        rule = rule_for(s, pd.DatetimeIndex(g["valid_date"]), lags)
        age = (m["cut"].dt.tz_localize(None) - m["valid_date"]).dt.days
        # monthly values are dated the 1st of their month: measure staleness from the month END
        if rule["rule"] in ("month_lag",):
            age = age - 30
        elif rule["rule"] == "year_lag":
            age = age - 365
        out[s] = m["value"].where(age <= float(rule.get("max_stale_days", 1e9))).to_numpy()
    return pd.DataFrame(out, index=pd.DatetimeIndex(sessions, name="date"))


def build_levels(sessions: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    if sessions is None:
        from marketcast.data.calendar import load_calendar

        sessions = pd.DatetimeIndex(load_calendar()["date"])
    long = build_long()
    lv = asof_levels(long, sessions)
    write_parquet(lv.reset_index(), LEVELS_PATH)
    cov = lv.notna().mean().round(3)
    log.info("global levels: %d sessions x %d series; lowest coverage: %s", len(lv), lv.shape[1], cov.nsmallest(5).to_dict())
    return lv


def load_levels() -> pd.DataFrame:
    if not LEVELS_PATH.exists():
        raise FileNotFoundError(f"{LEVELS_PATH} missing; run `python -m marketcast data global`")
    return pd.read_parquet(LEVELS_PATH).set_index("date")


def main() -> int:
    build_levels()
    return 0
