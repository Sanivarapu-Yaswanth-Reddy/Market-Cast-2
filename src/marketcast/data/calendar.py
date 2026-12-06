"""P1.1  Trading calendar and index-name aliases.

TRADING CALENDAR  (data/pit/ref_trading_calendar.parquet, one row per NSE session)
    A session is any date with a cash bhavcopy (02 §3). Columns:
      session_quality      normal | special | partial | outage     (special/outage days are dropped from targets)
      calendar_days_since_prev, weekday, month
      is_monthly_expiry / is_weekly_expiry / days_to_monthly_expiry   from NIFTY contracts in the F&O files
      is_rbi_policy_day    scheduled rate CHANGES only (no-change MPC meetings are not on disk: known gap)
      rbi_unscheduled, is_budget_day, is_election_result_day, is_market_halt
      is_index_rebalance_effective   first session of April and October (semi-annual Nifty reconstitution)
      fy_end_window        last 10 sessions of March;  holiday_adjacent  = next to a break of >= 3 calendar days
    Dated event lists come from configs/calendar_events.yaml (all UNVERIFIED until the owner checks them).

INDEX ALIASES  (configs/index_aliases.yaml)
    NSE renamed most indices twice (S&P CNX Nifty -> CNX Nifty -> Nifty 50). A rename is detected from the data:
    index A stops on date d, index B's next row has  close - chg  (= its own previous close) equal to A's last
    close. Chains are followed to the newest name. `canonical_indices()` applies the map and is what every
    consumer should read instead of the raw indices_daily table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from marketcast import CONFIGS, PIT, PROCESSED, RAW
from marketcast.data.build_panel import read_equity
from marketcast.util import get_logger, load_yaml, write_parquet, write_yaml

log = get_logger("data.calendar")
CAL_PATH = PIT / "ref_trading_calendar.parquet"
ALIAS_PATH = CONFIGS / "index_aliases.yaml"
# Renames that matter most; the detector should find them, this seed guarantees them if a file is missing.
SEED_ALIASES = {"S&P CNX Nifty": "Nifty 50", "CNX Nifty": "Nifty 50", "S&P CNX 500": "Nifty 500", "CNX 500": "Nifty 500",
                "CNX Bank": "Nifty Bank", "CNX IT": "Nifty IT"}


def _dates(cfg: dict, name: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(list(cfg.get(name) or [])))


def build_calendar() -> pd.DataFrame:
    e = read_equity(["date", "turnover"])
    cal = e.groupby("date").agg(n_rows=("turnover", "size"), total_turnover=("turnover", "sum")).reset_index()
    cal = cal.sort_values("date", ignore_index=True)
    cfg = load_yaml("calendar_events.yaml")
    d = pd.DatetimeIndex(cal["date"])
    cal["is_trading_day"] = True
    cal["weekday"] = d.weekday
    cal["month"] = d.month
    cal["calendar_days_since_prev"] = cal["date"].diff().dt.days.fillna(1).astype(int)
    days_to_next = (-cal["date"].diff(-1).dt.days).fillna(1).astype(int)

    # ---- session quality: config lists first, then data-driven detection of thin / weekend sessions
    q = pd.Series("normal", index=cal.index)
    med = cal["total_turnover"].rolling(20, min_periods=5).median().shift(1)
    thin = cal["total_turnover"] < float(cfg.get("thin_session_ratio", 0.35)) * med
    q[thin | (cal["weekday"] >= 5)] = "special"
    for name, label in [("special_sessions", "special"), ("partial_sessions", "partial"), ("outage_sessions", "outage")]:
        listed = _dates(cfg, name)
        missing = listed.difference(d)
        if len(missing):
            log.warning("calendar_events.%s: not sessions in the data, ignored: %s", name, [str(x.date()) for x in missing])
        q[d.isin(listed)] = label
    cal["session_quality"] = q
    for col, name in [("is_market_halt", "market_halts"), ("is_budget_day", "budget_days"),
                      ("is_election_result_day", "election_result_days"), ("rbi_unscheduled", "rbi_unscheduled")]:
        listed = _dates(cfg, name)
        missing = listed.difference(d)
        if len(missing):
            log.warning("calendar_events.%s: not sessions in the data, ignored: %s", name, [str(x.date()) for x in missing])
        cal[col] = d.isin(listed)

    # ---- RBI: dates on which the repo rate changed (announcement = effective date in the file)
    rbi_path = RAW / "macro" / "rbi" / "rbi_policy_rate_changes.csv"
    if rbi_path.exists():
        rbi = pd.read_csv(rbi_path, parse_dates=["effective_date"])
        ch = rbi.loc[rbi["repo"].notna(), "effective_date"]
        # a change announced on a non-session takes effect for the market on the next session
        pos = np.searchsorted(d.values, ch.values)
        hit = np.zeros(len(d), dtype=bool)
        hit[pos[pos < len(d)]] = True
        cal["is_rbi_policy_day"] = hit & ~cal["rbi_unscheduled"]
    else:
        log.warning("RBI policy file missing: is_rbi_policy_day is all False")
        cal["is_rbi_policy_day"] = False

    # ---- derivative expiries from the contracts NIFTY actually listed (PIT: a listed expiry is public)
    cal["is_monthly_expiry"], cal["is_weekly_expiry"] = False, False
    exp_path = PROCESSED / "fo_expiries.parquet"
    monthly = pd.DatetimeIndex([])
    if exp_path.exists():
        ex = pd.read_parquet(exp_path)
        ex = ex[ex["underlying"] == "NIFTY"]
        monthly = pd.DatetimeIndex(sorted(ex.loc[ex["kind"] == "fut", "expiry"].unique()))
        weekly = pd.DatetimeIndex(sorted(ex.loc[ex["kind"] == "opt", "expiry"].unique())).difference(monthly)
        cal["is_monthly_expiry"] = d.isin(monthly)
        cal["is_weekly_expiry"] = d.isin(weekly)
    else:
        log.warning("fo_expiries.parquet missing: expiry flags are all False (run build-panel --only fo)")
    # sessions until the next monthly expiry (0 on expiry day; capped at 30; 30 when unknown / before 2010)
    nxt = np.searchsorted(monthly.values, d.values, side="left")
    idx_of = d.get_indexer(monthly)
    dte = np.full(len(d), 30)
    ok = nxt < len(monthly)
    tgt = np.where(ok, idx_of[np.minimum(nxt, max(len(monthly) - 1, 0))] if len(monthly) else -1, -1)
    has = ok & (tgt >= 0)
    dte[has] = np.minimum(tgt[has] - np.arange(len(d))[has], 30)
    cal["days_to_monthly_expiry"] = dte

    ym = pd.Series(d.year * 100 + d.month)
    first_of_month = ym != ym.shift(1)
    cal["is_index_rebalance_effective"] = (first_of_month & pd.Series(d.month).isin([4, 10])).to_numpy()
    rank_from_end = cal.groupby(ym.to_numpy())["date"].rank(ascending=False, method="first")
    cal["fy_end_window"] = ((cal["month"] == 3) & (rank_from_end <= 10)).to_numpy()
    cal["holiday_adjacent"] = ((cal["calendar_days_since_prev"] >= 3) & (cal["weekday"] != 0)) | \
                              ((days_to_next >= 3) & (cal["weekday"] != 4)) | (cal["calendar_days_since_prev"] >= 4) | (days_to_next >= 4)
    write_parquet(cal, CAL_PATH)
    per_year = cal.groupby(d.year).size()
    bad = per_year[(per_year < 240) | (per_year > 252)]
    log.info("calendar: %d sessions %s..%s; quality %s; years outside 240-252 sessions: %s", len(cal), d[0].date(), d[-1].date(),
             cal["session_quality"].value_counts().to_dict(), bad.to_dict())
    return cal


def load_calendar() -> pd.DataFrame:
    if not CAL_PATH.exists():
        raise FileNotFoundError(f"{CAL_PATH} missing; run `python -m marketcast data calendar`")
    return pd.read_parquet(CAL_PATH)


def extend_calendar(cal: pd.DataFrame, n: int) -> pd.DataFrame:
    """Append n FUTURE pseudo-sessions (Mon-Fri) so forcings exist for the rollout of the latest dates.

    Exchange holidays in the future are not known to this code, so the appended rows carry `is_projected=True`;
    the live pipeline (P6.1) should replace them with NSE's published holiday list.
    """
    last = pd.Timestamp(cal["date"].iloc[-1])
    fut = pd.bdate_range(last + pd.Timedelta(days=1), periods=n)
    add = pd.DataFrame({"date": fut, "is_trading_day": True, "weekday": fut.weekday, "month": fut.month,
                        "session_quality": "normal", "is_projected": True})
    out = pd.concat([cal.assign(is_projected=False), add], ignore_index=True)
    out["calendar_days_since_prev"] = out["date"].diff().dt.days.fillna(1).astype(int)
    for c in out.columns:
        if out[c].dtype == object and c != "session_quality":
            out[c] = out[c].fillna(False)
    bool_cols = [c for c in cal.columns if cal[c].dtype == bool]
    out[bool_cols] = out[bool_cols].fillna(False).astype(bool)
    out["days_to_monthly_expiry"] = out["days_to_monthly_expiry"].fillna(30).astype(int)
    return out


# --------------------------------------------------------------------------- index aliases
def detect_aliases(ix: pd.DataFrame, tol: float = 2e-4) -> dict[str, str]:
    """Find old-name -> new-name renames from level continuity (see module docstring)."""
    ix = ix.sort_values(["index", "date"])
    last_date = ix["date"].max()
    grp = {name: g for name, g in ix.groupby("index")}
    ends = {n: g["date"].iloc[-1] for n, g in grp.items()}
    out: dict[str, str] = {}
    for a, ga in grp.items():
        a_end = ends[a]
        if a_end >= last_date - pd.Timedelta(days=10):
            continue                                   # still alive
        a_close = float(ga["close"].iloc[-1])
        cands = []
        for b, gb in grp.items():
            if b == a or ends[b] <= a_end:
                continue
            after = gb[gb["date"] > a_end]
            if after.empty or (after["date"].iloc[0] - a_end).days > 7:
                continue
            if (gb["date"] <= a_end).sum() > 5:        # B already had its own history: not a rename of A
                continue
            r = after.iloc[0]
            prev = r["close"] - r["chg"] if np.isfinite(r["chg"]) else np.nan
            if np.isfinite(prev) and abs(prev - a_close) <= tol * abs(a_close):
                cands.append(b)
        if len(cands) == 1:
            out[a] = cands[0]
        elif len(cands) > 1:
            log.warning("alias for %r ambiguous: %s (left unmapped)", a, cands)
    return out


def resolve_chains(m: dict[str, str]) -> dict[str, str]:
    """A -> B, B -> C  becomes  A -> C, B -> C. Cycles (should not exist) are cut."""
    out = {}
    for a in m:
        seen, b = {a}, m[a]
        while b in m and m[b] not in seen:
            seen.add(b)
            b = m[b]
        out[a] = b
    return out


def build_index_aliases() -> dict[str, str]:
    ix = pd.read_parquet(PROCESSED / "indices_daily.parquet", columns=["index", "date", "close", "chg"])
    found = detect_aliases(ix)
    merged = resolve_chains({**SEED_ALIASES, **found})
    seeded_only = sorted(set(SEED_ALIASES) - set(found))
    write_yaml({"aliases": dict(sorted(merged.items()))}, ALIAS_PATH,
               header="# Old NSE index name -> current name (P1.1). Detected from level continuity by "
                      "marketcast.data.calendar.build_index_aliases;\n# seeded (not detected) entries: "
                      f"{seeded_only}. Re-generated on every `data calendar` run; edit SEED_ALIASES in code, not this file.")
    log.info("index aliases: %d detected, %d total after seeds/chains", len(found), len(merged))
    return merged


def canonical_indices(columns: list[str] | None = None) -> pd.DataFrame:
    """indices_daily with old names mapped to current ones (one row per (index, date); newest name wins)."""
    cols = None if columns is None else list(dict.fromkeys(["index", "date", *columns]))
    ix = pd.read_parquet(PROCESSED / "indices_daily.parquet", columns=cols)
    alias = (load_yaml(ALIAS_PATH).get("aliases") if ALIAS_PATH.exists() else None) or resolve_chains(SEED_ALIASES)
    ix["is_alias"] = ix["index"].isin(alias)
    ix["index"] = ix["index"].replace(alias)
    # if an old and the new name both report a date, keep the row carrying the current name
    ix = ix.sort_values(["index", "date", "is_alias"]).drop_duplicates(["index", "date"], keep="first")
    return ix.drop(columns="is_alias").reset_index(drop=True)


def main() -> int:
    build_calendar()
    build_index_aliases()
    ix = canonical_indices(["close"])
    n50 = ix[ix["index"] == "Nifty 50"]
    gaps = n50["date"].diff().dt.days
    log.info("Nifty 50 after aliasing: %d rows %s..%s, longest calendar gap %s days", len(n50), n50["date"].min().date(),
             n50["date"].max().date(), int(gaps.max()))
    return 0
