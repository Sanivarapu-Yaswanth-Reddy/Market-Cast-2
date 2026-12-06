"""P1.5  Self-built point-in-time universes MC500 and MC1000 (02 §5, decision D-03).

RULE (imitates the semi-annual Nifty 500 reconstitution using only data known on the rebalance date)
    1. Rebalance on the last session of March and September.
    2. Eligible: a company share (not a fund/ETF), series EQ on the rebalance date (or BE/BZ if it traded as EQ
       within the last 126 sessions), a row within the last 5 sessions (still listed), traded on >= 90% of the
       last 126 sessions, listed >= 126 sessions (>= 63 when its rank is <= 100: very large new listings).
    3. Rank by average daily traded value over the last 126 sessions (zero for non-traded days).
    4. Top N enter. Buffer: an incumbent stays while rank <= 1.2 N; a new name enters if rank <= 0.8 N or a slot
       is free.  (N = 500: 600 / 400, exactly the numbers in 02 §5.)
    5. Effective from the next session after the rebalance date until the next rebalance date (inclusive).
    6. A member that stops trading mid-period stays a member; its cells are NaN, so it drops out of targets by
       itself while still counting as a (dead) member for survivorship-honest statistics.

Output  data/pit/ref_universe.parquet: (universe, rebalance_date, key, rank, avg_traded_value_6m,
        effective_from, effective_to).  `membership()` turns it into a boolean [T, K] matrix.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from marketcast import PIT, REPORTS
from marketcast.data.security_master import latest_reference_dir
from marketcast.data.wide import Wide, load_wide
from marketcast.data.build_panel import read_equity
from marketcast.util import get_logger, md_table, write_parquet, write_text

log = get_logger("data.universe")
UNIVERSE_PATH = PIT / "ref_universe.parquet"
LOOKBACK = 126
SIZES = {"MC500": 500, "MC1000": 1000}


def rebalance_rows(dates: pd.DatetimeIndex, first_row: int = LOOKBACK) -> np.ndarray:
    """Row numbers of the last session of every March and September (from `first_row` on)."""
    s = pd.Series(np.arange(len(dates)), index=dates)
    last = s.groupby([dates.year, dates.month]).last()
    rows = [int(r) for (y, m), r in last.items() if m in (3, 9) and r >= first_row]
    # the final month of the panel is only a rebalance if the month is complete (next month has started)
    if rows and rows[-1] == len(dates) - 1:
        rows = rows[:-1]
    return np.array(rows, dtype=int)


def select_members(rank: np.ndarray, eligible: np.ndarray, incumbent: np.ndarray, n: int) -> np.ndarray:
    """Apply the buffer rule for one rebalance. rank: 1 = most traded (np.inf if ineligible). Returns bool [K]."""
    keep = incumbent & eligible & (rank <= 1.2 * n)
    forced = ~incumbent & eligible & (rank <= 0.8 * n)
    members = keep | forced
    if members.sum() > n:                       # too many: drop the lowest-ranked incumbents first
        order = np.argsort(np.where(keep & ~forced, -rank, np.inf))   # worst kept incumbents first
        drop = order[: members.sum() - n]
        members[drop] = False
    if members.sum() < n:                       # free slots: best-ranked remaining eligible names
        cand = np.flatnonzero(eligible & ~members)
        cand = cand[np.argsort(rank[cand])][: n - members.sum()]
        members[cand] = True
    return members


def build() -> pd.DataFrame:
    w = load_wide(["turnover"], shares_only=True)
    e = read_equity(["date", "key", "series"], shares_only=True)
    ti, ki = w.dates.get_indexer(e["date"]), pd.Index(w.keys).get_indexer(e["key"])
    is_eq = np.zeros(w.shape, dtype=bool)
    is_eq[ti, ki] = (e["series"] == "EQ").to_numpy()
    del e
    turn = np.nan_to_num(w["turnover"], nan=0.0).astype(np.float64)
    traded = np.isfinite(w["turnover"])
    first_row = np.where(traded.any(axis=0), traded.argmax(axis=0), 10**9)
    csum_turn = np.vstack([np.zeros((1, turn.shape[1])), np.cumsum(turn, axis=0)])
    csum_trd = np.vstack([np.zeros((1, turn.shape[1]), dtype=np.int64), np.cumsum(traded, axis=0)])
    csum_eq = np.vstack([np.zeros((1, turn.shape[1]), dtype=np.int64), np.cumsum(is_eq, axis=0)])

    rbs = rebalance_rows(w.dates)
    out = []
    for name, n in SIZES.items():
        incumbent = np.zeros(len(w.keys), dtype=bool)
        for j, r in enumerate(rbs):
            lo = r + 1 - LOOKBACK
            avg = (csum_turn[r + 1] - csum_turn[lo]) / LOOKBACK
            frac = (csum_trd[r + 1] - csum_trd[lo]) / LOOKBACK
            alive = (csum_trd[r + 1] - csum_trd[max(r - 4, 0)]) > 0
            series_ok = (csum_eq[r + 1] - csum_eq[lo]) > 0          # traded as EQ at least once in the window
            listed = r - first_row + 1
            base = alive & series_ok & (frac >= 0.9) & (avg > 0)
            # two-pass listing-age rule: rank with the lenient 63-session rule, then require 126 unless rank <= 100
            prelim = base & (listed >= LOOKBACK // 2)
            rk = np.full(len(avg), np.inf)
            order = np.argsort(-np.where(prelim, avg, -1.0))
            rk[order[: prelim.sum()]] = np.arange(1, prelim.sum() + 1)
            eligible = prelim & ((listed >= LOOKBACK) | (rk <= 100))
            rank = np.full(len(avg), np.inf)
            order = np.argsort(-np.where(eligible, avg, -1.0))
            rank[order[: eligible.sum()]] = np.arange(1, eligible.sum() + 1)
            members = select_members(rank, eligible, incumbent, n)
            eff_from = w.dates[r + 1]
            eff_to = w.dates[rbs[j + 1]] if j + 1 < len(rbs) else pd.Timestamp("2262-01-01")
            idx = np.flatnonzero(members)
            out.append(pd.DataFrame({"universe": name, "rebalance_date": w.dates[r], "key": w.keys[idx], "rank": rank[idx].astype(int),
                                     "avg_traded_value_6m": avg[idx], "was_incumbent": incumbent[idx],
                                     "effective_from": eff_from, "effective_to": eff_to}))
            incumbent = members
    uni = pd.concat(out, ignore_index=True)
    write_parquet(uni, UNIVERSE_PATH)
    _report(uni, w)
    return uni


def load_universe() -> pd.DataFrame:
    if not UNIVERSE_PATH.exists():
        raise FileNotFoundError(f"{UNIVERSE_PATH} missing; run `python -m marketcast data universe`")
    return pd.read_parquet(UNIVERSE_PATH)


def membership(dates: pd.DatetimeIndex, keys: np.ndarray, name: str = "MC500", uni: pd.DataFrame | None = None) -> np.ndarray:
    """Boolean [T, K]: is company k a member of universe `name` on session t (PIT by construction)."""
    uni = load_universe() if uni is None else uni
    uni = uni[uni["universe"] == name]
    kidx = pd.Index(keys)
    m = np.zeros((len(dates), len(keys)), dtype=bool)
    for (f, t), g in uni.groupby(["effective_from", "effective_to"]):
        r0, r1 = dates.searchsorted(f, "left"), dates.searchsorted(t, "right")
        k = kidx.get_indexer(g["key"])
        m[r0:r1, k[k >= 0]] = True
    return m


def ever_members(name: str = "MC1000") -> np.ndarray:
    """Sorted keys that were ever in the universe: the column set of every model-side array."""
    uni = load_universe()
    return np.sort(uni.loc[uni["universe"] == name, "key"].unique().astype(str))


def _report(uni: pd.DataFrame, w: Wide) -> None:
    L = ["# P1.5 Universe check", "", f"Generated {pd.Timestamp.now().isoformat(timespec='seconds')} by `python -m marketcast data universe`.", ""]
    for name, n in SIZES.items():
        u = uni[uni["universe"] == name]
        per = u.groupby("rebalance_date").agg(members=("key", "size"), new=("was_incumbent", lambda s: int((~s).sum())))
        per["turnover_pct"] = (100 * per["new"] / n).round(1)
        L += [f"## {name}", "", f"- rebalances: {len(per)} ({per.index.min().date()} to {per.index.max().date()})",
              f"- members per period: min {per['members'].min()}, max {per['members'].max()} (target {n})",
              f"- names replaced per rebalance (excluding the first): median {per['turnover_pct'].iloc[1:].median()}%, "
              f"max {per['turnover_pct'].iloc[1:].max()}% (expected 5-12%)", ""]
    # overlap with the official Nifty 500 snapshot (02 §5 validation)
    try:
        ref = latest_reference_dir()
        n500 = pd.read_csv(ref / "index_constituents" / "ind_nifty500list.csv")
        isins = n500["ISIN Code"].astype(str).str.strip()
        e = read_equity(["key", "isin", "date"], years=[int(w.dates[-1].year)]).drop_duplicates("isin", keep="last")
        key_of = e.set_index("isin")["key"]
        off = set(isins.map(key_of).dropna())
        u = uni[uni["universe"] == "MC500"]
        cur = u[u["rebalance_date"] == u["rebalance_date"].max()]
        mine = set(cur["key"])
        tv = cur.set_index("key")["avg_traded_value_6m"]
        L += ["## Overlap with the official Nifty 500 snapshot", "",
              f"- snapshot {ref.name}: {len(isins)} constituents, {len(off)} resolved to a key",
              f"- MC500 (rebalance {cur['rebalance_date'].iloc[0].date()}) members also in Nifty 500: {len(mine & off)} of {len(mine)} "
              f"= {len(mine & off) / max(len(mine), 1):.1%} by count (target >= 80%)",
              f"- share of MC500 traded value that is in Nifty 500: {tv[list(mine & off)].sum() / tv.sum():.1%} (target >= 95%)",
              "- the gap is expected: MC500 ranks by traded value, the index by free-float market cap (gap G4).", ""]
    except Exception as ex:   # the report must not block the build
        L += [f"Overlap check skipped: {type(ex).__name__}: {ex}", ""]
    write_text("\n".join(L), REPORTS / "P1_universe_check.md")
    log.info("universe: %d rows; report reports/P1_universe_check.md", len(uni))


def main() -> int:
    build()
    return 0
