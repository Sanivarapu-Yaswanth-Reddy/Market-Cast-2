"""P1.2  Security master, symbol history and ISIN lineage.

The modelling key is `key` = company_id (02 §4.1, D-20). This module documents what each key IS:

  data/pit/ref_security_master.parquet   one row per key: first/last trade date, row count, latest symbol and
                                         ISIN, company name, listing date and face value (EQUITY_L snapshot),
                                         exit status and delisting reason (delisted.csv, Latin-1)
  data/pit/ref_symbol_history.parquet    (key, symbol, valid_from, valid_to): every ticker a company traded under
  data/pit/ref_isin_lineage.parquet      (key, isin, valid_from, valid_to): every ISIN of the company
  reports/P1_symbol_conflicts.csv        tickers that map to more than one company over time (needs a look)

PIT NOTE: EQUITY_L and delisted.csv are snapshots dated 2026-11-16. Names, listing dates and face values are
used for labelling and reports only. `exit_reason` is hindsight and must never become a model feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from marketcast import PIT, RAW, REPORTS
from marketcast.data.build_panel import read_equity
from marketcast.util import get_logger, write_parquet

log = get_logger("data.security_master")
MASTER_PATH = PIT / "ref_security_master.parquet"
SYMHIST_PATH = PIT / "ref_symbol_history.parquet"
LINEAGE_PATH = PIT / "ref_isin_lineage.parquet"
EXIT_GAP_SESSIONS = 10      # no row in the last 10 sessions of the panel = the company has exited


def latest_reference_dir():
    """Newest dated snapshot folder under raw/nse/reference (snapshots accumulate from quarterly re-runs)."""
    root = RAW / "nse" / "reference"
    dirs = sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []
    if not dirs:
        raise FileNotFoundError(f"no reference snapshot under {root}")
    return dirs[-1]


def _runs(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Collapse a (key, date)-sorted frame into intervals of constant `col` per key."""
    chg = (df[col] != df.groupby("key")[col].shift(1)) | (df["key"] != df["key"].shift(1))
    run = chg.cumsum()
    out = df.groupby(run).agg(key=("key", "first"), value=(col, "first"), valid_from=("date", "first"), valid_to=("date", "last"))
    return out.rename(columns={"value": col}).reset_index(drop=True)


def build() -> pd.DataFrame:
    e = read_equity(["date", "key", "isin", "symbol", "series", "is_fund", "turnover"]).sort_values(["key", "date"], ignore_index=True)
    sessions = np.sort(e["date"].unique())
    panel_end_cut = sessions[-EXIT_GAP_SESSIONS]

    sym_hist = _runs(e, "symbol")
    lineage = _runs(e.dropna(subset=["isin"]), "isin")
    write_parquet(sym_hist, SYMHIST_PATH)
    write_parquet(lineage, LINEAGE_PATH)

    g = e.groupby("key", sort=True)
    m = g.agg(first_date=("date", "first"), last_date=("date", "last"), n_rows=("date", "size"), symbol=("symbol", "last"),
              isin=("isin", "last"), last_series=("series", "last"), is_fund=("is_fund", "last"),
              n_symbols=("symbol", "nunique"), n_isins=("isin", "nunique"), median_turnover=("turnover", "median")).reset_index()
    m["exited"] = m["last_date"] < panel_end_cut

    ref = latest_reference_dir()
    m["snapshot_date"] = pd.Timestamp(ref.name)
    eql = pd.read_csv(ref / "EQUITY_L.csv", encoding="latin-1")
    eql.columns = [c.strip() for c in eql.columns]
    eql = eql.rename(columns={"SYMBOL": "symbol_l", "NAME OF COMPANY": "company_name", "DATE OF LISTING": "listing_date",
                              "ISIN NUMBER": "isin", "FACE VALUE": "face_value"})
    eql["listing_date"] = pd.to_datetime(eql["listing_date"], format="%d-%b-%Y", errors="coerce")
    eql["isin"] = eql["isin"].astype(str).str.strip()
    m = m.merge(eql[["isin", "company_name", "listing_date", "face_value"]].drop_duplicates("isin"), on="isin", how="left")
    by_sym = eql.drop_duplicates("symbol_l").set_index("symbol_l")
    miss = m["company_name"].isna()
    m.loc[miss, "company_name"] = m.loc[miss, "symbol"].map(by_sym["company_name"])

    # delisted.csv has no ISIN: join on any symbol the company ever used, keep the entry nearest its last trade
    dl = pd.read_csv(ref / "delisted.csv", encoding="latin-1").iloc[:, :4]
    dl.columns = ["symbol", "dl_company", "delisting_date", "exit_reason"]
    dl["symbol"] = dl["symbol"].astype(str).str.strip()
    dl["delisting_date"] = pd.to_datetime(dl["delisting_date"], format="%d-%b-%y", errors="coerce")
    j = sym_hist[["key", "symbol"]].drop_duplicates().merge(dl, on="symbol").merge(m[["key", "last_date"]], on="key")
    j["dist"] = (j["delisting_date"] - j["last_date"]).dt.days.abs()
    j = j[j["dist"] <= 400].sort_values("dist").drop_duplicates("key")
    m = m.merge(j[["key", "dl_company", "delisting_date", "exit_reason"]], on="key", how="left")
    m["company_name"] = m["company_name"].fillna(m["dl_company"]).fillna(m["symbol"])
    m["exit_reason"] = np.where(m["exited"], m["exit_reason"].fillna("unknown"), None)
    m = m.drop(columns="dl_company")
    write_parquet(m, MASTER_PATH)

    # tickers reused by more than one company: the pre-2011 ISIN backfill can be wrong for exactly these
    conflicts = sym_hist.groupby("symbol").filter(lambda x: x["key"].nunique() > 1).sort_values(["symbol", "valid_from"])
    REPORTS.mkdir(exist_ok=True)
    conflicts.to_csv(REPORTS / "P1_symbol_conflicts.csv", index=False)

    post = e[e["date"] >= "2011-01-01"]
    isin_value_share = float(post.loc[post["isin"].notna(), "turnover"].sum() / post["turnover"].sum())
    shares = m[~m["is_fund"]]
    log.info("security master: %d keys (%d shares, %d funds); exited %d (reason known for %d); "
             "symbols reused by >1 company: %d; ISIN coverage of 2011+ traded value: %.4f",
             len(m), len(shares), int(m["is_fund"].sum()), int(shares["exited"].sum()),
             int((shares["exit_reason"].notna() & (shares["exit_reason"] != "unknown")).sum()),
             conflicts["symbol"].nunique(), isin_value_share)
    return m


def load_master() -> pd.DataFrame:
    if not MASTER_PATH.exists():
        raise FileNotFoundError(f"{MASTER_PATH} missing; run `python -m marketcast data master`")
    return pd.read_parquet(MASTER_PATH)


def resolve_symbol(symbol: str, as_of=None) -> str | None:
    """Ticker -> key, optionally as of a date (uses the symbol history; never a bare ticker join)."""
    h = pd.read_parquet(SYMHIST_PATH)
    h = h[h["symbol"] == symbol]
    if as_of is not None:
        d = pd.Timestamp(as_of)
        hit = h[(h["valid_from"] <= d) & (h["valid_to"] >= d)]
        h = hit if len(hit) else h
    if h.empty:
        return None
    return str(h.sort_values("valid_to")["key"].iloc[-1])


def main() -> int:
    build()
    return 0
