"""P0.3  Raw NSE files -> processed tables, one year at a time (low memory, resumable).

PIPELINE (each stage is idempotent; re-running skips finished years unless --force)
---------------------------------------------------------------------------------
  stage A  parse_cm_year      raw cash bhavcopy zips + delivery MTO  -> processed/_stage/cm/<YYYY>.parquet
                              (plain typed rows, no identity logic; years run in parallel processes)
  stage B  build_identity     scan (symbol, isin, date) of all years -> symbol->ISIN backfill map and the
                              set of ISIN prefixes that must NOT be merged (share classes side by side)
  stage C  finalize_equity    per year, in date order, carrying each company's last close/date/row-count
                              across the year boundary -> processed/equity_daily/year=YYYY/part.parquet
  F&O      parse_fo_year      raw F&O bhavcopy zips -> processed/fo_daily/year=YYYY/part.parquet
                              + processed/fo_expiries.parquet (expiry calendar source)
  indices / FRED              small; rebuilt in one go.

IDENTITY RULES (02 §4.1, decisions D-20 and D-22, progress log 2026-11-16)
-------------------------------------------------------------------------
* company_id = ISIN[:9] only for company shares (ISIN starts with INE) whose ISINs REPLACE each other in time
  (a face-value split issues a new ISIN serial). ISINs that trade side by side (ordinary + DVR) and fund units
  (INF...) keep the full ISIN. Rows without any ISIN get "SYM:<symbol>".
* NSE's PREVCLOSE is NOT adjusted for splits/bonuses and is sometimes a placeholder, so the reference price is
  the company's OWN previous close. Splits/bonuses/consolidations are inferred when the open and the close gap
  both match a standard ratio. `pc` = own previous close x adj_factor = "yesterday's close on today's price
  basis"; every return in the project is close/pc - 1 (03 §1). `pc` is NaN on a first row and across gaps
  longer than `max_gap_days` calendar days, which masks the return instead of inventing one.
* Back-adjusted price LEVELS are deliberately not produced (they are not PIT-safe; models use returns only).

Run:  python -m marketcast data build-panel [--only equity,fo,indices,fred] [--force] [--workers 4]
"""
from __future__ import annotations

import io
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from marketcast import PROCESSED, RAW, REPORTS
from marketcast.util import get_logger, load_yaml, write_parquet, write_text

log = get_logger("data.build_panel")

STAGE_CM = PROCESSED / "_stage" / "cm"
EQUITY_DIR = PROCESSED / "equity_daily"
FO_DIR = PROCESSED / "fo_daily"

# Old bhavcopy (to 2024-07-05) and UDiFF (from 2024-07-08) column names -> one schema.
CM_MAP = {
    "SYMBOL": "symbol", "TckrSymb": "symbol", "SERIES": "series", "SctySrs": "series",
    "ISIN": "isin", "OPEN": "open", "OpnPric": "open", "HIGH": "high", "HghPric": "high",
    "LOW": "low", "LwPric": "low", "CLOSE": "close", "ClsPric": "close", "LAST": "last",
    "LastPric": "last", "PREVCLOSE": "prev_close", "PrvsClsgPric": "prev_close",
    "TOTTRDQTY": "volume", "TtlTradgVol": "volume", "TOTTRDVAL": "turnover",
    "TtlTrfVal": "turnover", "TOTALTRADES": "trades", "TtlNbOfTxsExctd": "trades",
}
FO_MAP = {
    "INSTRUMENT": "instr", "FinInstrmTp": "instr", "SYMBOL": "underlying", "TckrSymb": "underlying",
    "EXPIRY_DT": "expiry", "XpryDt": "expiry", "STRIKE_PR": "strike", "StrkPric": "strike",
    "OPTION_TYP": "opt_type", "OptnTp": "opt_type", "SETTLE_PR": "settle", "SttlmPric": "settle",
    "OPEN_INT": "oi", "OpnIntrst": "oi", "CHG_IN_OI": "chg_oi", "ChngInOpnIntrst": "chg_oi",
    "UndrlygPric": "underlying_px",
}
INSTR = {"FUTSTK": "STF", "FUTIDX": "IDF", "OPTSTK": "STO", "OPTIDX": "IDO"}
CM_NUM = ["open", "high", "low", "close", "last", "prev_close", "volume", "turnover", "trades"]
# Standard split / bonus / consolidation ratios R (earlier prices are multiplied by R).
STD_RATIOS = np.array([1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 6, 1 / 8, 1 / 10, 1 / 20, 2 / 3, 3 / 4, 4 / 5, 5 / 6,
                       2.0, 3.0, 5.0, 10.0])
_DATE_RE = re.compile(r"(\d{8})")


# --------------------------------------------------------------------------- raw readers
def file_date(p: Path) -> pd.Timestamp:
    """Trade date from the file name (cmDDMMMYYYY names were normalised to YYYYMMDD by the downloader)."""
    m = _DATE_RE.search(p.name)
    if not m:
        raise ValueError(f"no YYYYMMDD in file name {p.name}")
    s = m.group(1)
    # MTO files are named MTO_DDMMYYYY on NSE; the downloader stores YYYYMMDD. Accept both.
    try:
        return pd.Timestamp(year=int(s[:4]), month=int(s[4:6]), day=int(s[6:]))
    except ValueError:
        return pd.Timestamp(year=int(s[4:]), month=int(s[2:4]), day=int(s[:2]))


def read_zip_csv(p: Path) -> pd.DataFrame:
    with zipfile.ZipFile(p) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise ValueError("zip holds no csv")
        raw = z.read(names[0])
    df = pd.read_csv(io.BytesIO(raw), dtype=str)
    df.columns = [c.strip() for c in df.columns]
    return df.loc[:, ~df.columns.str.startswith("Unnamed")]


def read_mto(p: Path) -> pd.DataFrame:
    """Delivery file: record type 20 rows = (type, sr, symbol, series, traded qty, deliverable qty, %)."""
    rows = []
    for line in p.read_text(errors="ignore").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if parts and parts[0] == "20" and len(parts) >= 7:
            rows.append(parts[2:7])
    df = pd.DataFrame(rows, columns=["symbol", "series", "mto_qty", "deliv_qty", "deliv_pct"])
    for c in ["mto_qty", "deliv_qty", "deliv_pct"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.drop_duplicates(["symbol", "series"])


def _year_dirs(folder: Path) -> list[int]:
    return sorted(int(d.name) for d in folder.iterdir() if d.is_dir() and d.name.isdigit()) if folder.exists() else []


def _fresh(out: Path, src_dir: Path, pattern: str) -> bool:
    """True when `out` exists and is newer than every raw file of the year (so the stage can be skipped)."""
    if not out.exists():
        return False
    newest = max((p.stat().st_mtime for p in src_dir.glob(pattern)), default=0.0)
    return out.stat().st_mtime >= newest


# --------------------------------------------------------------------------- stage A: cash + delivery
def parse_cm_year(year: int, series: tuple[str, ...] = ("EQ", "BE", "BZ"), force: bool = False) -> tuple[int, int, int]:
    """Parse one year of cash bhavcopies (+ delivery). Returns (year, files parsed, rows). Process-safe."""
    src = RAW / "nse" / "cm_bhavcopy" / str(year)
    out = STAGE_CM / f"{year}.parquet"
    if not force and _fresh(out, src, "*.zip"):
        return year, -1, -1
    mto_dir = RAW / "nse" / "delivery_mto" / str(year)
    mto_by_date = {file_date(m): m for m in mto_dir.glob("*.DAT")} if mto_dir.exists() else {}
    frames, bad = [], 0
    for p in sorted(src.glob("*.zip")):
        try:
            df = read_zip_csv(p).rename(columns=CM_MAP)
        except Exception as e:  # a corrupt download must not kill a 20-year build; it is logged and counted
            bad += 1
            log.warning("skip %s: %s", p.name, e)
            continue
        df = df[[c for c in ["symbol", "series", "isin", *CM_NUM] if c in df.columns]].copy()
        df["symbol"] = df["symbol"].astype(str).str.strip()
        df["series"] = df["series"].astype(str).str.strip()
        df = df[df["series"].isin(series)]
        if df.empty:
            continue
        d = file_date(p)
        df["date"] = d
        m = mto_by_date.get(d)
        if m is not None:
            try:
                df = df.merge(read_mto(m), on=["symbol", "series"], how="left")
            except Exception as e:
                log.warning("delivery skipped for %s: %s", p.name, e)
        frames.append(df)
    if not frames:
        return year, 0, 0
    eq = pd.concat(frames, ignore_index=True)
    for c in CM_NUM:
        eq[c] = pd.to_numeric(eq[c], errors="coerce") if c in eq.columns else np.nan
    for c in ["mto_qty", "deliv_qty", "deliv_pct"]:
        if c not in eq.columns:
            eq[c] = np.nan
    eq["isin"] = eq["isin"].astype("string").str.strip() if "isin" in eq.columns else pd.Series(pd.NA, index=eq.index, dtype="string")
    eq.loc[eq["isin"].isin(["", "nan", "NA"]), "isin"] = pd.NA
    write_parquet(eq, out)
    return year, len(frames), len(eq)


# --------------------------------------------------------------------------- stage B: identity maps
def build_identity(years: list[int]) -> tuple[dict[str, str], set[str]]:
    """Return (symbol -> first observed ISIN, ISIN[:9] prefixes whose ISINs coexist and must stay separate)."""
    ids = pd.concat([pd.read_parquet(STAGE_CM / f"{y}.parquet", columns=["date", "symbol", "isin"]) for y in years],
                    ignore_index=True)
    known = ids.dropna(subset=["isin"]).sort_values("date")
    first_isin = known.drop_duplicates("symbol").set_index("symbol")["isin"].astype(str).to_dict()
    ids["isin"] = ids["isin"].astype(object).where(ids["isin"].notna(), ids["symbol"].map(first_isin))
    ine = ids[ids["isin"].astype(str).str.startswith("INE")]
    span = ine.groupby("isin")["date"].agg(["min", "max"]).reset_index()
    span["pref"] = span["isin"].str[:9]
    span = span.sort_values(["pref", "min"])
    # running max of earlier ISINs' last dates inside the prefix: overlap > 7 days = they trade side by side
    span["prev_max"] = span.groupby("pref")["max"].transform(lambda s: s.cummax().shift(1))
    span["overlap"] = (span["prev_max"] - span["min"]).dt.days > 7
    coexist = set(span.loc[span.groupby("pref")["overlap"].transform("any"), "pref"])
    log.info("identity: %d symbols with an ISIN; %d ISIN prefixes kept separate (share classes)", len(first_isin), len(coexist))
    return first_isin, coexist


def assign_identity(eq: pd.DataFrame, first_isin: dict[str, str], coexist: set[str]) -> pd.DataFrame:
    """Add isin (backfilled), company_id, key and is_fund. Pure function: unit-tested in tests/test_build_panel.py."""
    isin = eq["isin"].astype(object)
    isin = isin.where(isin.notna(), eq["symbol"].map(first_isin))
    s = isin.astype("string")
    is_ine = s.str.startswith("INE").fillna(False).to_numpy(dtype=bool)
    pref = s.str[:9]
    join = is_ine & ~pref.isin(coexist).to_numpy(dtype=bool)
    cid = np.where(join, pref.astype(object), isin)
    cid = np.where(pd.isna(cid), "SYM:" + eq["symbol"].astype(str), cid)
    out = eq.copy()
    out["isin"] = isin
    out["company_id"] = cid
    out["key"] = cid
    out["is_fund"] = s.str.startswith("INF").fillna(False).to_numpy(dtype=bool)
    return out


# --------------------------------------------------------------------------- corporate-action inference
def infer_corporate_actions(open_: np.ndarray, close: np.ndarray, ref: np.ndarray, *, min_price: float = 5.0,
                            open_jump: float = 1.22, unexplained_jump: float = 1.40
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Infer split/bonus/consolidation ratios from price gaps (D-22).

    ref = the company's own previous close (NaN when unusable). An event is declared when
    |ln(open/ref)| > ln(open_jump), ref >= min_price, and BOTH the open gap (within 0.06 in logs) and the close
    gap (within 0.16) match the same standard ratio. Returns (adj_factor, corp_action_flag, jump_unexplained).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = np.log(np.where(open_ > 0, open_, np.nan) / ref)
        lc = np.log(np.where(close > 0, close, np.nan) / ref)
    n = len(ref)
    fac, ok = np.ones(n), np.zeros(n, dtype=bool)
    cand = np.flatnonzero((np.abs(lo) > np.log(open_jump)) & (ref >= min_price))
    if len(cand):
        lstd = np.log(STD_RATIOS)
        jj = np.argmin(np.abs(lo[cand][:, None] - lstd[None, :]), axis=1)
        good = (np.abs(lo[cand] - lstd[jj]) < 0.06) & (np.abs(lc[cand] - lstd[jj]) < 0.16)
        ok[cand[good]] = True
        fac[cand[good]] = STD_RATIOS[jj[good]]
    unexplained = (~ok) & (np.abs(lc) > np.log(unexplained_jump))  # NaN compares False
    return fac, ok, unexplained


# --------------------------------------------------------------------------- stage C: per-year finalize
def finalize_year(eq: pd.DataFrame, carry: pd.DataFrame | None, ca_cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Finish one year given `carry` = each key's last (date, close, row count) from all earlier years.

    Returns (finished rows, updated carry). Splitting the build by year gives identical results to an
    all-in-memory build because the only cross-row state is exactly what `carry` holds.
    """
    max_gap = float(ca_cfg.get("max_gap_days", 10))
    # one row per (company, date): if an old and a new ISIN both trade, keep the more liquid row
    eq = eq.sort_values(["key", "date", "turnover"], ignore_index=True)
    eq = eq.drop_duplicates(["key", "date"], keep="last", ignore_index=True)
    g = eq.groupby("key", sort=False)
    own_prev = g["close"].shift(1)
    prev_date = g["date"].shift(1)
    first = g.cumcount() == 0
    n_before = pd.Series(0, index=eq.index, dtype="int64")
    if carry is not None and len(carry):
        c = carry.set_index("key")
        k = eq.loc[first, "key"]
        own_prev.loc[first] = k.map(c["close"]).to_numpy()
        prev_date.loc[first] = k.map(c["date"]).to_numpy()
        n_before = eq["key"].map(c["n"]).fillna(0).astype("int64")
    eq["gap_days"] = (eq["date"] - prev_date).dt.days.astype("float64")
    ref = own_prev.where((own_prev > 0) & (eq["gap_days"].fillna(1e9) <= max_gap)).to_numpy(dtype=float)
    fac, ok, unexpl = infer_corporate_actions(
        eq["open"].to_numpy(float), eq["close"].to_numpy(float), ref,
        min_price=float(ca_cfg.get("min_price", 5)), open_jump=float(ca_cfg.get("open_jump", 1.22)),
        unexplained_jump=float(ca_cfg.get("unexplained_jump", 1.40)))
    eq["adj_factor"], eq["corp_action_flag"], eq["jump_unexplained"] = fac, ok, unexpl
    eq["pc"] = ref * fac                                   # previous close on today's price basis
    eq["ret_1d"] = eq["close"] / eq["pc"] - 1.0             # price return (dividends missing: gap G2)
    eq["days_listed"] = n_before + g.cumcount()
    last = eq.groupby("key", sort=False).agg(date=("date", "last"), close=("close", "last"), n=("date", "size")).reset_index()
    if carry is not None and len(carry):
        old = carry.set_index("key")
        last["n"] = last["n"] + last["key"].map(old["n"]).fillna(0).astype("int64")
        keep = carry[~carry["key"].isin(last["key"])]
        last = pd.concat([keep, last], ignore_index=True)
    cols = ["date", "key", "company_id", "isin", "symbol", "series", "is_fund", "open", "high", "low", "close", "last",
            "prev_close", "pc", "volume", "turnover", "trades", "mto_qty", "deliv_qty", "deliv_pct", "adj_factor",
            "corp_action_flag", "jump_unexplained", "gap_days", "ret_1d", "days_listed"]
    return eq[cols].sort_values(["date", "key"], ignore_index=True), last


def build_equity(series: tuple[str, ...] = ("EQ", "BE", "BZ"), workers: int = 4, force: bool = False) -> pd.DataFrame:
    """Stages A-C. Returns the per-year summary that is also written to the data-quality report."""
    years = _year_dirs(RAW / "nse" / "cm_bhavcopy")
    if not years:
        raise FileNotFoundError("no raw cash bhavcopy folders; run the downloader first")
    STAGE_CM.mkdir(parents=True, exist_ok=True)
    log.info("stage A: parsing %d years of cash bhavcopy with %d workers", len(years), workers)
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for y, nf, nr in ex.map(parse_cm_year, years, [series] * len(years), [force] * len(years)):
            log.info("  %d: %s", y, "up to date" if nf < 0 else f"{nf} files, {nr:,} rows")
    years = [y for y in years if (STAGE_CM / f"{y}.parquet").exists()]
    first_isin, coexist = build_identity(years)
    ca_cfg = (load_yaml("data.yaml").get("corporate_actions") or {})
    carry, summary = None, []
    for y in years:                                         # strictly in time order: carry flows forward
        eq = assign_identity(pd.read_parquet(STAGE_CM / f"{y}.parquet"), first_isin, coexist)
        done, carry = finalize_year(eq, carry, ca_cfg)
        write_parquet(done, EQUITY_DIR / f"year={y}" / "part.parquet")
        sh = done[~done["is_fund"]]
        summary.append({"year": y, "days": done["date"].nunique(), "rows": len(done), "keys": done["key"].nunique(),
                        "deliv_cov": round(float(done["deliv_pct"].notna().mean()), 3),
                        "isin_missing": round(float(done["isin"].isna().mean()), 4),
                        "events": int(done["corp_action_flag"].sum()), "unexplained": int(sh["jump_unexplained"].sum()),
                        "abs_ret_gt_50pct": int((sh["ret_1d"].abs() > 0.5).sum())})
        log.info("  equity %d: %s", y, summary[-1])
    return pd.DataFrame(summary)


def read_equity(columns: list[str] | None = None, years: list[int] | None = None, shares_only: bool = False) -> pd.DataFrame:
    """Read processed/equity_daily (all years or a subset). The single loader the rest of the code uses."""
    ys = years or sorted(int(p.name.split("=")[1]) for p in EQUITY_DIR.glob("year=*"))
    if not ys:
        raise FileNotFoundError(f"{EQUITY_DIR} is empty; run `python -m marketcast data build-panel`")
    cols = None if columns is None else list(dict.fromkeys(columns + (["is_fund"] if shares_only else [])))
    df = pd.concat([pd.read_parquet(EQUITY_DIR / f"year={y}" / "part.parquet", columns=cols) for y in ys], ignore_index=True)
    if shares_only:
        df = df[~df["is_fund"]]
        if columns is not None and "is_fund" not in columns:
            df = df.drop(columns="is_fund")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- F&O
def fo_one_file(p: Path) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """One F&O bhavcopy -> (per-underlying aggregates, distinct index expiries listed that day)."""
    df = read_zip_csv(p).rename(columns=FO_MAP)
    df = df[[c for c in dict.fromkeys(FO_MAP.values()) if c in df.columns]].copy()
    df["instr"] = df["instr"].str.strip().replace(INSTR)
    for c in ["settle", "oi", "chg_oi", "strike", "underlying_px"]:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    df["underlying"] = df["underlying"].str.strip()
    df["opt_type"] = df["opt_type"].astype(str).str.strip() if "opt_type" in df.columns else ""
    df["expiry"] = pd.to_datetime(df["expiry"], errors="coerce", format="mixed")
    d = file_date(p)
    df = df[df["expiry"] >= d]                                # drop stale rows with past expiries
    fut = df[df["instr"].isin(["STF", "IDF"])].sort_values("expiry")
    if fut.empty:
        return None, None
    near = fut.groupby("underlying").head(1).set_index("underlying")
    agg = fut.groupby("underlying").agg(fut_oi=("oi", "sum"), fut_chg_oi=("chg_oi", "sum"))
    agg["fut_near_settle"] = near["settle"]
    agg["fut_near_expiry"] = near["expiry"]
    agg["is_index"] = near["instr"].eq("IDF")
    agg["underlying_px"] = near["underlying_px"]
    opt = df[df["instr"].isin(["STO", "IDO"]) & df["opt_type"].isin(["CE", "PE"])]
    if len(opt):
        oi = opt.pivot_table(index="underlying", columns="opt_type", values="oi", aggfunc="sum")
        agg["call_oi"] = oi.get("CE")
        agg["put_oi"] = oi.get("PE")
        # At-the-money pair on the SAME expiry as the near future: strike closest to the future's settle.
        o = opt.merge(near[["settle", "expiry"]].rename(columns={"settle": "F"}).reset_index(), on=["underlying", "expiry"])
        if len(o):
            o["dist"] = (o["strike"] - o["F"]).abs()
            k = o.loc[o.groupby("underlying")["dist"].idxmin(), ["underlying", "strike"]]
            atm = o.merge(k, on=["underlying", "strike"]).pivot_table(index="underlying", columns="opt_type", values="settle", aggfunc="first")
            agg["atm_strike"] = k.set_index("underlying")["strike"]
            agg["atm_call"] = atm.get("CE")
            agg["atm_put"] = atm.get("PE")
    for c in ["call_oi", "put_oi", "atm_strike", "atm_call", "atm_put"]:
        if c not in agg.columns:
            agg[c] = np.nan
    agg["pcr_oi"] = agg["put_oi"] / agg["call_oi"].replace(0, np.nan)
    agg["date"] = d
    idx = df[df["instr"].isin(["IDF", "IDO"]) & df["underlying"].isin(["NIFTY", "BANKNIFTY"])]
    exp = idx.assign(kind=np.where(idx["instr"].eq("IDF"), "fut", "opt"))[["underlying", "kind", "expiry"]].drop_duplicates()
    exp["date"] = d
    return agg.reset_index(), exp


def parse_fo_year(year: int, force: bool = False) -> tuple[int, int, int]:
    src = RAW / "nse" / "fo_bhavcopy" / str(year)
    out = FO_DIR / f"year={year}" / "part.parquet"
    out_exp = PROCESSED / "_stage" / "fo_exp" / f"{year}.parquet"
    if not force and _fresh(out, src, "*.zip") and out_exp.exists():
        return year, -1, -1
    aggs, exps, bad = [], [], 0
    for p in sorted(src.glob("*.zip")):
        try:
            a, e = fo_one_file(p)
        except Exception as e_:
            bad += 1
            log.warning("skip %s: %s: %s", p.name, type(e_).__name__, e_)
            continue
        if a is not None:
            aggs.append(a)
            exps.append(e)
    if not aggs:
        return year, 0, bad
    write_parquet(pd.concat(aggs, ignore_index=True), out)
    ex = pd.concat(exps, ignore_index=True)
    # first/last session on which each expiry was listed: an expiry is PIT-known from `first_seen`
    ex = ex.groupby(["underlying", "kind", "expiry"])["date"].agg(first_seen="min", last_seen="max").reset_index()
    write_parquet(ex, out_exp)
    return year, len(aggs), bad


def build_fo(workers: int = 4, force: bool = False) -> None:
    years = _year_dirs(RAW / "nse" / "fo_bhavcopy")
    log.info("F&O: parsing %d years with %d workers", len(years), workers)
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for y, nf, bad in ex.map(parse_fo_year, years, [force] * len(years)):
            log.info("  fo %d: %s", y, "up to date" if nf < 0 else f"{nf} files ({bad} skipped)")
    parts = sorted((PROCESSED / "_stage" / "fo_exp").glob("*.parquet"))
    if parts:
        ex = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        ex = ex.groupby(["underlying", "kind", "expiry"]).agg(first_seen=("first_seen", "min"), last_seen=("last_seen", "max")).reset_index()
        write_parquet(ex, PROCESSED / "fo_expiries.parquet")


def read_fo(columns: list[str] | None = None) -> pd.DataFrame:
    parts = sorted(FO_DIR.glob("year=*/part.parquet"))
    if not parts:
        raise FileNotFoundError(f"{FO_DIR} is empty; run `python -m marketcast data build-panel --only fo`")
    return pd.concat([pd.read_parquet(p, columns=columns) for p in parts], ignore_index=True)


# --------------------------------------------------------------------------- indices and FRED (small)
def build_indices() -> None:
    files = sorted((RAW / "nse" / "indices_close_all").rglob("*.csv"))
    frames = []
    for p in files:
        try:
            df = pd.read_csv(p, dtype=str)
        except Exception as e:
            log.warning("skip %s: %s", p.name, e)
            continue
        df.columns = [c.strip() for c in df.columns]
        frames.append(df)
    if not frames:
        log.warning("no index files found")
        return
    ix = pd.concat(frames, ignore_index=True).rename(columns={
        "Index Name": "index", "Index Date": "date", "Open Index Value": "open", "High Index Value": "high",
        "Low Index Value": "low", "Closing Index Value": "close", "Points Change": "chg", "Change(%)": "chg_pct",
        "Volume": "volume", "Turnover (Rs. Cr.)": "turnover_cr", "P/E": "pe", "P/B": "pb", "Div Yield": "div_yield"})
    ix["date"] = pd.to_datetime(ix["date"], format="%d-%m-%Y", errors="coerce")
    ix["index"] = ix["index"].str.strip()
    for c in ["open", "high", "low", "close", "chg", "chg_pct", "volume", "turnover_cr", "pe", "pb", "div_yield"]:
        ix[c] = pd.to_numeric(ix[c].replace("-", np.nan), errors="coerce")
    ix = ix.dropna(subset=["date", "index"]).drop_duplicates(["index", "date"]).sort_values(["index", "date"])
    write_parquet(ix[["index", "date", "open", "high", "low", "close", "chg", "chg_pct", "volume", "turnover_cr", "pe", "pb", "div_yield"]],
                  PROCESSED / "indices_daily.parquet")
    log.info("indices: %d rows, %d names", len(ix), ix["index"].nunique())


def build_fred() -> None:
    series = []
    for p in sorted((RAW / "global" / "fred").glob("*.csv")):
        if p.name.startswith("_"):
            continue
        try:
            df = pd.read_csv(p)
            df.columns = ["date", p.stem]
            s = pd.to_numeric(df[p.stem], errors="coerce")
            s.index = pd.to_datetime(df["date"], errors="coerce")
            series.append(s[s.index.notna()].rename(p.stem))
        except Exception as e:
            log.warning("skip %s: %s", p.name, e)
    if series:
        wide = pd.concat(series, axis=1).sort_index().rename_axis("date").reset_index()
        write_parquet(wide, PROCESSED / "fred_global.parquet")
        log.info("fred: %d series, %d dates", len(series), len(wide))


# --------------------------------------------------------------------------- report + entry point
def quality_report(summary: pd.DataFrame | None = None) -> Path:
    """reports/data_quality.txt: per-year counts and the known-event spot checks from the progress log."""
    e = read_equity(["date", "key", "symbol", "isin", "close", "ret_1d", "adj_factor", "corp_action_flag", "is_fund"])
    L = [f"MarketCast processed-data report {pd.Timestamp.now().isoformat(timespec='seconds')}",
         f"equity_daily: {len(e):,} rows, {e['key'].nunique():,} keys, {e['date'].min().date()} to {e['date'].max().date()}, "
         f"{e['date'].nunique():,} sessions; fund/ETF rows {e['is_fund'].mean():.2%}"]
    if summary is not None:
        L += ["", summary.to_string(index=False)]
    sh = e[~e["is_fund"]]
    r = sh["ret_1d"]
    L += ["", f"shares only: ret_1d mean {r.mean():.5f} std {r.std():.4f}  |ret|>0.5: {(r.abs() > 0.5).sum():,}  missing: {r.isna().mean():.3%}",
          "Largest |ret_1d| (shares):", sh.loc[r.abs().nlargest(10).index, ["date", "symbol", "close", "ret_1d", "adj_factor"]].to_string(index=False),
          "", "Known-event checks (D-22): expected factor in brackets"]
    for sym, day, want in [("RELIANCE", "2017-09-07", 0.5), ("HDFCBANK", "2019-09-19", 0.5), ("GARFIBRES", "2025-01-03", 0.2),
                           ("KAMDHENU", "2025-01-08", 0.1), ("SHRIRAMFIN", "2025-01-10", 0.2), ("YESBANK", "2020-03-06", 1.0)]:
        row = sh[(sh["symbol"] == sym) & (sh["date"] == day)]
        got = float(row["adj_factor"].iloc[0]) if len(row) else float("nan")
        ret = float(row["ret_1d"].iloc[0]) if len(row) else float("nan")
        L.append(f"  {sym} {day} [{want}]: factor {got}  ret_1d {ret:+.4f}  {'OK' if abs(got - want) < 1e-9 else 'CHECK'}")
    hb = sorted(sh.loc[sh["symbol"] == "HDFCBANK", "isin"].dropna().unique())
    L.append(f"  HDFCBANK ISINs {hb} -> keys {sorted(sh.loc[sh['symbol'] == 'HDFCBANK', 'key'].unique())} (must be one key)")
    return write_text("\n".join(L) + "\n", REPORTS / "data_quality.txt")


def main(only: str = "fred,indices,equity,fo", force: bool = False, workers: int = 4) -> int:
    todo = {s.strip() for s in only.split(",") if s.strip()}
    series = tuple(load_yaml("data.yaml").get("equity_series", ["EQ", "BE", "BZ"]))
    if "fred" in todo:
        build_fred()
    if "indices" in todo:
        build_indices()
    summary = build_equity(series, workers, force) if "equity" in todo else None
    if "fo" in todo:
        build_fo(workers, force)
    if summary is not None:
        log.info("report: %s", quality_report(summary))
    return 0
