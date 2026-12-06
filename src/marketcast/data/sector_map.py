"""P1.6  Sector map: the hierarchy ("warp") of the sector fabric.

WHAT IS ON DISK vs WHAT THE PLAN WANTS
    The plan's tree is NSE's four-level classification (macro-economic sector -> sector -> industry -> basic
    industry). That document is not on disk (gap G3). What IS on disk: 37 index constituent lists whose
    `Industry` column is NSE's SECTOR level (22 labels). So v1 builds a three-level tree:

        market -> macro_sector (12, fixed NSE mapping) -> sector (22, from constituent lists) -> industry

    where `industry` refines a sector only where a thematic index list supports it (PSU / private banks,
    pharmaceuticals); elsewhere industry == sector. The model code takes the level list from this table, so
    dropping in the official four-level file later needs no model change.

LABEL SOURCES, in priority order (column `source`, with `confidence`)
    1. constituent   any constituent list containing the company's ISIN            confidence 1.0
    2. keyword       reviewed keyword rules on the company name (old/delisted)     confidence 0.4
    3. unclassified  nothing matched                                               confidence 0.0

PIT NOTE (decision D-08): the classification is the 2026-11-16 snapshot applied to all history
(`hindsight_class = True`). A company that changed business is labelled by what it is today.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from marketcast import CONFIGS, PIT, REPORTS
from marketcast.data.security_master import latest_reference_dir, load_master
from marketcast.util import get_logger, load_yaml, md_table, write_parquet, write_text

log = get_logger("data.sector_map")
SECTOR_PATH = PIT / "ref_sector_map.parquet"
LEVELS = ["industry", "sector", "macro_sector"]     # bottom-up; "market" sits above macro_sector

# NSE sector (22) -> macro-economic sector (12). Fixed by NSE's classification structure.
MACRO = {
    "Chemicals": "Commodities", "Construction Materials": "Commodities", "Metals & Mining": "Commodities",
    "Forest Materials": "Commodities",
    "Automobile and Auto Components": "Consumer Discretionary", "Consumer Durables": "Consumer Discretionary",
    "Textiles": "Consumer Discretionary", "Media Entertainment & Publication": "Consumer Discretionary",
    "Realty": "Consumer Discretionary", "Consumer Services": "Consumer Discretionary",
    "Oil Gas & Consumable Fuels": "Energy", "Fast Moving Consumer Goods": "Fast Moving Consumer Goods",
    "Financial Services": "Financial Services", "Healthcare": "Healthcare",
    "Construction": "Industrials", "Capital Goods": "Industrials", "Information Technology": "Information Technology",
    "Services": "Services", "Telecommunication": "Telecommunication", "Power": "Utilities", "Utilities": "Utilities",
    "Diversified": "Diversified", "Unclassified": "Unclassified",
}
# Thematic lists that refine a sector into an industry: file stem -> (required sector, industry label).
REFINE = [("ind_niftypsubanklist", "Financial Services", "PSU Banks"),
          ("ind_nifty_privatebanklist", "Financial Services", "Private Banks"),
          ("ind_niftybanklist", "Financial Services", "Banks - Other"),
          ("ind_niftypharmalist", "Healthcare", "Pharmaceuticals")]
# Ordered keyword rules for names that are in no constituent list (first match wins). UNREVIEWED: 08 §4.
KEYWORDS: list[tuple[str, str, str]] = [
    (r"\bbank", "Financial Services", "Banks - Other"),
    (r"petrochem|petrol|refiner|\boil\b|\bgas\b|\bcoal\b", "Oil Gas & Consumable Fuels", ""),
    (r"pharma|drug|\blab|biotech|health|hospital|medic|remed|life ?scien|diagnos", "Healthcare", ""),
    (r"financ|capital|invest|leasing|securit|insur|credit|holding|wealth|broking|fincorp|finserv|finvest", "Financial Services", ""),
    (r"software|infotech|technolog|computer|info ?sys|\bdata|digital|\bsystems?\b|infoway|cyber", "Information Technology", ""),
    (r"steel|metal|alumin|copper|zinc|mining|mineral|ferro|alloy|\biron\b|ispat|\btubes?\b", "Metals & Mining", ""),
    (r"cement", "Construction Materials", ""),
    (r"sugar|\btea\b|agro|food|beverag|brewer|distill|dairy|tobacco|coffee|edible|\bmilk", "Fast Moving Consumer Goods", ""),
    (r"textile|spinning|\bmills?\b|cotton|synthetic|garment|apparel|fabric|silk|denim|weaving|yarn|fibre|knit", "Textiles", ""),
    (r"power|energy|electricity|hydro|transmission", "Power", ""),
    (r"\bauto|motor|tyre|tractor|forg|bearing|vehicle|wheels", "Automobile and Auto Components", ""),
    (r"chem|fertili|pestic|paint|\bdye|polymer|plast|organic|petro", "Chemicals", ""),
    (r"realty|estate|housing|propert|developers", "Realty", ""),
    (r"construct|infra|project|buildcon|\broads?\b", "Construction", ""),
    (r"telecom|communic|tele", "Telecommunication", ""),
    (r"media|entertain|broadcast|film|\btv\b|publish|print|news", "Media Entertainment & Publication", ""),
    (r"hotel|resort|travel|retail|restaurant|leisure|education", "Consumer Services", ""),
    (r"paper|wood|\bply|board", "Forest Materials", ""),
    (r"shipping|logistic|\bport|transport|airline|aviation|cargo", "Services", ""),
    (r"jewel|appliance|watch|ceramic|glass|footwear|electronics", "Consumer Durables", ""),
    (r"electr|engineer|machin|cable|pump|tools|turbine|equipment|industr|control", "Capital Goods", ""),
]


def read_constituents(ref_dir) -> pd.DataFrame:
    """Union of all constituent lists: one row per (isin, list) with the list's Industry label."""
    rows = []
    for p in sorted((ref_dir / "index_constituents").glob("*.csv")):
        try:
            d = pd.read_csv(p, encoding="latin-1")
        except Exception as e:
            log.warning("skip %s: %s", p.name, e)
            continue
        d.columns = [c.strip() for c in d.columns]
        if not {"Industry", "ISIN Code"} <= set(d.columns):
            continue
        rows.append(pd.DataFrame({"isin": d["ISIN Code"].astype(str).str.strip(), "sector": d["Industry"].astype(str).str.strip(),
                                  "list": p.stem}))
    return pd.concat(rows, ignore_index=True)


def classify_name(name: str) -> tuple[str, str] | None:
    """Keyword fallback: company name -> (sector, industry) or None."""
    s = str(name).lower()
    for pat, sector, industry in KEYWORDS:
        if re.search(pat, s):
            return sector, industry or sector
    return None


def build() -> pd.DataFrame:
    ref = latest_reference_dir()
    master = load_master()
    master = master[~master["is_fund"]].copy()
    lineage = pd.read_parquet(PIT / "ref_isin_lineage.parquet")
    key_of_isin = lineage.drop_duplicates("isin", keep="last").set_index("isin")["key"]

    cons = read_constituents(ref)
    cons["key"] = cons["isin"].map(key_of_isin)
    # fall back on the ISIN prefix (a list may carry a newer ISIN serial than the last one that traded)
    pref_key = pd.Series(master["key"].values, index=master["key"].values)
    cons["key"] = cons["key"].fillna(cons["isin"].str[:9].map(pref_key))
    cons = cons.dropna(subset=["key"])
    # sector = most frequent label across lists (they agree in practice; mode guards against a stray edit)
    sector = cons.groupby("key")["sector"].agg(lambda s: s.mode().iloc[0])
    industry = sector.copy()
    for stem, need, label in REFINE:                      # earlier entries win (PSU/private before "other")
        ks = cons.loc[cons["list"] == stem, "key"].unique()
        hit = [k for k in ks if sector.get(k) == need and industry.get(k) == need]
        industry.loc[hit] = label

    out = master[["key", "isin", "symbol", "company_name"]].copy()
    out["sector"] = out["key"].map(sector)
    out["industry"] = out["key"].map(industry)
    out["source"] = np.where(out["sector"].notna(), "constituent", None)
    out["confidence"] = np.where(out["sector"].notna(), 1.0, np.nan)
    # ---- hand map (configs/sector_manual.yaml), matched on ANY ticker the company ever used
    manual = load_yaml("sector_manual.yaml") if (CONFIGS / "sector_manual.yaml").exists() else {}
    sym_sector = {s: sec for sec, syms in (manual.get("sectors") or {}).items() for s in syms}
    sym_industry = {s: ind for ind, syms in (manual.get("industry") or {}).items() for s in syms}
    hist = pd.read_parquet(PIT / "ref_symbol_history.parquet")[["key", "symbol"]].drop_duplicates()
    hist["m_sector"] = hist["symbol"].map(sym_sector)
    hist["m_industry"] = hist["symbol"].map(sym_industry)
    hit = hist.dropna(subset=["m_sector"]).drop_duplicates("key").set_index("key")
    todo = out["sector"].isna() & out["key"].isin(hit.index)
    out.loc[todo, "sector"] = out.loc[todo, "key"].map(hit["m_sector"])
    out.loc[todo, "industry"] = out.loc[todo, "key"].map(hit["m_industry"]).fillna(out.loc[todo, "sector"])
    out.loc[todo, "source"], out.loc[todo, "confidence"] = "manual", 0.8
    for i in out.index[out["sector"].isna()]:
        hit = classify_name(out.at[i, "company_name"]) or classify_name(out.at[i, "symbol"])
        if hit:
            out.at[i, "sector"], out.at[i, "industry"], out.at[i, "source"], out.at[i, "confidence"] = hit[0], hit[1], "keyword", 0.4
    out["sector"] = out["sector"].fillna("Unclassified")
    out["industry"] = out["industry"].fillna("Unclassified")
    out["source"] = out["source"].fillna("unclassified")
    out["confidence"] = out["confidence"].fillna(0.0)
    unknown = sorted(set(out["sector"]) - set(MACRO))
    if unknown:
        log.warning("sectors without a macro mapping (sent to 'Unclassified'): %s", unknown)
    out["macro_sector"] = out["sector"].map(MACRO).fillna("Unclassified")
    out["valid_from"] = pd.Timestamp(ref.name)
    out["hindsight_class"] = True
    write_parquet(out, SECTOR_PATH)
    _report(out)
    return out


def load_sector_map() -> pd.DataFrame:
    if not SECTOR_PATH.exists():
        raise FileNotFoundError(f"{SECTOR_PATH} missing; run `python -m marketcast data sectors`")
    return pd.read_parquet(SECTOR_PATH)


def _report(sm: pd.DataFrame) -> None:
    L = ["# P1.6 Sector coverage", "", f"Generated {pd.Timestamp.now().isoformat(timespec='seconds')}. Snapshot classification applied to "
         "all history (`hindsight_class`, D-08). Tree: market -> macro_sector -> sector -> industry (gap G3: no basic-industry level).", "",
         "## Node counts", "", f"- macro sectors: {sm['macro_sector'].nunique()}", f"- sectors: {sm['sector'].nunique()}",
         f"- industries: {sm['industry'].nunique()}", f"- companies: {len(sm)}", "",
         "## Label source (all companies ever traded)", "", md_table(sm["source"].value_counts().rename_axis("source").reset_index(name="companies")), ""]
    try:   # coverage of MC500 traded value per year (acceptance: <= 5% unclassified in any year)
        from marketcast.data.universe import load_universe

        u = load_universe()
        u = u[u["universe"] == "MC500"].merge(sm[["key", "source"]], on="key", how="left")
        u["year"] = u["rebalance_date"].dt.year
        tv = u.pivot_table(index="year", columns="source", values="avg_traded_value_6m", aggfunc="sum").fillna(0)
        share = (100 * tv.div(tv.sum(axis=1), axis=0)).round(2)
        L += ["## Share of MC500 traded value by label source, % (acceptance: unclassified <= 5 in every year)", "",
              md_table(share.reset_index()), ""]
        if "unclassified" in share and (share["unclassified"] > 5).any():
            L += [f"**FAILS in years {share.index[share['unclassified'] > 5].tolist()}** - extend KEYWORDS or obtain the NSE classification file (G3).", ""]
        L += ["Keyword-labelled value is low-confidence (0.4) and should be reviewed by hand for the largest names.", ""]
    except FileNotFoundError:
        L += ["(Universe not built yet: traded-value coverage table skipped.)", ""]
    write_text("\n".join(L), REPORTS / "P1_sector_coverage.md")
    log.info("sector map: %d companies, sources %s", len(sm), sm["source"].value_counts().to_dict())


def main() -> int:
    build()
    return 0
