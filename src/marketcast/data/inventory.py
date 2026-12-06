"""P0.1 raw-download inventory.

Counts raw files per folder and year from disk (filenames carry YYYYMMDD), summarises
data/manifest.csv, and checks every NSE daily series against the cash-bhavcopy calendar.
Acceptance (06_BUILD_PLAN.md P0.1): cm >= 5,300 files; delivery within 1% of cm;
fo >= 4,100 (2010->); indices >= 3,450 (2012-07->); no gap > 3 consecutive sessions vs cm.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pandas as pd

from marketcast import RAW, REPORTS, DATA

DAILY = {  # folder -> (label, first expected date, minimum file count)
    "cm_bhavcopy": ("cash-market bhavcopy", "2005-01-03", 5300),
    "delivery_mto": ("delivery (MTO)", "2005-01-03", None),
    "fo_bhavcopy": ("F&O bhavcopy", "2010-01-04", 4100),
    "indices_close_all": ("index closes", "2012-07-02", 3450),
}
_DATE = re.compile(r"(20\d{6})")


def _dates(folder: Path) -> pd.DatetimeIndex:
    out = []
    for p in folder.rglob("*"):
        if p.is_file():
            m = _DATE.search(p.name)
            if m:
                out.append(m.group(1))
    return pd.DatetimeIndex(sorted(set(pd.to_datetime(out, format="%Y%m%d"))))


def longest_missing_run(calendar: pd.DatetimeIndex, have: pd.DatetimeIndex) -> tuple[int, str]:
    """Longest run of consecutive calendar sessions absent from `have`; returns (length, first date)."""
    miss = ~calendar.isin(have)
    best, start, run, run_start = 0, "", 0, None
    for d, m in zip(calendar, miss):
        if m:
            run += 1
            run_start = run_start or d
            if run > best:
                best, start = run, str(run_start.date())
        else:
            run, run_start = 0, None
    return best, start


def inventory(raw: Path = RAW, manifest: Path | None = None) -> dict:
    nse = raw / "nse"
    dates = {f: _dates(nse / f) if (nse / f).exists() else pd.DatetimeIndex([]) for f in DAILY}
    cal = dates["cm_bhavcopy"]
    rows, checks = [], []
    for f, (label, first, min_n) in DAILY.items():
        d = dates[f]
        c = cal[cal >= pd.Timestamp(first)]
        run, at = longest_missing_run(c, d) if len(c) else (0, "")
        rows.append({"folder": f, "series": label, "files": len(d),
                     "first": str(d.min().date()) if len(d) else "-", "last": str(d.max().date()) if len(d) else "-",
                     "missing_vs_cm": int((~c.isin(d)).sum()), "longest_gap_sessions": run, "gap_starts": at})
        if min_n:
            checks.append((f"{f} >= {min_n:,} files", len(d) >= min_n, f"{len(d):,}"))
        if f != "cm_bhavcopy":
            checks.append((f"{f}: no gap > 3 sessions vs cm", run <= 3, f"longest {run} from {at or '-'}"))
    if len(cal):
        dl = len(dates["delivery_mto"])
        checks.append(("delivery within 1% of cm", abs(dl - len(cal)) <= 0.01 * len(cal), f"{dl:,} vs {len(cal):,}"))
    per_year = pd.DataFrame({f: pd.Series(1, index=dates[f]).groupby(dates[f].year).sum() for f in DAILY}).fillna(0).astype(int)
    other = {}
    for sub in sorted(p for p in raw.iterdir() if p.is_dir() and p.name != "nse") if raw.exists() else []:
        other[sub.name] = sum(1 for q in sub.rglob("*") if q.is_file())
    ref = nse / "reference"
    if ref.exists():
        other["nse/reference"] = sum(1 for q in ref.rglob("*") if q.is_file())
    man = None
    manifest = manifest or (DATA / "manifest.csv")
    if manifest.exists():
        m = pd.read_csv(manifest)
        m = m.sort_values("fetched_at_utc").drop_duplicates("path", keep="last")
        man = m.groupby(["group", "status"]).size().rename("n").reset_index()
        fails = m[m["status"].astype(str).str.startswith("err")][["group", "status", "url"]]
    else:
        fails = pd.DataFrame()
    return {"summary": pd.DataFrame(rows), "per_year": per_year, "checks": checks, "other": other,
            "manifest": man, "failures": fails}


def _md(df: pd.DataFrame, index: bool = False) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def write_report(out: str | Path | None = None, raw: Path = RAW, manifest: Path | None = None) -> Path:
    inv = inventory(raw, manifest)
    out = Path(out) if out else REPORTS / "P0_raw_inventory.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    L = [f"# P0.1 Raw download inventory", "", f"Generated {dt.datetime.now().isoformat(timespec='seconds')} by "
         "`python -m marketcast data inventory`. Calendar = dates with a cash-market bhavcopy.", "",
         "## Acceptance checks", "", "| Check | Result | Detail |", "|---|---|---|"]
    L += [f"| {n} | {'PASS' if ok else 'FAIL'} | {d} |" for n, ok, d in inv["checks"]]
    L += ["", "## Daily NSE series", "", _md(inv["summary"]), "",
          "## Files per year", "", _md(inv["per_year"].rename_axis("year"), index=True), "", "## Other raw folders (file counts)", ""]
    L += [f"- {k}: {v}" for k, v in inv["other"].items()]
    if inv["manifest"] is not None:
        L += ["", "## Manifest (latest status per file)", "", _md(inv["manifest"])]
        if len(inv["failures"]):
            L += ["", "### Failed fetches", "", _md(inv["failures"])]
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out
