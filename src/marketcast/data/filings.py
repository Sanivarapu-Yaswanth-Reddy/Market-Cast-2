"""Company filings collector (D-50: approved 2026-12-06; dev_plan/12 section 3, Tier 2).

    python -m marketcast filings poll              # one poll of NSE's official announcements RSS feed
    python -m marketcast filings pdfs [--limit N]  # download attachments of model-panel companies (paced 1/s)
    python -m marketcast filings loop --every 300  # poll every N seconds (+ PDFs every 6th poll); Ctrl-C to stop

WHY COLLECT NOW: the RSS feed shows only the latest ~70-100 announcements, and there is no permitted way to list
older ones (NSE's internal /api/ is off limits). Text features are only clean after the reader model's training cutoff
(June 2026; D-50), so every day not collected is clean evidence lost.

SOURCE: https://nsearchives.nseindia.com/content/RSS/Online_announcements.xml (NSE's published RSS feed, an archive
file, not /api/). Attachments are archive PDFs / XBRL files linked from each item.

STORE (DATA/raw/filings/):
    nse_rss.parquet   one row per announcement, append-only, deduplicated on `link`:
                      pub_ist (exchange dissemination time, IST, naive), fetched_utc, title (company name), subject,
                      description, link, symbol (from the attachment file name), key (model-panel company or "")
    poll_log.csv      one row per poll: fetched_utc, items, new, oldest_ist, newest_ist, gap (True when the oldest item
                      of this fetch is newer than the newest one already stored: announcements may have been missed)
    pdf/<YYYY-MM>/    attachments of model-panel companies; pdf_log.csv: link, path, bytes, sha256, fetched_utc, status

POINT IN TIME: a filing is usable from `pub_ist`; one published after the 15:30 IST cutoff belongs to the next
session (02 data contract). Nothing here reads prices or outcomes.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from marketcast import DATA
from marketcast.util import get_logger

log = get_logger("data.filings")
FEED = "https://nsearchives.nseindia.com/content/RSS/Online_announcements.xml"
UA = "Mozilla/5.0 (research data client)"
ROOT = DATA / "raw" / "filings"
STORE, POLL_LOG, PDF_LOG = ROOT / "nse_rss.parquet", ROOT / "poll_log.csv", ROOT / "pdf_log.csv"
COLS = ["pub_ist", "fetched_utc", "title", "subject", "description", "link", "symbol", "key"]
_SYM = re.compile(r"/corporate/([A-Z0-9&\-]+?)_\d{14}_")


def parse_feed(xml_text: str, fetched_utc: pd.Timestamp) -> pd.DataFrame:
    """RSS XML -> one row per item (no key mapping yet)."""
    root = ET.fromstring(xml_text.encode("utf-8") if isinstance(xml_text, str) else xml_text)
    rows = []
    for it in root.iter("item"):
        link = (it.findtext("link") or "").strip()
        desc = (it.findtext("description") or "").strip()
        m = _SYM.search(link)
        rows.append({"pub_ist": pd.to_datetime(it.findtext("pubDate"), format="%d-%b-%Y %H:%M:%S", errors="coerce"),
                     "fetched_utc": fetched_utc, "title": (it.findtext("title") or "").strip(),
                     "subject": desc.split("|SUBJECT:", 1)[1].strip() if "|SUBJECT:" in desc else "",
                     "description": desc, "link": link, "symbol": m.group(1) if m else "", "key": ""})
    return pd.DataFrame(rows, columns=COLS)


def symbol_map() -> dict[str, str]:
    """NSE symbol -> company key, using the latest symbol of each key (ref_symbol_history)."""
    h = pd.read_parquet(DATA / "pit" / "ref_symbol_history.parquet").sort_values("valid_to")
    return {str(s): str(k) for k, s in h.groupby("key").symbol.last().items()}


def merge(store: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, int, bool]:
    """Append rows whose link is unseen. gap = the store is non-empty and even the oldest fetched item is newer than
    everything stored, so items between the two may have scrolled off the feed unseen."""
    fresh = new[~new.link.isin(set(store.link))] if len(store) else new
    gap = bool(len(store) and len(new) and new.pub_ist.min() > store.pub_ist.max())
    out = pd.concat([store, fresh], ignore_index=True) if len(store) else fresh.reset_index(drop=True)
    return out, len(fresh), gap


def _get(url: str, timeout: int = 60) -> bytes:
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _append_csv(path: Path, row: dict) -> None:
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def poll() -> dict:
    ROOT.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    new = parse_feed(_get(FEED).decode("utf-8", errors="replace"), now)
    smap = symbol_map()
    new["key"] = new.symbol.map(smap).fillna("")
    store = pd.read_parquet(STORE) if STORE.exists() else pd.DataFrame(columns=COLS)
    out, n_new, gap = merge(store, new)
    out.to_parquet(STORE, index=False)
    rec = {"fetched_utc": now, "items": len(new), "new": n_new, "oldest_ist": new.pub_ist.min(), "newest_ist": new.pub_ist.max(), "gap": gap}
    _append_csv(POLL_LOG, rec)
    (log.warning if gap else log.info)("filings poll: %d items, %d new%s (store %d)", len(new), n_new,
                                       ", GAP: items may have been missed" if gap else "", len(out))
    return rec


def panel_keys() -> set[str]:
    """Companies in the MC500 on the latest panel date (the attachments worth storing)."""
    import numpy as np

    from marketcast.targets.build import ModelPanel

    p = ModelPanel()
    m = np.asarray(p["member500"][-1], dtype=bool)
    return set(map(str, np.asarray(p.keys)[m]))


def fetch_pdfs(limit: int | None = None, per_s: float = 1.0) -> int:
    if not STORE.exists():
        return 0
    s = pd.read_parquet(STORE)
    done = set(pd.read_csv(PDF_LOG).link) if PDF_LOG.exists() else set()
    want = s[s.key.isin(panel_keys()) & ~s.link.isin(done) & (s.link.str.len() > 0)].sort_values("pub_ist")
    if limit:
        want = want.head(limit)
    n = 0
    for r in want.itertuples(index=False):
        t0 = time.time()
        name = r.link.rsplit("/", 1)[-1]
        sub = ROOT / "pdf" / (r.pub_ist.strftime("%Y-%m") if pd.notna(r.pub_ist) else "unknown")
        sub.mkdir(parents=True, exist_ok=True)
        rec = {"link": r.link, "path": "", "bytes": 0, "sha256": "", "fetched_utc": pd.Timestamp.now(tz="UTC").tz_localize(None), "status": ""}
        try:
            b = _get(r.link, timeout=120)
            (sub / name).write_bytes(b)
            rec.update(path=str((sub / name).relative_to(ROOT)), bytes=len(b), sha256=hashlib.sha256(b).hexdigest(), status="ok")
            n += 1
        except Exception as e:                                   # keep going; a failed link is retried only by hand
            rec["status"] = f"error: {str(e)[:80]}"
        _append_csv(PDF_LOG, rec)
        time.sleep(max(0.0, 1.0 / per_s - (time.time() - t0)))
    log.info("filings pdfs: %d downloaded of %d wanted", n, len(want))
    return n


def acquire_lock(path: Path = ROOT / "loop.lock"):
    """Exclusive OS lock held for the life of the process (released automatically when it exits), so two collectors
    never write the store at once. Returns the open handle, or None if another collector holds it."""
    import msvcrt

    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    try:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        fh.close()
        return None
    return fh


def loop(every: int = 300, pdf_every: int = 6) -> None:
    lock = acquire_lock()
    if lock is None:
        log.info("another filings collector is running; exiting")
        return
    i = 0
    while True:
        try:
            poll()
            if i % pdf_every == 0:
                fetch_pdfs()
        except Exception as e:                                   # network hiccup: log and try again next round
            log.warning("filings loop error: %s", str(e)[:200])
            _append_csv(POLL_LOG, {"fetched_utc": pd.Timestamp.now(tz="UTC").tz_localize(None), "items": 0, "new": 0,
                                   "oldest_ist": pd.NaT, "newest_ist": pd.NaT, "gap": f"error: {str(e)[:80]}"})
        i += 1
        time.sleep(every)


def main(cmd: str, limit: int | None = None, every: int = 300) -> int:
    if cmd == "poll":
        poll()
    elif cmd == "pdfs":
        fetch_pdfs(limit)
    else:
        loop(every)
    return 0
