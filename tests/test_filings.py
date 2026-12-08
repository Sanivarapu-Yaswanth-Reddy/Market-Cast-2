"""Acceptance tests for the filings collector (D-50): parsing, symbol extraction, de-duplication, gap detection."""
import pandas as pd

from marketcast.data.filings import COLS, merge, parse_feed

XML = """<rss version="2.0"><channel><title>NSE</title>
<item><title>Tera Software Limited</title>
<link>https://nsearchives.nseindia.in/corporate/TERASOFT_06122026181911_TranscriptEarningCall03122026TSL.pdf</link>
<description>Tera Software Limited has informed the Exchange about Transcript |SUBJECT: Analysts/Institutional Investor Meet/Con. Call Updates</description>
<pubDate>06-Dec-2026 18:19:46</pubDate></item>
<item><title>M&amp;M Limited</title>
<link>https://nsearchives.nseindia.in/corporate/M&amp;M_06122026101500_Outcome.pdf</link>
<description>Board meeting outcome</description><pubDate>06-Dec-2026 10:15:00</pubDate></item>
<item><title>Ideal Technoplast</title>
<link>https://nsearchives.nseindia.in/corporate/xbrl/NOTICE_23813_WebXMLFile_20261206_180317995.xml</link>
<description>x |SUBJECT: Notice</description><pubDate>06-Dec-2026 18:03:18</pubDate></item>
</channel></rss>"""
NOW = pd.Timestamp("2026-12-06 13:00")


def test_parse_feed_fields():
    df = parse_feed(XML, NOW)
    assert list(df.columns) == COLS and len(df) == 3
    assert df.pub_ist.iloc[0] == pd.Timestamp("2026-12-06 18:19:46")
    assert df.symbol.tolist() == ["TERASOFT", "M&M", ""]                 # XBRL links carry no symbol
    assert df.subject.iloc[0].startswith("Analysts/Institutional") and df.subject.iloc[1] == ""


def test_merge_dedupes_and_flags_gaps():
    a = parse_feed(XML, NOW)
    store, n, gap = merge(pd.DataFrame(columns=COLS), a)
    assert n == 3 and not gap                                          # first poll: nothing to have missed
    store2, n2, gap2 = merge(store, a)
    assert n2 == 0 and len(store2) == 3 and not gap2                   # same feed again: no new rows
    later = a.assign(link=a.link + "?2", pub_ist=a.pub_ist + pd.Timedelta(days=1))
    _, n3, gap3 = merge(store2, later)
    assert n3 == 3 and gap3                                            # oldest fetched item newer than all stored


def test_single_instance_lock(tmp_path):
    from marketcast.data.filings import acquire_lock

    a = acquire_lock(tmp_path / "x.lock")
    assert a is not None
    assert acquire_lock(tmp_path / "x.lock") is None           # a second collector is refused
    a.close()
    b = acquire_lock(tmp_path / "x.lock")                      # released with the holder
    assert b is not None
    b.close()
