"""Windowless launcher for the filings collector (D-50), started by the Windows scheduled task "MarketCast filings".

    pythonw.exe scripts/filings_service.py      # no console window; output goes to DATA/raw/filings/loop.log

Redirects output to the log file BEFORE importing marketcast (pythonw has no stderr), then runs the 180 s loop. A second
copy exits at once (process lock in data/filings.acquire_lock); the task's hourly trigger restarts a stopped collector.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = Path("C:/Users/PC/OneDrive/Desktop/data/raw/filings/loop.log")
LOG.parent.mkdir(parents=True, exist_ok=True)
sys.stdout = sys.stderr = open(LOG, "a", buffering=1, encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

from marketcast.data.filings import loop  # noqa: E402

loop(every=180)
