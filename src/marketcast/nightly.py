"""Nightly data updater (spec 11 Q6, owner request 2026-12-04: "make the nightly updater").

    python -m marketcast nightly                # download -> intraday top-up -> rebuild -> history check -> report
    python -m marketcast nightly --dry-run      # print the plan only
    python -m marketcast nightly --skip-download --skip-intraday

STEPS
 1. lock (data/nightly.lock; a second run exits; stale after 6 h) so two updates never write the same tables
 2. download the last 10 days of published NSE archive files and FRED/global series with the existing resumable
    downloader (scripts/marketcast_download.py; files already on disk are skipped; never NSE /api/ endpoints)
 3. Angel One 15-minute top-up (scripts/angel_intraday.py fetch: resumes each stock from its last bar), skipped
    while the backfill is still running
 4. rebuild the derived tables in dependency order (REBUILD_STEPS). Folds and the held-out company list are
    deliberately NOT rebuilt: they are frozen research design (00 rule 6, D-40), and the held-out list is
    computed from "ever in MC500", so a rebuild could silently move companies in or out of training
 5. history check: every target array is compared, aligned by (date, key), with its pre-update copy on all
    dates that existed before. New rows and new companies are expected; any changed past cell is reported
    (a point-in-time pipeline should only append) and the run exits with code 3 so it is noticed
 6. report reports/nightly/<date>.md (what was downloaded, new last session, rows and companies added, drift)
Forecast issuing is not part of this updater yet: it is added once a model passes its gate (D-40 / D-44).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from marketcast import DATA, REPORTS, ROOT

LOCK = DATA / "nightly.lock"
CHECK_ARRAYS = ("ell", "rv2", "sigma", "z", "med_turn60", "member500", "target_mask")
DOWNLOAD_GROUPS = "reference,global,indices,cm,delivery,fo"


def _step(name):
    def run():
        import importlib

        mod, fn = {"build_panel": ("marketcast.data.build_panel", "main"), "calendar": ("marketcast.data.calendar", "main"),
                   "master": ("marketcast.data.security_master", "main"), "universe": ("marketcast.data.universe", "main"),
                   "sectors": ("marketcast.data.sector_map", "main"), "derivatives": ("marketcast.data.derivatives", "main"),
                   "global": ("marketcast.data.global_align", "main"), "targets": ("marketcast.targets.build", "main"),
                   "intraday": ("marketcast.data.intraday", "build")}[name]
        out = getattr(importlib.import_module(mod), fn)()
        return 0 if name == "intraday" else out           # intraday.build returns the output folder, not a code
    return run


REBUILD_STEPS = [(n, _step(n)) for n in ("build_panel", "calendar", "master", "universe", "sectors", "derivatives", "global", "targets",
                                                  "intraday")]                  # D-45 features follow the panel's rows


def download_start(last_session: dt.date, back_days: int = 10) -> dt.date:
    return last_session - dt.timedelta(days=back_days)


def acquire_lock(path: Path, stale_hours: float = 6.0) -> bool:
    path = Path(path)
    if path.exists() and time.time() - path.stat().st_mtime < stale_hours * 3600:
        return False
    path.write_text(json.dumps({"pid": os.getpid(), "at": dt.datetime.now().isoformat(timespec="seconds")}))
    return True


def snapshot(names=CHECK_ARRAYS) -> dict:
    meta = json.loads((DATA / "targets" / "meta.json").read_text())
    arrs = {}
    for n in names:
        f = DATA / "targets" / f"{n}.npy"
        if f.exists():
            arrs[n] = np.array(np.load(f, mmap_mode="r"))
    return {"dates": [str(d)[:10] for d in meta["dates"]], "keys": [str(k) for k in meta["keys"]], "arrays": arrs}


def history_drift(old: dict, new: dict) -> dict:
    """Changed cells per array on (date, key) pairs present before the update; new rows/columns are ignored."""
    nd, nk = {d: i for i, d in enumerate(new["dates"])}, {k: j for j, k in enumerate(new["keys"])}
    od_keep = [(i, nd[d]) for i, d in enumerate(old["dates"]) if d in nd]
    ok_keep = [(j, nk[k]) for j, k in enumerate(old["keys"]) if k in nk]
    out = {}
    oi, ni = np.array([a for a, _ in od_keep], int), np.array([b for _, b in od_keep], int)
    oj, nj = np.array([a for a, _ in ok_keep], int), np.array([b for _, b in ok_keep], int)
    for name, a in old["arrays"].items():
        if name not in new["arrays"]:
            out[name] = -1
            continue
        x = np.asarray(a)[np.ix_(oi, oj)].astype(np.float64)
        y = np.asarray(new["arrays"][name])[np.ix_(ni, nj)].astype(np.float64)
        same = (x == y) | (np.isnan(x) & np.isnan(y))
        out[name] = int((~same).sum())
    miss_d, miss_k = len(old["dates"]) - len(od_keep), len(old["keys"]) - len(ok_keep)
    if miss_d or miss_k:
        out["_missing_dates"], out["_missing_keys"] = miss_d, miss_k
    return out


def _run(cmd: list[str], log, timeout: int) -> int:
    log(f"$ {' '.join(cmd)}")
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    tail = (p.stdout + p.stderr).strip().splitlines()[-5:]
    for line in tail:
        log(f"    {line}")
    log(f"  rc={p.returncode} in {(time.time() - t0) / 60:.1f} min")
    return p.returncode


def _backfill_running() -> bool:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select -Expand CommandLine"],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return False
    return any("angel_intraday.py" in line and "fetch" in line for line in out.splitlines())


def main(dry_run: bool = False, skip_download: bool = False, skip_intraday: bool = False) -> int:
    today = dt.date.today()
    out_dir = REPORTS / "nightly"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    old = snapshot()
    last = dt.date.fromisoformat(old["dates"][-1])
    start = download_start(last)
    log(f"# Nightly update {today}  (last session before: {last}; {len(old['dates'])} sessions, {len(old['keys'])} companies)")
    plan = [f"download {DOWNLOAD_GROUPS} from {start}" if not skip_download else "download: skipped",
            "Angel One 15-minute top-up" if not skip_intraday else "intraday: skipped",
            "rebuild: " + ", ".join(n for n, _ in REBUILD_STEPS) + " (folds and held-out list frozen)",
            "history check on " + ", ".join(old["arrays"])]
    for p in plan:
        log(f"- {p}")
    if dry_run:
        return 0
    if not acquire_lock(LOCK):
        log("another nightly run holds the lock; exiting")
        return 2
    rc_final = 0
    try:
        py = sys.executable
        if not skip_download:
            _run([py, "scripts/marketcast_download.py", "--only", DOWNLOAD_GROUPS, "--start", str(start), "--fo-start", str(start),
                  "--end", str(today)], log, timeout=3 * 3600)
        if not skip_intraday:
            if _backfill_running():
                log("intraday: the Angel One backfill is still running; top-up skipped tonight")
            elif (ROOT / ".env").exists():
                _run([py, "scripts/angel_intraday.py", "fetch"], log, timeout=3 * 3600)
            else:
                log("intraday: no .env credentials; skipped")
        for name, fn in REBUILD_STEPS:
            t0 = time.time()
            rc = fn() or 0
            log(f"rebuild {name}: rc={rc} in {(time.time() - t0) / 60:.1f} min")
            if rc:
                log(f"rebuild stopped at {name}")
                return 1
        new = snapshot()
        drift = history_drift(old, new)
        bad = {k: v for k, v in drift.items() if v}
        log(f"after: last session {new['dates'][-1]}; +{len(new['dates']) - len(old['dates'])} sessions, "
            f"+{len(set(new['keys']) - set(old['keys']))} companies")
        if bad:
            log(f"HISTORY CHANGED (past cells rewritten): {bad}. Investigate before training or scoring on this data.")
            rc_final = 3
        else:
            log("history check: no past cell changed")
    finally:
        LOCK.unlink(missing_ok=True)
        (out_dir / f"{today}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rc_final
