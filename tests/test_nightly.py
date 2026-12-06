"""Acceptance tests for the nightly updater (written before marketcast/nightly.py)."""
import datetime as dt
import time

import numpy as np
import pytest

from marketcast import nightly as N


def test_download_window_reaches_back_ten_days():
    assert N.download_start(dt.date(2026, 11, 13)) == dt.date(2026, 11, 3)


def _snap(dates, keys, arr):
    return {"dates": list(dates), "keys": list(keys), "arrays": {"ell": np.asarray(arr, float)}}


def test_drift_zero_when_only_new_rows_and_columns_are_added():
    old = _snap(["d1", "d2"], ["A", "B"], [[1.0, np.nan], [2.0, 3.0]])
    new = _snap(["d1", "d2", "d3"], ["A", "C", "B"], [[1.0, 9.0, np.nan], [2.0, 9.0, 3.0], [5.0, 5.0, 5.0]])
    assert N.history_drift(old, new) == {"ell": 0}


def test_drift_counts_changed_history_cells():
    old = _snap(["d1", "d2"], ["A", "B"], [[1.0, 2.0], [2.0, 3.0]])
    new = _snap(["d1", "d2"], ["B", "A"], [[2.0, 1.0], [3.5, 2.0]])     # key order changed; one cell rewritten
    assert N.history_drift(old, new) == {"ell": 1}


def test_drift_flags_dropped_history():
    old = _snap(["d1", "d2"], ["A", "B"], [[1.0, 2.0], [2.0, 3.0]])
    new = _snap(["d2"], ["A"], [[2.0]])
    d = N.history_drift(old, new)
    assert d["_missing_dates"] == 1 and d["_missing_keys"] == 1


def test_lock_blocks_second_run_and_expires(tmp_path):
    p = tmp_path / "nightly.lock"
    assert N.acquire_lock(p)
    assert not N.acquire_lock(p)
    old = time.time() - 7 * 3600
    import os
    os.utime(p, (old, old))
    assert N.acquire_lock(p)                                   # stale after 6 hours


def test_rebuild_steps_never_touch_folds_or_heldout():
    names = [s for s, _ in N.REBUILD_STEPS]
    assert "folds" not in names and "heldout" not in names
    assert names[0] == "build_panel" and names.index("targets") < names.index("intraday") == len(names) - 1   # features follow the panel
