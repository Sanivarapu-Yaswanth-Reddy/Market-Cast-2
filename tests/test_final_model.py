"""Acceptance tests for the final-model plumbing (D-49): the process-wide vault seal and the trunk leakage rule."""
import json

import numpy as np
import pandas as pd
import pytest

from marketcast.targets.build import ModelPanel
from marketcast.train.q_data import trunk_allowed


@pytest.fixture
def tiny_panel(tmp_path):
    dates = pd.bdate_range("2025-12-24", "2026-01-09")
    keys = ["a", "b", "c"]
    (tmp_path / "meta.json").write_text(json.dumps({"dates": [str(d.date()) for d in dates], "keys": keys}))
    np.save(tmp_path / "z.npy", np.arange(len(dates) * 3, dtype=np.float32).reshape(len(dates), 3))
    np.save(tmp_path / "heldout.npy", np.array([False, True, False]))
    pd.DataFrame({"date": dates, "m_ell": np.arange(len(dates), dtype=float)}).to_parquet(tmp_path / "market.parquet")
    yield tmp_path, dates
    ModelPanel.seal(None)


def test_seal_cuts_every_date_indexed_reader(tiny_panel):
    root, dates = tiny_panel
    ModelPanel.seal("2026-01-01")
    p = ModelPanel(root)
    n = int((dates < "2026-01-01").sum())
    assert len(p.dates) == n and p.dates.max() < pd.Timestamp("2026-01-01")
    assert p["z"].shape == (n, 3)
    assert p.heldout.tolist() == [False, True, False]             # per-key array untouched
    assert pd.DatetimeIndex(p.market().index).max() < pd.Timestamp("2026-01-01")


def test_unsealed_panel_is_whole(tiny_panel):
    root, dates = tiny_panel
    ModelPanel.seal("2026-01-01")
    ModelPanel.seal(None)
    p = ModelPanel(root)
    assert len(p.dates) == len(dates) and p["z"].shape[0] == len(dates) and len(p.market()) == len(dates)


def test_trunk_rule():
    assert trunk_allowed("F7", "F7")
    assert trunk_allowed("F7", "Vault")            # F7 trunk: fitted to 2021, selected on 2022 <= Vault training end 2024
    assert trunk_allowed("F7", "F8")               # selected on 2022 = F8 training end
    assert not trunk_allowed("F7", "F6")           # the F7 trunk saw F6's validation year
    assert not trunk_allowed("Vault", "F7")
    assert not trunk_allowed("nope", "F7")


def test_sealed_panel_drops_later_loadings_refreshes(tiny_panel, tmp_path):
    from marketcast.graph.loadings import Loadings

    root, dates = tiny_panel
    n_all = len(dates)
    lp = tmp_path / "loadings.npz"
    np.savez(lp, refresh_rows=np.array([1, 3, n_all - 2]), keys=np.array(["a", "b", "c"]), sector=np.zeros(3, int),
             sector_names=np.array(["s"]), heldout=np.zeros(3, bool), X_daily=np.zeros((n_all, 1)), M_daily=np.zeros(n_all))
    with pytest.raises(RuntimeError):                       # an unsealed panel that is shorter = a stale build
        Loadings.load(lp, panel=type("P", (), {"keys": ["a", "b", "c"], "dates": dates[:4]})())
    ModelPanel.seal("2026-01-01")
    p = ModelPanel(root)
    L = Loadings.load(lp, panel=p)
    assert L.refresh_rows.tolist() == [1, 3] and L.a["X_daily"].shape[0] == len(p.dates) == L.a["M_daily"].shape[0]


def test_vault_split_d50():
    from marketcast.eval import folds as F

    F.assert_not_vault(pd.DatetimeIndex(["2025-12-31"]))
    with pytest.raises(PermissionError, match="sealed"):
        F.assert_not_vault(pd.DatetimeIndex(["2026-03-02"]))
    with pytest.raises(PermissionError, match="sealed"):                  # live permission does not open the sealed half
        F.assert_not_vault(pd.DatetimeIndex(["2026-06-30", "2026-07-01"]), allow_live=True)
    with pytest.raises(PermissionError, match="live window"):
        F.assert_not_vault(pd.DatetimeIndex(["2026-07-01"]))
    with pytest.raises(PermissionError, match="live window"):             # opening the sealed half does not open live
        F.assert_not_vault(pd.DatetimeIndex(["2026-08-03"]), allow_vault=True, who="test")
    F.assert_not_vault(pd.DatetimeIndex(["2026-07-01", "2026-12-04"]), allow_live=True)
