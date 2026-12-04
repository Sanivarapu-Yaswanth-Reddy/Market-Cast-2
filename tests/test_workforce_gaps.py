"""Tests written BEFORE the fixes of reports/workforce_audit_2026-12-02.md (acceptance test before code).

A1  eval compare compares the per-date joint scores (energy / variogram) on identical dates
A2  eval compare adds Holm-adjusted p-values and can pool several folds
A3  every run record carries a hash of the code that ran (git is not on PATH here)
A4  the data snapshot hash depends on file CONTENT, not on where the data lives or when it was copied
A5  gate overrides (train.allow_*) are written into the run registry
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import pytest

from marketcast.eval import compare as C


# ---------------------------------------------------------------- A2: Holm
def test_holm_matches_hand_computation():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.20])
    adj = C.holm(p)
    # sorted finite: 0.01 (x4) = 0.04, 0.03 (x3) = 0.09, 0.04 (x2) = 0.08 -> monotone 0.09, 0.20 (x1) = 0.20
    assert adj[0] == pytest.approx(0.04)
    assert adj[2] == pytest.approx(0.09)
    assert adj[1] == pytest.approx(0.09)          # monotonicity: never below an earlier (smaller-p) step
    assert adj[4] == pytest.approx(0.20)
    assert np.isnan(adj[3])
    assert np.all(adj[np.isfinite(adj)] <= 1.0)


# ---------------------------------------------------------------- helpers: two fake score folders
def _write(root, model, fold, split, cells: pd.DataFrame, dates: pd.DataFrame):
    d = root / "scores" / model
    d.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(d / f"{fold}_{split}.parquet")
    dates.to_parquet(d / f"{fold}_{split}_dates.parquet")


def _fake(rng, dates, better: float):
    keys = [f"K{i}" for i in range(30)]
    rows = []
    for d in dates:
        for k in keys:
            for h in (1, 20):
                base = 0.6 + 0.05 * rng.standard_normal()
                rows.append({"date": d, "key": k, "h": h, "heldout": k in ("K0", "K1"), "crps": base - better,
                             "qlike": 0.3 + 0.01 * rng.standard_normal()})
    cells = pd.DataFrame(rows)
    per = pd.DataFrame({"date": dates, "energy_h20": 1.0 - better + 0.01 * rng.standard_normal(len(dates)),
                        "variogram_h20": 5.0 + 0.1 * rng.standard_normal(len(dates))})
    return cells, per


@pytest.fixture()
def fake_reports(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    for fold, year in (("F4", 2019), ("F5", 2020)):
        dates = pd.date_range(f"{year}-01-01", periods=40, freq="7D")
        cm, pm = _fake(rng, dates, better=0.05)
        cb, pb = _fake(rng, dates, better=0.0)
        _write(tmp_path, "M", fold, "val", cm, pm)
        _write(tmp_path, "R", fold, "val", cb, pb)
    monkeypatch.setattr(C, "REPORTS", tmp_path)
    return tmp_path


# ---------------------------------------------------------------- A1: joint scores
def test_joint_scores_compared_on_identical_dates(fake_reports):
    res = C.compare(["M"], ["R"], "F4", "val")
    joint = res[res["metric"].isin(["energy", "variogram"])]
    assert set(joint["metric"]) == {"energy", "variogram"}
    e = joint[joint["metric"] == "energy"].iloc[0]
    assert e["h"] == 20 and e["dates"] == 40 and e["cells"] == 40      # one joint value per date
    assert e["change_pct"] < -3.0 and e["dm_p"] < 0.01                  # the model's basket is 0.05 better


# ---------------------------------------------------------------- A2: pooling and Holm column
def test_pooled_folds_double_the_dates_and_add_holm(fake_reports):
    one = C.compare(["M"], ["R"], "F4", "val")
    two = C.compare(["M"], ["R"], "F4,F5", "val")
    r1 = one[(one.metric == "crps") & (one.h == 20)].iloc[0]
    r2 = two[(two.metric == "crps") & (two.h == 20)].iloc[0]
    assert r2["dates"] == 2 * r1["dates"] and r2["cells"] == 2 * r1["cells"]
    assert "dm_p_holm" in two
    assert ((two["dm_p_holm"] >= two["dm_p"] - 1e-12) | two["dm_p"].isna()).all()
    assert r2["folds"] == "F4,F5"


# ---------------------------------------------------------------- A3 / A5: run record
def test_run_record_has_code_hash_and_overrides(tmp_path, monkeypatch):
    from marketcast.train import logging as L

    monkeypatch.setattr(L, "RUNS", tmp_path)
    cfg = {"name": "x", "train": {"allow_before_g2": True, "allow_foo": False, "lr": 1e-4}}
    rl = L.RunLogger("x-F4-s0", cfg, "F4", 0, "content:abc")
    assert rl.meta["code_hash"].startswith("sha256:") and len(rl.meta["code_hash"]) > 20
    assert rl.meta["overrides"] == ["allow_before_g2"]
    rec = json.loads((tmp_path / "registry.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rec["overrides"] == ["allow_before_g2"] and rec["code_hash"] == rl.meta["code_hash"]


def test_code_hash_is_stable():
    from marketcast.util import code_hash

    assert code_hash() == code_hash()


# ---------------------------------------------------------------- A4: content hash
def test_snapshot_hash_ignores_location_and_mtime_but_not_content(tmp_path):
    from marketcast.util import snapshot_hash

    a, b = tmp_path / "pc" / "targets", tmp_path / "cloud" / "mc" / "data" / "targets"
    for d in (a, b):
        d.mkdir(parents=True)
        (d / "meta.json").write_text('{"rows": 5}', encoding="utf-8")
    old = time.time() - 86400
    os.utime(b / "meta.json", (old, old))
    ha = snapshot_hash([a / "meta.json"], root=tmp_path / "pc")
    hb = snapshot_hash([b / "meta.json"], root=tmp_path / "cloud" / "mc" / "data")
    assert ha == hb and ha.startswith("content:")
    (b / "meta.json").write_text('{"rows": 6}', encoding="utf-8")
    assert snapshot_hash([b / "meta.json"], root=tmp_path / "cloud" / "mc" / "data") != ha
