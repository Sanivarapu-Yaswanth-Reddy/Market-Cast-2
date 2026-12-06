"""The D-40 / D-43 gate is computed by code (D-43 rule 8). Written before eval/gate.py.

Synthetic score folders for a model whose runs are named per fold (`M-{fold}`) and the four references the gate
uses (B0, B2 in the short layout; B0_L63, B2_L63 in the 63-session layout), over two folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from marketcast.eval import compare as C
from marketcast.eval import gate as G

FOLDS = ("F5", "F6")


def _cells(rng, dates, hs, crps_shift=0.0, qlike_shift=0.0, cover=0.8):
    keys = [f"K{i}" for i in range(40)]
    rows = []
    for d in dates:
        for k in keys:
            for h in hs:
                rows.append({"date": d, "key": k, "h": h, "heldout": k in ("K0", "K1", "K2", "K3"),
                             "crps": 0.65 - crps_shift + 0.03 * rng.standard_normal(),
                             "qlike": 0.20 - qlike_shift + 0.01 * rng.standard_normal(),
                             "in80": bool(rng.random() < cover), "pit": float(rng.random())})
    return pd.DataFrame(rows)


def _dates(rng, dates, hs, energy_shift=0.0, vario_shift=0.0):
    out = {"date": dates}
    for h in hs:
        out[f"energy_h{h}"] = 5.0 - energy_shift + 0.02 * rng.standard_normal(len(dates))
        out[f"variogram_h{h}"] = 200.0 - vario_shift + 1.0 * rng.standard_normal(len(dates))
    return pd.DataFrame(out)


def _write(root, model, fold, split, cells, dates):
    d = root / "scores" / model
    d.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(d / f"{fold}_{split}.parquet")
    dates.to_parquet(d / f"{fold}_{split}_dates.parquet")


def _build(tmp_path, monkeypatch, model_better=True, vario_worse=False, cover=0.8, hs=(20,), crps_shift=None):
    rng = np.random.default_rng(1)
    for fi, fold in enumerate(FOLDS):
        for split in ("val", "test"):
            dates = pd.date_range(f"{2020 + fi}-01-03", periods=45, freq="7D") + (pd.Timedelta(days=400) if split == "test" else pd.Timedelta(0))
            s = 0.04 if model_better else 0.0
            mh = tuple(hs) + (63,)
            _write(tmp_path, f"M-{fold}", fold, split, _cells(rng, dates, mh, s if crps_shift is None else crps_shift, s / 2, cover),
                   _dates(rng, dates, mh, 0.0, -8.0 if vario_worse else 0.0))
            for ref in ("B0", "B2"):
                _write(tmp_path, ref, fold, split, _cells(rng, dates, tuple(hs)), _dates(rng, dates, tuple(hs)))
            # the 63-session layout is purged: it lacks the last 10 dates of the split
            for ref in ("B0_L63", "B2_L63"):
                _write(tmp_path, ref, fold, split, _cells(rng, dates[:-10], (20, 63)), _dates(rng, dates[:-10], (20, 63)))
    monkeypatch.setattr(C, "REPORTS", tmp_path)
    monkeypatch.setattr(G, "REPORTS", tmp_path)
    monkeypatch.setattr(C, "trials_on", lambda fold: 3)


def test_fold_placeholder_pools_per_fold_runs(tmp_path, monkeypatch):
    _build(tmp_path, monkeypatch)
    a = C.load_scores("M-{fold}", list(FOLDS), "val")
    assert set(a["fold"]) == set(FOLDS) and len(a) == 2 * 45 * 40 * 2


def test_better_model_passes_g1_g2_and_h63_uses_purged_cells(tmp_path, monkeypatch):
    _build(tmp_path, monkeypatch, model_better=True)
    res = G.run_gate("M-{fold}", FOLDS)
    g1 = res["tests"][res["tests"]["family"] == "G1"]
    assert len(g1) == 4 and res["G1"]["pass"] and res["G2"]["pass"]
    h63 = g1[g1["h"] == 63]
    assert (h63["dates"] == 2 * 35).all()                       # only the dates both files hold (purged layout)
    assert (g1["dm_p_holm"] >= g1["dm_p"] - 1e-12).all()
    assert res["G4"]["pass"] and res["verdict"].startswith("monthly and quarterly")


def test_holm_is_within_family_not_across_the_table(tmp_path, monkeypatch):
    _build(tmp_path, monkeypatch, model_better=True)
    res = G.run_gate("M-{fold}", FOLDS)
    t = res["tests"]
    for fam, n in (("G1", 4), ("G2", 2), ("G4", 4)):
        sub = t[t["family"] == fam]
        assert len(sub) == n
        assert np.allclose(sub["dm_p_holm"].to_numpy(), C.holm(sub["dm_p"].to_numpy()), equal_nan=True)


def test_significantly_worse_variogram_fails_g4(tmp_path, monkeypatch):
    _build(tmp_path, monkeypatch, model_better=True, vario_worse=True)
    res = G.run_gate("M-{fold}", FOLDS)
    assert not res["G4"]["pass"]
    assert not res["verdict"].startswith("monthly and quarterly")


def test_no_skill_model_gets_no_return_claim(tmp_path, monkeypatch):
    _build(tmp_path, monkeypatch, model_better=False)
    res = G.run_gate("M-{fold}", FOLDS)
    assert not res["G1"]["pass"]
    assert res["verdict"].startswith("no return skill")


def test_g3_coverage_window(tmp_path, monkeypatch):
    _build(tmp_path, monkeypatch, cover=0.80)
    assert G.run_gate("M-{fold}", FOLDS)["G3"]["pass"]
    _build(tmp_path, monkeypatch, cover=0.60)
    g3 = G.run_gate("M-{fold}", FOLDS)["G3"]
    assert g3["raw"][20] == pytest.approx(0.60, abs=0.03)


def test_report_is_written(tmp_path, monkeypatch):
    _build(tmp_path, monkeypatch)
    res = G.run_gate("M-{fold}", FOLDS, confirm=True)
    p = G.write_report(res, tmp_path / "gate.md")
    txt = p.read_text(encoding="utf-8")
    assert "Verdict" in txt and "G4" in txt and "Confirmation" in txt and "effective n" in txt


# ---------------------------------------------------------------- D-46: the two-week gate (h = 10, alpha 0.025)
def test_d40_spec_is_unchanged():
    assert G.families("d40") == G.FAMILIES and G.SPECS["d40"]["alpha"] == 0.05
    assert G.FAMILIES["G1"] == [("crps", 20, "B0"), ("crps", 20, "B2"), ("crps", 63, "B0_L63"), ("crps", 63, "B2_L63")]


def test_d46_better_model_gets_two_week_skill(tmp_path, monkeypatch):
    _build(tmp_path, monkeypatch, model_better=True, hs=(10, 20))
    res = G.run_gate("M-{fold}", FOLDS, confirm=True, spec="d46")
    t = res["tests"]
    assert set(t["h"]) == {10} and len(t[t["family"] == "G1"]) == 2 and len(t[t["family"] == "G4"]) == 2
    assert res["G1"]["pass"] and res["G2"]["pass"] and res["G3"]["pass"] and res["G4"]["pass"]
    assert res["verdict"] == "two-week skill" and res["confirmation"]["G1"]["by_h"] == {10: True}
    out = G.write_report(res, tmp_path / "d46.md")
    txt = out.read_text()
    assert "D-46 gate" in txt and "h10" in txt and "h20" not in txt.split("## Every test")[0]


def test_d46_volatility_only_and_none(tmp_path, monkeypatch):
    _build(tmp_path, monkeypatch, model_better=True, hs=(10, 20), crps_shift=0.0)
    res = G.run_gate("M-{fold}", FOLDS, spec="d46")
    assert not res["G1"]["pass"] and res["G2"]["pass"] and res["verdict"] == "two-week volatility skill only"
    _build(tmp_path, monkeypatch, model_better=False, hs=(10, 20))
    assert G.run_gate("M-{fold}", FOLDS, spec="d46")["verdict"] == "no two-week skill claimed"


def test_d46_uses_the_stricter_alpha():
    r = {"change_pct": -1.0, "dm_p_holm": 0.03}
    assert G._better(r, 0.05) and not G._better(r, G.SPECS["d46"]["alpha"])
