"""Like-for-like model comparison on IDENTICAL (date, stock, horizon) cells (05 §4 "Diebold-Mariano").

    python -m marketcast eval compare --models p3-det-F4-s0 --vs B0,B5 --fold F4 --split val
    python -m marketcast eval compare --models p4-gen2-F4-s0 --vs B0 --fold F4 --split val --out reports/compare_p4.md

WHY A SEPARATE COMPARISON
    Each model's score file covers whatever cells it could forecast (a model scores held-out stocks, a baseline may
    skip a stock with too little history, a generative run may score every 5th date only). Averages over different
    cells are not comparable. This module inner-joins the score files on (date, key, h) and compares only the
    cells both models scored.

WHAT IT REPORTS, per model pair, metric (QLIKE for volatility, fair CRPS for returns) and horizon
    * mean score of each model on the common cells and the relative change (negative = model better)
    * Diebold-Mariano test on the per-DATE mean loss difference, because stocks on the same day are strongly
      correlated: the effective sample is the number of dates, not of stock-days. Variance: equal-weighted cosine
      with t_nu reference (D-48, Lazarus-Lewis-Stock-Watson 2018); `dm="nw"` gives the pre-2026-12-06 Newey-West
      lag h + 5, whose lag counted observations (5 sessions each) and overstated significance
    * the same means restricted to held-out companies (05 §3): skill that vanishes there is memorisation
    * JOINT scores (workforce audit A1): the per-date energy and variogram scores of the same liquid basket, paired
      by date (one value per date, so cells = dates). Co-movement errors show up here, not in per-stock CRPS
    * dm_p_holm (audit A2): Holm step-down adjustment over every test in this call, so a table of many
      comparisons keeps a 5 % family-wise error. Raw dm_p is kept for reference
    * several folds at once (`--fold F5,F6,F7`): cells are pooled with the fold as part of the cell key, and the
      per-date loss series are concatenated in date order (validation years do not overlap)

Reads reports/scores/<model>/<fold>_<split>.parquet and <fold>_<split>_dates.parquet (written by `baselines run`
and `eval score`). Nothing here trains or refits anything.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from marketcast import REPORTS
from marketcast.eval.metrics import diebold_mariano
from marketcast.util import get_logger, md_table, write_text

log = get_logger("eval.compare")
METRICS = ("qlike", "crps")          # lower is better for both
JOINT = ("energy", "variogram")      # per-date joint scores, lower is better


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN stays NaN): sort the m finite p ascending, multiply the k-th smallest by
    (m - k), keep the running maximum, cap at 1. Controls the family-wise error without independence assumptions."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    m = len(idx)
    if m == 0:
        return out
    order = idx[np.argsort(p[idx], kind="stable")]
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        out[i] = run
    return out


def _folds(fold: str | list[str]) -> list[str]:
    return [f.strip() for f in fold.split(",")] if isinstance(fold, str) else list(fold)


def load_scores(model: str, fold: str | list[str], split: str, dates: bool = False) -> pd.DataFrame:
    """Score cells (or, with dates=True, the per-date joint scores) of one model, for one fold or several pooled
    folds; a `fold` column is added so pooled cells never collide. A model trained per fold is named with a
    placeholder, e.g. `p5-hybrid-{fold}-s0`, which is filled with each fold in turn."""
    parts = []
    for f in _folds(fold):
        name = model.format(fold=f) if "{fold}" in model else model
        p = REPORTS / "scores" / name / f"{f}_{split}{'_dates' if dates else ''}.parquet"
        if not p.exists():
            if dates:                    # older score folders may lack the per-date file: no joint rows then
                return pd.DataFrame()
            raise FileNotFoundError(f"{p} missing: score '{model}' on {f} {split} first (baselines run / eval score)")
        parts.append(pd.read_parquet(p).assign(fold=f))
    return pd.concat(parts, ignore_index=True)


def compare_pair(a: pd.DataFrame, b: pd.DataFrame, col: str, dm: str = "ewc") -> pd.DataFrame:
    """Rows per horizon comparing model `a` with reference `b` on the cells both scored for metric `col`.
    Returns an empty frame if either side lacks the metric."""
    if col not in a or col not in b or a[col].isna().all() or b[col].isna().all():
        return pd.DataFrame()
    a = a if "fold" in a else a.assign(fold="")
    b = b if "fold" in b else b.assign(fold="")
    j = a[["fold", "date", "key", "h", "heldout", col]].merge(b[["fold", "date", "key", "h", col]], on=["fold", "date", "key", "h"],
                                                               suffixes=("_m", "_b")).dropna(subset=[f"{col}_m", f"{col}_b"])
    rows = []
    for h, g in j.groupby("h"):
        per_date = g.groupby(["fold", "date"])[[f"{col}_m", f"{col}_b"]].mean().sort_index(level="date")
        dm_r = diebold_mariano(per_date[f"{col}_m"].to_numpy(), per_date[f"{col}_b"].to_numpy(), h=int(h), method=dm) \
            if len(per_date) > 10 else None
        ho = g[g["heldout"]]
        m, r = float(g[f"{col}_m"].mean()), float(g[f"{col}_b"].mean())
        rows.append({"metric": col, "h": int(h), "cells": len(g), "dates": int(per_date.shape[0]),
                     "model": m, "reference": r, "change_pct": 100.0 * (m / r - 1.0),
                     "dm_p": dm_r.pvalue if dm_r else np.nan,
                     "heldout_model": float(ho[f"{col}_m"].mean()) if len(ho) else np.nan,
                     "heldout_reference": float(ho[f"{col}_b"].mean()) if len(ho) else np.nan})
    return pd.DataFrame(rows)


def compare_joint(a: pd.DataFrame, b: pd.DataFrame, dm: str = "ewc") -> pd.DataFrame:
    """Per-date joint scores (energy_h*, variogram_h*) paired on identical (fold, date). The basket is fixed by the
    truth (the most liquid valid names that date), so both models are scored on the same stocks."""
    if a.empty or b.empty:
        return pd.DataFrame()
    rows = []
    for name in JOINT:
        for c in sorted(c for c in a.columns if c.startswith(f"{name}_h") and c in b.columns):
            h = int(c.split("_h")[1])
            j = a[["fold", "date", c]].merge(b[["fold", "date", c]], on=["fold", "date"], suffixes=("_m", "_b"))
            j = j.dropna(subset=[f"{c}_m", f"{c}_b"]).sort_values("date")
            if j.empty:
                continue
            dm_r = diebold_mariano(j[f"{c}_m"].to_numpy(), j[f"{c}_b"].to_numpy(), h=h, method=dm) if len(j) > 10 else None
            m, r = float(j[f"{c}_m"].mean()), float(j[f"{c}_b"].mean())
            rows.append({"metric": name, "h": h, "cells": len(j), "dates": len(j), "model": m, "reference": r,
                         "change_pct": 100.0 * (m / r - 1.0), "dm_p": dm_r.pvalue if dm_r else np.nan,
                         "heldout_model": np.nan, "heldout_reference": np.nan})
    return pd.DataFrame(rows)


def compare(models: list[str], refs: list[str], fold: str | list[str] = "F4", split: str = "val") -> pd.DataFrame:
    out = []
    folds = ",".join(_folds(fold))
    for m in models:
        a, aj = load_scores(m, fold, split), load_scores(m, fold, split, dates=True)
        for ref in refs:
            b, bj = load_scores(ref, fold, split), load_scores(ref, fold, split, dates=True)
            for col in METRICS:
                t = compare_pair(a, b, col)
                if len(t):
                    out.append(t.assign(model_id=m, reference_id=ref))
            t = compare_joint(aj, bj)
            if len(t):
                out.append(t.assign(model_id=m, reference_id=ref))
    if not out:
        return pd.DataFrame()
    res = pd.concat(out, ignore_index=True)
    res["dm_p_holm"] = holm(res["dm_p"].to_numpy())
    res["folds"] = folds
    cols = ["model_id", "reference_id", "metric", "h", "cells", "dates", "model", "reference", "change_pct", "dm_p",
            "dm_p_holm", "heldout_model", "heldout_reference", "folds"]
    return res[cols]


def trials_on(fold: str | list[str]) -> int:
    """Distinct non-smoke, non-baseline model runs logged on these folds (this PC + fetched cloud registry): the
    number of configurations that have been judged on this data, reported next to every comparison (audit A2)."""
    import json

    from marketcast.train.logging import RUNS

    want, seen = set(_folds(fold)), set()
    for name in ("registry.jsonl", "registry_cloud.jsonl"):
        p = RUNS / name
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("smoke") or r.get("fold") not in want or "baseline" in str(r.get("run_name", "")):
                continue
            if str(r.get("run_name", "")).split("-")[0].split("_")[0] in ("B0", "B0g", "B1", "B2", "B5"):
                continue
            seen.add(r.get("run_name"))
    return len(seen)


def main(models: str, refs: str, fold: str = "F4", split: str = "val", out: str | None = None) -> int:
    res = compare(models.split(","), refs.split(","), fold, split)
    if res.empty:
        log.error("no common metric between the requested score files")
        return 1
    n_trials = trials_on(fold)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(res.drop(columns="folds").round(4).to_string(index=False))
    print(f"\n{len(res)} tests in this table (dm_p_holm adjusts over all of them); {n_trials} model configurations are "
          f"logged on {fold} so far (multiple-testing context, registry incl. fetched cloud runs).")
    if out:
        txt = "\n".join([f"# Comparison on identical cells ({fold} {split})", "",
                         f"Generated {pd.Timestamp.now().isoformat(timespec='seconds')} by `python -m marketcast eval compare`. "
                         "Lower is better; change_pct < 0 means the model beats the reference. dm_p = Diebold-Mariano p-value "
                         "on per-date mean losses (Newey-West, lag h+5); dm_p_holm = Holm-adjusted over the "
                         f"{len(res)} tests of this table. energy / variogram rows are per-date joint scores of the same "
                         f"liquid basket (cells = dates). {n_trials} model configurations are logged on {fold}: "
                         "the more were tried, the more a single small p-value can be luck. A gate result needs the "
                         "pre-registered gate (D-40), not this table alone.", "",
                         md_table(res), ""])
        log.info("written %s", write_text(txt, Path(out)))
    return 0
