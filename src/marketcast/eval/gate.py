"""The pre-registered skill gate D-40 as amended by D-43, computed by code (D-43 rule 8).

    python -m marketcast eval gate                         # p5-hybrid on pooled F5-F7 validation + confirmation
    python -m marketcast eval gate --model "q1-{fold}-s0"  # any model trained per fold

WHAT IS TESTED (dev_plan/08, rows D-40 and D-43; change them only by a new row written BEFORE the numbers)
    decision data  pooled validation years of the folds (default F5, F6, F7), identical cells, eval.compare
    G1 returns     fair CRPS below B0 and B2 at h = 20 (short layout) and below B0_L63 and B2_L63 at h = 63
                   (the 63-session layout, purged for h = 63): 4 tests, Holm within G1, every one with change < 0
                   and Holm p < 0.05, and the held-out companies' change negative at both horizons
    G2 volatility  QLIKE below B2 (h = 20) and B2_L63 (h = 63): 2 tests, Holm within G2
    G3 calibration raw 80 % coverage within 0.76-0.84 at h = 20 and h = 63, else ACI coverage inside the window
    G4 joint       energy and variogram scores at h = 20 vs B0 and h = 63 vs B0_L63: 4 tests, Holm within G4;
                   fails only where the model is WORSE with Holm p < 0.05
    confirmation   G1 on the pooled test years, read once, never used to choose
    verdict        all of G1-G4 -> monthly and quarterly skill; G1 at h = 20 only (+ G2-G4) -> monthly skill
                   only; otherwise no return skill claimed beyond volatility
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from marketcast import REPORTS
from marketcast.eval import compare as C

COVER = (0.76, 0.84)
ALPHA = 0.05
SHORT, Q = 20, 63
REFS = {"B0": "B0", "B2": "B2", "B0_L63": "B0_L63", "B2_L63": "B2_L63"}
FAMILIES = {
    "G1": [("crps", SHORT, "B0"), ("crps", SHORT, "B2"), ("crps", Q, "B0_L63"), ("crps", Q, "B2_L63")],
    "G2": [("qlike", SHORT, "B2"), ("qlike", Q, "B2_L63")],
    "G4": [("energy", SHORT, "B0"), ("variogram", SHORT, "B0"), ("energy", Q, "B0_L63"), ("variogram", Q, "B0_L63")],
}


def _one(model: str, folds: list[str], split: str, metric: str, h: int, ref: str, cache: dict) -> dict:
    key = (model, split)
    if key not in cache:
        cache[key] = (C.load_scores(model, folds, split), C.load_scores(model, folds, split, dates=True))
    rkey = (ref, split)
    if rkey not in cache:
        cache[rkey] = (C.load_scores(ref, folds, split), C.load_scores(ref, folds, split, dates=True))
    (a, aj), (b, bj) = cache[key], cache[rkey]
    t = C.compare_joint(aj, bj) if metric in C.JOINT else C.compare_pair(a, b, metric)
    t = t[(t["metric"] == metric) & (t["h"] == h)] if len(t) else t
    if not len(t):
        return {"metric": metric, "h": h, "reference": ref, "cells": 0, "dates": 0, "model_mean": np.nan,
                "reference_mean": np.nan, "change_pct": np.nan, "dm_p": np.nan, "heldout_change_pct": np.nan}
    r = t.iloc[0]
    ho = 100.0 * (r["heldout_model"] / r["heldout_reference"] - 1.0) if np.isfinite(r["heldout_reference"]) else np.nan
    return {"metric": metric, "h": h, "reference": ref, "cells": int(r["cells"]), "dates": int(r["dates"]),
            "model_mean": float(r["model"]), "reference_mean": float(r["reference"]), "change_pct": float(r["change_pct"]),
            "dm_p": float(r["dm_p"]), "heldout_change_pct": float(ho)}


def _families(model: str, folds: list[str], split: str, cache: dict, which=("G1", "G2", "G4")) -> pd.DataFrame:
    rows = []
    for fam in which:
        part = [dict(family=fam, **_one(model, folds, split, m, h, ref, cache)) for m, h, ref in FAMILIES[fam]]
        p = np.array([x["dm_p"] for x in part], dtype=float)
        for x, ph in zip(part, C.holm(p)):
            x["dm_p_holm"] = float(ph)
        rows += part
    return pd.DataFrame(rows)


def _better(r) -> bool:
    return bool(np.isfinite(r["change_pct"]) and r["change_pct"] < 0 and np.isfinite(r["dm_p_holm"]) and r["dm_p_holm"] < ALPHA)


def _worse(r) -> bool:
    return bool(np.isfinite(r["change_pct"]) and r["change_pct"] > 0 and np.isfinite(r["dm_p_holm"]) and r["dm_p_holm"] < ALPHA)


def _g1(t: pd.DataFrame) -> dict:
    g = t[t["family"] == "G1"]
    by_h = {}
    for h in (SHORT, Q):
        gh = g[g["h"] == h]
        ok = len(gh) == 2 and all(_better(r) for _, r in gh.iterrows())
        ho = len(gh) == 2 and all(np.isfinite(r["heldout_change_pct"]) and r["heldout_change_pct"] < 0 for _, r in gh.iterrows())
        by_h[h] = bool(ok and ho)
    return {"pass": all(by_h.values()), "by_h": by_h}


def _coverage(model: str, folds: list[str], split: str, cache: dict) -> dict:
    """Raw and ACI 80 % coverage at h = 20 (short-layout cells) and h = 63 (cells kept by the B0_L63 join)."""
    from marketcast.eval.conformal import calibrate

    a = cache[(model, split)][0] if (model, split) in cache else C.load_scores(model, folds, split)
    ref = cache[("B0_L63", split)][0] if ("B0_L63", split) in cache else C.load_scores("B0_L63", folds, split)
    raw, aci, n = {}, {}, {}
    for h in (SHORT, Q):
        cells = a[a["h"] == h]
        if h == Q:
            keep = ref[ref["h"] == Q][["fold", "date", "key"]]
            cells = cells.merge(keep, on=["fold", "date", "key"])
        cells = cells.dropna(subset=["in80"])
        n[h] = int(len(cells))
        raw[h] = float(cells["in80"].astype(float).mean()) if len(cells) else np.nan
        num, den = 0.0, 0
        for _, cf in cells.groupby("fold"):
            tab = calibrate(cf[["date", "h", "pit"]], every=5)
            r = tab[(tab["h"] == h) & np.isclose(tab["level"], 0.8)]
            if len(r):
                num += float(r["aci_coverage"].iloc[0]) * len(cf)
                den += len(cf)
        aci[h] = num / den if den else np.nan
    inside = lambda x: bool(np.isfinite(x) and COVER[0] <= x <= COVER[1])  # noqa: E731
    ok = {h: inside(raw[h]) or inside(aci[h]) for h in (SHORT, Q)}
    return {"pass": all(ok.values()), "raw": raw, "aci": aci, "cells": n, "by_h": ok,
            "raw_miss": [h for h in (SHORT, Q) if not inside(raw[h])]}


def run_gate(model: str = "p5-hybrid-{fold}-s0", folds=("F5", "F6", "F7"), confirm: bool = False) -> dict:
    folds = list(folds)
    cache: dict = {}
    t = _families(model, folds, "val", cache)
    g1 = _g1(t)
    g2 = {"pass": all(_better(r) for _, r in t[t["family"] == "G2"].iterrows())}
    g3 = _coverage(model, folds, "val", cache)
    g4_rows = t[t["family"] == "G4"]
    g4 = {"pass": bool(len(g4_rows) == 4 and not any(_worse(r) for _, r in g4_rows.iterrows())),
          "worse": [f"{r['metric']} h{r['h']}" for _, r in g4_rows.iterrows() if _worse(r)]}
    rest = g2["pass"] and g3["pass"] and g4["pass"]
    if g1["pass"] and rest:
        verdict = "monthly and quarterly skill claimed"
    elif g1["by_h"].get(SHORT) and rest:
        verdict = "monthly skill only"
    else:
        verdict = "no return skill claimed beyond volatility"
    out = {"model": model, "folds": folds, "tests": t, "G1": g1, "G2": g2, "G3": g3, "G4": g4, "verdict": verdict,
           "trials": C.trials_on(folds)}
    if confirm:
        ct = _families(model, folds, "test", cache, which=("G1",))
        out["confirmation"] = {"tests": ct, "G1": _g1(ct)}
    return out


def write_report(res: dict, out: Path | None = None) -> Path:
    from marketcast.util import md_table, write_text

    out = Path(out) if out else REPORTS / "D40_gate.md"
    fmt = lambda x: "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.4f}"  # noqa: E731
    t = res["tests"].copy()
    lines = [f"# D-40 / D-43 gate: `{res['model']}` on pooled {', '.join(res['folds'])} validation", "",
             f"Generated {pd.Timestamp.now().isoformat(timespec='seconds')} by `python -m marketcast eval gate` "
             "(dev_plan/08 rows D-40 and D-43; the code is tested in tests/test_gate.py).", "",
             f"## Verdict: **{res['verdict']}**", "",
             "| Gate | Pass | Detail |", "|---|---|---|",
             f"| G1 returns | {res['G1']['pass']} | h20 {res['G1']['by_h'].get(SHORT)}, h63 {res['G1']['by_h'].get(Q)} (each: both references beaten, Holm p < 0.05, held-out sign negative) |",
             f"| G2 volatility | {res['G2']['pass']} | QLIKE below B2 at h20 and h63, Holm p < 0.05 |",
             f"| G3 calibration | {res['G3']['pass']} | raw 80 %: h20 {fmt(res['G3']['raw'][SHORT])}, h63 {fmt(res['G3']['raw'][Q])}; "
             f"ACI: h20 {fmt(res['G3']['aci'][SHORT])}, h63 {fmt(res['G3']['aci'][Q])}; window {COVER[0]}-{COVER[1]}; raw misses: {res['G3']['raw_miss'] or 'none'} |",
             f"| G4 joint | {res['G4']['pass']} | significantly worse: {res['G4']['worse'] or 'none'} |", "",
             "## Every test (Holm within its family; change_pct < 0 = the model is better; dates = effective n)", "",
             md_table(t.round(5)), "",
             f"Context: {res['trials']} model configurations are logged on these folds (multiple-testing context).", ""]
    if "confirmation" in res:
        c = res["confirmation"]
        lines += ["## Confirmation (pooled test years, read once, never used to choose)", "",
                  f"G1 on the test years: **{c['G1']['pass']}** (h20 {c['G1']['by_h'].get(SHORT)}, h63 {c['G1']['by_h'].get(Q)}). "
                  "A sign flip relative to validation withdraws the claim.", "", md_table(c["tests"].round(5)), ""]
    return write_text("\n".join(lines), out)


def main(model: str = "p5-hybrid-{fold}-s0", folds: str = "F5,F6,F7", confirm: bool = True, out: str | None = None) -> int:
    res = run_gate(model, [f.strip() for f in folds.split(",")], confirm=confirm)
    p = write_report(res, Path(out) if out else None)
    print(f"verdict: {res['verdict']}  (G1 {res['G1']['pass']}, G2 {res['G2']['pass']}, G3 {res['G3']['pass']}, G4 {res['G4']['pass']})")
    print(f"report: {p}")
    return 0
