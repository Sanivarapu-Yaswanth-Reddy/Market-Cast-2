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
# pre-registered gate specifications: horizon -> (B0-type reference, B2-type reference, layout filter reference or None)
SPECS = {
    "d40": {"rows": "D-40 and D-43", "alpha": 0.05, "hs": {SHORT: ("B0", "B2", None), Q: ("B0_L63", "B2_L63", "B0_L63")},
            "verdicts": ("monthly and quarterly skill claimed", "monthly skill only", "no return skill claimed beyond volatility")},
    "d46": {"rows": "D-46", "alpha": 0.025, "hs": {10: ("B0", "B2", None)},
            "verdicts": ("two-week skill", "two-week volatility skill only", "no two-week skill claimed")},
}


def families(spec: str = "d40") -> dict:
    hs = SPECS[spec]["hs"]
    return {"G1": [("crps", h, ref) for h, r in hs.items() for ref in r[:2]],
            "G2": [("qlike", h, r[1]) for h, r in hs.items()],
            "G4": [(m, h, r[0]) for h, r in hs.items() for m in ("energy", "variogram")]}


FAMILIES = families("d40")


def _one(model: str, folds: list[str], split: str, metric: str, h: int, ref: str, cache: dict, dm: str = "ewc") -> dict:
    key = (model, split)
    if key not in cache:
        cache[key] = (C.load_scores(model, folds, split), C.load_scores(model, folds, split, dates=True))
    rkey = (ref, split)
    if rkey not in cache:
        cache[rkey] = (C.load_scores(ref, folds, split), C.load_scores(ref, folds, split, dates=True))
    (a, aj), (b, bj) = cache[key], cache[rkey]
    t = C.compare_joint(aj, bj, dm=dm) if metric in C.JOINT else C.compare_pair(a, b, metric, dm=dm)
    t = t[(t["metric"] == metric) & (t["h"] == h)] if len(t) else t
    if not len(t):
        return {"metric": metric, "h": h, "reference": ref, "cells": 0, "dates": 0, "model_mean": np.nan,
                "reference_mean": np.nan, "change_pct": np.nan, "dm_p": np.nan, "heldout_change_pct": np.nan}
    r = t.iloc[0]
    ho = 100.0 * (r["heldout_model"] / r["heldout_reference"] - 1.0) if np.isfinite(r["heldout_reference"]) else np.nan
    return {"metric": metric, "h": h, "reference": ref, "cells": int(r["cells"]), "dates": int(r["dates"]),
            "model_mean": float(r["model"]), "reference_mean": float(r["reference"]), "change_pct": float(r["change_pct"]),
            "dm_p": float(r["dm_p"]), "heldout_change_pct": float(ho)}


def _families(model: str, folds: list[str], split: str, cache: dict, which=("G1", "G2", "G4"), spec: str = "d40", dm: str = "ewc") -> pd.DataFrame:
    rows = []
    fams = families(spec)
    for fam in which:
        part = [dict(family=fam, **_one(model, folds, split, m, h, ref, cache, dm)) for m, h, ref in fams[fam]]
        p = np.array([x["dm_p"] for x in part], dtype=float)
        for x, ph in zip(part, C.holm(p)):
            x["dm_p_holm"] = float(ph)
        rows += part
    return pd.DataFrame(rows)


def _better(r, alpha: float = ALPHA) -> bool:
    return bool(np.isfinite(r["change_pct"]) and r["change_pct"] < 0 and np.isfinite(r["dm_p_holm"]) and r["dm_p_holm"] < alpha)


def _worse(r, alpha: float = ALPHA) -> bool:
    return bool(np.isfinite(r["change_pct"]) and r["change_pct"] > 0 and np.isfinite(r["dm_p_holm"]) and r["dm_p_holm"] < alpha)


def _g1(t: pd.DataFrame, spec: str = "d40") -> dict:
    g = t[t["family"] == "G1"]
    alpha = SPECS[spec]["alpha"]
    by_h = {}
    for h in SPECS[spec]["hs"]:
        gh = g[g["h"] == h]
        ok = len(gh) == 2 and all(_better(r, alpha) for _, r in gh.iterrows())
        ho = len(gh) == 2 and all(np.isfinite(r["heldout_change_pct"]) and r["heldout_change_pct"] < 0 for _, r in gh.iterrows())
        by_h[h] = bool(ok and ho)
    return {"pass": all(by_h.values()), "by_h": by_h}


def _coverage(model: str, folds: list[str], split: str, cache: dict, spec: str = "d40") -> dict:
    """Raw and ACI 80 % coverage per gated horizon: short-layout cells, or (h = 63) the cells kept by the B0_L63 join."""
    from marketcast.eval.conformal import calibrate

    hs = SPECS[spec]["hs"]
    a = cache[(model, split)][0] if (model, split) in cache else C.load_scores(model, folds, split)
    raw, aci, n = {}, {}, {}
    for h, (_, _, lay) in hs.items():
        cells = a[a["h"] == h]
        if lay is not None:
            ref = cache[(lay, split)][0] if (lay, split) in cache else C.load_scores(lay, folds, split)
            keep = ref[ref["h"] == h][["fold", "date", "key"]]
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
    ok = {h: inside(raw[h]) or inside(aci[h]) for h in hs}
    return {"pass": all(ok.values()), "raw": raw, "aci": aci, "cells": n, "by_h": ok,
            "raw_miss": [h for h in hs if not inside(raw[h])]}


def run_gate(model: str = "p5-hybrid-{fold}-s0", folds=("F5", "F6", "F7"), confirm: bool = False, spec: str = "d40", dm: str = "ewc") -> dict:
    folds = list(folds)
    cache: dict = {}
    sp = SPECS[spec]
    alpha, hs = sp["alpha"], list(sp["hs"])
    t = _families(model, folds, "val", cache, spec=spec, dm=dm)
    g1 = _g1(t, spec)
    g2 = {"pass": all(_better(r, alpha) for _, r in t[t["family"] == "G2"].iterrows())}
    g3 = _coverage(model, folds, "val", cache, spec)
    g4_rows = t[t["family"] == "G4"]
    g4 = {"pass": bool(len(g4_rows) == 2 * len(hs) and not any(_worse(r, alpha) for _, r in g4_rows.iterrows())),
          "worse": [f"{r['metric']} h{r['h']}" for _, r in g4_rows.iterrows() if _worse(r, alpha)]}
    rest = g2["pass"] and g3["pass"] and g4["pass"]
    full, partial, none = sp["verdicts"]
    if g1["pass"] and rest:
        verdict = full
    elif spec == "d40" and g1["by_h"].get(SHORT) and rest:
        verdict = partial
    elif spec == "d46" and rest:
        verdict = partial
    else:
        verdict = none
    out = {"model": model, "folds": folds, "tests": t, "G1": g1, "G2": g2, "G3": g3, "G4": g4, "verdict": verdict,
           "trials": C.trials_on(folds), "spec": spec, "dm": dm}
    if confirm:
        ct = _families(model, folds, "test", cache, which=("G1",), spec=spec, dm=dm)
        out["confirmation"] = {"tests": ct, "G1": _g1(ct, spec)}
    return out


def write_report(res: dict, out: Path | None = None) -> Path:
    from marketcast.util import md_table, write_text

    spec = res.get("spec", "d40")
    sp = SPECS[spec]
    hs = list(sp["hs"])
    out = Path(out) if out else REPORTS / ("D40_gate.md" if spec == "d40" else f"{spec.upper()}_gate.md")
    fmt = lambda x: "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.4f}"  # noqa: E731
    hn = lambda d: ", ".join(f"h{h} {d.get(h)}" for h in hs)                                             # noqa: E731
    hf = lambda d: ", ".join(f"h{h} {fmt(d.get(h))}" for h in hs)                                        # noqa: E731
    at = " and ".join(f"h{h}" for h in hs)
    t = res["tests"].copy()
    title = "D-40 / D-43 gate" if spec == "d40" else f"{sp['rows']} gate"
    lines = [f"# {title}: `{res['model']}` on pooled {', '.join(res['folds'])} validation", "",
             f"Generated {pd.Timestamp.now().isoformat(timespec='seconds')} by `python -m marketcast eval gate --spec {spec}` "
             f"(dev_plan/08 rows {sp['rows']}; the code is tested in tests/test_gate.py).", "",
             f"## Verdict: **{res['verdict']}**", "",
             "| Gate | Pass | Detail |", "|---|---|---|",
             f"| G1 returns | {res['G1']['pass']} | {hn(res['G1']['by_h'])} (each: both references beaten, Holm p < {sp['alpha']}, held-out sign negative) |",
             f"| G2 volatility | {res['G2']['pass']} | QLIKE below B2 at {at}, Holm p < {sp['alpha']} |",
             f"| G3 calibration | {res['G3']['pass']} | raw 80 %: {hf(res['G3']['raw'])}; "
             f"ACI: {hf(res['G3']['aci'])}; window {COVER[0]}-{COVER[1]}; raw misses: {res['G3']['raw_miss'] or 'none'} |",
             f"| G4 joint | {res['G4']['pass']} | significantly worse: {res['G4']['worse'] or 'none'} |", "",
             f"## Every test (Holm within its family; change_pct < 0 = the model is better; dates = effective n; DM variance: {res.get('dm', 'nw')})", "",
             md_table(t.round(5)), "",
             f"Context: {res['trials']} model configurations are logged on these folds (multiple-testing context).", ""]
    if "confirmation" in res:
        c = res["confirmation"]
        lines += ["## Confirmation (pooled test years, read once, never used to choose)", "",
                  f"G1 on the test years: **{c['G1']['pass']}** ({hn(c['G1']['by_h'])}). "
                  "A sign flip relative to validation withdraws the claim.", "", md_table(c["tests"].round(5)), ""]
    return write_text("\n".join(lines), out)


def main(model: str = "p5-hybrid-{fold}-s0", folds: str = "F5,F6,F7", confirm: bool = True, out: str | None = None, spec: str = "d40",
         dm: str = "ewc") -> int:
    res = run_gate(model, [f.strip() for f in folds.split(",")], confirm=confirm, spec=spec, dm=dm)
    p = write_report(res, Path(out) if out else None)
    print(f"verdict: {res['verdict']}  (G1 {res['G1']['pass']}, G2 {res['G2']['pass']}, G3 {res['G3']['pass']}, G4 {res['G4']['pass']})")
    print(f"report: {p}")
    return 0
