"""D-47: score FROZEN fold models and frozen baselines on years no choice has used (default 2024-2025, h = 10).

    python scripts/fresh_check.py --part q          # q10c / q10ic (F7 heads, F7 trunk cache extended through 2025)
    python scripts/fresh_check.py --part B0
    python scripts/fresh_check.py --part B2 --chunk 0/3      # GARCH is slow: split the dates over processes
    python scripts/fresh_check.py --part gate        # EWC DM, Holm, alpha 0.05 -> reports/D47_fresh_check.md

The panel handed to every truth / target reader is CUT at the vault (rows < 2026-01-01), so no 2026 outcome is read.
Scores go to reports/scores/<id>/F7_fresh.parquet, so eval.compare can read them with split "fresh".
"""
from __future__ import annotations

import argparse
import zlib

import numpy as np
import pandas as pd

FOLD, START, END, EVERY, H = "F7", "2024-01-01", "2025-12-31", 5, 10


class CutPanel:
    """A ModelPanel view that ends at row `cut` (exclusive): readers see no row at or after the vault."""

    def __init__(self, panel, cut: int):
        self._p, self._cut = panel, int(cut)
        self.dates = panel.dates[: self._cut]
        self.keys = panel.keys

    def __getitem__(self, name):
        return self._p[name][: self._cut]

    @property
    def heldout(self):
        return self._p.heldout

    def __getattr__(self, name):
        return getattr(self._p, name)


def _rows(panel):
    from marketcast.eval.folds import VAULT_START

    d = panel.dates
    cut = int(d.searchsorted(VAULT_START, "left"))
    last = int(d.searchsorted(pd.Timestamp(END), "right")) - 1
    first = int(d.searchsorted(pd.Timestamp(START), "left"))
    rows = np.arange(first, last - H + 1)[::EVERY]                 # every target window ends on or before END
    return rows, cut


def part_q():
    from marketcast.eval.forecast import save_scores, score_forecast, truth_for
    from marketcast.graph.loadings import Loadings
    from marketcast.targets.build import ModelPanel
    from marketcast.train.q_calib import WINDOW, build_history
    from marketcast.train.q_data import QData
    from marketcast.train.q_train import forecast, load

    full = ModelPanel()
    rows, cut = _rows(full)
    panel = CutPanel(full, cut)
    L = Loadings.load(panel=full)
    for run in ("q10-F7-s0", "q10i-F7-s0"):
        model, ck = load(run)
        qd = QData(FOLD, ck["emb_run"], grid=tuple(model.grid), panel=panel, loadings=L, intraday=bool(ck["q_cfg"].get("intraday")))
        have = set(int(r) for r in qd.cache.rows)
        rr = [int(r) for r in rows if int(r) in have]
        cal = build_history(model, qd, min(rr) - max(qd.grid) - WINDOW, max(rr) - min(qd.grid))
        cid = run.split("-", 1)[0] + "c-fresh"
        ps, pd_ = [], []
        for r in rr:
            rng = np.random.default_rng([0, r])
            fc, cols = forecast(model, qd, r, 256, rng, cid, calib=cal.at(r))
            df, joint = score_forecast(fc, truth_for(panel, r, cols, horizon=H), rng)
            ps.append(df)
            pd_.append({"date": fc.date, **joint})
        save_scores(cid, FOLD, "fresh", ps, pd_)
        print("scored", cid, len(rr), "dates", flush=True)


def part_baseline(name: str, chunk: str | None):
    from marketcast.baselines.common import Ctx
    from marketcast.baselines.run import make
    from marketcast.eval.forecast import save_scores, score_forecast, truth_for
    from marketcast.targets.build import ModelPanel

    full = ModelPanel()
    rows, cut = _rows(full)
    panel = CutPanel(full, cut)
    if chunk:
        i, n = (int(x) for x in chunk.split("/"))
        rows = np.array_split(rows, n)[i]
    ctx = Ctx.open(FOLD)
    bl = make(name)
    bl.fit(ctx)                                                       # F7 training years only: frozen like the model
    ps, pd_ = [], []
    for r in rows:
        rng = np.random.default_rng([zlib.crc32(name.encode()), int(r)])
        fc = bl.forecast(int(r), 256, rng)
        cols = pd.Index(full.keys).get_indexer(fc.keys)
        df, joint = score_forecast(fc, truth_for(panel, int(r), cols, horizon=H), rng)
        ps.append(df)
        pd_.append({"date": fc.date, **joint})
    sid = f"{name}-fresh" + (f"-part{chunk.replace('/', 'of')}" if chunk else "")
    save_scores(sid, FOLD, "fresh", ps, pd_)
    print("scored", sid, len(rows), "dates", flush=True)


def _merge_parts(name: str):
    from marketcast import REPORTS

    root = REPORTS / "scores"
    parts = sorted(root.glob(f"{name}-fresh-part*"))
    if not parts:
        return
    for suffix in ("", "_dates"):
        df = pd.concat([pd.read_parquet(p / f"{FOLD}_fresh{suffix}.parquet") for p in parts], ignore_index=True)
        (root / f"{name}-fresh").mkdir(parents=True, exist_ok=True)
        df.to_parquet(root / f"{name}-fresh" / f"{FOLD}_fresh{suffix}.parquet")


def part_gate():
    from marketcast import REPORTS
    from marketcast.eval import compare as C
    from marketcast.util import md_table, write_text

    for b in ("B0", "B2"):
        _merge_parts(b)
    lines = ["# D-47 fresh-years check: frozen F7 models on 2024-2025, two-week horizon", "",
             f"Generated {pd.Timestamp.now().isoformat(timespec='seconds')} by scripts/fresh_check.py (dev_plan/08 row D-47; "
             "DM variance EWC per D-48; Holm over the two G1 tests; alpha 0.05). Decision dates every 5th session, "
             "targets ending on or before 2025-12-31; the panel is cut at the vault.", ""]
    verdicts = {}
    for m in ("q10c-fresh", "q10ic-fresh"):
        a, aj = C.load_scores(m, FOLD, "fresh"), C.load_scores(m, FOLD, "fresh", dates=True)
        tabs = []
        for ref in ("B0-fresh", "B2-fresh"):
            b, bj = C.load_scores(ref, FOLD, "fresh"), C.load_scores(ref, FOLD, "fresh", dates=True)
            for col in ("crps", "qlike"):
                t = C.compare_pair(a, b, col, dm="ewc")
                tabs.append(t[t.h == H].assign(reference_id=ref))
            t = C.compare_joint(aj, bj, dm="ewc")
            tabs.append(t[t.h == H].assign(reference_id=ref))
        t = pd.concat(tabs, ignore_index=True)
        g1 = t[t.metric == "crps"].copy()
        g1["dm_p_holm"] = C.holm(g1.dm_p.to_numpy())
        ho = 100 * (g1.heldout_model / g1.heldout_reference - 1)
        ok = bool(len(g1) == 2 and (g1.change_pct < 0).all() and (g1.dm_p_holm < 0.05).all() and (ho < 0).all())
        verdicts[m] = ok
        cov = float(a[a.h == H].in80.mean())
        lines += [f"## {m}: G1 {'PASS' if ok else 'FAIL'}" + (" (primary, gated)" if m == "q10c-fresh" else " (reported, not gated)"), "",
                  f"80 % coverage at h10: {cov:.4f}; held-out change vs B0 / B2: {ho.round(3).tolist()} %", "",
                  md_table(g1.round(5)), "", "All rows (QLIKE, joint scores):", "", md_table(t.round(5)), ""]
    lines.insert(4, f"**Verdict (primary q10c): {'two-week return skill CONFIRMED on fresh data' if verdicts['q10c-fresh'] else 'NOT confirmed: the two-week return claim is withdrawn'}**\n")
    p = write_text("\n".join(lines), REPORTS / "D47_fresh_check.md")
    print("verdict", verdicts, "->", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["q", "B0", "B2", "gate"])
    ap.add_argument("--chunk", default=None, help="i/n: this process scores the i-th of n date chunks")
    a = ap.parse_args()
    {"q": part_q, "gate": part_gate}.get(a.part, lambda: part_baseline(a.part, a.chunk))()
