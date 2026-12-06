"""D-49: the final MarketCast-Q model, trained on 2008-2025 only (owner 2026-12-06: "Train to 2025 only"; the 2026
vault stays sealed, so the model is built and frozen but issues no forecast from a 2026 decision date).

    python scripts/final_model.py --part select      # A: q10 heads on fold Vault (train 2008-2024, early stop on 2025)
    python scripts/final_model.py --part refit       # B: same config on train + 2025 rows for A's best epoch count
    python scripts/final_model.py --part forecast    # C: calibrated forecast at the last 2025 session + reports/final_model.md
    python scripts/final_model.py --part all

Every panel this process opens is SEALED at 2026-01-01 (ModelPanel.seal): no reader sees a 2026 session. Targets of
2025 rows end at least E = 20 sessions before the vault (eval.folds.target_limits). Trunk: p5-hybrid-F7-s0 (fitted to
2021, selected on 2022; its embedding cache was extended through 2025-12-31), allowed by q_data.trunk_allowed.
Primary candidate q10 (no intraday): D-46 / D-47 tested it; the D-47 fresh check withdrew the return claim, so the
model is labelled "volatility, risk bands and co-movement; no return-skill claim".
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from marketcast.eval.folds import VAULT_START
from marketcast.targets.build import ModelPanel

ModelPanel.seal(VAULT_START)                                  # before anything opens a panel

FOLD, CONFIG, TRUNK = "Vault", "model/q10.yaml", "p5-hybrid-F7-s0"
SEL, FINAL = "q10sel", "q10final"
LABEL = "volatility, risk bands and co-movement; no return-skill claim (D-47)"


def _run(name: str) -> str:
    return f"{name}-{FOLD}-s0"


def part_select():
    from marketcast.train.q_train import score, train

    d = train(FOLD, CONFIG, 0, overrides={"name": SEL, "emb_run": TRUNK})
    print("selected", d, flush=True)
    ids = score(_run(SEL), None, "val", every=5, layouts=(20,))          # 2025 sanity scores (not a gate: 2025 is spent)
    print("scored", ids, flush=True)


def part_refit():
    import torch

    from marketcast.train.q_train import RUNS, train

    ck = torch.load(RUNS / _run(SEL) / "ckpt_best.pt", map_location="cpu", weights_only=False)
    n = int(ck["best_epoch"])
    d = train(FOLD, CONFIG, 0, overrides={"name": FINAL, "emb_run": TRUNK}, refit_epochs=n)
    print("refit", d, "epochs", n, flush=True)


def part_forecast():
    from marketcast import REPORTS
    from marketcast.eval import compare as C
    from marketcast.train.q_calib import WINDOW, build_history
    from marketcast.train.q_data import QData
    from marketcast.train.q_train import RUNS, forecast, load
    from marketcast.util import md_table, write_text

    final, ck = load(_run(FINAL))
    sel, _ = load(_run(SEL))
    qd = QData(FOLD, TRUNK, grid=tuple(final.grid))
    row = int(len(qd.panel.dates) - 1)
    assert qd.panel.dates[row] < VAULT_START and row in set(int(r) for r in qd.cache.rows)
    # D-44 calibration history from the SELECTION model, whose 2025 residuals are out of sample (the refit model trained
    # on 2025, so its own residuals there would understate the spread)
    cal = build_history(sel, qd, row - max(qd.grid) - WINDOW, row - min(qd.grid))
    fc, cols = forecast(final, qd, row, 1024, np.random.default_rng([49, row]), _run(FINAL).replace(FINAL, FINAL + "c"), calib=cal.at(row))
    sigma = np.asarray(qd.sigma[row, cols], dtype=np.float64)
    out = []
    for h in qd.grid:
        q10, q50, q90 = np.quantile(fc.zh[h], [0.1, 0.5, 0.9], axis=0)
        s = sigma * np.sqrt(h)
        out.append(pd.DataFrame({"key": fc.keys, "h": h, "ret_q10": q10 * s, "ret_q50": q50 * s, "ret_q90": q90 * s,
                                 "vol_h": np.sqrt(fc.var_h[h]), "vol_ann": np.sqrt(fc.var_h[h] * 252.0 / h),
                                 "ewma_vol_ann": sigma * np.sqrt(252.0), "heldout": np.asarray(qd.heldout[cols])}))
    df = pd.concat(out, ignore_index=True)
    day = str(qd.panel.dates[row].date())
    p = RUNS / _run(FINAL) / f"forecast_{day}.parquet"
    df.to_parquet(p, index=False)
    summ = df.groupby("h").agg(stocks=("key", "size"), vol_ann_median=("vol_ann", "median"), ewma_vol_ann_median=("ewma_vol_ann", "median"),
                               band80_median=("ret_q90", lambda x: float(np.median(x - df.loc[x.index, "ret_q10"]))),
                               ret_q50_median=("ret_q50", "median")).reset_index()
    # 2025 sanity (selection model; 2025 was used for early stopping and by D-47, so this is NOT evidence of skill)
    sc = C.load_scores(_run(SEL).replace(SEL, SEL + "c"), FOLD, "val")
    cov = sc.groupby("h").in80.mean().rename("cov80_2025").reset_index()
    sel_sum = json.loads((RUNS / _run(SEL) / "summary.json").read_text())
    fin_sum = json.loads((RUNS / _run(FINAL) / "summary.json").read_text())
    lines = ["# Final MarketCast-Q model (D-49): trained on 2008-2025, vault sealed", "",
             f"Generated {pd.Timestamp.now().isoformat(timespec='seconds')} by scripts/final_model.py. Label: **{LABEL}**.", "",
             f"- Trunk {TRUNK} (fitted 2008-2021, selected on 2022), embeddings through 2025-12-31.",
             f"- Stage A `{_run(SEL)}`: heads trained 2008-2024, early-stopped on 2025: best epoch {sel_sum.get('best_epoch')}, "
             f"val metric {sel_sum.get('best_val_metric'):.4f} (pinball + QLIKE relative to the untrained B0-identity model; < 1 = better).",
             f"- Stage B `{_run(FINAL)}`: same config refit on 2008-2025 rows for {fin_sum.get('epochs')} epochs (no selection). "
             "Targets of 2025 rows end at least 20 sessions before 2026-01-01.",
             "- Calibration (D-44): history from the stage-A model's 2025 residuals (out of sample for it).",
             f"- Forecast issued at the last 2025 session ({day}) for h = {list(qd.grid)} sessions: `{p.relative_to(RUNS.parent)}`. "
             "Its outcomes lie in the sealed vault: nothing here reads them.", "",
             "## Forecast summary (medians across stocks)", "", md_table(summ.round(4)), "",
             "## 2025 band coverage of the stage-A model (sanity only: 2025 is not fresh)", "", md_table(cov.round(4)), "",
             "Evidence of skill lives in reports/D46_gate_q10c_ewc.md (validation and test years) and reports/D47_fresh_check.md "
             "(2024-2025: volatility confirmed, return claim withdrawn)."]
    rp = write_text("\n".join(lines), REPORTS / "final_model.md")
    print(summ.round(4).to_string(index=False))
    print(cov.round(4).to_string(index=False))
    print("->", rp, p, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["select", "refit", "forecast", "all"])
    a = ap.parse_args()
    parts = {"select": [part_select], "refit": [part_refit], "forecast": [part_forecast],
             "all": [part_select, part_refit, part_forecast]}[a.part]
    for f in parts:
        f()
