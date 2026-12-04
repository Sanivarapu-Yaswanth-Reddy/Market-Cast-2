"""Re-score ONLY the volatility (QLIKE) column of a D-33 generative run with its own variance head.

    python scripts/rescore_variance.py p4-gen3-F4-s0 [--split val]

The cloud job scored volatility from the mean of exp(2v) over 16 simulated paths (eval/forecast.to_marginals,
before 2026-11-28). D-33 models also carry the QLIKE-trained 1 / 5 / 20-day variance forecast (the Phase 3 head);
eval/score.py now scores that, exactly as the Phase 3 model is scored. Re-running the whole scorer re-simulates
every 20-day path (~1 h on a CPU); this script computes the variance forecast with one forward pass per date
and swaps the qlike column into the existing score file. Return columns (crps, coverage, energy) are untouched.
The original file is kept as <name>_pathvar/.
"""
from __future__ import annotations

import argparse
import shutil

import numpy as np
import pandas as pd
import torch

from marketcast import REPORTS
from marketcast.eval import metrics as MT
from marketcast.eval.folds import split_rows
from marketcast.eval.forecast import HORIZONS, truth_for
from marketcast.eval.score import load_run
from marketcast.train.data_loader import Store


@torch.no_grad()
def main(run: str, split: str = "val", every: int = 5) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_run(run, device)
    if getattr(model.heads, "style", None) != "scale":
        raise SystemExit(f"{run} has no variance head (head_style is not 'scale')")
    fold = ck["fold"]
    tc = ck["cfg"]["train"]
    store = Store(fold, tuple(tc["edges"]), tc["universe"])
    rows = getattr(split_rows(fold, store.dates), split)[::every]
    out = []
    for row in rows:
        b = store.make(int(row), train=False, k_steps=1, with_state=True).to(device)
        cols = b.meta["cols"]
        gen = torch.Generator(device=device).manual_seed(int(row))
        e = torch.randn(16, model.cfg.noise_dim, device=device, generator=gen)
        s = model(b, e, generator=gen)["s"].float().mean(0).cpu().numpy()       # [N, 3] log variance, h = 1, 5, 20
        tr = truth_for(store.panel, int(row), cols)
        cum_ok = np.cumsum(~tr.mask, axis=0) == 0
        cum_rv2 = np.cumsum(np.nan_to_num(tr.rv2), axis=0)
        for i, h in enumerate(HORIZONS):
            ok = cum_ok[h - 1] & np.isfinite(tr.sigma)
            vf, rv = np.exp(s[ok, i].astype(np.float64)), cum_rv2[h - 1, ok]
            good = (vf > 0) & (rv > 0)
            q = np.where(good, MT.qlike(np.where(good, rv, 1.0), np.where(good, vf, 1.0)), np.nan)
            out.append(pd.DataFrame({"date": store.dates[row], "key": store.panel.keys[cols][ok], "h": h, "qlike_head": q}))
    new = pd.concat(out, ignore_index=True)
    d = REPORTS / "scores" / run
    p = d / f"{fold}_{split}.parquet"
    backup = REPORTS / "scores" / f"{run}_pathvar"
    if not backup.exists():
        shutil.copytree(d, backup)
    old = pd.read_parquet(p)
    merged = old.drop(columns=["qlike"], errors="ignore").merge(new, on=["date", "key", "h"], how="left").rename(columns={"qlike_head": "qlike"})
    merged.to_parquet(p, index=False)
    print(merged.groupby(["h", "heldout"])["qlike"].mean().round(4).to_string())
    print(f"written {p} (path-based original kept in {backup})")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    raise SystemExit(main(a.run, a.split))
