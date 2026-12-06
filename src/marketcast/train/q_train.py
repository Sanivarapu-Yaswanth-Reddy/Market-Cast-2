"""MarketCast-Q stage 3: train the Q heads on cached embeddings (CPU), then score them through the shared scorer.

    python -m marketcast q train --fold F5 --config model/q1.yaml          # -> runs/q1-F5-s0/
    python -m marketcast q score --run q1-F5-s0 --split val                # short + long (_L252) layouts
    python -m marketcast q score --untrained --fold F5 --split val         # q0: the decomposition with no network

TRAINING (Q report "Training losses and schedule")
    * anchors every 21 sessions with a fresh random offset each epoch: nearly non-overlapping windows per epoch,
      every date eventually seen (ladder B1's "subsampled targets" test)
    * early stopping on the fold's validation year, primary-tier parts only (h = 20 and 63; 84 / 126 never select,
      D-37 / D-41), each part measured against the untrained model (= B0), so the metric is a skill ratio
    * no dependence parameter receives a gradient: loadings, sector correlations and nu are estimated
SCORING: per decision date the heads give each stock's 11 quantiles and RV per horizon; the cross-horizon factor
t-copula (model/q_copula.py) draws joint uniforms from the estimated loadings, sector correlations (up / down by the
path's tide) and nu, and each stock's draws are its own quantile function at those uniforms.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from marketcast.model.horizon_heads import QUANTILES
from marketcast.model.q_heads import GRID, QHeads, q_loss
from marketcast.train.logging import RUNS, RunLogger
from marketcast.util import get_logger, load_yaml

log = get_logger("train.q")
PRIMARY_PARTS = ("pinball_h20", "pinball_h63", "qlike_h20", "qlike_h63")
DEFAULT = {"grid": list(GRID), "hidden": 64, "dropout": 0.1, "lr": 1.0e-3, "weight_decay": 1.0e-4, "max_epochs": 60, "patience": 6,
           "every": 21, "val_every": 5, "seed": 0, "w_rel": 0.5, "w_qlike": 1.0, "w_sector": 0.5, "w_median": 1.0e-2,
           "w_eta": 1.0e-2, "w_smooth": 1.0e-2, "w_tail": 1.0e-3, "paths": 256, "emb_run": "p5-hybrid-{fold}-s0", "name": "q1", "intraday": False}


def n_char(c: dict) -> int:
    """27 long-context characteristics, plus the D-45 intraday block when the config asks for it."""
    from marketcast.data.intraday import N_INTRA

    return 27 + (N_INTRA if c.get("intraday") else 0)


def _loss_kw(c: dict) -> dict:
    return {k: c[k] for k in ("w_rel", "w_qlike", "w_sector", "w_median", "w_eta", "w_smooth", "w_tail")}


@torch.no_grad()
def _val_parts(model, qd, rows, c) -> dict:
    model.eval()
    acc: dict = {}
    for r in rows:
        d = qd.date(int(r), "val")
        _, parts = q_loss(model(d.x), d.tg, d.x, qd.grid, **_loss_kw(c))
        for k, v in parts.items():
            acc.setdefault(k, []).append(float(v))
    model.train()
    return {k: float(np.mean(v)) for k, v in acc.items()}


def _metric(parts: dict, ref: dict) -> float:
    names = PRIMARY_PARTS + ("pinball_h10", "qlike_h10")        # D-46: h = 10 selects too when it is on the grid
    vals = [parts[p] / ref[p] for p in names if p in parts and p in ref and ref[p] > 0]
    return float(np.mean(vals)) if vals else float("inf")


def train(fold: str, config: str | None = "model/q1.yaml", seed: int = 0, overrides: dict | None = None, qd=None,
          refit_epochs: int | None = None) -> Path:
    """Heads-only training with early stopping on the fold's validation year. refit_epochs = N: train on the training
    AND validation rows (each masked by its own split's target limits) for exactly N epochs, no selection (the final
    model: N is the best epoch of the early-stopped run on the same fold)."""
    from marketcast.eval.folds import split_rows
    from marketcast.train.q_data import QData
    from marketcast.util import snapshot_hash

    c = {**DEFAULT, **((load_yaml(config) or {}).get("q", {}) if config else {}), **(overrides or {})}
    c["seed"] = seed
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    emb_run = c["emb_run"].format(fold=fold)
    qd = qd or QData(fold, emb_run, grid=tuple(c["grid"]), intraday=bool(c.get("intraday")))
    dates = qd.panel.dates
    sp = split_rows(fold, dates, horizon=20)
    have = set(int(r) for r in qd.cache.rows)
    tr_rows = np.array([r for r in sp.train if int(r) in have])
    va_rows = np.array([r for r in sp.val[:: c["val_every"]] if int(r) in have])
    split_of = {}
    if refit_epochs:
        va_all = np.array([r for r in sp.val if int(r) in have], dtype=tr_rows.dtype)
        split_of = {int(r): "val" for r in va_all}
        tr_rows = np.concatenate([tr_rows, va_all])
    run_name = f"{c['name']}-{fold}-s{seed}"
    run_dir = RUNS / run_name
    from marketcast import DATA

    rl = RunLogger(run_name, {"q": c, "phase": "Q", "train": {}}, fold, seed,
                   snapshot_hash([DATA / "targets" / "meta.json", DATA / "graph" / "loadings.npz", qd.cache.dir / "meta.json"]))
    model = QHeads(int(qd.cache.meta["d"]), n_char=n_char(c), grid=qd.grid, hidden=c["hidden"], dropout=c["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    ref = {} if refit_epochs else _val_parts(model, qd, va_rows, c)   # the untrained model = B0 (tested identity)
    rl.log(0, **{f"ref_{k}": v for k, v in ref.items()})
    best, best_state, bad, best_ep, t0 = float("inf"), None, 0, 0, time.time()
    for ep in range(1, (refit_epochs or c["max_epochs"]) + 1):
        rows = tr_rows[int(rng.integers(c["every"]))::c["every"]].copy()
        rng.shuffle(rows)
        tot = []
        for r in rows:
            d = qd.date(int(r), split_of.get(int(r), "train"))
            if not bool(d.tg["z_ok"].any()):
                continue
            loss, _ = q_loss(model(d.x), d.tg, d.x, qd.grid, **_loss_kw(c))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot.append(float(loss))
        if refit_epochs:
            rl.log(ep, train_loss=float(np.mean(tot)) if tot else float("nan"))
            log.info("%s refit epoch %d/%d: train %.4f %.0fs", run_name, ep, refit_epochs, np.mean(tot) if tot else np.nan, time.time() - t0)
            best_state, best_ep, best = copy.deepcopy(model.state_dict()), ep, float("nan")
            continue
        parts = _val_parts(model, qd, va_rows, c)
        m = _metric(parts, ref)
        rl.log(ep, train_loss=float(np.mean(tot)) if tot else float("nan"), metric=m, **{f"val_{k}": v for k, v in parts.items()},
               **{f"lambda_h{h}": float(x) for h, x in zip(qd.grid, torch.sigmoid(model.theta).detach())})
        log.info("%s epoch %d: train %.4f val metric %.4f (best %.4f) %.0fs", run_name, ep, np.mean(tot) if tot else np.nan, m, best, time.time() - t0)
        if m < best - 1e-5:
            best, best_state, bad, best_ep = m, copy.deepcopy(model.state_dict()), 0, ep
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "q_cfg": c, "fold": fold, "grid": list(qd.grid), "d": int(qd.cache.meta["d"]),
                "emb_run": emb_run, "best_metric": best, "best_epoch": best_ep, "refit_epochs": refit_epochs}, run_dir / "ckpt_best.pt")
    rl.finish("finished", best_val_metric=best, epochs=ep, best_epoch=best_ep, refit=bool(refit_epochs), minutes=round((time.time() - t0) / 60, 2), ref=ref)
    return run_dir


def load(run: str) -> tuple[QHeads, dict]:
    ck = torch.load(RUNS / run / "ckpt_best.pt", map_location="cpu", weights_only=False)
    c = ck["q_cfg"]
    m = QHeads(ck["d"], n_char=n_char(c), grid=tuple(ck["grid"]), hidden=c["hidden"], dropout=c["dropout"])
    m.load_state_dict(ck["model"])
    return m.eval(), ck


@torch.no_grad()
def forecast(model: QHeads, qd, row: int, paths: int, rng: np.random.Generator, model_id: str, calib: tuple | None = None):
    """One date's joint forecast. calib = (k, rho) from train/q_calib.Calibrator.at(row) (D-44): the factor stds at each
    anchor are scaled to match the realised basket correlation, and scenarios are widened about each stock's median."""
    from marketcast.eval.forecast import Forecast
    from marketcast.model.q_copula import CopulaSpec, map_uniforms, sample

    d = qd.date(int(row), with_targets=False)
    out = model(d.x)
    x = d.x
    q = out["q"].numpy().astype(np.float64)                              # [n, A, Q]
    spec = CopulaSpec(beta=x["beta"].numpy().astype(np.float64), gamma=x["gamma"].numpy().astype(np.float64), sector=d.sector_tree,
                      s_m=out["s_m"].numpy().astype(np.float64), s_s=out["s_s"].numpy().astype(np.float64),
                      s_e=out["s_e"].numpy().astype(np.float64), R_up=x["R_up"], R_down=x["R_down"],
                      nu=x["nu"] if np.isfinite(x["nu"]) else None, grid=qd.grid)
    meta = {}
    if calib is not None:
        from marketcast.train.q_calib import BASKET, basket_corr_scale

        kw, rho = calib
        idx = np.argsort(-x["stock_w"].numpy())[: min(BASKET, len(d.cols))]
        c = np.array([basket_corr_scale(spec, idx, a, rho[h]) if rho.get(h) is not None else 1.0 for a, h in enumerate(qd.grid)])
        spec.s_m = np.asarray(spec.s_m, np.float64) * c
        spec.s_s = np.asarray(spec.s_s, np.float64) * c
        meta = {"calib_k": {h: float(kw[h]) for h in qd.grid}, "calib_c": {h: float(v) for h, v in zip(qd.grid, c)},
                "calib_rho": {h: (None if rho.get(h) is None else float(rho[h])) for h in qd.grid}}
    smp = sample(spec, paths, rng)
    u = smp["u_stock"]                                                   # [M, n, A]
    taus = np.asarray(QUANTILES)
    zh = {h: map_uniforms(u[:, :, k], q[:, k, :], taus) for k, h in enumerate(qd.grid)}
    if calib is not None:
        i50 = list(QUANTILES).index(0.5)
        zh = {h: q[None, :, k, i50] + calib[0][h] * (zh[h] - q[None, :, k, i50]) for k, h in enumerate(qd.grid)}
    var_h = {h: np.exp(out["s"][:, k].numpy().astype(np.float64)) for k, h in enumerate(qd.grid)}
    fc = Forecast(model_id, qd.fold, qd.panel.dates[int(row)], np.asarray(qd.panel.keys)[d.cols], zh=zh, var_h=var_h,
                  meta={"common_share_mean": {h: float(out["common_share"][:, k].mean()) for k, h in enumerate(qd.grid)}, **meta})
    return fc, d.cols


def score(run: str | None, fold: str | None, split: str = "val", every: int = 5, paths: int = 256, untrained: bool = False,
          layouts=(20, 252), seed: int = 0, calibrate: bool = True) -> list[str]:
    from marketcast.eval.folds import split_rows
    from marketcast.eval.forecast import save_scores, score_forecast, truth_for
    from marketcast.train.q_data import QData

    if untrained:
        c = dict(DEFAULT)
        model = QHeads(256, n_char=27, grid=tuple(c["grid"]), hidden=c["hidden"]).eval()
        base_id = f"q0-{fold}-s0"
        emb_run = c["emb_run"].format(fold=fold)
    else:
        model, ck = load(run)
        fold, c = ck["fold"], ck["q_cfg"]
        base_id, emb_run = run, ck["emb_run"]
    qd = QData(fold, emb_run, grid=tuple(model.grid), intraday=bool(c.get("intraday")))
    if untrained:
        model = QHeads(int(qd.cache.meta["d"]), n_char=27, grid=qd.grid, hidden=c["hidden"]).eval()
    have = set(int(r) for r in qd.cache.rows)
    ids = []
    lay_rows = {lay: [int(r) for r in getattr(split_rows(fold, qd.panel.dates, horizon=lay), split)[::every] if int(r) in have]
                for lay in layouts}
    cal = None
    if calibrate and any(lay_rows.values()):
        from marketcast.train.q_calib import WINDOW, build_history

        allr = [r for v in lay_rows.values() for r in v]
        t0 = time.time()
        cal = build_history(model, qd, min(allr) - max(qd.grid) - WINDOW, max(allr) - min(qd.grid))
        log.info("calibration history: %d rows in %.0fs", len(cal.rows), time.time() - t0)
    cal_id = base_id.split("-", 1)[0] + "c-" + base_id.split("-", 1)[1]
    for lay in layouts:
        rows = lay_rows[lay]
        sfx = "" if lay <= 63 else f"_L{lay}"
        mid, cmid = base_id + sfx, cal_id + sfx
        per_stock, per_date, cps, cpd, t0 = [], [], [], [], time.time()
        for i, r in enumerate(rows):
            rng = np.random.default_rng([seed, r])
            fc, cols = forecast(model, qd, r, paths, rng, mid)
            tr = truth_for(qd.panel, r, cols)
            df, joint = score_forecast(fc, tr, rng)
            per_stock.append(df)
            per_date.append({"date": fc.date, **joint, **{f"common_share_h{h}": v for h, v in fc.meta["common_share_mean"].items()}})
            if cal is not None:
                rng = np.random.default_rng([seed, r])
                fcc, _ = forecast(model, qd, r, paths, rng, cmid, calib=cal.at(r))
                dfc, jc = score_forecast(fcc, tr, rng)
                cps.append(dfc)
                cpd.append({"date": fcc.date, **jc, **{f"calib_{n}_h{h}": v for n in ("k", "c", "rho")
                                                         for h, v in fcc.meta[f"calib_{n}"].items() if v is not None}})
            if (i + 1) % 20 == 0:
                log.info("%s %s %s: %d/%d dates, %.1fs/date", mid, fold, split, i + 1, len(rows), (time.time() - t0) / (i + 1))
        save_scores(mid, fold, split, per_stock, per_date)
        ids.append(mid)
        if cal is not None:
            save_scores(cmid, fold, split, cps, cpd)
            ids.append(cmid)
        log.info("scored %s %s %s: %d dates", mid, fold, split, len(rows))
    return ids


def main(cmd: str, fold: str | None = None, config: str | None = "model/q1.yaml", run: str | None = None, split: str = "val",
         every: int = 5, paths: int = 256, untrained: bool = False, seed: int = 0) -> int:
    if cmd == "train":
        d = train(fold, config, seed)
        print(f"trained {d}")
        return 0
    ids = score(run, fold, split, every, paths, untrained, seed=seed)
    print("scored", ", ".join(ids))
    return 0
