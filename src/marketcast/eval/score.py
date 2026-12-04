"""Scoring of trained MarketCast runs (06 P4.3) through the shared scorer in eval/forecast.py.

    python -m marketcast eval score --run p4-gen-F4-s0 --split val --paths 16 --every 5

For each scored decision date the EMA ("best") checkpoint rolls out `paths` scenarios for 20 sessions over the
EVALUATION graph (MC500 members including held-out companies, inserted inductively), and the paths are scored
against what happened. Output: reports/scores/<run>/<fold>_<split>.parquet with one row per
(date, stock, horizon), flagged held-in / held-out. The deterministic Phase 3 model has no paths: its
1/5/20-day variance forecasts are scored with QLIKE only.

The test split of the Vault fold cannot be scored from here without allow_vault (00 rule 6).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from marketcast.eval.folds import split_rows
from marketcast.eval.forecast import Forecast, save_scores, score_forecast, truth_for
from marketcast.model.marketcast import MarketCast, ModelConfig
from marketcast.model.rollout import rollout
from marketcast.train.data_loader import HORIZON, Store
from marketcast.train.logging import RUNS
from marketcast.util import get_logger

log = get_logger("eval.score")


def load_run(run: str, device: torch.device, which: str = "best") -> tuple[MarketCast, dict]:
    """Rebuild the model of a run from its checkpoint (falls back to ckpt_last if no best exists yet)."""
    d = Path(run) if Path(run).exists() else RUNS / run
    p = d / f"ckpt_{which}.pt"
    if not p.exists():
        p = d / "ckpt_last.pt"
    if not p.exists():
        raise FileNotFoundError(f"no checkpoint in {d}")
    ck = torch.load(p, map_location=device, weights_only=False)
    if ck.get("arch") == "tft":                                  # B6 benchmark (D-36)
        from marketcast.model.tft import TFT, TFTConfig

        model = TFT(TFTConfig(**ck["tft_cfg"])).to(device)
        model.load_state_dict(ck["model"] if p.name == "ckpt_best.pt" else {**ck["model"], **ck["ema"]})
        model.eval()
        return model, ck
    mc = dict(ck["model_cfg"])
    mc.setdefault("node_noise_dim", 0)          # checkpoints from before D-28 (2026-11-26) used pure-FGN heads
    model = MarketCast(ModelConfig(**mc)).to(device)
    # ckpt_best holds EMA weights in "model"; ckpt_last holds raw weights with the EMA alongside
    state = ck["model"] if p.name == "ckpt_best.pt" else {**ck["model"], **ck["ema"]}
    model.load_state_dict(state)
    model.eval()
    return model, ck


@torch.no_grad()
def hybrid_marginals(model: MarketCast, b, path_ell: np.ndarray | None, sigma: np.ndarray, n_long: int,
                     gen: torch.Generator, variance_short: bool = False) -> tuple[dict, dict]:
    """D-37 hybrid forecast of every direct-head horizon: (zh {h: [M, N]}, var_h {h: [N]}).
    h <= 20 with paths: ENSEMBLE COPULA COUPLING. Each stock's path scenarios are ranked and the direct head's
        quantile curve is read at the rank's normal score, so the marginal is the direct head's and the
        dependence (which scenario is a bad day for whom) is the graph simulation's.
    otherwise: the heads' factor copula (HorizonHeads.sample_joint) with n_long scenarios.
    var_h: the direct heads' variance for h > 20 (and for h <= 20 only if variance_short: the scale heads' QLIKE
    head is kept there, it is the proven volatility forecast)."""
    from scipy import stats

    from marketcast.model.horizon_heads import quantile_at_np

    hh = model.hheads
    out = model.horizon(model.encode(b), b)
    s = out["s"].float().cpu().numpy()
    zh, var_h = {}, {}
    cum = np.cumsum(path_ell.astype(np.float64), axis=1) if path_ell is not None else None
    for j, h in enumerate(hh.horizons):
        q = out["q"][h].float().cpu().numpy().astype(np.float64)
        if cum is not None and h <= cum.shape[1]:
            zp = cum[:, h - 1] / (sigma[None, :] * np.sqrt(h))                       # [M, N]
            m = zp.shape[0]
            r = np.argsort(np.argsort(zp, axis=0, kind="stable"), axis=0)
            zh[h] = quantile_at_np(q, stats.norm.ppf((r + 0.5) / m))
        else:
            eps = torch.randn(n_long, hh.W.shape[1], device=out["s"].device, generator=gen)
            u = torch.randn(n_long, q.shape[0], device=out["s"].device, generator=gen)
            zh[h] = hh.sample_joint(out, h, eps, u).float().cpu().numpy()
        if h > 20 or variance_short:
            var_h[h] = np.exp(s[:, j])
    return zh, var_h


@torch.no_grad()
def forecast_date(model: MarketCast, store: Store, row: int, paths: int, device, norm, seed: int = 0, chunk: int = 16,
                  model_id: str = "MC", variant: str = "hybrid", long_paths: int = 256) -> tuple[Forecast, np.ndarray]:
    """One decision date -> Forecast (paths for gen, variance marginals for det). Returns (forecast, stock cols).
    D-37: a model with direct horizon heads adds their marginals (variant "hybrid"); variant "paths" scores the
    rollout paths alone, as before."""
    hybrid = bool(model.cfg.horizon_heads) and variant == "hybrid"
    b = store.make(row, train=False, k_steps=1, with_state=True, long_ctx=bool(model.cfg.long_context)).to(device)
    cols = b.meta["cols"]
    date = store.dates[row]
    sig_np = np.asarray(store.panel["sigma"][row, cols], dtype=np.float64)
    if model.cfg.mode == "det":
        s = model(b, None, 1)["s"][0].float().cpu().numpy()                   # [N, 3] log variance for h = 1, 5, 20
        var_h = {h: np.exp(s[:, i]) for i, h in enumerate((1, 5, 20))}
        zh = None
        if hybrid:
            g0 = torch.Generator(device=device).manual_seed(seed * 100003 + row)
            zh, vl = hybrid_marginals(model, b, None, sig_np, long_paths, g0)
            var_h.update(vl)
        return Forecast(model_id, store.fold, date, store.panel.keys[cols], zh=zh, var_h=var_h), cols
    gen = torch.Generator(device=device).manual_seed(seed * 100003 + row)      # reproducible: same seed + date = same paths
    ells, vs = [], []
    for start in range(0, paths, chunk):
        m = min(chunk, paths - start)
        eps = torch.randn(HORIZON, m, model.cfg.noise_dim, device=device, generator=gen)
        out = rollout(model, b, eps, norm[0], norm[1], generator=gen)
        ells.append(out["ell"].cpu().numpy().astype(np.float32))
        vs.append(out["v"].cpu().numpy().astype(np.float32))
    var_h = None
    if getattr(model.heads, "style", None) == "scale":
        # D-33 models carry their own 1 / 5 / 20-day variance forecast (the QLIKE-trained Phase 3 head): score that,
        # exactly as the Phase 3 model is scored, instead of the mean of exp(2v) over a handful of noisy paths
        e = torch.randn(min(paths, 16), model.cfg.noise_dim, device=device, generator=gen)
        s = model(b, e, generator=gen)["s"].float().mean(0).cpu().numpy()              # [N, 3]
        var_h = {h: np.exp(s[:, i]) for i, h in enumerate((1, 5, 20))}
    ell = np.concatenate(ells)
    zh = None
    if hybrid:
        zh, vl = hybrid_marginals(model, b, ell, sig_np, long_paths, gen, variance_short=var_h is None)
        var_h = {**(var_h or {}), **vl}
    return Forecast(model_id, store.fold, date, store.panel.keys[cols], ell=ell, v=np.concatenate(vs), zh=zh, var_h=var_h), cols


def score_run(run: str, split: str = "val", paths: int = 16, every: int = 5, allow_vault: bool = False, variant: str = "hybrid",
              horizon: int | None = None) -> int:
    """Score a run. D-37: `variant` "hybrid" (direct heads, when the model has them) or "paths" (rollout only; the
    score folder gets a _paths suffix for hybrid models). `horizon` picks the fold layout and purge (default 20 =
    the usual short layout; 126 or 252 = the long test year, validation trimmed against it, eval.folds)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_run(run, device)
    fold, tc = ck["fold"], ck["cfg"]["train"]
    store = Store(fold, tuple(tc["edges"]), tc["universe"])
    rows = getattr(split_rows(fold, store.dates, allow_vault=allow_vault, horizon=horizon), split)[::every]
    has_h = bool(getattr(model, "cfg", None) is not None and getattr(model.cfg, "horizon_heads", None))
    sid = Path(run).name + ("_paths" if (has_h and variant == "paths") else "") + (f"_L{horizon}" if horizon and horizon > 20 else "")
    norm = (torch.from_numpy(ck["norm_median"]).to(device), torch.from_numpy(ck["norm_scale"]).to(device)) if "norm_median" in ck else None
    per_stock, per_date = [], []
    for i, row in enumerate(rows):
        if ck.get("arch") == "tft":
            from marketcast.train.tft_loop import forecast_date as tft_forecast

            # marginal samples are cheap: 256 like B5, so the sampled CRPS is as precise as the baseline's
            fc, cols = tft_forecast(model, store, int(row), max(paths, 256), device, seed=ck["seed"], model_id=Path(run).name)
        else:
            fc, cols = forecast_date(model, store, int(row), paths, device, norm, seed=ck["seed"], model_id=sid, variant=variant)
        df, joint = score_forecast(fc, truth_for(store.panel, int(row), cols))
        per_stock.append(df)
        per_date.append({"date": fc.date, **joint})
        if (i + 1) % 10 == 0:
            log.info("scored %d/%d dates", i + 1, len(rows))
    a, _ = save_scores(sid, fold, split, per_stock, per_date)
    allv = pd.concat(per_stock, ignore_index=True) if per_stock else pd.DataFrame()
    if len(allv):
        cols_ = [c for c in ("crps", "qlike", "in90") if c in allv]
        log.info("%s %s %s: %d dates\n%s", Path(run).name, fold, split, len(rows), allv.groupby(["h", "heldout"])[cols_].mean().round(4).to_string())
    log.info("scores written to %s", a)
    return 0
