"""B6  Training loop of the Temporal Fusion Transformer benchmark (model/tft.py, decision D-36).

    python -m marketcast train --config model/b6_tft.yaml --fold F4 --seed 0          # GPU (cloud: CLOUD.bat submit)
    python -m marketcast train --config model/b6_tft.yaml --fold F4 --smoke           # code-path check on a CPU

`train/loop.main` hands any config with `arch: tft` to `run` here, so the CLI, the cloud job, resume, the run
registry and `eval score` work unchanged.

SAME RULES AS MARKETCAST
    rows from eval.folds.split_rows (purged, embargoed, vault-checked); held-out companies in no training batch;
    AdamW + warm-up + cosine, gradient clip, EMA weights evaluated and checkpointed as "best", early stopping;
    every run in the registry (multiple-testing count). Recipe numbers come from configs/train/default.yaml with
    the B6 config on top.

TARGETS: Z_{t,h} for h = 1, 5, 20 from the next 20 days (Batch k_steps = 20) and realized variance rv2_h.

YARDSTICK (D-32 / D-35): an untrained copy (standard-normal quantiles, variance at the level estimated on
training dates) scored on the same validation dates. The validation metric is the weighted mean of
part / baseline part over pinball_h1/5/20 and qlike_h1/5/20 (1.0 = baseline); skill = 1 - metric.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch

from marketcast import DATA
from marketcast.eval.folds import split_rows
from marketcast.model.tft import TFT, TFTConfig, tft_loss
from marketcast.train.data_loader import HIST, Store, StoreDataset, loader
from marketcast.train.guards import Watchdog, relative_metric
from marketcast.train.logging import RUNS, RunLogger
from marketcast.util import get_logger, set_seed, snapshot_hash

log = get_logger("train.tft")
PARTS = ["pinball_h1", "pinball_h5", "pinball_h20", "qlike_h1", "qlike_h5", "qlike_h20"]
SMOKE_TFT = {"d": 16, "heads": 2}
SMOKE_TRAIN = {"max_steps": 3, "eval_every": 3, "eval_dates": 2, "workers": 0, "warmup_steps": 1, "max_stocks": 24,
               "amp": False, "log_every": 1, "ckpt_every": 3, "dates_per_step": 1}


def build_tft(cfg: dict, store: Store) -> TFT:
    t = cfg.get("tft", {})
    return TFT(TFTConfig(f_stock=store.dims["f_stock"], f_global=store.dims["f_global"], n_global=int(store.glob.shape[1]),
                         f_forcing=store.dims["f_forcing"], n_ind=int(store.fabric.n_ind), n_sec=int(store.fabric.n_sec),
                         d=int(t.get("d", 64)), heads=int(t.get("heads", 4)), dropout=float(t.get("dropout", 0.1)),
                         long_horizons=[int(h) for h in t.get("long_horizons", [])], long_context=bool(t.get("long_context", False))))


@torch.no_grad()
def set_variance_level(model: TFT, levels: dict) -> None:
    """Start the variance heads at the level-corrected EWMA (levels from loop.variance_levels / horizon_levels,
    training dates). Long-horizon levels are keyed "L{h}"."""
    for j, h in enumerate((1, 5, 20)):
        model.v_head[j].bias.fill_(math.log(levels[h]))
    for j, h in enumerate(getattr(model, "long_h", ())):
        model.lv_head[j].bias.fill_(math.log(levels.get(f"L{h}", 1.0)))


@torch.no_grad()
def evaluate(model: TFT, dl, tc: dict, device, amp_ctx, ref: dict | None = None) -> dict:
    model.eval()
    tot, cnt, n = {}, {}, 0
    for b in dl:
        b = b.to(device)
        if b.n_stock < 8:
            continue
        with amp_ctx():
            _, parts = tft_loss(model(b), b.targets, float(tc.get("w_qlike", 1.0)))
        for k, v in parts.items():
            if math.isfinite(float(v)):
                tot[k] = tot.get(k, 0.0) + float(v)
                cnt[k] = cnt.get(k, 0) + 1
        n += 1
    model.train()
    out = {k: v / cnt[k] for k, v in tot.items()}
    parts = PARTS + [p for h in getattr(model, "long_h", ()) if h < 64 for p in (f"pinball_h{h}", f"qlike_h{h}")]   # D-37: primary only
    out["metric"] = relative_metric(out, ref, parts, tc.get("metric_weights")) if ref is not None else 1.0
    out["n_dates"] = n
    return out


def run(cfg: dict, fold: str, seed: int, resume: bool = False, smoke: bool = False) -> int:
    from marketcast.eval.folds import target_limits
    from marketcast.train.loop import EMA, horizon_levels, lr_at, param_groups, save_ckpt, variance_levels

    if smoke:
        cfg = {**cfg, "tft": {**cfg.get("tft", {}), **SMOKE_TFT}, "train": {**cfg["train"], **SMOKE_TRAIN}}
    tc = cfg["train"]
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tc["amp"]) and device.type == "cuda"
    amp_ctx = lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp)     # noqa: E731
    run_name = f"{cfg.get('name', 'b6-tft')}-{fold}-s{seed}" + ("-smoke" if smoke else "")
    run_dir = RUNS / run_name

    edges = ("tree",)                                                   # only the tree: industry / sector ids
    store = Store(fold, edges, tc["universe"])
    split = split_rows(fold, store.dates)
    first_ok = HIST + 252
    tr_rows = split.train[split.train >= first_ok]
    va_rows = split.val[:: max(1, len(split.val) // int(tc["eval_dates"]))][: int(tc["eval_dates"])]
    max_stocks = tc.get("max_stocks", cfg.get("tft", {}).get("max_stocks"))
    long_h = tuple(int(h) for h in cfg.get("tft", {}).get("long_horizons", []))           # D-37 B6-long
    lctx = bool(cfg.get("tft", {}).get("long_context", False))
    hk_tr = dict(long_h=long_h, limits=target_limits(fold, store.dates, "train", long_h), long_ctx=lctx) if long_h else {}
    hk_va = dict(long_h=long_h, limits=target_limits(fold, store.dates, "val", long_h), long_ctx=lctx) if long_h else {}
    ds_tr = StoreDataset(fold, tr_rows, train=True, k_steps=20, use_edges=edges, universe=tc["universe"], max_nodes=max_stocks, **hk_tr)
    ds_va = StoreDataset(fold, va_rows, train=True, k_steps=20, use_edges=edges, universe=tc["universe"],
                         max_nodes=SMOKE_TRAIN["max_stocks"] if smoke else None, **hk_va)
    dl_va = loader(ds_va, shuffle=False, workers=0)
    model = build_tft(cfg, store).to(device)
    levels = variance_levels(ds_tr)
    if long_h:
        levels.update({f"L{h}": c for h, c in horizon_levels(ds_tr, long_h).items()})
    log.info("variance level from training dates (target / EWMA): %s", {k: round(v, 3) for k, v in levels.items()})
    set_variance_level(model, levels)
    opt = torch.optim.AdamW(param_groups(model, tc["weight_decay"]), lr=tc["lr"], betas=(0.9, 0.95))
    ema = EMA(model, tc["ema"])
    step, best, bad, watch_state, best_ev = 0, float("inf"), 0, None, None
    ckpt_last, ckpt_best = run_dir / "ckpt_last.pt", run_dir / "ckpt_best.pt"
    if resume and ckpt_last.exists():
        ck = torch.load(ckpt_last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.shadow = ck["ema"]
        opt.load_state_dict(ck["opt"])
        step, best, bad, watch_state, best_ev = ck["step"], ck["best"], ck["bad"], ck.get("watch"), ck.get("best_ev")
        log.info("resumed %s at step %d (best %.5f)", run_name, step, best)

    data_hash = snapshot_hash([DATA / "targets" / "meta.json", DATA / "features" / "meta.json", DATA / "features" / fold / "norm.json",
                               DATA / "graph" / "tree.json"])
    rl = RunLogger(run_name, cfg, fold, seed, data_hash, smoke, resume)
    npar = sum(p.numel() for p in model.parameters())
    log.info("run %s | B6 TFT | device %s | amp %s | params %d | train dates %d | val dates %d | stocks per train date <= %s",
             run_name, device, use_amp, npar, len(tr_rows), len(va_rows), max_stocks)
    rl.log(step, event="start", params_total=npar, g2_override=bool(tc.get("allow_before_g2")))

    ref_model = build_tft(cfg, store).to(device)                          # the yardstick: untrained, level-corrected
    set_variance_level(ref_model, levels)
    reference = evaluate(ref_model, dl_va, tc, device, amp_ctx)
    del ref_model
    rl.log(step, **{f"ref_{k}": v for k, v in reference.items()})
    log.info("reference (untrained = Gaussian EWMA at the right level): %s", {k: round(v, 5) for k, v in reference.items()})
    watch = Watchdog(reference, "det", tc)
    watch.load(watch_state)

    def ckpt(path: Path, state: dict) -> None:
        save_ckpt(path, model=state, ema=ema.shadow, opt=opt.state_dict(), step=step, best=best, bad=bad, cfg=cfg, arch="tft",
                  tft_cfg=model.cfg.to_dict(), fold=fold, seed=seed, watch=watch.state(), best_ev=best_ev, levels=levels)

    model.train()
    status, t0, acc = "finished", time.time(), {}
    try:
        epoch = 0
        while step < tc["max_steps"]:
            it = iter(loader(ds_tr, shuffle=True, seed=seed + epoch + step, workers=int(tc["workers"])))
            epoch += 1
            exhausted = False
            while step < tc["max_steps"] and not exhausted:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step, tc) * g.get("lr_mult", 1.0)
                opt.zero_grad(set_to_none=True)
                used = 0
                for _ in range(int(tc["dates_per_step"])):
                    b = next(it, None)
                    if b is None:
                        exhausted = True
                        break
                    if b.n_stock < 8:
                        continue
                    b = b.to(device)
                    with amp_ctx():
                        loss, parts = tft_loss(model(b), b.targets, float(tc.get("w_qlike", 1.0)))
                    if not torch.isfinite(loss):
                        log.warning("non-finite loss on %s: date skipped", b.meta["date"])
                        continue
                    (loss / int(tc["dates_per_step"])).backward()
                    used += 1
                    acc["loss"] = acc.get("loss", 0.0) + float(loss.detach())
                    for k, v in parts.items():
                        acc[k] = acc.get(k, 0.0) + float(v)
                    acc["n"] = acc.get("n", 0) + 1
                if not used:
                    continue
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
                opt.step()
                step += 1
                ema.update(model, step)
                if step % int(tc["log_every"]) == 0 and acc.get("n"):
                    nacc = acc.pop("n")
                    avg = {k: v / nacc for k, v in acc.items()}
                    acc = {}
                    mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
                    rl.log(step, lr=lr_at(step, tc), grad_norm=float(gn), gpu_gb=mem, **{f"train_{k}": v for k, v in avg.items()})
                    log.info("step %6d  loss %.4f  lr %.2e  |g| %.2f  %.1f GB  %.0fs", step, avg["loss"], lr_at(step, tc), float(gn), mem, time.time() - t0)
                if step % int(tc["ckpt_every"]) == 0:
                    ckpt(ckpt_last, model.state_dict())
                if step % int(tc["eval_every"]) == 0 or step == tc["max_steps"]:
                    backup = ema.copy_to(model)
                    ev = evaluate(model, dl_va, tc, device, amp_ctx, ref=reference)
                    act = watch.check(ev, float("nan"))
                    rl.log(step, **{f"val_{k}": v for k, v in ev.items()}, guard_flags=",".join(act["flags"]))
                    improved = ev["metric"] < best - 1e-6
                    if improved:
                        best, bad, best_ev = ev["metric"], 0, dict(ev, step=step)
                        ckpt(ckpt_best, copy.deepcopy(model.state_dict()))
                    else:
                        bad += 1
                    model.load_state_dict(backup, strict=False)
                    log.info("eval step %d: %s%s (best %.5f, patience %d/%d)%s", step, {k: round(v, 5) for k, v in ev.items()},
                             " *" if improved else "", best, bad, tc["patience"], f"  GUARD: {', '.join(act['flags'])}" if act["flags"] else "")
                    if act["stop"]:
                        status = "no_skill"
                        raise StopIteration
                    if bad >= int(tc["patience"]):
                        status = "early_stopped"
                        raise StopIteration
    except StopIteration:
        pass
    except KeyboardInterrupt:
        status = "interrupted"
    ckpt(ckpt_last, model.state_dict())
    if not ckpt_best.exists():
        backup = ema.copy_to(model)
        ckpt(ckpt_best, copy.deepcopy(model.state_dict()))
        model.load_state_dict(backup, strict=False)
    verdict = watch.verdict(best_ev)
    rl.finish(status, best_val_metric=best, steps=step, minutes=round((time.time() - t0) / 60, 1), params=npar, **verdict)
    log.info("run %s %s at step %d; best val metric %.5f; VERDICT: %s", run_name, status, step, best, verdict["verdict"])
    return 0


# --------------------------------------------------------------------------- scoring (called by eval/score.py)
@torch.no_grad()
def forecast_date(model: TFT, store: Store, row: int, paths: int, device, seed: int = 0, model_id: str = "B6"):
    """One decision date -> Forecast in the MARGINAL form, exactly like B5: the 11 predicted quantiles become an
    inverse CDF (linear inside, exponential tails) sampled through a Gaussian copula with B0's shrunk correlation
    of the past z, so joint scores are comparable; the variance forecast is exp(s)."""
    from scipy import stats

    from marketcast.baselines.common import chol, shrunk_corr
    from marketcast.baselines.ewma import CORR_WINDOW
    from marketcast.baselines.lgbm_quantile import inverse_cdf
    from marketcast.eval.forecast import Forecast
    from marketcast.model.tft import QUANTILES

    b = store.make(row, train=False, k_steps=1, long_ctx=bool(getattr(model.cfg, "long_context", False))).to(device)
    cols = b.meta["cols"]
    out = model(b)
    zwin = np.asarray(store.panel["z"][max(0, row - CORR_WINDOW + 1): row + 1][:, cols], dtype=np.float64)
    lmat = chol(shrunk_corr(zwin))
    rng = np.random.default_rng(seed * 100003 + row)
    zh, var_h = {}, {}
    s = out["s"].float().cpu().numpy()
    for j, h in enumerate((1, 5, 20)):
        qv = out["q"][h].float().cpu().numpy().astype(np.float64)
        u = np.clip(stats.norm.cdf(rng.standard_normal((paths, len(cols))) @ lmat.T), 1e-6, 1 - 1e-6)
        zh[h] = inverse_cdf(np.array(QUANTILES), qv, u)
        var_h[h] = np.exp(s[:, j])
    if "s_long" in out:                                                                   # D-37 B6-long, same copula
        sl = out["s_long"].float().cpu().numpy()
        for j, h in enumerate(model.long_h):
            qv = out["q"][h].float().cpu().numpy().astype(np.float64)
            u = np.clip(stats.norm.cdf(rng.standard_normal((paths, len(cols))) @ lmat.T), 1e-6, 1 - 1e-6)
            zh[h] = inverse_cdf(np.array(QUANTILES), qv, u)
            var_h[h] = np.exp(sl[:, j])
    return Forecast(model_id, store.fold, store.dates[row], store.panel.keys[cols], zh=zh, var_h=var_h), cols
