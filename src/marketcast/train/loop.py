"""P3.4 / P4  Training loop (04 "Training recipe").

    python -m marketcast train --config model/p4_gen.yaml --fold F4 --seed 0            # on the GPU machine
    python -m marketcast train --config model/p3_det.yaml --fold F4 --smoke             # code-path check, CPU, ~1 min

RECIPE
    AdamW (weight decay 0.05, no decay on biases / norms / embeddings), peak lr 3e-4, linear warm-up then cosine
    decay to 3e-6, gradient clip 1.0, bfloat16 autocast on CUDA, EMA of weights 0.999 (the EMA is what gets
    evaluated and checkpointed as "best"). One optimiser step = `dates_per_step` decision dates x `n_samples`
    noise scenarios, accumulated date by date so only one market graph is on the GPU at a time (8 GB card).
    Early stopping on the validation metric with a patience of 5 evaluations.

STAGES (selected by the config, see configs/model/)
    det           Phase 3: log-variance heads, QLIKE-consistent loss
    gen, k = 1    S1: single-step fair CRPS on z and v (+ market head, + trend cross-entropy)
    gen, k > 1    S3: unrolled fine-tuning through k rollout steps (lower lr, warm-start with train.init_from)

SAFETY RAILS
    * 00 rule 8: no neural training before gate G2 is signed off. A non-smoke run refuses to start until
      dev_plan/state/G2.done exists, unless train.allow_before_g2=true is passed explicitly (and then says so
      in the run registry).
    * rows come from eval.folds.split_rows: purged, embargoed, vault-checked; held-out stocks are not in any
      training batch (data_loader).
    * every run is registered (train/logging.py) with config hash, git commit and data snapshot hash.
    * checkpoints are written atomically; --resume continues from ckpt_last.pt with optimiser, EMA and step.
    * D-32 "is it actually predicting" guards (train/guards.py): every evaluation is compared with an untrained
      copy of the model (= the baseline) scored on the same dates, with the realised cross-stock correlation,
      and with 80 % coverage. Collapsed checkpoints are never "best"; a run with no skill over its start is
      stopped; an overfitting trend head is frozen; the verdict is written to summary.json and the registry.
"""
from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from marketcast import DATA, ROOT
from marketcast.eval.folds import LONG_LAYOUT_MIN_H, split_rows, target_limits
from marketcast.model.marketcast import MarketCast, ModelConfig, count_parameters
from marketcast.model.rollout import rollout
from marketcast.train import losses as LS
from marketcast.train.data_loader import Store, StoreDataset, loader
from marketcast.train.guards import Watchdog, relative_metric, train_metric
from marketcast.train.logging import RUNS, RunLogger
from marketcast.util import deep_update, get_logger, load_yaml, set_seed, snapshot_hash

log = get_logger("train")
SMOKE_MODEL = {"d": 32, "d_e": 32, "enc_layers": 1, "enc_heads": 2, "enc_ff": 64, "proc_layers": 2, "proc_heads": 4, "proc_ff": 64, "cond_dim": 32}
SMOKE_TRAIN = {"max_steps": 3, "eval_every": 3, "eval_dates": 2, "eval_samples": 4, "workers": 0, "warmup_steps": 1, "max_nodes": 48,
               "amp": False, "log_every": 1, "ckpt_every": 3, "dates_per_step": 1}


# --------------------------------------------------------------------------- config
def resolve_config(path: str, overrides: list[str], smoke: bool) -> dict:
    cfg = deep_update(load_yaml("train/default.yaml"), load_yaml(path))
    for item in overrides or []:
        key, _, val = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        import yaml

        v = yaml.safe_load(val)
        if isinstance(v, str):               # YAML 1.1 reads "5e-4" as text (it wants "5.0e-4"); accept both
            try:
                v = float(v)
            except ValueError:
                pass
        node[parts[-1]] = v
    if smoke:
        cfg["model"] = {**cfg.get("model", {}), **SMOKE_MODEL}
        cfg["train"] = {**cfg["train"], **SMOKE_TRAIN}
    return cfg


def build_model(cfg: dict, dims: dict) -> MarketCast:
    allowed = {f.name for f in fields(ModelConfig)}
    unknown = set(cfg.get("model", {})) - allowed
    if unknown:
        raise ValueError(f"unknown model config keys: {sorted(unknown)}")
    return MarketCast(ModelConfig(**dims, **cfg.get("model", {})))


def param_groups(model: torch.nn.Module, weight_decay: float, scalar_lr_mult: float = 1.0) -> list[dict]:
    """AdamW groups: decayed matrices, non-decayed vectors/norms, and (D-34) the output heads' single-number
    settings (common share, tail weight, return level, ...) with their own learning-rate multiplier: Adam moves a
    parameter by about lr per step, so at lr 1e-4 a scalar needs ~10,000 steps to move by 1."""
    decay, no_decay, scalars = [], [], []
    for n, p in model.named_parameters():
        if scalar_lr_mult != 1.0 and p.dim() == 0 and n.startswith("heads."):   # no extra group otherwise: old
                                                                                # checkpoints resume with 2 groups
            scalars.append(p)
        else:
            (no_decay if p.dim() < 2 or "emb" in n or "norm" in n or n.endswith(("lam", "feat", "query", "pos")) else decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay, "lr_mult": 1.0}, {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0}]
    if scalars:
        groups.append({"params": scalars, "weight_decay": 0.0, "lr_mult": float(scalar_lr_mult)})
    return groups


def lr_at(step: int, tc: dict) -> float:
    if step < tc["warmup_steps"]:
        return tc["lr"] * (step + 1) / tc["warmup_steps"]
    prog = min(1.0, (step - tc["warmup_steps"]) / max(1, tc["max_steps"] - tc["warmup_steps"]))
    return tc["lr_min"] + 0.5 * (tc["lr"] - tc["lr_min"]) * (1.0 + math.cos(math.pi * prog))


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))            # fast start so early evaluations are meaningful
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

    def copy_to(self, model: torch.nn.Module) -> dict:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}
        model.load_state_dict(self.shadow, strict=False)
        return backup


def _check_metric_parts(tc: dict, long_h: tuple) -> None:
    """D-37 leakage rule: validation targets longer than a quarter run into the short test year, so an outlook
    horizon (h > 63) must never drive model selection. Refuse such metric parts."""
    import re

    for p in tc.get("metric_parts") or []:
        m = re.search(r"_h(\d+)$", str(p))
        if m and int(m.group(1)) >= LONG_LAYOUT_MIN_H:
            raise ValueError(f"metric part {p!r}: horizons above 63 sessions may not enter model selection (their validation "
                             "outcomes overlap the short test year; D-37). Report them, do not select on them.")


def set_trainable_short(model: MarketCast, on: bool, tc: dict) -> None:
    """D-37 train.freeze_short_steps: while off, only the new hybrid parts (long_ctx, hheads) learn, so the
    p4-gen4 trunk and its volatility skill are not disturbed by the fresh heads' early, large gradients."""
    for n, p in model.named_parameters():
        if not n.startswith(("hheads.", "long_ctx.")):
            p.requires_grad_(on)
    if on and float(tc.get("w_trend", 0.0)) == 0.0 and hasattr(model.heads, "trend"):
        for p in model.heads.trend.parameters():                    # keep a frozen trend head frozen
            p.requires_grad_(False)


def freeze_trend_head(model: MarketCast, tc: dict) -> None:
    """D-32: stop training the trend head (it overfits and is not part of the validation metric)."""
    for p in model.heads.trend.parameters():
        p.requires_grad_(False)                                     # grad stays None: AdamW skips it, no weight decay
    tc["w_trend"] = 0.0


def save_ckpt(path: Path, **obj) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(obj, tmp)
    for k in range(8):                                              # OneDrive may hold the old file briefly
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if k == 7:
                raise
            time.sleep(0.5 * (k + 1))


# --------------------------------------------------------------------------- one date
def date_loss(model: MarketCast, b, tc: dict, norm: tuple[torch.Tensor, torch.Tensor], n_samples: int, gen: torch.Generator | None,
              bgen: torch.Generator | None = None):
    """Loss of one decision date under the configured stage. Returns (loss, parts) or None if nothing is trainable.
    gen draws the noise (on the training device); bgen (CPU) picks the random baskets of the joint loss."""
    if b.n_stock < 8:
        return None
    mode, k = model.cfg.mode, int(tc.get("k_steps", 1))
    dev = b.x_s.device
    joint = dict(w_joint=float(tc.get("w_joint", 0.0)), joint_size=int(tc.get("joint_size", 32)),
                 joint_baskets=int(tc.get("joint_baskets", 4)), generator=bgen, w_rel=float(tc.get("w_rel", 0.0)))
    w_qlike = float(tc.get("w_qlike", 0.0))
    hybrid = bool(model.cfg.horizon_heads) and "zL" in b.targets
    if mode == "det":
        if not bool(b.targets["rv2_mask"].any()):
            return None
        res = LS.det_loss(model(b, None, 1), b.targets, tc["w_trend"])
        return _add_horizon(model, model.encode(b) if hybrid else None, b, tc, res, n_samples, gen, bgen)
    if not bool(b.targets["mask"][0].any()):
        return None
    if k <= 1:
        eps = torch.randn(n_samples, model.cfg.noise_dim, device=dev, generator=gen)
        h0 = model.encode(b)
        res = LS.gen_loss(model.simulate(h0, b, eps, generator=gen), b.targets, tc["alpha_v"], tc["w_mkt"], tc["w_trend"], tc["w_cons"],
                          w_qlike=w_qlike, w_basket=float(tc.get("w_basket", 0.0)), **joint)
        return _add_horizon(model, h0 if hybrid else None, b, tc, res, n_samples, gen, bgen)
    eps = torch.randn(k, n_samples, model.cfg.noise_dim, device=dev, generator=gen)
    res = LS.rollout_loss(rollout(model, b, eps, norm[0], norm[1], generator=gen), b.targets, tc["alpha_v"], **joint)
    return _add_horizon(model, model.encode(b) if hybrid else None, b, tc, res, n_samples, gen, bgen)


def _add_horizon(model: MarketCast, h0, b, tc: dict, res, n_samples: int, gen, bgen):
    """D-37: add the direct horizon heads' loss (losses.horizon_loss) to a stage loss, weight train.w_horizon."""
    if h0 is None or res is None:
        return res
    loss, parts = res
    hl, hp = LS.horizon_loss(model.horizon(h0, b), b.targets, model.hheads, w_qlike=float(tc.get("w_qlike_h", 1.0)),
                             w_joint_h=float(tc.get("w_basket_h", 1.0)), n_samples=max(int(n_samples), 8),
                             weights=tc.get("horizon_weights"), gen=gen, bgen=bgen)
    parts = {**parts, **hp}
    return loss + float(tc.get("w_horizon", 1.0)) * hl, parts


def mean_offdiag_corr(x: torch.Tensor) -> float:
    """Mean pairwise correlation between the columns of x [S, D] (correlation over the S rows)."""
    x = x - x.mean(0, keepdim=True)
    c = (x.T @ x) / (x.norm(dim=0, keepdim=True).T @ x.norm(dim=0, keepdim=True) + 1e-12)
    d = c.shape[0]
    return float((c.sum() - c.diagonal().sum()) / (d * d - d))


@torch.no_grad()
def level_correct_baseline(ref_model: MarketCast, ds, n_dates: int = 60) -> dict:
    """D-35: give the untrained yardstick the RIGHT volatility level, estimated on TRAINING dates only.

    The untrained variance forecast is h * sigma_hat^2 (EWMA of close-to-close returns), but the QLIKE target is
    Garman-Klass range variance, measured at 1.65-1.77 x that level on F4. A yardstick that is 40 % too low on
    every stock-day makes "skill" mostly the model learning a constant. The QLIKE-optimal constant multiplier of a
    forecast f for target y is c = E[y / f]; it is estimated per horizon (weighted like the loss) and written into
    the variance head's bias: s = 2 ln sigma_hat + ln h + ln c_h.
    The log-volatility output v is scored by CRPS, whose right centre is the typical LOG level, not the mean
    level: range variance is skewed, so 0.5 ln c_1 (mean) overshoots E[0.5 ln(rv2 / sigma^2)]. v_bias is set so
    v is centred on the latter (for scale heads v also carries delta_1 / 2 = 0.5 ln c_1, which is subtracted).
    Returns {h: c_h, "v_log": E[0.5 ln(rv2_1 / sigma^2)]}."""
    lev = variance_levels(ds, n_dates)
    heads = ref_model.heads
    if hasattr(heads, "var"):
        heads.var[-1].bias.copy_(torch.tensor([math.log(lev[h]) for h in (1, 5, 20)], dtype=heads.var[-1].bias.dtype))
    if hasattr(heads, "v_bias"):
        shift = 0.5 * math.log(lev[1]) if getattr(heads, "style", None) == "scale" else 0.0
        heads.v_bias.fill_(lev["v_log"] - shift)
    if getattr(ref_model, "hheads", None) is not None:
        lev.update(set_horizon_levels(ref_model, ds, n_dates))
    return lev


@torch.no_grad()
def set_horizon_levels(model: MarketCast, ds, n_dates: int = 60) -> dict:
    """D-37: the direct heads' variance level per horizon, c_h = E[RV2_h / (h sigma_hat^2)] on TRAINING dates, written
    into each v_head bias (same idea as D-35). Used for the yardstick AND for the trained model's fresh heads (a
    p4-gen4 warm start has none), so QLIKE starts from the level-corrected EWMA. Returns {"h{h}": c_h}."""
    hh = model.hheads
    lev = horizon_levels(ds, hh.horizons, n_dates)
    for j, h in enumerate(hh.horizons):
        hh.v_head[j].bias.fill_(math.log(lev[h]))
    return {f"h{h}": c for h, c in lev.items()}


def horizon_levels(ds, horizons, n_dates: int = 60) -> dict:
    """{h: E[RV2_h / (h sigma_hat^2)]} over the dataset's dates for the direct-head targets rvL (whose columns
    follow `horizons`), weighted like the loss; 1.0 where no target exists. Shared by MarketCast and B6-long."""
    num, den = np.zeros(len(horizons)), np.zeros(len(horizons))
    for i in np.linspace(0, len(ds) - 1, min(n_dates, len(ds))).astype(int):
        tg = ds[int(i)].targets
        if "rvL" not in tg:
            continue
        rv, ok = tg["rvL"].numpy().astype(np.float64), tg["rvL_mask"].numpy()
        sig2 = tg["sigma"].numpy().astype(np.float64) ** 2
        w = tg["weight"].numpy().astype(np.float64)
        for j, h in enumerate(horizons):
            m = ok[:, j] & np.isfinite(rv[:, j]) & (sig2 > 0)
            num[j] += float((w[m] * rv[m, j] / (h * sig2[m])).sum())
            den[j] += float(w[m].sum())
    return {int(h): (float(num[j] / den[j]) if den[j] > 0 else 1.0) for j, h in enumerate(horizons)}


def variance_levels(ds, n_dates: int = 60) -> dict:
    """{h: E[rv2_h / (h sigma_hat^2)] for h = 1, 5, 20, "v_log": E[0.5 ln(rv2_1 / sigma_hat^2)]} on the dataset's
    dates (training dates only), weighted like the loss. Shared by the MarketCast yardstick and B6 (D-35, D-36)."""
    num, den = np.zeros(3), np.zeros(3)
    lv, lw = 0.0, 0.0
    for i in np.linspace(0, len(ds) - 1, min(n_dates, len(ds))).astype(int):
        tg = ds[int(i)].targets
        rv, ok = tg["rv2_h"].numpy().astype(np.float64), tg["rv2_mask"].numpy()
        sig2 = tg["sigma"].numpy().astype(np.float64) ** 2
        w = tg["weight"].numpy().astype(np.float64)
        for j, h in enumerate((1, 5, 20)):
            m = ok[:, j] & np.isfinite(rv[:, j]) & (sig2 > 0)
            num[j] += float((w[m] * rv[m, j] / (h * sig2[m])).sum())
            den[j] += float(w[m].sum())
            if j == 0:
                m &= rv[:, 0] > 0
                lv += float((w[m] * 0.5 * np.log(rv[m, 0] / sig2[m])).sum())
                lw += float(w[m].sum())
    c = {h: float(num[j] / den[j]) if den[j] > 0 else 1.0 for j, h in enumerate((1, 5, 20))}
    return {**c, "v_log": lv / lw if lw > 0 else 0.0}


def pooled_moments(z: torch.Tensor) -> tuple[float, float]:
    """(D * mean^2, mean of z^2) of a cross-section z [..., D], averaged over any leading (scenario) axis.
    D-35: the co-movement check applies realised_xcorr to these moments on BOTH sides: the realised returns of a
    date and every simulated scenario of that date, pooled over dates the same way. A per-date ratio is biased
    (true 0.30 reads 0.22: the mean of a ratio is not the ratio of means) and the old check compared a pooled
    realised value with a per-date correlation over scenarios, two different quantities."""
    d = z.shape[-1]
    return float((d * z.mean(-1) ** 2).mean()), float((z ** 2).mean())


def realised_xcorr(a: float, q: float, d: float) -> float:
    """Average pairwise correlation of REALISED z across stocks, from per-date moments averaged over dates:
    a = mean over dates of D * (cross-sectional mean z)^2, q = mean of the cross-sectional mean of z^2, d = mean D.
    For D standardised returns with common correlation rho, E[D * mean^2] = E[z^2] * (1 + (D - 1) rho)."""
    if not (q > 0 and d > 1):
        return float("nan")
    return float((a / q - 1.0) / (d - 1.0))


def sample_diagnostics(model: MarketCast, b, n_samples: int, gen: torch.Generator | None, max_stocks: int = 64) -> dict:
    """Validation diagnostics of the scenarios for one date (D-32, see train/guards.py):
    xcorr_scen  mean pairwise correlation ACROSS STOCKS of the simulated next-day z over scenarios, on the most
                liquid valid stocks (the pre-D-35 "xcorr"; diagnostic only, not comparable with reality).
    cov80       share of valid stocks whose realised z lies inside the simulated 10-90 % range (calibrated ~0.8).
    _sim_*, _real_*  pooled_moments of the same liquid stocks for the simulated scenarios and the realised day;
                evaluate() pools them over dates into xcorr (simulated) and xcorr_real with ONE estimator (D-35)."""
    m = b.targets["mask"][0]
    idx = torch.nonzero(m).squeeze(-1)
    if idx.numel() < 8 or n_samples < 3:
        return {}
    eps = torch.randn(n_samples, model.cfg.noise_dim, device=b.x_s.device, generator=gen)
    z_sim = model(b, eps, generator=gen)["z"].float()                 # [S, N]
    z_obs = torch.nan_to_num(b.targets["z"][0].float())
    top = idx[torch.argsort(b.targets["weight"][idx], descending=True)[:max_stocks]]
    q = torch.quantile(z_sim[:, idx], torch.tensor([0.1, 0.9], device=z_sim.device), dim=0)
    inside = ((z_obs[idx] >= q[0]) & (z_obs[idx] <= q[1])).float().mean()
    sa, sq = pooled_moments(z_sim[:, top])
    ra, rq = pooled_moments(z_obs[top])
    return {"xcorr_scen": mean_offdiag_corr(z_sim[:, top]), "cov80": float(inside),
            "_sim_a": sa, "_sim_q": sq, "_real_a": ra, "_real_q": rq, "_real_d": float(top.numel())}


def sample_xcorr(model: MarketCast, b, n_samples: int, gen: torch.Generator | None, max_stocks: int = 64) -> float:
    """Kept for callers of the old name: the simulated cross-stock correlation only."""
    return sample_diagnostics(model, b, n_samples, gen, max_stocks).get("xcorr_scen", float("nan"))


@torch.no_grad()
def evaluate(model: MarketCast, dl, tc: dict, norm, device, amp_ctx, ref: dict | None = None) -> dict:
    """Validation metric (lower is better): CRPS(z) + alpha_v CRPS(v) + w_joint * basket energy for gen;
    mean QLIKE over horizons for det. With train.metric_parts set and the baseline evaluation `ref` given, the
    gen metric is instead the mean of part / baseline part over those parts (D-33, guards.relative_metric). For gen it also reports the D-32 diagnostics (sample_diagnostics):
    xcorr (simulated cross-stock correlation), xcorr_real (the same on realised returns) and cov80 (calibration)."""
    model.eval()
    gen = torch.Generator(device=device).manual_seed(1234)          # same noise every evaluation: comparable numbers
    bgen = torch.Generator().manual_seed(4321)                      # same baskets every evaluation
    tot, cnt, n = {}, {}, 0
    eval_tc = {**tc, "k_steps": 1}
    for b in dl:
        b = b.to(device)
        with amp_ctx():
            res = date_loss(model, b, eval_tc, norm, int(tc["eval_samples"]), gen, bgen)
            if res is not None and model.cfg.mode == "gen":
                res[1].update(sample_diagnostics(model, b, int(tc["eval_samples"]) * 4, gen))
        if res is None:
            continue
        _, parts = res
        for k_, v in parts.items():
            if math.isfinite(float(v)):
                tot[k_] = tot.get(k_, 0.0) + float(v)
                cnt[k_] = cnt.get(k_, 0) + 1
        n += 1
    model.train()
    out = {k_: v / cnt[k_] for k_, v in tot.items()}                # each part averaged over the dates that have it
    if "_real_q" in out:
        d_ = out.pop("_real_d")                                     # D-35: one pooled estimator on both sides
        out["xcorr_real"] = realised_xcorr(out.pop("_real_a"), out.pop("_real_q"), d_)
        if "_sim_q" in out:
            out["xcorr"] = realised_xcorr(out.pop("_sim_a"), out.pop("_sim_q"), d_)
    if model.cfg.mode == "det":
        out["metric"] = float(np.mean([out.get(f"qlike_h{h}", np.nan) for h in (1, 5, 20)]))
    else:
        out["metric"] = out.get("crps_z", np.nan) + tc["alpha_v"] * out.get("crps_v", np.nan) \
            + float(tc.get("w_joint", 0.0)) * out.get("energy", 0.0) + float(tc.get("w_rel", 0.0)) * out.get("crps_rel", 0.0)
        if tc.get("metric_parts") and ref is not None:
            # D-33: mean relative score vs the untrained baseline (1.0 = baseline); the old sum is kept as metric_raw
            out["metric_raw"] = out["metric"]
            out["metric"] = relative_metric(out, ref, list(tc["metric_parts"]), tc.get("metric_weights"))
    out["n_dates"] = n
    return out


# --------------------------------------------------------------------------- main
def main(config: str, fold: str, seed: int, resume: bool = False, smoke: bool = False, overrides: list[str] | None = None) -> int:
    cfg = resolve_config(config, overrides or [], smoke)
    tc = cfg["train"]
    if not smoke and not tc.get("allow_before_g2") and not (ROOT / "dev_plan" / "state" / "G2.done").exists():
        log.error("Gate G2 (harness and baselines) is not signed off: 00 rule 8 forbids neural training before it. "
                  "Use --smoke to test the code path, or pass --set train.allow_before_g2=true to override on purpose.")
        return 2
    if cfg.get("arch") == "tft":                                    # B6 benchmark (D-36): its own trainer, same CLI
        from marketcast.train.tft_loop import run as run_tft

        return run_tft(cfg, fold, seed, resume, smoke)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tc["amp"]) and device.type == "cuda"
    amp_ctx = lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp)     # noqa: E731
    run_name = f"{cfg.get('name', Path(config).stem)}-{fold}-s{seed}" + ("-smoke" if smoke else "")
    run_dir = RUNS / run_name

    store = Store(fold, tuple(tc["edges"]), tc["universe"])
    split = split_rows(fold, store.dates)
    first_ok = 60 + 252                                             # rows with a full history window
    tr_rows = split.train[split.train >= first_ok]
    va_rows = split.val[:: max(1, len(split.val) // int(tc["eval_dates"]))][: int(tc["eval_dates"])]
    if tc.get("overfit_dates"):
        # 06 P3.4 acceptance check: "overfits a 20-date subset". Train AND validate on the same few dates; a
        # healthy model drives the loss far below the persistence level. Diagnostic only, never a result.
        tr_rows = tr_rows[np.linspace(0, len(tr_rows) - 1, int(tc["overfit_dates"])).astype(int)]
        va_rows = tr_rows
    if len(tr_rows) == 0 or len(va_rows) == 0:
        raise RuntimeError(f"fold {fold} has no usable train/val decision dates")
    k_steps = int(tc.get("k_steps", 1))
    mk = dict(use_edges=tuple(tc["edges"]), universe=tc["universe"], max_nodes=tc.get("max_nodes"))
    # D-37 hybrid: direct-head targets, masked per horizon at the purge boundary of the NEXT split (eval.folds)
    long_h = tuple(int(h) for h in (cfg.get("model", {}).get("horizon_heads") or []))
    long_ctx = bool(cfg.get("model", {}).get("long_context", False))
    _check_metric_parts(tc, long_h)
    hk_tr = dict(long_h=long_h, limits=target_limits(fold, store.dates, "train", long_h), long_ctx=long_ctx) if (long_h or long_ctx) else {}
    hk_va = dict(long_h=long_h, limits=target_limits(fold, store.dates, "val", long_h), long_ctx=long_ctx) if (long_h or long_ctx) else {}
    if long_h:
        log.info("direct horizon heads %s; last target-end row train %s, val %s", long_h, hk_tr["limits"], hk_va["limits"])
    ds_tr = StoreDataset(fold, tr_rows, train=True, k_steps=k_steps, with_state=k_steps > 1, **mk, **hk_tr)
    ds_va = StoreDataset(fold, va_rows, train=True, k_steps=1, **mk, **hk_va)       # validation also excludes held-out stocks
    dl_va = loader(ds_va, shuffle=False, workers=0)
    model = build_model(cfg, store.dims).to(device)
    norm = (torch.from_numpy(store.snorm.median).to(device), torch.from_numpy(store.snorm.scale).to(device))
    opt = torch.optim.AdamW(param_groups(model, tc["weight_decay"], float(tc.get("scalar_lr_mult", 1.0))), lr=tc["lr"], betas=(0.9, 0.95))
    ema = EMA(model, tc["ema"])
    step, best, bad = 0, float("inf"), 0
    watch_state, best_ev = None, None
    ckpt_last, ckpt_best = run_dir / "ckpt_last.pt", run_dir / "ckpt_best.pt"
    if resume and ckpt_last.exists():
        ck = torch.load(ckpt_last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.shadow = ck["ema"]
        opt.load_state_dict(ck["opt"])
        step, best, bad = ck["step"], ck["best"], ck["bad"]
        watch_state, best_ev = ck.get("watch"), ck.get("best_ev")
        log.info("resumed %s at step %d (best %.5f)", run_name, step, best)
    elif tc.get("init_from"):
        src = ROOT / tc["init_from"]
        if not src.exists() and os.environ.get("MARKETCAST_SRC"):      # cloud job: runs/ of earlier jobs live in the bucket
            src = Path(os.environ["MARKETCAST_SRC"]) / tc["init_from"]
        ck = torch.load(src, map_location=device, weights_only=False)
        sd = ck.get("ema", ck["model"])
        # the Phase 3 trend head overfit (val cross-entropy 1.10 -> 1.38): start that head fresh, take the rest
        sd = {k: v for k, v in sd.items() if not k.startswith(tuple(tc.get("init_skip", ["heads.trend."])))}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        log.info("warm start from %s: %d tensors loaded, %d missing, %d unexpected (heads differ between det and gen by design)",
                 src, len(sd) - len(unexpected), len(missing), len(unexpected))
        ema = EMA(model, tc["ema"])
    if getattr(model, "hheads", None) is not None and not (resume and ckpt_last.exists()):
        lv = set_horizon_levels(model, ds_tr)                        # fresh direct heads start at the corrected EWMA level
        log.info("direct heads' volatility level from training dates (target / EWMA): %s", {k_: round(v, 3) for k_, v in lv.items()})
        ema = EMA(model, tc["ema"])
    data_hash = snapshot_hash([DATA / "targets" / "meta.json", DATA / "features" / "meta.json", DATA / "features" / fold / "norm.json",
                               DATA / "graph" / "tree.json", DATA / "graph" / "corr.npz"])
    rl = RunLogger(run_name, cfg, fold, seed, data_hash, smoke, resume)
    npar = count_parameters(model)
    log.info("run %s | device %s | amp %s | params %s | train dates %d (%s..%s) | val dates %d | stage %s k=%d", run_name, device, use_amp, npar,
             len(tr_rows), store.dates[tr_rows[0]].date(), store.dates[tr_rows[-1]].date(), len(va_rows), model.cfg.mode, k_steps)
    rl.log(step, event="start", **{f"params_{k}": v for k, v in npar.items()}, g2_override=bool(tc.get("allow_before_g2")))

    # D-32 yardstick: an UNTRAINED copy (all heads zero = the EWMA baseline) on the same validation dates and noise,
    # D-35: with its volatility level corrected on training dates (EWMA is ~40 % too low for the range-variance target)
    ref_model = build_model(cfg, store.dims).to(device)
    levels = level_correct_baseline(ref_model, ds_tr) if tc.get("level_correct_baseline", True) else {}
    if levels:
        log.info("yardstick volatility level from training dates (target / EWMA; v_log = log-vol centre): %s",
                 {h: round(c, 3) for h, c in levels.items()})
    reference = evaluate(ref_model, dl_va, tc, norm, device, amp_ctx)
    del ref_model
    if model.cfg.mode == "gen" and tc.get("metric_parts"):
        reference["metric_raw"], reference["metric"] = reference["metric"], 1.0      # relative metric: baseline = 1
    rl.log(step, **{f"ref_{k_}": v for k_, v in reference.items()})
    log.info("reference (untrained model = baseline) on the validation dates: %s", {k_: round(v, 5) for k_, v in reference.items()})
    watch = Watchdog(reference, model.cfg.mode, tc)
    watch.load(watch_state)
    if watch.trend_frozen:
        freeze_trend_head(model, tc)

    def ckpt(path: Path, state: dict) -> None:
        save_ckpt(path, model=state, ema=ema.shadow, opt=opt.state_dict(), step=step, best=best, bad=bad, cfg=cfg,
                  watch=watch.state(), best_ev=best_ev,
                  model_cfg=model.cfg.to_dict(), fold=fold, seed=seed, norm_median=store.snorm.median, norm_scale=store.snorm.scale,
                  stock_channels=store.snorm.names)

    gen = torch.Generator(device=device).manual_seed(seed + 1000 * step)
    bgen = torch.Generator().manual_seed(seed + 7 + 1000 * step)         # CPU: picks the joint-loss baskets
    model.train()
    freeze_short = int(tc.get("freeze_short_steps", 0)) if getattr(model, "hheads", None) is not None else 0
    if freeze_short and step < freeze_short:
        set_trainable_short(model, False, tc)
        log.info("D-37: only the hybrid parts train for the first %d steps (train.freeze_short_steps)", freeze_short)
    status, t0, acc, acc_ev = "finished", time.time(), {}, {}            # acc_ev: training parts since the last evaluation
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
                    b = b.to(device)
                    with amp_ctx():
                        res = date_loss(model, b, tc, norm, int(tc["n_samples"]), gen, bgen)
                    if res is None:
                        continue
                    loss, parts = res
                    if not torch.isfinite(loss):
                        log.warning("non-finite loss on %s: date skipped", b.meta["date"])
                        continue
                    (loss / int(tc["dates_per_step"])).backward()
                    used += 1
                    acc["loss"] = acc.get("loss", 0.0) + float(loss.detach())
                    for k_, v in parts.items():
                        acc[k_] = acc.get(k_, 0.0) + float(v)
                        acc_ev[k_] = acc_ev.get(k_, 0.0) + float(v)
                    acc["n"] = acc.get("n", 0) + 1
                    acc_ev["n"] = acc_ev.get("n", 0) + 1
                if not used:
                    continue
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
                opt.step()
                step += 1
                ema.update(model, step)
                if freeze_short and step == freeze_short:
                    set_trainable_short(model, True, tc)
                    log.info("D-37: step %d, the whole model trains from now on", step)
                if step % int(tc["log_every"]) == 0 and acc.get("n"):
                    n = acc.pop("n")
                    avg = {k_: v / n for k_, v in acc.items()}
                    acc = {}
                    mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
                    rl.log(step, lr=lr_at(step, tc), grad_norm=float(gn), gpu_gb=mem, **{f"train_{k_}": v for k_, v in avg.items()})
                    log.info("step %6d  loss %.4f  lr %.2e  |g| %.2f  %.1f GB  %.0fs", step, avg["loss"], lr_at(step, tc), float(gn), mem, time.time() - t0)
                if step % int(tc["ckpt_every"]) == 0:
                    ckpt(ckpt_last, model.state_dict())
                if step % int(tc["eval_every"]) == 0 or step == tc["max_steps"]:
                    backup = ema.copy_to(model)
                    ev = evaluate(model, dl_va, tc, norm, device, amp_ctx, ref=reference)
                    n_ev = acc_ev.pop("n", 0)
                    tr_m = train_metric({k_: v / n_ev for k_, v in acc_ev.items()}, model.cfg.mode, tc, reference) if n_ev else float("nan")
                    acc_ev = {}
                    act = watch.check(ev, tr_m)                                  # adds skill, xcorr_limit, gap to ev
                    rl.log(step, **{f"val_{k_}": v for k_, v in ev.items()}, guard_flags=",".join(act["flags"]))
                    improved = act["eligible"] and ev["metric"] < best - 1e-6    # a collapsed checkpoint is never "best"
                    if improved:
                        best, bad, best_ev = ev["metric"], 0, dict(ev, step=step)
                        ckpt(ckpt_best, copy.deepcopy(model.state_dict()))       # EMA weights are in the model right now
                    else:
                        bad += 1
                    model.load_state_dict(backup, strict=False)
                    log.info("eval step %d: %s%s (best %.5f, patience %d/%d)%s", step, {k_: round(v, 5) for k_, v in ev.items()},
                             " *" if improved else "", best, bad, tc["patience"],
                             f"  GUARD: {', '.join(act['flags'])}" if act["flags"] else "")
                    if act["freeze_trend"]:
                        freeze_trend_head(model, tc)
                        log.warning("trend head frozen: its validation cross-entropy is worse than 'no idea' (ln 3)")
                    if act["stop"]:
                        status = "no_skill"
                        log.warning("stopping: no skill over the untrained baseline after %d evaluations", watch.n_evals)
                        raise StopIteration
                    if bad >= int(tc["patience"]):
                        status = "early_stopped"
                        raise StopIteration
    except StopIteration:
        pass
    except KeyboardInterrupt:
        status = "interrupted"
        log.warning("interrupted: writing the last checkpoint so --resume can continue")
    ckpt(ckpt_last, model.state_dict())
    if not ckpt_best.exists():
        # nothing passed the guards: keep the EMA weights so the run can still be inspected, flagged in the verdict
        backup = ema.copy_to(model)
        ckpt(ckpt_best, copy.deepcopy(model.state_dict()))
        model.load_state_dict(backup, strict=False)
    verdict = watch.verdict(best_ev)
    rl.finish(status, best_val_metric=best, steps=step, minutes=round((time.time() - t0) / 60, 1), params=npar["total"], **verdict)
    log.info("run %s %s at step %d; best val metric %.5f; artefacts in %s", run_name, status, step, best, run_dir)
    log.info("VERDICT: %s | %s", verdict["verdict"], {k_: v for k_, v in verdict.items() if k_ != "verdict"})
    return 0
