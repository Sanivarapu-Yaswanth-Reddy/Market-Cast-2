"""Training losses (04 "Fair CRPS" and §L7). Torch mirrors of the NumPy metrics in eval/metrics.py; the two are
compared in tests/test_losses.py so the number optimised is the number reported.

    fair CRPS   (1/S) sum_m |x_m - y|  -  1/(2 S (S-1)) sum_{m != m'} |x_m - x_m'|        (sample axis FIRST here)
    total       sum_i mask_i w_i [CRPS(z_i) + alpha_v CRPS(v_i)] / sum_i mask_i w_i
                + w_mkt * CRPS(market z) + w_trend * cross-entropy(trend) + w_cons * consistency penalty
    QLIKE-consistent (deterministic model):  RV2 / exp(s) + s      (minimised at s = ln E[RV2])

All reductions ignore masked targets; a date with no valid target contributes 0 (and is counted, so the
caller can skip it).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def crps_fair(samples: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """samples [S, ...], obs [...] -> fair CRPS [...]. O(S log S) through the sorted-sample identity."""
    s = samples.shape[0]
    if s < 2:
        raise ValueError("fair CRPS needs at least 2 samples")
    term1 = (samples - obs.unsqueeze(0)).abs().mean(0)
    if s == 2:                                                   # the training case: one pair
        return term1 - 0.5 * (samples[0] - samples[1]).abs()
    xs, _ = samples.sort(dim=0)
    w = (2.0 * torch.arange(1, s + 1, device=samples.device, dtype=samples.dtype) - s - 1).view(-1, *([1] * (samples.dim() - 1)))
    return term1 - (xs * w).sum(0) / (s * (s - 1))


def masked_weighted_mean(loss: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """sum(mask * w * loss) / sum(mask * w); 0 when nothing is valid. NaN losses at masked positions are ignored."""
    w = mask.to(loss.dtype) if weight is None else mask.to(loss.dtype) * weight.to(loss.dtype)
    loss = torch.where(mask, loss, torch.zeros_like(loss))
    return (loss * w).sum() / w.sum().clamp_min(1e-8)


def qlike_logvar(s: torch.Tensor, rv2: torch.Tensor) -> torch.Tensor:
    """RV2 / exp(s) + s, the QLIKE-consistent loss for a predicted log variance s."""
    return rv2 * torch.exp(-s) + s


def energy_fair(samples: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """Fair energy score. samples [S, ..., D], obs [..., D] -> [...].

    (1/S) sum_m ||x_m - y||  -  1/(2 S (S-1)) sum_{m != m'} ||x_m - x_m'||      (the multivariate fair CRPS)
    Norms use sqrt(sum of squares + 1e-8) so the gradient exists when two vectors coincide.
    """
    s = samples.shape[0]
    if s < 2:
        raise ValueError("fair energy score needs at least 2 samples")
    nrm = lambda a: torch.sqrt((a * a).sum(-1) + 1e-8)                  # noqa: E731
    term1 = nrm(samples - obs.unsqueeze(0)).mean(0)
    diff = samples.unsqueeze(0) - samples.unsqueeze(1)                   # [S, S, ..., D]
    pair = nrm(diff).sum((0, 1)) - s * (1e-8) ** 0.5                     # remove the S diagonal terms (each sqrt(1e-8))
    return term1 - pair / (2.0 * s * (s - 1))


def basket_energy(z_samples: torch.Tensor, z_obs: torch.Tensor, mask: torch.Tensor, size: int = 32, n_baskets: int = 4,
                  generator: torch.Generator | None = None) -> torch.Tensor | None:
    """Joint-skill loss (D-28): mean fair energy score over random baskets of `size` valid stocks, divided by
    sqrt(size) so it sits on the same scale as the per-stock CRPS. Returns None if too few valid stocks.

    WHY: fair CRPS judges every stock on its own, so a model whose stocks all move identically pays no
    penalty for it (observed: simulated cross-stock correlation 0.999 vs 0.175 realised). The energy score is a
    proper score for the JOINT distribution of a basket: too much or too little co-movement both cost.
    Baskets are random (not sector baskets) so every pair of stocks is eventually seen together.
    """
    idx = torch.nonzero(mask).squeeze(-1)
    if idx.numel() < size:
        return None
    rows = [idx[torch.randperm(idx.numel(), generator=generator, device="cpu").to(idx.device)[:size]] for _ in range(n_baskets)]
    sel = torch.stack(rows)                                              # [B, D]
    x = z_samples[:, sel]                                                # [S, B, D]
    y = z_obs[sel]                                                       # [B, D]
    return energy_fair(x, y).mean() / size ** 0.5


def basket_crps(z_samples: torch.Tensor, z_obs: torch.Tensor, mask: torch.Tensor, size: int = 32, n_baskets: int = 8,
                generator: torch.Generator | None = None) -> torch.Tensor | None:
    """Co-movement loss (D-34): fair CRPS of the EQUAL-WEIGHT MEAN z of random baskets of `size` valid stocks,
    plus the mean of all valid stocks, divided by the realised-scale factor so it sits near the per-stock CRPS.

    WHY: a basket's average return has spread sqrt(rho + (1 - rho) / D) for equicorrelation rho, so its CRPS
    pins the common part of the moves directly. Measured on F4 (random 32-stock baskets): realised implied
    rho 0.205 on train and val; basket CRPS 0.2655 at rho 0.2 vs 0.2812 at rho 0.5 (+6 %), whereas p4-gen3
    simulated 0.50 with the energy score (weakly sensitive to dependence) and relative CRPS (which a calm year
    pushes the same way) on. Returns None if too few valid stocks."""
    idx = torch.nonzero(mask).squeeze(-1)
    if idx.numel() < size:
        return None
    rows = [idx[torch.randperm(idx.numel(), generator=generator, device="cpu").to(idx.device)[:size]] for _ in range(n_baskets)]
    sel = torch.stack(rows)                                              # [B, D]
    sim = z_samples[:, sel].mean(-1)                                     # [S, B]
    obs = z_obs[sel].mean(-1)                                            # [B]
    m = mask.to(z_samples.dtype)
    sim_all = (z_samples * m).sum(-1, keepdim=True) / m.sum()            # [S, 1] every valid stock
    obs_all = (torch.nan_to_num(z_obs) * m).sum(-1, keepdim=True) / m.sum()
    c = crps_fair(torch.cat([sim, sim_all], -1), torch.cat([obs, obs_all], -1))
    return c.mean() / 0.48                                               # 0.48 = realised std of a 32-stock basket mean


def relative_crps(samples: torch.Tensor, obs: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Fair CRPS of MARKET-RELATIVE returns (D-31): each stock's value minus the cross-sectional mean of the
    valid stocks, computed per scenario for the samples and once for the observation.

    samples [S, N], obs [N], mask [N]. WHY: the 17 M-parameter run of 2026-11-27 learned to move every stock
    with the shared noise again (simulated correlation 0.99) although the basket energy score was on: with 2
    samples per date that score is too noisy to stop it, and per-stock CRPS cannot see co-movement at all. If all
    stocks move as one, every relative sample is 0 and this term costs E|relative return| on every stock-day: a
    strong, low-noise signal that works with 2 samples. Together with the CRPS of the total return it pins both
    the market-wide and the stock-specific part of each move.
    """
    m = mask.to(samples.dtype)
    n = m.sum().clamp_min(1.0)
    s_bar = (samples * m).sum(-1, keepdim=True) / n                     # [S, 1] scenario's market average
    o_bar = (torch.nan_to_num(obs) * m).sum() / n
    rel_s = samples - s_bar
    rel_o = torch.nan_to_num(obs) - o_bar
    return masked_weighted_mean(crps_fair(rel_s, rel_o), mask, weight)


def gen_loss(out: dict, tg: dict, alpha_v: float = 1.0, w_mkt: float = 0.1, w_trend: float = 0.1, w_cons: float = 0.0,
             w_joint: float = 0.0, joint_size: int = 32, joint_baskets: int = 4, generator: torch.Generator | None = None,
             w_rel: float = 0.0, w_qlike: float = 0.0, w_basket: float = 0.0) -> tuple[torch.Tensor, dict]:
    """Single-step generative loss for one date. out: model outputs with a sample axis; tg: batch.targets.
    With scale-first heads (D-33) out["s"] carries the Phase 3 log-variance forecast; w_qlike adds its QLIKE loss
    (1, 5 and 20 days) so the scale every scenario is drawn with stays a proper volatility forecast."""
    z, v = tg["z"][0], tg["v"][0]
    mask, w = tg["mask"][0], tg["weight"]
    l_z = masked_weighted_mean(crps_fair(out["z"].float(), torch.nan_to_num(z)), mask, w)
    l_v = masked_weighted_mean(crps_fair(out["v"].float(), torch.nan_to_num(v)), mask, w)
    loss = l_z + alpha_v * l_v
    parts = {"crps_z": l_z.detach(), "crps_v": l_v.detach()}
    if "s" in out and bool(tg["rv2_mask"].any()):
        l_q, q_parts = det_loss({"s": out["s"].float().mean(0, keepdim=True), "trend": out["trend"]}, tg, w_trend=0.0)
        parts.update(q_parts)
        if w_qlike:
            loss = loss + w_qlike * l_q
    if "common_share" in out:
        parts["common_share"] = out["common_share"]
    if w_rel:
        l_r = relative_crps(out["z"].float(), z, mask, w)
        loss = loss + w_rel * l_r
        parts["crps_rel"] = l_r.detach()
    if w_joint:
        l_j = basket_energy(out["z"].float(), torch.nan_to_num(z), mask, joint_size, joint_baskets, generator)
        if l_j is not None:
            loss = loss + w_joint * l_j
            parts["energy"] = l_j.detach()
    if w_basket:
        l_b = basket_crps(out["z"].float(), torch.nan_to_num(z), mask, joint_size, 2 * joint_baskets, generator)
        if l_b is not None:
            loss = loss + w_basket * l_b
            parts["crps_basket"] = l_b.detach()
    if w_mkt and bool(tg["mkt_valid"]):
        l_m = crps_fair(out["mkt_z"].float(), tg["mkt_z"])
        loss = loss + w_mkt * l_m
        parts["crps_mkt"] = l_m.detach()
    if w_trend:
        l_t = trend_loss(out["trend"], tg["trend"])
        loss = loss + w_trend * l_t
        parts["trend_ce"] = l_t.detach()
    if w_cons and bool(tg["mkt_valid"]):
        # market-consistency penalty: the market head and the significance-weighted member aggregate should agree
        agg = (out["z"].float() * tg["sigma"].unsqueeze(0) * tg["sig_w"].unsqueeze(0)).sum(-1) / tg["mkt_sigma"]
        l_c = ((out["mkt_z"].float() - agg) ** 2).mean()
        loss = loss + w_cons * l_c
        parts["cons"] = l_c.detach()
    return loss, parts


def rollout_loss(paths: dict, tg: dict, alpha_v: float = 1.0, w_joint: float = 0.0, joint_size: int = 32, joint_baskets: int = 4,
                 generator: torch.Generator | None = None, w_rel: float = 0.0) -> tuple[torch.Tensor, dict]:
    """Unrolled loss (stage S3): mean over steps of the single-step CRPS, in decision-date sigma units, plus the
    basket energy score of the K-day CUMULATIVE scaled return (the quantity portfolio risk is read from).

    Simulated returns are compared with realised returns after both are divided by sigma_hat_t, so every step
    is on the same scale as step 1 (where the two definitions coincide).
    """
    k = paths["ell"].shape[1]
    sig = tg["sigma"].view(1, 1, -1)
    zs = paths["ell"] / sig                                          # [S, K, N]
    tz, tv, mask, w = tg["z"][:k], tg["v"][:k], tg["mask"][:k], tg["weight"]
    l_z = masked_weighted_mean(crps_fair(zs, torch.nan_to_num(tz)), mask, w.unsqueeze(0).expand_as(mask))
    l_v = masked_weighted_mean(crps_fair(paths["v"], torch.nan_to_num(tv)), mask, w.unsqueeze(0).expand_as(mask))
    loss, parts = l_z + alpha_v * l_v, {"crps_z": l_z.detach(), "crps_v": l_v.detach()}
    full = mask.all(0)                                               # every day of the window is a valid target
    cum_sim = zs.sum(1) / k ** 0.5
    cum_obs = torch.nan_to_num(tz).sum(0) / k ** 0.5
    if w_rel and bool(full.any()):
        l_r = relative_crps(cum_sim, cum_obs, full, w)
        loss = loss + w_rel * l_r
        parts["crps_rel"] = l_r.detach()
    if w_joint:
        l_j = basket_energy(cum_sim, cum_obs, full, joint_size, joint_baskets, generator)
        if l_j is not None:
            loss = loss + w_joint * l_j
            parts["energy"] = l_j.detach()
    return loss, parts


def det_loss(out: dict, tg: dict, w_trend: float = 0.1) -> tuple[torch.Tensor, dict]:
    """Deterministic (Phase 3) loss: QLIKE-consistent on the 1/5/20-day realized variance + trend cross-entropy."""
    s = out["s"][0].float()                                          # [N, 3]
    rv2, mask = tg["rv2_h"], tg["rv2_mask"]                          # [N, 3]
    per = qlike_logvar(s, torch.nan_to_num(rv2, nan=1.0))
    # report the proper QLIKE (>= 0, 0 when exact) next to the optimised form
    ratio = torch.nan_to_num(rv2, nan=1.0) * torch.exp(-s)
    q = ratio - torch.log(ratio.clamp_min(1e-12)) - 1.0
    w = tg["weight"].unsqueeze(-1).expand_as(per)
    loss = masked_weighted_mean(per, mask, w)
    parts = {f"qlike_h{h}": masked_weighted_mean(q[:, i], mask[:, i], tg["weight"]).detach() for i, h in enumerate((1, 5, 20))}
    if w_trend:
        l_t = trend_loss(out["trend"], tg["trend"])
        loss = loss + w_trend * l_t
        parts["trend_ce"] = l_t.detach()
    return loss, parts


def horizon_weight(h: int, weights: dict | None = None, overlap: bool = True) -> float:
    """D-37 per-horizon weight of the direct heads: the tier weight (horizons.LOSS_WEIGHT, primary tier first)
    divided by sqrt(h / 20) above a month, because daily-sampled windows of h > 20 sessions overlap so heavily
    that their targets carry far fewer independent outcomes (a yearly target changes little from day to day)."""
    from marketcast.horizons import LOSS_WEIGHT

    w = float((weights or {}).get(h, (weights or {}).get(str(h), LOSS_WEIGHT.get(int(h), 1.0))))
    return w / (max(h, 20) / 20.0) ** 0.5 if overlap else w


def horizon_loss(hout: dict, tg: dict, hheads, w_qlike: float = 1.0, w_joint_h: float = 1.0, n_samples: int = 16,
                 weights: dict | None = None, gen: torch.Generator | None = None, bgen: torch.Generator | None = None,
                 basket_size: int = 32, n_baskets: int = 8) -> tuple[torch.Tensor, dict]:
    """D-37 loss of the direct horizon heads for one date:
        sum_h  w_h [ pinball(Z_h)  +  w_qlike QLIKE(RV2_h)  +  w_joint_h basket CRPS of copula scenarios ]
    pinball is the probability-weighted multi-quantile loss of B6 (2 x weighted sum ~ CRPS, model/tft.pinball);
    the basket CRPS (D-34) of the factor-copula scenarios (HorizonHeads.sample_joint) teaches the dependence at
    that horizon. Targets: tg zL / rvL [N, nH] and masks maskL / rvL_mask (data_loader, long_window).
    gen draws the copula noise on the model's device; bgen (CPU) picks the baskets.
    Part names: pinball_h{h}, basket_h{h}, hcorr_h{h}; QLIKE of the direct heads is qlike_h{h} for h > 20 and
    dqlike_h{h} for h <= 20 (qlike_h1/5/20 already name the scenario model's own variance head)."""
    from marketcast.model.tft import pinball

    zl, ml = tg["zL"], tg["maskL"]
    rvl, mr = tg["rvL"], tg["rvL_mask"]
    w = tg["weight"]
    loss = zl.new_zeros(())
    parts: dict = {}
    dev = zl.device
    for j, h in enumerate(hheads.horizons):
        m = ml[:, j]
        wh = horizon_weight(h, weights)
        if bool(m.any()):
            pb = masked_weighted_mean(pinball(hout["q"][h].float(), torch.nan_to_num(zl[:, j])), m, w)
            loss = loss + wh * pb
            parts[f"pinball_h{h}"] = pb.detach()
            if w_joint_h and int(m.sum()) >= basket_size:
                eps = torch.randn(n_samples, hheads.W.shape[1], device=dev, generator=gen)
                u = torch.randn(n_samples, zl.shape[0], device=dev, generator=gen)
                xs = hheads.sample_joint(hout, h, eps, u)
                lb = basket_crps(xs, torch.nan_to_num(zl[:, j]), m, basket_size, n_baskets, bgen)
                if lb is not None:
                    loss = loss + wh * w_joint_h * lb
                    parts[f"basket_h{h}"] = lb.detach()
        if bool(mr[:, j].any()):
            s = hout["s"][:, j].float()
            rv = torch.nan_to_num(rvl[:, j], nan=1.0)
            lq = masked_weighted_mean(qlike_logvar(s, rv), mr[:, j], w)
            ratio = rv * torch.exp(-s)
            parts[f"{'qlike' if h > 20 else 'dqlike'}_h{h}"] = masked_weighted_mean(ratio - torch.log(ratio.clamp_min(1e-12)) - 1.0,
                                                                                    mr[:, j], w).detach()
            if w_qlike:
                loss = loss + wh * w_qlike * lq
    with torch.no_grad():
        for h in hheads.horizons:
            if h > 20:
                parts[f"hcorr_h{h}"] = hheads.common_corr(hout, h).detach()
    return loss, parts


def trend_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over {down, sideways, up} for each horizon; label -1 = undefined (ignored)."""
    if not bool((labels >= 0).any()):
        return logits.sum() * 0.0
    return F.cross_entropy(logits.float(), labels, ignore_index=-1)
