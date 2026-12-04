"""Evidence pack behind a swing-trend call (decision D-37, 2026-11-29). Every item is a NUMBER with its source and
the time it became public; nothing is a story without data.

ITEMS
    attribution  gradient x input of the sector's expected h-session return in the hybrid model, summed over the
                 sector's member stocks, grouped into input families (momentum, volatility, liquidity and delivery,
                 derivatives, market link, the past year's blocks) and global drivers (oil, USD-INR, metals ...).
                 "What the model's forecast leaned on", not causality.
    exposure     the sector's estimated sensitivity to a demand / cost driver: OLS beta and t-statistic of the
                 sector's 21-session return on the driver's 21-session change, over the last 36 non-overlapping
                 blocks ending at t (point-in-time), times the driver's latest move = the move's implied push.
    driver       the driver's latest value as the model saw it, with the FRED / NSDL series id and the
                 `available_at` of the newest observation behind it (data/pit/global_long.parquet; publication
                 lags of configs/pit_lags.yaml, conservative, gap G9: FRED serves revised values, so revisable
                 series such as IIP and trade still carry revision look-ahead until ALFRED vintages exist).
    trend        the sector's own 63 / 126-session momentum and breadth (share of members up over 63 sessions).
    track_record validation-year hit rate of calls with a similar probability (readout/swing.reliability).

FORWARD-LOOKING PUBLIC DEMAND (news, search interest, budget allocations, GST, auto sales, power demand) is not
on disk; the candidate sources are listed in dev_plan/10_FUTURE_DIRECTIONS.md item B. Until they are added,
every explanation says its evidence is prices, the sector web, commodities and macro only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# global channel -> (label, source series id or None); the channels are the feature store's (features/global_nodes.py)
DRIVERS = {
    ("OIL", "brent_dln20"): ("Brent crude, one-month change", "DCOILBRENTEU"),
    ("USDINR", "dln20"): ("USD-INR, one-month change", "DEXINUS"),
    ("METALS", "copper_dln21"): ("copper price, one-month change", "PCOPPUSDM"),
    ("METALS", "alu_dln21"): ("aluminium price, one-month change", "PALUMUSDM"),
    ("METALS", "iron_dln21"): ("iron ore price, one-month change", "PIORECRUSDM"),
    ("METALS", "coal_dln21"): ("coal price, one-month change", "PCOALAUUSDM"),
    ("AGRI", "wheat_dln21"): ("wheat price, one-month change", "PWHEAMTUSDM"),
    ("AGRI", "rice_dln21"): ("rice price, one-month change", "PRICENPQUSDM"),
    ("AGRI", "sugar_dln21"): ("sugar price, one-month change", "PSUGAISAUSDM"),
    ("AGRI", "cotton_dln21"): ("cotton price, one-month change", "PCOTTINDUSDM"),
    ("AGRI", "rubber_dln21"): ("rubber price, one-month change", "PRUBBUSDM"),
    ("INDIA_MACRO", "iip_yoy"): ("India industrial production, year on year", "INDPROINDMISMEI"),
    ("INDIA_MACRO", "exports_yoy"): ("India exports, year on year", "XTEXVA01INM667S"),
    ("INDIA_MACRO", "imports_yoy"): ("India imports, year on year", "XTIMVA01INM667S"),
    ("INDIA_MACRO", "cpi_yoy"): ("India CPI inflation, year on year", "INDCPIALLMINMEI"),
    ("INDIA_MACRO", "m3_yoy"): ("India money supply M3, year on year", "MABMM301INM189S"),
    ("FLOWS", "fpi_3m"): ("foreign portfolio equity flows, three months", "FPI_EQUITY_NET"),
    ("US_EQ", "sp500_dln20"): ("US S&P index, one-month change", "SP500"),
    ("US_RATES", "d_dgs10_20"): ("US ten-year yield, one-month change", "DGS10"),
}
CHANNEL_FAMILY = {
    "momentum": ("z", "mom5", "mom20", "mom60", "mom120", "pos52_hi", "pos52_lo", "dd20", "dd60"),
    "volatility": ("skew60", "kurt60", "semi60", "v", "lnrv5", "lnrv20", "lnrv60", "ln_sigma", "rv5_60", "volofvol20", "gap", "range", "close_loc"),
    "liquidity and delivery": ("z_ln_turnover", "z_ln_volume", "z_ln_trades", "z_ln_ticket", "ln_med_turn60", "deliv_pct", "z_deliv_pct",
                               "deliv_vs_mean20", "amihud20", "stale_share20"),
    "derivatives positioning": ("ln_fut_oi", "dln_fut_oi", "z_dln_fut_oi", "basis_ann", "pcr_oi", "z_pcr_oi", "ln_atm_iv", "ln_iv_rv20"),
    "link to the market": ("beta", "corr_mkt", "resid_share", "sector_rank20"),
}
BLOCKS, MIN_BLOCKS = 36, 24


def _family_of(names: list[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        fam = next((f for f, chans in CHANNEL_FAMILY.items() if n in chans), "other stock inputs")
        out.setdefault(fam, []).append(i)
    return out


def attribution(model, b, members: np.ndarray, weight: np.ndarray, h: int, stock_channels: list[str], global_nodes: list[str],
                top: int = 3) -> list[dict]:
    """Gradient x input of sum_i w_i * median Z_{i,h} * sigma_i (the sector's expected h-return) w.r.t. the inputs."""
    import torch

    x_s = b.x_s.detach().clone().requires_grad_(True)
    x_g = b.x_g.detach().clone().requires_grad_(True)
    x_l = b.x_long.detach().clone().requires_grad_(True) if b.x_long is not None else None
    from dataclasses import replace

    bb = replace(b, x_s=x_s, x_g=x_g, x_long=x_l)
    with torch.enable_grad():
        out = model.horizon(model.encode(bb), bb)
        q = out["q"][h][:, 5]                                                            # median (tau 0.5)
        sig = torch.exp(bb.ln_sigma.float())
        idx = torch.as_tensor(members, device=q.device)
        w = torch.as_tensor(weight / max(weight.sum(), 1e-12), device=q.device, dtype=q.dtype)
        target = (q[idx] * sig[idx] * w).sum() * float(np.sqrt(h))
        target.backward()
    items = []
    gs = (x_s.grad * x_s).detach()[torch.as_tensor(members, device=q.device)].sum(dim=(0, 1)).float().cpu().numpy()   # [F]
    for fam, ix in _family_of(stock_channels).items():
        items.append({"kind": "attribution", "name": fam, "value": float(gs[ix].sum())})
    gg = (x_g.grad * x_g).detach().sum(dim=(1, 2)).float().cpu().numpy()                 # [G]
    for gi, name in enumerate(global_nodes):
        items.append({"kind": "attribution", "name": f"global: {name}", "value": float(gg[gi])})
    if x_l is not None:
        gl = (x_l.grad * x_l).detach()[torch.as_tensor(members, device=q.device)].sum(0).float().cpu().numpy()
        items.append({"kind": "attribution", "name": "past year's monthly returns", "value": float(gl[:12].sum())})
        items.append({"kind": "attribution", "name": "past year's monthly volatility", "value": float(gl[12:24].sum())})
        items.append({"kind": "attribution", "name": "52-week momentum and drawdown", "value": float(gl[24:].sum())})
    items.sort(key=lambda d: -abs(d["value"]))
    tot = sum(abs(d["value"]) for d in items) or 1.0
    for d in items:
        d["share"] = round(abs(d["value"]) / tot, 2)
        d["direction"] = "up" if d["value"] > 0 else "down"
    return items[:top]


def sector_index_returns(panel, rows: np.ndarray, members: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Weighted mean daily log return of a fixed member set on `rows` (weights known at the decision date)."""
    e = np.asarray(panel["ell"][rows][:, members], dtype=np.float64)
    ok = np.isfinite(e)
    w = np.where(ok, weight[None, :], 0.0)
    return np.where(w.sum(1) > 0, (np.where(ok, e, 0.0) * w).sum(1) / np.maximum(w.sum(1), 1e-12), np.nan)


def exposures(panel, glob_raw, node_names: list[str], chan_names: list[list[str]], row: int, members: np.ndarray, weight: np.ndarray,
              pit_long: pd.DataFrame | None, decision_date: pd.Timestamp, top: int = 3, t_min: float = 2.0) -> list[dict]:
    """Sector beta to each catalogued driver from 36 non-overlapping 21-session blocks ending at `row` (all inputs
    <= row), the driver's latest value, and the implied push (beta x latest move). Keeps |t| >= t_min."""
    ends = row - 21 * np.arange(BLOCKS)[::-1]
    ends = ends[ends - 21 >= 0]
    if len(ends) < MIN_BLOCKS:
        return []
    daily = sector_index_returns(panel, np.arange(ends[0] - 20, row + 1), members, weight)
    base = ends[0] - 20
    blk = np.array([np.nansum(daily[e - 20 - base: e + 1 - base]) for e in ends])
    out = []
    for (node, ch), (label, sid) in DRIVERS.items():
        if node not in node_names:
            continue
        gi = node_names.index(node)
        if ch not in chan_names[gi]:
            continue
        ci = chan_names[gi].index(ch)
        x = np.asarray(glob_raw[ends, gi, ci], dtype=np.float64)
        ok = np.isfinite(x) & np.isfinite(blk)
        if ok.sum() < MIN_BLOCKS or np.std(x[ok]) <= 0:
            continue
        xc, yc = x[ok] - x[ok].mean(), blk[ok] - blk[ok].mean()
        beta = float((xc * yc).sum() / (xc * xc).sum())
        resid = yc - beta * xc
        se = float(np.sqrt((resid ** 2).sum() / max(ok.sum() - 2, 1) / (xc * xc).sum()))
        tstat = beta / se if se > 0 else 0.0
        latest = float(glob_raw[row, gi, ci])
        if not np.isfinite(latest) or abs(tstat) < t_min:
            continue
        avail = None
        if pit_long is not None and sid is not None:
            g = pit_long[pit_long["series"] == sid]
            cut = pd.Timestamp(decision_date).tz_localize("Asia/Kolkata") + pd.Timedelta(hours=15, minutes=30)
            g = g[g["available_at"] <= cut]
            if len(g):
                avail = str(g["available_at"].max().date())
        # rounded at the source, so the "why" sentence prints exactly the JSON numbers (explain/validate_numbers.py)
        out.append({"kind": "exposure", "name": label, "source": sid, "available_at": avail, "beta": round(beta, 2), "t": round(tstat, 1),
                    "latest": round(latest, 3), "push": beta * latest, "blocks": int(ok.sum())})
    out.sort(key=lambda d: -abs(d["push"]) * min(abs(d["t"]), 5.0))
    return out[:top]


def trend_state(panel, row: int, members: np.ndarray, weight: np.ndarray) -> list[dict]:
    """The sector's own 63 / 126-session log return and breadth (share of members up over 63 sessions)."""
    items = []
    for n in (63, 126):
        if row - n + 1 < 0:
            continue
        r = sector_index_returns(panel, np.arange(row - n + 1, row + 1), members, weight)
        items.append({"kind": "trend", "name": f"sector return over the last {n} sessions", "value": float(np.nansum(r))})
    if row - 62 >= 0:
        e = np.asarray(panel["ell"][row - 62: row + 1][:, members], dtype=np.float64)
        up = np.nansum(e, axis=0) > 0
        items.append({"kind": "trend", "name": "share of member stocks up over 63 sessions", "value": float(up.mean())})
    return items
