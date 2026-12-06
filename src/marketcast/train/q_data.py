"""MarketCast-Q per-date inputs and targets (spec Q4.4 / Q4.6): joins the four closed-form or cached layers.

    embeddings   train/cache_embeddings.EmbCache        (the fold's own trunk, one noise-free pass per date)
    loadings     graph/loadings.Loadings                (estimated beta / gamma / sector correlations, weekly, PIT)
    tide         baselines/market_head.MarketHead       (fitted on the fold's training dates; w_h on its validation)
    B0           baselines/ewma.EwmaRW                  (pooled z_std and the Garman-Klass offset: the "untrained" model)

One `QDate` per decision row: tensors for QHeads.forward (x) and for q_loss (tg), plus bookkeeping. Targets use the
D-37 long-window rule (targets/long_horizon.long_window) and are masked where the window would cross the next split's
purge boundary (eval.folds.target_limits). Held-out companies get train weight 0 but stay in the forecast.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from marketcast.model.q_heads import GRID

CHAR_BLOCK = 21


def trunk_allowed(trunk_fold: str | None, fold: str, cfg: dict | None = None) -> bool:
    """Leakage rule Q4.2: heads of `fold` may use the trunk of `fold` itself, or of an EARLIER fold whose training and
    validation years (everything that trunk was fitted or selected on) end on or before `fold`'s training end. The
    final model uses the F7 trunk (fitted to 2021, selected on 2022) under heads trained to 2024 / 2025."""
    import pandas as pd

    from marketcast.eval.folds import load_folds

    if trunk_fold == fold:
        return True
    folds = (cfg or load_folds())["folds"]
    if trunk_fold not in folds or fold not in folds:
        return False
    return pd.Timestamp(folds[trunk_fold]["val"][1]) <= pd.Timestamp(folds[fold]["train"][1])


def rank_normalise(x: np.ndarray) -> np.ndarray:
    """Cross-sectional ranks per column in [-0.5, 0.5] (Gu-Kelly-Xiu); NaN -> 0 (the median)."""
    out = np.zeros_like(x, dtype=np.float32)
    for j in range(x.shape[1]):
        c = x[:, j]
        ok = np.isfinite(c)
        if ok.sum() > 1:
            r = np.argsort(np.argsort(c[ok]))
            out[ok, j] = r / (ok.sum() - 1) - 0.5
    return out


def interp_log_h(values: np.ndarray, from_h, to_h) -> np.ndarray:
    """values [n, len(from_h)] -> [n, len(to_h)] by linear interpolation in ln h (flat beyond the ends)."""
    lf, lt = np.log(np.asarray(from_h, float)), np.log(np.asarray(to_h, float))
    return np.stack([np.array([np.interp(t, lf, row) for t in lt]) for row in values]) if len(values) else np.zeros((0, len(to_h)))


@dataclass
class QDate:
    row: int
    cols: np.ndarray
    x: dict
    tg: dict
    sector_tree: np.ndarray        # [n] tree-sector index (-1 = none) of each stock
    heldout: np.ndarray


class QData:
    def __init__(self, fold: str, emb_run: str, grid=GRID, panel=None, loadings=None, market_head=None, b0=None, intraday: bool = False):
        from marketcast.baselines.common import Ctx
        from marketcast.baselines.ewma import EwmaRW
        from marketcast.baselines.market_head import MarketHead
        from marketcast.graph.loadings import Loadings
        from marketcast.targets.build import ModelPanel
        from marketcast.train.cache_embeddings import EmbCache

        self.fold, self.grid = fold, tuple(int(h) for h in grid)
        self.panel = panel or ModelPanel()
        self.cache = EmbCache(emb_run)
        if not trunk_allowed(self.cache.meta.get("fold"), fold):
            raise ValueError(f"embedding cache of {emb_run} is for fold {self.cache.meta.get('fold')}, not {fold} (leakage rule Q4.2)")
        self.L = loadings or Loadings.load(panel=self.panel)
        self.mh = market_head or MarketHead(self.grid).fit(fold)
        if b0 is None:
            ctx = Ctx.open(fold)
            b0 = EwmaRW(gaussian=True)
            b0.fit(ctx)
        self.b0_zstd = float(b0.z_std)
        self.b0_rvoff = float(np.exp(2.0 * b0.mu_v + 2.0 * b0.sd_v ** 2))
        # tree sectors (cache order) <- loadings sector names
        tree_secs = list(self.cache.meta["sectors"])
        self.n_sec = len(tree_secs)
        name_to_tree = {s: i for i, s in enumerate(tree_secs)}
        self.l2t = np.array([name_to_tree.get(str(s), -1) for s in self.L.sector_names], dtype=np.int64)
        self.hh_horizons = tuple(self.cache.meta.get("horizons") or ())
        p = self.panel
        self.ell = p["ell"]
        self.sigma = p["sigma"]
        self.med_turn = p["med_turn60"]
        self.member = np.asarray(p["member500"], dtype=bool)
        self.heldout = np.asarray(p.heldout, dtype=bool)
        self.md = self.mh._md()
        self.X_daily = np.asarray(self.L.a["X_daily"], dtype=np.float64)[: len(p.dates)]   # [T, S]; never past the panel end
        self._limits = {}
        self.intra = None
        if intraday:                                   # D-45: optional, masked intraday summaries
            from marketcast.data.intraday import IntradayFeatures

            self.intra = IntradayFeatures().aligned(self.panel)

    # ------------------------------------------------------------------ helpers
    def limits(self, split: str) -> dict:
        from marketcast.eval.folds import target_limits

        if split not in self._limits:
            self._limits[split] = target_limits(self.fold, self.panel.dates, split, list(self.grid))
        return self._limits[split]

    def _sector_targets(self, row: int, sig_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Realised sector excess Z_S,h [S, A] in tree order: the window sum of the loadings' own daily sector excess
        series X_S (held-in MC1000 members, traded-value weighted, minus the tide M; graph/loadings.py), scaled by the
        loadings' sector excess sigma x sqrt(h). One definition for the target, sigma_S and the copula."""
        S, A = self.n_sec, len(self.grid)
        zs, ok = np.full((S, A), np.nan), np.zeros((S, A), dtype=bool)
        X = self.X_daily
        for k, h in enumerate(self.grid):
            if row + h >= X.shape[0]:
                continue
            win = X[row + 1: row + h + 1]                                  # [h, S_loadings]
            cover = np.isfinite(win).mean(0) >= 0.8
            L = np.where(np.isfinite(win), win, 0.0).sum(0)
            for li, ti in enumerate(self.l2t):
                if ti >= 0 and cover[li] and np.isfinite(sig_s[ti]) and sig_s[ti] > 0:
                    zs[ti, k] = L[li] / (sig_s[ti] * np.sqrt(h))
                    ok[ti, k] = True
        return zs, ok

    # ------------------------------------------------------------------ one decision date
    def date(self, row: int, split: str | None = None, with_targets: bool = True) -> QDate:
        from marketcast.targets.long_horizon import long_context, long_window

        e = self.cache.at(row)
        cols = e["cols"].astype(np.int64)
        n, A = len(cols), len(self.grid)
        snap = self.L.at(row)
        lsec = np.asarray(snap.sector)[cols]
        sec_t = np.where(lsec >= 0, self.l2t[np.clip(lsec, 0, None)], -1)
        # per-sector quantities in TREE order (loadings sectors mapped by name; unmapped -> NaN / identity)
        sig_s = np.full(self.n_sec, np.nan)
        R_up, R_dn = np.eye(self.n_sec), np.eye(self.n_sec)
        for li, ti in enumerate(self.l2t):
            if ti >= 0:
                sig_s[ti] = np.sqrt(max(float(snap.sec_var_w[li]), 1e-12) / 5.0)
        lt = [(li, ti) for li, ti in enumerate(self.l2t) if ti >= 0]
        for la, ta in lt:
            for lb, tb in lt:
                R_up[ta, tb], R_dn[ta, tb] = snap.R_up[la, lb], snap.R_down[la, lb]
        sig_s_f = np.where(np.isfinite(sig_s), sig_s, np.nanmedian(sig_s))
        sigma = np.asarray(self.sigma[row, cols], dtype=np.float64)
        beta, gamma = np.asarray(snap.beta)[cols].astype(np.float64), np.asarray(snap.gamma)[cols].astype(np.float64)
        beta, gamma = np.nan_to_num(beta, nan=1.0), np.where(sec_t >= 0, np.nan_to_num(gamma, nan=0.0), 0.0)
        tide = self.mh.predict(row)
        tide_q = np.stack([np.asarray(tide[h]["q"], dtype=np.float64) for h in self.grid])
        sig_m = float(self.md.sigma[row])
        turn = np.nan_to_num(np.asarray(self.med_turn[row, cols], dtype=np.float64), nan=0.0)
        stock_w = np.sqrt(turn) + 1e-6
        sec_w = np.bincount(np.clip(sec_t, 0, None), weights=turn * (sec_t >= 0), minlength=self.n_sec) + 1e-6
        lc = long_context(self.panel, row, cols).astype(np.float64)
        chars = rank_normalise(lc)
        if self.intra is not None:
            from marketcast.data.intraday import ERA_START, daily_proxy, intraday_chars

            lo = max(0, row - 21)
            prox = daily_proxy(np.asarray(self.panel["rv2"][lo: row + 1][:, cols], dtype=np.float64), sigma)
            match = np.column_stack([prox, lc, np.log1p(turn)])
            chars = np.concatenate([chars, intraday_chars(self.intra, row, cols, match, era=self.panel.dates[row] >= ERA_START)], axis=1)
        if self.hh_horizons and "hh_s" in e:
            b0_log = np.log(np.asarray(self.hh_horizons, float)[None, :] * (sigma ** 2)[:, None] * self.b0_rvoff)
            aux = interp_log_h(e["hh_s"].astype(np.float64) - b0_log, self.hh_horizons, self.grid)
        else:
            aux = np.zeros((n, A))
        f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)       # noqa: E731
        x = {"E": f32(e["stock"]), "chars": f32(chars), "aux": f32(np.clip(aux, -3, 3)), "Es": f32(e["sector"]), "Em": f32(e["market"]),
             "sector": torch.as_tensor(sec_t, dtype=torch.long), "sec_w": f32(sec_w), "stock_w": f32(stock_w),
             "beta": f32(beta), "gamma": f32(gamma), "sigma": f32(sigma), "sig_m": torch.tensor(sig_m, dtype=torch.float32),
             "sig_s": f32(sig_s_f), "tide_q": f32(tide_q), "b0_zstd": torch.tensor(self.b0_zstd), "b0_rvoff": torch.tensor(self.b0_rvoff),
             "R_up": R_up, "R_down": R_dn, "nu": float(snap.nu)}
        tg = {}
        if with_targets:
            lim = self.limits(split) if split else {}
            z, zok, rv, rvok = (np.full((n, A), np.nan), np.zeros((n, A), bool), np.full((n, A), np.nan), np.zeros((n, A), bool))
            for k, h in enumerate(self.grid):
                zz, rr, oz, orv, _ = long_window(self.panel, row, cols, h)
                ok_lim = row + h <= lim.get(h, row + h) if lim else True
                z[:, k], rv[:, k] = zz, rr
                zok[:, k], rvok[:, k] = oz & ok_lim & np.isfinite(zz), orv & ok_lim & np.isfinite(rr)
            zs, zsok = self._sector_targets(row, sig_s)
            if lim:
                for k, h in enumerate(self.grid):
                    if row + h > lim.get(h, row + h):
                        zsok[:, k] = False
            ho = self.heldout[cols]
            tg = {"z": f32(np.nan_to_num(np.clip(z, -12, 12))), "z_ok": torch.as_tensor(zok), "rv": f32(np.nan_to_num(rv, nan=1.0)),
                  "rv_ok": torch.as_tensor(rvok), "zs": f32(np.nan_to_num(np.clip(zs, -12, 12))), "zs_ok": torch.as_tensor(zsok),
                  "train_w": f32(np.where(ho, 0.0, np.minimum(stock_w / stock_w.mean(), 5.0)))}
        return QDate(int(row), cols, x, tg, sec_t, self.heldout[cols])
