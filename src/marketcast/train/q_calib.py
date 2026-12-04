"""MarketCast-Q point-in-time calibration layer (D-44): rolling conformal width and basket-correlation matching.

Why (measured on F4 val 2019, development fold, reports/progress_log.md 2026-12-04): the trained heads were close to
calibrated on their training years but about 1.5x too narrow in variance out of sample (cov80 0.71-0.74), and the
copula's implied average pairwise correlation (0.28) sat above the realised one (about 0.21). Both are level shifts
that a network trained on 2008-2018 cannot know about; both can be read from outcomes that are already complete.

At decision row r and horizon h, only rows r' with r' + h <= r and r' > r - h - window enter (point in time):

    width    e = (z - median) / (half-width80 / z_0.9), the model's own standardised residual per stock;
             k_h = q_0.8(|e|) / z_0.9 over every valid held-in cell (rolling split-conformal scale: the 80 % band
             widened by k_h would have covered 80 % of the window). Scenarios become median + k_h (x - median).
    corr     per row: the D most liquid valid held-in stocks' mean residual ebar and mean square m2;
             rho_h = (mean ebar^2 - mean m2 / D) / (mean m2 (1 - 1/D)) (exact for equicorrelated residuals,
             unaffected by the scale k). The tide and sector factor stds at anchor h are multiplied by c_h, the
             value that makes the copula's mean implied pairwise correlation on the forecast basket equal rho_h.
    neutral  fewer than min_rows complete rows -> k = 1 and no correlation change.

Constants fixed before any F5-F7 Model-Q number is read: window 250 sessions, basket 50, min_rows 60, level 80 %,
history rows every 2nd session. Marginal variance forecasts (QLIKE) are not changed.
"""
from __future__ import annotations

import dataclasses

import numpy as np

Z90 = 1.2815515655446004
WINDOW, BASKET, MIN_ROWS, HIST_EVERY = 250, 50, 60, 2


def realised_corr(ebar, m2, D: int) -> float:
    ebar, m2 = np.asarray(ebar, float), np.asarray(m2, float)
    v = float(np.mean(m2))
    if v <= 0 or D < 2:
        return float("nan")
    return float((np.mean(ebar ** 2) - v / D) / (v * (1.0 - 1.0 / D)))


class Calibrator:
    def __init__(self, grid, window: int = WINDOW, basket: int = BASKET, min_rows: int = MIN_ROWS):
        self.grid = tuple(int(h) for h in grid)
        self.window, self.basket, self.min_rows = int(window), int(basket), int(min_rows)
        self.rows: list[int] = []
        self.abs_e = {h: [] for h in self.grid}
        self.bk = {h: [] for h in self.grid}            # (ebar, m2, D) per row, or None

    def add(self, row: int, e: dict, ok: dict, weight) -> None:
        """e[h] [n] standardised residuals, ok[h] [n] valid held-in cells, weight [n] liquidity (basket choice)."""
        if self.rows and row <= self.rows[-1]:
            raise ValueError("rows must be added in increasing order")
        self.rows.append(int(row))
        w = np.asarray(weight, float)
        for h in self.grid:
            v, m = np.asarray(e[h], float), np.asarray(ok[h], bool) & np.isfinite(e[h])
            self.abs_e[h].append(np.abs(v[m]).astype(np.float32))
            if m.sum() >= 5:
                top = np.argsort(-np.where(m, w, -np.inf))[: min(self.basket, int(m.sum()))]
                b = v[top]
                self.bk[h].append((float(b.mean()), float((b ** 2).mean()), len(top)))
            else:
                self.bk[h].append(None)

    def at(self, row: int) -> tuple[dict, dict]:
        rows = np.asarray(self.rows)
        k, rho = {}, {}
        for h in self.grid:
            sel = np.nonzero((rows + h <= row) & (rows > row - h - self.window))[0]
            if len(sel) < self.min_rows:
                k[h], rho[h] = 1.0, None
                continue
            ae = np.concatenate([self.abs_e[h][i] for i in sel])
            k[h] = float(np.quantile(ae, 0.8) / Z90) if len(ae) else 1.0
            bk = [self.bk[h][i] for i in sel if self.bk[h][i] is not None]
            if len(bk) < self.min_rows:
                rho[h] = None
                continue
            D = int(np.median([b[2] for b in bk]))
            r = realised_corr([b[0] for b in bk], [b[1] for b in bk], D)
            rho[h] = float(np.clip(r, 0.0, 0.95)) if np.isfinite(r) else None
        return k, rho


def _scaled(spec, a: int, c: float):
    f = np.ones(len(spec.grid))
    f[a] = c
    return dataclasses.replace(spec, s_m=np.asarray(spec.s_m, float) * f, s_s=np.asarray(spec.s_s, float) * f)


def _mean_corr(spec, idx, a: int) -> float:
    from marketcast.model.q_copula import implied_corr

    idx = np.asarray(idx)
    m = implied_corr(spec, idx[:, None], idx[None, :], a)
    return float(m[np.triu_indices(len(idx), 1)].mean())


def basket_corr_scale(spec, idx, a: int, target: float, lo: float = 0.05, hi: float = 5.0, iters: int = 40) -> float:
    """Factor-std multiplier c at anchor index a so the mean implied pairwise correlation over idx equals target
    (bisection; the mean correlation increases in c). Clipped to [lo, hi] when the target is out of reach."""
    if _mean_corr(_scaled(spec, a, lo), idx, a) >= target:
        return lo
    if _mean_corr(_scaled(spec, a, hi), idx, a) <= target:
        return hi
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        if _mean_corr(_scaled(spec, a, mid), idx, a) < target:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def build_history(model, qd, first_row: int, last_row: int, every: int = HIST_EVERY) -> Calibrator:
    """Run the heads (no sampling) over cache rows in [first_row, last_row], every `every`-th, and store each row's
    standardised residuals. Outcomes are read for every row, but Calibrator.at only uses completed ones."""
    import torch

    from marketcast.model.horizon_heads import QUANTILES

    i10, i50, i90 = QUANTILES.index(0.1), QUANTILES.index(0.5), QUANTILES.index(0.9)
    cal = Calibrator(qd.grid)
    have = sorted(int(r) for r in qd.cache.rows if first_row <= int(r) <= last_row)
    for r in have[::every]:
        d = qd.date(r, None, with_targets=True)
        with torch.no_grad():
            q = model(d.x)["q"].numpy().astype(np.float64)
        z, zok = d.tg["z"].numpy().astype(np.float64), d.tg["z_ok"].numpy()
        held_in = ~np.asarray(d.heldout, bool)
        e, ok = {}, {}
        for a, h in enumerate(qd.grid):
            hw = np.maximum((q[:, a, i90] - q[:, a, i10]) / 2.0, 1e-9)
            e[h] = (z[:, a] - q[:, a, i50]) / (hw / Z90)
            ok[h] = zok[:, a] & held_in
        cal.add(r, e, ok, d.x["stock_w"].numpy())
    return cal
