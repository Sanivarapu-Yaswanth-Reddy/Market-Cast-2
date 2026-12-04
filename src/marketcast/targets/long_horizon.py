"""Long-horizon targets and long-memory inputs (decision D-37, 2026-11-29). ONE implementation, used by the
training loader and by the scorer, so the number trained on is the number scored.

TARGET of decision date t, horizon h (63 / 126 / 252 sessions; also usable for any h):
    L_{t,h}   = sum of the stock's log returns over rows t+1 .. t+h            (the log price change)
    Z_{t,h}   = L_{t,h} / (sigma_hat_t sqrt(h))                                 (scaled like the short Z)
    RV2_{t,h} = sum of RV2 over the window's valid days x h / n_valid           (variance over the window)

WHY A DIFFERENT VALIDITY RULE THAN THE SHORT HORIZONS ("every day a valid target"): over a quarter or a year
almost every stock has some circuit-limited, stale or special-session day, and the price change across such
a day is real. Requiring all 252 days valid would score only the calmest, most liquid stocks (selection bias).
A long window is valid iff
    * sigma_hat_t exists (the stock has a price state at t),
    * the stock traded on at least MIN_COVER of the window's sessions and on one of its last END_SLACK sessions
      (so the window really ends near t+h; a stock that stopped trading has exited),
    * no unexplained jump (> 40 %, no standard corporate-action ratio) lies inside the window: such a row is a
      data error or an unadjusted corporate action, not a return.
RV2 additionally needs MIN_COVER of the days to have a finite, non-stale range.

SURVIVORSHIP: stocks that exit inside the window (delisting, merger, suspension) are NOT scored, because their
terminal payoff is unknown (gap G15). This biases long-horizon outcomes towards survivors; `exit_share` is
reported with every long-horizon score so the bias is visible.

LONG-MEMORY INPUT (no feature-store rebuild): 12 blocks of 21 sessions ending at t, per stock
    block return  sum of ell in the block / (sigma_hat_t sqrt 21)              12 values
    block vol     0.5 ln(mean RV2 in the block / sigma_hat_t^2)                12 values
    plus the 252-session momentum / (sigma sqrt 252), the drawdown from the 252-session high / (sigma sqrt 252)
    and the share of traded days in the year                                   3 values  -> N_LONG = 27
Every value uses rows <= t only.
"""
from __future__ import annotations

import numpy as np

MIN_COVER = 0.8
END_SLACK = 5
N_BLOCKS, BLOCK = 12, 21
N_LONG = 2 * N_BLOCKS + 3
CLIP = 6.0


def long_window(panel, row: int, cols: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """(Z [n], RV2_h [n], ok_z [n], ok_rv [n], n_exit) for decision row `row`, horizon h, stock columns `cols`.
    Windows that run past the panel end are invalid (ok = False). Reads rows row+1 .. row+h only."""
    n = len(cols)
    if n == 0 or row + h >= len(panel.dates):
        return np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), 0
    sl = slice(row + 1, row + h + 1)
    return window_from_arrays(np.asarray(panel["ell"][sl][:, cols], dtype=np.float64), np.asarray(panel["rv2"][sl][:, cols], dtype=np.float64),
                              np.asarray(panel["stale"][sl][:, cols]).astype(bool), np.asarray(panel["jump_unexplained"][sl][:, cols]).astype(bool),
                              np.asarray(panel["sigma"][row, cols], dtype=np.float64), h)


def window_from_arrays(ell: np.ndarray, rv2: np.ndarray, stale: np.ndarray, jump: np.ndarray, sigma: np.ndarray, h: int):
    """The rule of long_window on arrays of the first h days after t ([>= h, n]; sigma [n]); used by the scorer,
    whose Truth already holds the future rows. Returns (Z, RV2_h, ok_z, ok_rv, n_exit)."""
    n = ell.shape[1]
    if ell.shape[0] < h:
        return np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), 0
    ell, rv2, stale, jump = ell[:h], rv2[:h], stale[:h], jump[:h]
    traded = np.isfinite(ell)
    n_tr = traded.sum(axis=0)
    ends = traded[-END_SLACK:].any(axis=0)
    alive = np.isfinite(sigma) & (sigma > 0)
    exit_ = alive & ~ends
    good = alive & ends & (n_tr >= MIN_COVER * h) & ~jump.any(axis=0)
    L = np.where(traded, ell, 0.0).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(good, L / (sigma * np.sqrt(h)), np.nan)
    rv_ok = np.isfinite(rv2) & ~stale
    n_rv = rv_ok.sum(axis=0)
    good_rv = good & (n_rv >= MIN_COVER * h)
    with np.errstate(divide="ignore", invalid="ignore"):
        rv = np.where(good_rv, np.where(rv_ok, rv2, 0.0).sum(axis=0) * h / np.maximum(n_rv, 1), np.nan)
    return z, rv, good, good_rv, int(exit_.sum())


def long_context(panel, row: int, cols: np.ndarray) -> np.ndarray:
    """[n, N_LONG] float32 long-memory summary of each stock up to and including row (see module docstring)."""
    n = len(cols)
    out = np.zeros((n, N_LONG), dtype=np.float32)
    w = N_BLOCKS * BLOCK
    if n == 0 or row - w + 1 < 0:
        return out
    sl = slice(row - w + 1, row + 1)
    ell = np.asarray(panel["ell"][sl][:, cols], dtype=np.float64)                  # [252, n] oldest first
    rv2 = np.asarray(panel["rv2"][sl][:, cols], dtype=np.float64)
    sigma = np.asarray(panel["sigma"][row, cols], dtype=np.float64)
    sig = np.where(np.isfinite(sigma) & (sigma > 0), sigma, np.nan)
    traded = np.isfinite(ell)
    e0 = np.where(traded, ell, 0.0)
    blk = e0.reshape(N_BLOCKS, BLOCK, n).sum(axis=1)                                # [12, n]
    rvb = np.where(np.isfinite(rv2), rv2, 0.0).reshape(N_BLOCKS, BLOCK, n)
    cnt = np.isfinite(rv2).reshape(N_BLOCKS, BLOCK, n).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        bz = blk / (sig * np.sqrt(BLOCK))
        bv = 0.5 * np.log(np.maximum(rvb.sum(axis=1) / np.maximum(cnt, 1), 1e-8) / sig ** 2)
        bv = np.where(cnt > 0, bv, 0.0)
        p = np.cumsum(e0, axis=0)
        mom = p[-1] / (sig * np.sqrt(w))
        dd = (p[-1] - p.max(axis=0)) / (sig * np.sqrt(w))
    out[:, :N_BLOCKS] = bz.T
    out[:, N_BLOCKS:2 * N_BLOCKS] = bv.T
    out[:, -3] = mom
    out[:, -2] = dd
    out[:, -1] = traded.mean(axis=0)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(out, -CLIP, CLIP).astype(np.float32)
