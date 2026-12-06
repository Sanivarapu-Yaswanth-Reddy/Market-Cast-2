"""P1.9  Censoring and masks (03 §5). Pure functions on wide [T, K] arrays; the orchestration and the files
on disk are in targets/build.py.

A mask is TRUE when the condition holds (e.g. `stale[t, k]` = that stock-day is stale). The final
`target_mask` is TRUE when the stock-day MAY be used as a training / scoring target.

    censored      inferred circuit-band hit (non-F&O stocks only, D-18) or a market-wide halt day
    stale         volume == 0, or open = high = low = close = pc (no price discovery)
    session_bad   the session is special / partial / outage
    history_short fewer than 60 valid returns so far (sigma_hat not valid yet)
    jump_unexplained   a > 40% move with no matching split/bonus ratio (demerger, rights, relisting or a real
                       crash): masked until an official corporate-action table (gap G15) classifies it
    terminal_unknown   the company's LAST traded day when it exited the panel before its end: the next-day
                       return (delisting / merger payoff) is unknown, so no target exists after it
    NOT IMPLEMENTED (no data on disk): merger_window, dividend_exdate_unadjusted (gaps G2, G15). They are
    written as all-False columns so downstream code and the report already carry them.
"""
from __future__ import annotations

import numpy as np

CIRCUIT_BANDS = (0.02, 0.05, 0.10, 0.20)
CIRCUIT_TOL = 0.0015


def circuit_hits(close: np.ndarray, high: np.ndarray, low: np.ndarray, pc: np.ndarray, has_fo: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Infer fixed-band circuit hits (03 §5). Returns (upper_hit, lower_hit) boolean [T, K].

    upper: the close is the day's high AND the return sits within 0.15 pp of a band; lower: mirror image.
    Stocks with an F&O contract that day are skipped (they have dynamic bands, not fixed circuits).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        r = close / pc - 1.0
    near_up = np.zeros(r.shape, dtype=bool)
    near_dn = np.zeros(r.shape, dtype=bool)
    for b in CIRCUIT_BANDS:
        near_up |= np.abs(r - b) <= CIRCUIT_TOL
        near_dn |= np.abs(r + b) <= CIRCUIT_TOL
    no_fo = ~has_fo
    return (close == high) & near_up & no_fo, (close == low) & near_dn & no_fo


def stale_mask(volume: np.ndarray, open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray, pc: np.ndarray) -> np.ndarray:
    """stale = volume == 0 or OHLC all equal to pc. A missing row is not 'stale' (it is simply absent)."""
    flat = (open_ == high) & (high == low) & (low == close) & (close == pc)
    return (volume == 0) | flat


def terminal_rows(traded: np.ndarray, exit_gap: int = 10) -> np.ndarray:
    """TRUE on a company's last traded row when that row is more than `exit_gap` sessions before the panel end."""
    t, k = traded.shape
    last = t - 1 - np.argmax(traded[::-1], axis=0)
    has = traded.any(axis=0)
    out = np.zeros((t, k), dtype=bool)
    cols = np.flatnonzero(has & (last < t - exit_gap))
    out[last[cols], cols] = True
    return out


def target_mask(z: np.ndarray, v: np.ndarray, censored: np.ndarray, stale: np.ndarray, session_bad: np.ndarray,
                jump_unexplained: np.ndarray) -> np.ndarray:
    """A stock-day is a valid TARGET iff z and v exist and none of the exclusion masks fire (03 §5).

    `z` is NaN whenever the return is missing, sigma_hat is not valid yet (history_short) or the previous
    close was unusable, so those cases need no separate term. session_bad is [T] and broadcasts over stocks.
    """
    return (np.isfinite(z) & np.isfinite(v) & ~censored & ~stale & ~jump_unexplained & ~session_bad[:, None])
