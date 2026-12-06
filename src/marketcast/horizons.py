"""Forecast horizons in trading sessions (decisions D-37, 2026-11-29, and D-41, 2026-12-03). ONE list, used everywhere.

    SHORT   1, 5, 10, 20       next day, next week, two weeks (D-46), next month (20 sessions = about 28-30 calendar days)
    LONG    63, 84, 126, 252   quarter, four months (D-41), half-year, year

CONFIDENCE TIERS (owner, 2026-11-29: news, public opinion and technological or social shifts can overturn
long-range outcomes, so skill is claimed only where it is validated)
    primary       20, 63     validated, gated, calibrated; the highest loss weight; model selection uses these
    provisional   84         D-41: gated (QLIKE, calibration), return skill reported but NOT claimed until its
                             gate has passed once on confirmation data; never a model-selection part (h > 63)
    outlook       126, 252   always shown with a "low confidence" label, wider adaptive bands and a regime-shift
                             caveat; reported for calibration only, never gated, never presented as accurate
    two-week      10         D-46: its own pre-registered gate (eval gate --spec d46); claimed only if it passes
    short         1, 5       kept as before (volatility, risk, the daily scenario engine)

Nothing here is a guarantee of accuracy: what is guaranteed is that accuracy is measured and shown.
Existing model configs list their horizons explicitly (`model.horizon_heads`), so adding 84 here changes no
trained model; it adds 84 to scoring, baselines (`baselines run --horizon 252`) and new configs.
"""
from __future__ import annotations

SHORT = (1, 5, 10, 20)
LONG = (63, 84, 126, 252)
ALL = SHORT + LONG
MAX_H = max(ALL)

LABEL = {1: "next day", 5: "next week", 10: "two weeks", 20: "month", 63: "quarter", 84: "four months", 126: "half-year", 252: "year"}
PRIMARY = (20, 63)
PROVISIONAL = (84,)
OUTLOOK = (126, 252)
TWO_WEEK = (10,)


def tier(h: int) -> str:
    """'primary', 'provisional', 'outlook' or 'short'."""
    if h in PRIMARY:
        return "primary"
    if h in PROVISIONAL:
        return "provisional"
    if h in OUTLOOK:
        return "outlook"
    if h in TWO_WEEK:
        return "two-week"
    return "short"


# default per-horizon loss weights of the direct heads (D-37; 84 -> 0.75 by D-41): primary tier first, so the
# outlook horizons cannot pull the shared trunk away from monthly / quarterly skill. The overlap correction
# (/ sqrt of the overlap of daily-sampled windows) is applied on top in train/losses.horizon_loss.
LOSS_WEIGHT = {1: 0.5, 5: 0.5, 10: 1.0, 20: 1.0, 63: 1.0, 84: 0.75, 126: 0.5, 252: 0.25}
