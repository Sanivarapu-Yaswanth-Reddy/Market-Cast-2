"""Counter-measures that check a run is actually learning to PREDICT, not just lowering a loss (decision D-32).

Every validation evaluation passes through `Watchdog.check`. It compares the model with three fixed yardsticks:

1. THE UNTRAINED START (= the baseline)
   Every head starts at zero (model/heads.py), so before the first step the model IS the baseline: EWMA
   volatility with independent noise (gen) or the EWMA variance forecast (det). The loop scores a fresh,
   untrained copy of the model on the same validation dates and seed before training starts. `skill` is
   1 - metric / reference: > 0 means the run beats its own starting point, i.e. it has learned something
   the baseline did not know. A run with no skill after `guard_stop_no_skill` evaluations is stopped
   (status "no_skill"): it would only spend cloud money.

2. REALITY, FOR HOW STOCKS MOVE TOGETHER (gen only)
   `xcorr` is the simulated correlation between stocks; `xcorr_real` is the same quantity measured on the
   realised returns of the same validation dates and stocks. Since D-35 both come from ONE pooled estimator
   (loop.pooled_moments -> realised_xcorr) applied to the simulated scenarios and to the realised days alike;
   before, a pooled realised value was compared with a per-date correlation over scenarios, two different
   quantities. The margin (0.30) only catches gross collapse; it is a judgement, not derived. A model whose scenarios move far more in
   lockstep than reality (xcorr > xcorr_real + guard_collapse_margin, or > guard_collapse_abs) has
   COLLAPSED (the failure fixed by D-28 / D-31). A collapsed checkpoint is never saved as "best", however
   low its loss.

3. CALIBRATION (gen only)
   `cov80` is the share of realised returns that fall inside the model's own 10-90 % range. A calibrated
   model gives about 0.8 (a little lower with few scenarios, see COV80_TARGET). Too high = ranges too wide
   (timid), too low = overconfident. Reported and flagged, not used to stop.

Two more checks act on training itself:

* TREND HEAD OVERFIT. The trend head is a side output and not part of the validation metric, so early
  stopping cannot protect it. Its untrained output is "no idea" (uniform: cross-entropy ln 3 = 1.0986). If
  its validation cross-entropy is worse than that for `guard_trend_patience` evaluations in a row, the head
  is frozen (no further updates) and its loss weight set to 0. This happened in p3-det (1.10 -> 1.38).
* TRAIN / VALIDATION GAP. If the validation metric has not improved for 2+ evaluations while the training
  metric keeps falling, the run is memorising its training years (classic overfitting). Logged as a flag;
  early stopping (patience) is what ends the run.

The final `verdict()` goes into summary.json and the run registry, so a run that never learned, collapsed or
is miscalibrated cannot pass silently into the scorecard.
"""
from __future__ import annotations

import math

UNIFORM_TREND_CE = math.log(3.0)
COV80_TARGET = 0.8                    # the loop uses 4 x eval_samples = 32 scenarios: expected value about 0.78

DEFAULTS = {"guard_collapse_margin": 0.30, "guard_collapse_abs": 0.9, "guard_cov_tol": 0.10, "guard_trend_patience": 2,
            "guard_min_evals": 3, "guard_stop_no_skill": 5}


def _finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def relative_metric(ev: dict, ref: dict, parts: list[str], weights: dict | None = None) -> float:
    """D-33 validation metric: the weighted mean over forecast parts of (part / the same part of the baseline).
    1.0 = baseline, 0.9 = 10 % better on average. Every part counts by its RELATIVE improvement, so the
    return CRPS terms (large numbers, little skill possible) no longer drown out volatility, market-index and
    co-movement skill, as they did in the raw sum (crps_z + crps_v + 0.5 energy + crps_rel ~ 1.75, of which
    volatility is 0.24). `weights` (part -> weight, default 1) lets a config count some parts less (D-35: the
    three QLIKE horizons at 0.5 each, so volatility is a third of the score, not 4 of 9 parts). Parts missing on
    either side are skipped."""
    w = weights or {}
    pairs = [(float(w.get(p, 1.0)), ev[p] / ref[p]) for p in parts if _finite(ev.get(p)) and _finite(ref.get(p)) and ref[p] > 0]
    tot = sum(a for a, _ in pairs)
    return float(sum(a * r for a, r in pairs) / tot) if tot > 0 else float("nan")


def train_metric(parts: dict, mode: str, tc: dict, ref: dict | None = None) -> float:
    """The validation metric's formula applied to averaged TRAINING parts (for the train / val gap)."""
    if mode == "gen" and tc.get("metric_parts") and ref:
        return relative_metric(parts, ref, list(tc["metric_parts"]), tc.get("metric_weights"))
    if mode == "det":
        vals = [parts.get(f"qlike_h{h}") for h in (1, 5, 20)]
        return float(sum(vals) / 3) if all(_finite(v) for v in vals) else float("nan")
    if not _finite(parts.get("crps_z")):
        return float("nan")
    return (parts["crps_z"] + float(tc["alpha_v"]) * parts.get("crps_v", 0.0) + float(tc.get("w_joint", 0.0)) * parts.get("energy", 0.0)
            + float(tc.get("w_rel", 0.0)) * parts.get("crps_rel", 0.0))


class Watchdog:
    def __init__(self, reference: dict, mode: str, tc: dict):
        self.ref, self.mode = reference, mode
        self.p = {k: float(tc.get(k, v)) for k, v in DEFAULTS.items()}
        self.n_evals = 0
        self.best_skill = -math.inf
        self.trend_bad = 0
        self.trend_frozen = False
        self.val_best = math.inf
        self.train_at_val_best = math.nan
        self.val_stale = 0
        self.flags: set[str] = set()
        self.last: dict = {}

    # ------------------------------------------------------------------ state (saved in checkpoints for --resume)
    def state(self) -> dict:
        return {k: (sorted(v) if isinstance(v, set) else v) for k, v in self.__dict__.items() if k not in ("ref", "mode", "p")}

    def load(self, st: dict | None) -> None:
        for k, v in (st or {}).items():
            setattr(self, k, set(v) if k == "flags" else v)

    # ------------------------------------------------------------------ one evaluation
    def check(self, ev: dict, train_m: float = math.nan) -> dict:
        """Adds skill / collapse / calibration fields to `ev` (in place) and returns the actions:
        {"eligible": may be saved as best, "freeze_trend": freeze the trend head now, "stop": end the run,
         "flags": list of warnings raised by this evaluation}."""
        self.n_evals += 1
        flags: list[str] = []
        ref_m = self.ref.get("metric", math.nan)
        skill = 1.0 - ev["metric"] / ref_m if _finite(ref_m) and ref_m > 0 and _finite(ev.get("metric")) else math.nan
        ev["skill"] = skill
        if _finite(skill):
            self.best_skill = max(self.best_skill, skill)

        collapsed = False
        if self.mode == "gen" and _finite(ev.get("xcorr")):
            real = ev.get("xcorr_real")
            limit = min(self.p["guard_collapse_abs"], real + self.p["guard_collapse_margin"]) if _finite(real) else self.p["guard_collapse_abs"]
            ev["xcorr_limit"] = limit
            collapsed = ev["xcorr"] > limit
            if collapsed:
                flags.append("collapsed")
        if self.mode == "gen" and _finite(ev.get("cov80")) and abs(ev["cov80"] - COV80_TARGET) > self.p["guard_cov_tol"]:
            flags.append("too_wide" if ev["cov80"] > COV80_TARGET else "overconfident")

        freeze = False
        if not self.trend_frozen and _finite(ev.get("trend_ce")):
            self.trend_bad = self.trend_bad + 1 if ev["trend_ce"] > UNIFORM_TREND_CE + 0.005 else 0
            if self.trend_bad >= self.p["guard_trend_patience"]:
                freeze, self.trend_frozen = True, True
                flags.append("trend_frozen")

        if _finite(ev.get("metric")) and _finite(train_m):
            ev["train_metric"] = train_m
            ev["gap"] = ev["metric"] - train_m
            if ev["metric"] < self.val_best:
                self.val_best, self.train_at_val_best = ev["metric"], train_m
                self.val_stale = 0
            else:
                self.val_stale += 1
                if self.val_stale >= 2 and _finite(self.train_at_val_best) and train_m < 0.98 * self.train_at_val_best:
                    flags.append("overfitting")

        stop = False
        if self.n_evals >= self.p["guard_min_evals"] and not self.best_skill > 0:
            flags.append("no_skill")
            stop = self.p["guard_stop_no_skill"] > 0 and self.n_evals >= self.p["guard_stop_no_skill"]
        self.flags.update(flags)
        self.last = {"skill": skill, "collapsed": collapsed, "flags": flags}
        return {"eligible": not collapsed, "freeze_trend": freeze, "stop": stop, "flags": flags}

    # ------------------------------------------------------------------ end of run
    def verdict(self, best_ev: dict | None) -> dict:
        """Plain summary for summary.json / the registry. best_ev: the evaluation of the saved best checkpoint."""
        b = best_ev or {}
        problems = []
        if not self.best_skill > 0:
            problems.append("no skill over its untrained start (the baseline)")
        if best_ev is None:
            problems.append("no checkpoint passed the collapse check")
        if self.mode == "gen" and _finite(b.get("cov80")) and abs(b["cov80"] - COV80_TARGET) > self.p["guard_cov_tol"]:
            problems.append(f"miscalibrated at best (cov80 {b['cov80']:.2f}, target ~{COV80_TARGET})")
        return {"verdict": "learning" if not problems else "check: " + "; ".join(problems),
                "best_skill": self.best_skill if _finite(self.best_skill) else None,
                "best_xcorr": b.get("xcorr"), "xcorr_real": b.get("xcorr_real"), "best_cov80": b.get("cov80"),
                "reference_metric": self.ref.get("metric"), "flags_seen": sorted(self.flags), "trend_frozen": self.trend_frozen}
