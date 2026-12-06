"""Wide ("matrix") view of the equity panel: one float32 array [T sessions, K companies] per column.

WHY: almost every formula in 03_FEATURES_AND_TARGETS.md is either a per-company trailing-window statistic
(operate down a column) or a per-date cross-section (operate along a row). Wide arrays make both vectorised
and keep the whole 2005-2026 panel in a few hundred MB. A missing (date, company) cell is NaN, which is how
"did not trade / not listed / suspended" propagates into masks without any special casing.

Row index = `dates` (every NSE session, sorted). Column index = `keys` (company_id, sorted).
Long <-> wide conversion is exact; nothing is filled or interpolated here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from marketcast.data.build_panel import read_equity


@dataclass
class Wide:
    dates: pd.DatetimeIndex                    # [T] sessions
    keys: np.ndarray                           # [K] company_id strings
    a: dict[str, np.ndarray] = field(default_factory=dict)   # name -> [T, K] array

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.dates), len(self.keys)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.a[name]

    def __setitem__(self, name: str, arr: np.ndarray) -> None:
        if arr.shape != self.shape:
            raise ValueError(f"{name}: shape {arr.shape} != panel shape {self.shape}")
        self.a[name] = arr

    def key_index(self) -> dict[str, int]:
        return {k: i for i, k in enumerate(self.keys)}

    def date_index(self, d) -> int:
        """Row of session d (exact match required: a non-session date is a caller bug, not something to round)."""
        i = self.dates.get_indexer([pd.Timestamp(d)])[0]
        if i < 0:
            raise KeyError(f"{d} is not a trading session")
        return int(i)

    def select_keys(self, keep: np.ndarray) -> "Wide":
        """Return a panel restricted to the given columns (boolean mask or integer index)."""
        return Wide(self.dates, self.keys[keep], {n: v[:, keep] for n, v in self.a.items()})

    def to_long(self, names: list[str] | None = None, drop_all_nan: bool = True) -> pd.DataFrame:
        names = names or list(self.a)
        t, k = np.meshgrid(np.arange(len(self.dates)), np.arange(len(self.keys)), indexing="ij")
        out = pd.DataFrame({"date": self.dates.to_numpy()[t.ravel()], "key": self.keys[k.ravel()]})
        for n in names:
            out[n] = self.a[n].ravel()
        if drop_all_nan:
            num = [n for n in names if out[n].dtype.kind == "f"]
            if num:
                out = out[out[num].notna().any(axis=1)]
        return out.reset_index(drop=True)


def pivot(df: pd.DataFrame, cols: list[str], dates: pd.DatetimeIndex | None = None, keys: np.ndarray | None = None,
          dtype=np.float32) -> Wide:
    """Long (date, key, cols...) -> Wide. Duplicated (date, key) rows are a bug upstream and raise."""
    dates = pd.DatetimeIndex(np.sort(df["date"].unique())) if dates is None else dates
    keys = np.sort(df["key"].unique().astype(str)) if keys is None else keys
    ti = dates.get_indexer(df["date"])
    ki = pd.Index(keys).get_indexer(df["key"].astype(str))
    ok = (ti >= 0) & (ki >= 0)
    if pd.Series(ti[ok] * len(keys) + ki[ok]).duplicated().any():
        raise ValueError("duplicate (date, key) rows in long frame")
    w = Wide(dates, keys)
    for c in cols:
        v = df[c].to_numpy()
        if v.dtype == bool or v.dtype == object:
            v = pd.to_numeric(pd.Series(v), errors="coerce").to_numpy(dtype=float) if v.dtype == object else v.astype(float)
        arr = np.full((len(dates), len(keys)), np.nan, dtype=dtype)
        arr[ti[ok], ki[ok]] = v[ok]
        w.a[c] = arr
    return w


def load_wide(cols: list[str], keys: np.ndarray | None = None, shares_only: bool = True) -> Wide:
    """Read processed/equity_daily and pivot the requested numeric columns.

    Boolean columns become 0/1 floats (NaN where the company has no row that day).
    """
    df = read_equity(["date", "key", *cols], shares_only=shares_only)
    if keys is not None:
        df = df[df["key"].isin(set(keys))]
    return pivot(df, cols, keys=keys)


# --------------------------------------------------------------------------- trailing-window helpers
# All helpers are PIT-safe by construction: the value at row t uses rows <= t only.

def roll(arr: np.ndarray, n: int, how: str, min_periods: int | None = None) -> np.ndarray:
    """Trailing-window statistic down the time axis, NaN-aware (pandas does the work, column-wise)."""
    r = pd.DataFrame(arr).rolling(n, min_periods=min_periods or max(2, n // 2))
    out = getattr(r, how)()
    return out.to_numpy(dtype=np.float32)


def robust_z(arr: np.ndarray, n: int) -> np.ndarray:
    """z(x, n) of 03 §7: (x - trailing median) / (1.4826 * trailing MAD), per company, PIT.

    The MAD is computed around the same-day trailing median (not a rolling median of rolling deviations),
    approximated by the rolling median of |x - rolling median|, which is what a streaming system can compute.
    """
    med = roll(arr, n, "median")
    mad = roll(np.abs(arr - med), n, "median")
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (arr - med) / (1.4826 * mad)
    z[~np.isfinite(z)] = np.nan
    return z.astype(np.float32)


def lag(arr: np.ndarray, k: int = 1) -> np.ndarray:
    """Value k sessions earlier (row t gets row t-k); the first k rows are NaN."""
    out = np.full_like(arr, np.nan, dtype=np.float32)
    if k < len(arr):
        out[k:] = arr[:-k]
    return out


def ffill(arr: np.ndarray, limit: int | None = None) -> np.ndarray:
    """Forward fill down time (optionally at most `limit` sessions). Used only for slow status channels."""
    return pd.DataFrame(arr).ffill(limit=limit).to_numpy(dtype=np.float32)
