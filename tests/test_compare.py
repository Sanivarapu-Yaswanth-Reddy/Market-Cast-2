"""eval/compare.py joins on identical cells only and gets the sign and the held-out slice right. Data-free."""
import numpy as np
import pandas as pd

from marketcast.eval.compare import compare_pair


def _frame(scale: float, drop_keys=(), seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-02", periods=40)
    keys = [f"K{i}" for i in range(20)]
    rows = [(d, k, 1, k in ("K0", "K1")) for d in dates for k in keys if k not in drop_keys]
    df = pd.DataFrame(rows, columns=["date", "key", "h", "heldout"])
    df["qlike"] = scale * (0.4 + 0.05 * rng.standard_normal(len(df)))
    return df


def test_compare_uses_common_cells_and_signs():
    better = _frame(0.8)
    worse = _frame(1.0, drop_keys=("K5",), seed=1)          # reference lacks one stock: it must be excluded
    t = compare_pair(better, worse, "qlike")
    row = t.iloc[0]
    assert row["cells"] == 40 * 19 and row["dates"] == 40
    assert row["change_pct"] < -15 and row["dm_p"] < 0.01
    assert row["heldout_model"] < row["heldout_reference"]


def test_compare_skips_missing_metric():
    a = _frame(1.0)
    assert compare_pair(a, a.drop(columns="qlike"), "qlike").empty
