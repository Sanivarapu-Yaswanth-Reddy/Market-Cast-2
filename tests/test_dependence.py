"""D-38 dependence values (graph/dependence.py) on a synthetic market with planted structure (no files needed).

    1  a planted beta, a planted industry lead-lag, a planted peer lead-lag, a planted oil exposure and a planted
       sector lead-lag are recovered;
    2  point in time: values of refresh r do not change when every row after r is replaced by garbage;
    3  held-out isolation: garbage in the held-out columns changes no held-in value (the two-block contract of corr.npz).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from marketcast.features.global_nodes import NODES
from marketcast.graph import dependence as D

T, K, N_IND = 1100, 40, 4
HELDOUT = (9, 19, 29, 39)
FIRST = "2006-01-01"


class FakePanel:
    def __init__(self, arrays: dict, dates: pd.DatetimeIndex, heldout: np.ndarray):
        self._a, self.dates, self._ho = arrays, dates, heldout
        self.keys = np.array([f"S{i:02d}" for i in range(K)])

    def __getitem__(self, name):
        return self._a[name]

    @property
    def heldout(self):
        return self._ho

    def market(self):
        return pd.DataFrame({"session_bad": np.zeros(len(self.dates), dtype=bool)}, index=self.dates)


def _tree() -> dict:
    return {"industries": [f"Sec{s} | Ind{i}" for i, s in enumerate((0, 0, 1, 2))], "sectors": ["Sec0", "Sec1", "Sec2"],
            "macros": ["Mac0", "Mac1"], "stock_industry": [i // 10 for i in range(K)], "industry_sector": [0, 0, 1, 2],
            "sector_macro": [0, 0, 1], "keys": [f"S{i:02d}" for i in range(K)]}


def _market(seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2004-06-01", periods=T)
    mkt = 0.01 * rng.standard_normal(T)
    oil = 0.02 * rng.standard_normal(T)
    u = 0.008 * rng.standard_normal((T, N_IND))
    f = np.zeros((T, N_IND))
    f[:, 0], f[:, 1] = mkt + u[:, 0], mkt + u[:, 1]
    f[1:, 2] = mkt[1:] + 0.5 * f[:-1, 0] + u[1:, 2]                       # sector 1 (industry 2) follows sector 0 by a day
    f[:, 3] = mkt + 0.3 * oil + u[:, 3]                                    # sector 2 (industry 3) is exposed to oil
    e = 0.01 * rng.standard_normal((T, K))
    ind = np.arange(K) // 10
    r = f[:, ind] + e
    r[:, 0] = 2.0 * f[:, 0] + e[:, 0]                                     # planted beta 2
    r[:, 10] = 0.3 * f[:, 1] + e[:, 10]                                   # planted beta 0.3
    r[1:, 20] = 0.6 * f[:-1, 2] + 0.4 * f[1:, 2] + e[1:, 20]              # follows its industry with a one-day lag
    r[1:, 30] = f[1:, 3] + 0.7 * r[:-1, 31] + e[1:, 30]                   # receiver 30 follows peer 31
    arrays = {"ell": r.astype(np.float32), "z": (r / 0.015).astype(np.float32), "sigma": np.full((T, K), 0.015, np.float32),
              "med_turn60": np.full((T, K), 1e6, np.float32), "member1000": np.ones((T, K), bool), "member500": np.ones((T, K), bool),
              "stale": np.zeros((T, K), bool), "jump_unexplained": np.zeros((T, K), bool)}
    heldout = np.isin(np.arange(K), HELDOUT)
    names = [list(D.DRIVERS[n][0]) for n in NODES]
    glob = np.full((T, len(NODES), 9), np.nan, dtype=np.float32)
    glob[:, NODES.index("OIL"), 0] = oil
    glob[:, NODES.index("MARKET"), 0] = mkt / 0.01
    return FakePanel(arrays, dates, heldout), glob, names


def _corr(panel) -> dict:
    """Synthetic corr.npz: held-in receivers take the next 3 held-in stocks (31 is 30's first peer); held-out
    receivers take 3 held-in peers."""
    mr = D.month_rows_for(panel.dates, FIRST)
    hin = [i for i in range(K) if i not in HELDOUT]
    out = {"month_rows": mr}
    for name, recv in (("in", hin), ("ho", list(HELDOUT))):
        src, dst, ptr = [], [], [0]
        for _ in mr:
            for i in recv:
                if name == "in":
                    p = hin.index(i)
                    peers = [hin[(p + k) % len(hin)] for k in (1, 2, 3)]
                    if i == 30:
                        peers = [31, 32, 33]
                else:
                    peers = [hin[(i + k) % len(hin)] for k in (0, 1, 2)]
                src += peers
                dst += [i] * 3
            ptr.append(len(src))
        out[f"src_{name}"], out[f"dst_{name}"] = np.array(src, np.int32), np.array(dst, np.int32)
        out[f"ptr_{name}"] = np.array(ptr, np.int64)
    return out


@pytest.fixture(scope="module")
def built():
    panel, glob, names = _market()
    corr = _corr(panel)
    return panel, glob, names, corr, D.build_dependence(panel, _tree(), glob, names, corr, first_date=FIRST)


def _col(name):
    return D.TREE_COLS.index(name)


def test_planted_beta_lead_lag_exposure(built):
    panel, _, _, corr, dep = built
    m = len(dep["month_rows"]) - 1
    st = dep["stock_tree"][m].astype(np.float64)
    # LOO parent of stock 0 = mean of 8 held-in beta-1 stocks: attenuation var(f) / (var(f) + var(e)/8) = 0.93
    assert abs(st[0, _col("beta_raw")] - 2.0 * 0.93) < 0.2
    assert abs(st[10, _col("beta_raw")] - 0.3 * 0.93) < 0.15
    assert 1.0 < st[0, _col("beta")] < st[0, _col("beta_raw")]                # shrunk toward the industry, not past it
    assert st[0, _col("r2")] > st[1, _col("r2")] > st[10, _col("r2")]
    assert abs(st[0, _col("beta21_raw")] - 1.86) < 0.6                         # 36 non-overlapping blocks: noisier
    # one-day lag behind the industry shows up as ll_parent_leads for stock 20
    llp = st[:, _col("ll_parent_leads")]
    assert llp[20] > 0.35
    # industry 2 as a whole follows yesterday's market shock (its factor carries 0.5 f0_{t-1}, and f0_{t-1} holds
    # mkt_{t-1}, which the leave-one-out parent of t-1 also holds): expected corr 0.5 var(mkt) / sqrt(var p var c) ~ 0.2
    ind2 = np.arange(21, 30)
    assert 0.1 < np.nanmedian(llp[ind2]) < 0.35
    # stocks with no planted lag anywhere: noise only (SE of a 250-day corr ~ 0.063)
    clean = np.setdiff1d(np.arange(K), np.r_[np.arange(20, 30), 30])
    assert np.nanmax(np.abs(llp[clean])) < 0.25
    # peer lead-lag on the (31 -> 30) corr edge
    a, b = corr["ptr_in"][m], corr["ptr_in"][m + 1]
    e = np.flatnonzero((corr["src_in"][a:b] == 31) & (corr["dst_in"][a:b] == 30))[0]
    pr = dep["peer_in"][a + e]
    assert pr[D.PEER_COLS.index("ll_peer_leads")] > 0.35
    assert np.nanmedian(np.abs(dep["peer_in"][a:b, D.PEER_COLS.index("ll_peer_leads")])) < 0.15
    # oil exposure of sector 2 beyond the market
    gs = dep["glob_sec"][m, NODES.index("OIL")]
    tx = gs[:, D.GLOB_COLS.index("t_excess")]
    assert tx[2] > 4 and np.nanmax(np.abs(tx[:2])) < tx[2]
    assert abs(gs[2, D.GLOB_COLS.index("beta")] - 0.3) < 0.15
    # sector 0 leads sector 1 by a day
    ll = dep["sec_ll"][m]
    assert ll[0, 1] > 0.2 and ll[0, 1] > ll[1, 0] + 0.1
    se = D.sector_edges(dep, m, t_min=2.0)
    assert se.ndim == 2 and se.shape[1] == 2


def test_values_use_only_rows_up_to_the_refresh(built):
    panel, glob, names, corr, dep = built
    mr = dep["month_rows"]
    cut = int(mr[len(mr) // 2])
    rng = np.random.default_rng(7)
    arrays = {k: np.array(v, copy=True) for k, v in panel._a.items()}
    for k in ("ell", "z"):
        arrays[k][cut + 1:] = rng.standard_normal(arrays[k][cut + 1:].shape) * 0.05
    arrays["med_turn60"][cut + 1:] = rng.uniform(1, 1e7, arrays["med_turn60"][cut + 1:].shape)
    arrays["member1000"][cut + 1:] = rng.random(arrays["member1000"][cut + 1:].shape) > 0.5
    g2 = glob.copy()
    g2[cut + 1:] = rng.standard_normal(g2[cut + 1:].shape)
    p2 = FakePanel(arrays, panel.dates, panel.heldout)
    dep2 = D.build_dependence(p2, _tree(), g2, names, corr, first_date=FIRST)
    upto = np.flatnonzero(mr <= cut)
    assert len(upto) > 5
    for key in ("stock_tree", "ind_tree", "sec_tree", "mac_tree", "glob_sec", "glob_mkt", "glob_stock_t", "sec_ll", "sec_ll_partial", "sec_pcorr"):
        np.testing.assert_array_equal(dep[key][upto], dep2[key][upto], err_msg=key)
    for name in ("in", "ho"):
        end = corr[f"ptr_{name}"][upto[-1] + 1]
        np.testing.assert_array_equal(dep[f"peer_{name}"][:end], dep2[f"peer_{name}"][:end], err_msg=name)
    later = np.flatnonzero(mr > cut)
    assert not np.array_equal(dep["stock_tree"][later], dep2["stock_tree"][later], equal_nan=True)   # the garbage did reach later refreshes


def test_heldout_columns_never_move_held_in_values(built):
    panel, glob, names, corr, dep = built
    rng = np.random.default_rng(11)
    ho = np.asarray(HELDOUT)
    arrays = {k: np.array(v, copy=True) for k, v in panel._a.items()}
    arrays["ell"][:, ho] = rng.standard_normal((T, len(ho))) * 0.08
    arrays["z"][:, ho] = arrays["ell"][:, ho] / 0.015
    arrays["med_turn60"][:, ho] = 1e12                                    # would dominate any aggregate it entered
    p2 = FakePanel(arrays, panel.dates, panel.heldout)
    dep2 = D.build_dependence(p2, _tree(), glob, names, corr, first_date=FIRST)
    hin = ~panel.heldout
    np.testing.assert_array_equal(dep["stock_tree"][:, hin], dep2["stock_tree"][:, hin])
    np.testing.assert_array_equal(dep["glob_stock_t"][:, hin], dep2["glob_stock_t"][:, hin])
    for key in ("ind_tree", "sec_tree", "mac_tree", "glob_sec", "glob_mkt", "sec_ll", "sec_ll_partial", "sec_pcorr", "peer_in"):
        np.testing.assert_array_equal(dep[key], dep2[key], err_msg=key)
    assert not np.array_equal(dep["stock_tree"][:, ho], dep2["stock_tree"][:, ho], equal_nan=True)   # their own rows did change
    assert not np.array_equal(dep["peer_ho"], dep2["peer_ho"], equal_nan=True)


def test_feature_transforms_are_finite_and_flag_missing():
    s = np.full((3, len(D.TREE_COLS)), np.nan, dtype=np.float32)
    s[0, D.TREE_COLS.index("beta")] = 1.4
    s[0, D.TREE_COLS.index("r2")] = 0.5
    f = D.tree_features(s)
    assert f.shape == (3, D.N_EDGE_FEAT - 1) and np.isfinite(f).all()
    assert f[0, 0] == pytest.approx(0.4) and f[0, -1] == 1 and f[1, -1] == 0
    assert np.isfinite(D.peer_features(np.full((2, len(D.PEER_COLS)), np.nan, np.float32))).all()
    assert np.isfinite(D.glob_features(np.full((2, len(D.GLOB_COLS)), np.nan, np.float32))).all()
