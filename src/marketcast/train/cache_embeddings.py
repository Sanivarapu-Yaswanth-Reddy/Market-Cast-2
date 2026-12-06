"""Q4.2 per-fold embedding cache: run a fold's OWN trunk once over every date and store what MarketCast-Q reads.

    python -m marketcast cache --run p5-hybrid-F5-s0            # all pre-vault dates of the run's fold
    python -m marketcast cache --run p5-hybrid-F4-s0 --max-rows 3 --device cpu   # smoke / timing

WHAT IS STORED (runs/<run>/emb/, so a cloud job's normal sync carries it back)
    per decision row r (the same evaluation batch `eval score` uses: MC500 members incl. held-out, inductive)
        stock   [n_r, d] fp16   stock states after the ONE noise-free processor pass of MarketCast.horizon
        sector  [S, d]   fp16   the processed sector nodes (fixed order: graph tree "sectors")
        market  [d]      fp16   the processed market node
        hh_s    [n_r, nH] fp32  the hybrid's direct log-variance heads (its proven volatility forecasts)
        hh_q    [n_r, nH, 11] fp16  the hybrid's direct quantile heads
        ln_sigma [n_r]   fp32   ln sigma_hat_t
        cols    [n_r]    int32  panel column of each stock
    stock rows of all dates are concatenated; ptr [R + 1] gives each date's slice. meta.json records the run,
    fold, checkpoint sha256, code hash, horizons, d and sector names.

LEAKAGE RULE (spec Q4.2): a fold's cache comes from that fold's own trunk (trained on its training years only);
never a trunk trained on later years. Vault rows (decision dates >= 2026-01-01) are never embedded.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from marketcast.util import code_hash, get_logger

log = get_logger("train.cache")


def processed_states(model, b) -> torch.Tensor:
    """[N_total, d] node states after the noise-free processor pass, exactly as MarketCast.horizon computes them."""
    h0 = model.encode(b)
    h = h0.unsqueeze(0) if h0.dim() == 2 else h0[:1]
    f = torch.cat([b.f_fut[0], b.f_fut.new_tensor([1.0 / model.cfg.max_steps])])
    h = h + model.forcing(f).to(h.dtype)
    c = model.noise(torch.zeros(1, model.cfg.noise_dim, device=h.device, dtype=h.dtype))
    return model.processor(h, c, b.node_type, b.edges)[0]


@torch.no_grad()
def embed_date(model, b, o_sec: int, n_sec: int) -> dict:
    h = processed_states(model, b)
    n = b.n_stock
    out = {"stock": h[:n].float().cpu().numpy(), "sector": h[o_sec:o_sec + n_sec].float().cpu().numpy(),
           "market": h[b.market_idx].float().cpu().numpy(), "ln_sigma": b.ln_sigma.float().cpu().numpy()}
    if getattr(model, "hheads", None) is not None:
        hh = model.hheads(h[:n], b.ln_sigma)
        out["hh_s"] = hh["s"].float().cpu().numpy()
        out["hh_q"] = np.stack([hh["q"][hz].float().cpu().numpy() for hz in model.hheads.horizons], axis=1)
    return out


def write_cache(per_row: list[dict], out_dir: Path, meta: dict) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = np.array([p["row"] for p in per_row], dtype=np.int64)
    ptr = np.concatenate([[0], np.cumsum([len(p["cols"]) for p in per_row])]).astype(np.int64)
    cat = lambda k, dt: np.concatenate([p[k] for p in per_row]).astype(dt)            # noqa: E731
    np.save(out_dir / "rows.npy", rows)
    np.save(out_dir / "ptr.npy", ptr)
    np.save(out_dir / "cols.npy", cat("cols", np.int32))
    np.save(out_dir / "stock.npy", cat("stock", np.float16))
    np.save(out_dir / "ln_sigma.npy", cat("ln_sigma", np.float32))
    np.save(out_dir / "sector.npy", np.stack([p["sector"] for p in per_row]).astype(np.float16))
    np.save(out_dir / "market.npy", np.stack([p["market"] for p in per_row]).astype(np.float16))
    if "hh_s" in per_row[0]:
        np.save(out_dir / "hh_s.npy", cat("hh_s", np.float32))
        np.save(out_dir / "hh_q.npy", cat("hh_q", np.float16))
    (out_dir / "meta.json").write_text(json.dumps({**meta, "n_rows": int(len(rows)), "n_cells": int(ptr[-1])}, indent=1), encoding="utf-8")
    return out_dir


class EmbCache:
    """Memory-mapped reader: `at(row)` -> dict of one date's arrays; `rows` = the cached decision rows."""

    def __init__(self, path: str | Path):
        p = Path(path)
        if not (p / "meta.json").exists():
            from marketcast.train.logging import RUNS

            p = RUNS / str(path) / "emb"
        self.dir = p
        self.meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
        ld = lambda k: np.load(p / f"{k}.npy", mmap_mode="r") if (p / f"{k}.npy").exists() else None   # noqa: E731
        self.rows, self.ptr, self.cols = np.load(p / "rows.npy"), np.load(p / "ptr.npy"), ld("cols")
        self.stock, self.sector, self.market = ld("stock"), ld("sector"), ld("market")
        self.hh_s, self.hh_q, self.ln_sigma = ld("hh_s"), ld("hh_q"), ld("ln_sigma")
        self._pos = {int(r): i for i, r in enumerate(self.rows)}

    def has(self, row: int) -> bool:
        return int(row) in self._pos

    def at(self, row: int) -> dict:
        i = self._pos[int(row)]
        a, b = int(self.ptr[i]), int(self.ptr[i + 1])
        out = {"row": int(row), "cols": np.asarray(self.cols[a:b]), "stock": np.asarray(self.stock[a:b], dtype=np.float32),
               "sector": np.asarray(self.sector[i], dtype=np.float32), "market": np.asarray(self.market[i], dtype=np.float32),
               "ln_sigma": np.asarray(self.ln_sigma[a:b])}
        if self.hh_s is not None:
            out["hh_s"] = np.asarray(self.hh_s[a:b])
            out["hh_q"] = np.asarray(self.hh_q[a:b], dtype=np.float32)
        return out


def _file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_run(run: str, device: str = "auto", max_rows: int | None = None, out: str | None = None, extend_to: str | None = None) -> Path:
    from marketcast.eval.folds import VAULT_START, split_rows
    from marketcast.eval.score import load_run
    from marketcast.train.data_loader import Store
    from marketcast.train.logging import RUNS

    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
    model, ck = load_run(run, dev)
    run_dir = RUNS / run
    cfg_json = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    fold = cfg_json["fold"]
    store = Store(fold)
    fab = store.fabric
    dates = store.dates
    hist = int(model.cfg.hist_len)
    vault_row = int(dates.searchsorted(VAULT_START, "left"))
    # the rows this fold can ever use: its first training date to the end of its long test year (h > 63 layout)
    s_short, s_long = split_rows(fold, dates, horizon=20), split_rows(fold, dates, horizon=252)
    lo = max(hist, int(s_short.train.min()))
    hi = max([int(x.max()) for x in (s_short.test, s_long.test, s_short.val) if len(x)])
    rows = np.arange(lo, min(hi + 1, vault_row, len(dates) - 1))
    old = None
    if extend_to is not None:
        # append later rows (still before the vault) to an existing cache of the SAME trunk: a frozen fold model can
        # then be scored on years after its own test year (fresh out-of-sample data, D-47) or used as a final model
        old = EmbCache(run_dir / "emb")                    # write the extended cache to --out first, then swap
        end = min(int(dates.searchsorted(pd.Timestamp(extend_to), "right")), vault_row, len(dates) - 1)
        rows = np.arange(int(old.rows.max()) + 1, end)
    if max_rows:
        rows = rows[-max_rows:]
    log.info("cache %s (fold %s) on %s: %d rows", run, fold, dev, len(rows))
    per_row, t0 = [], time.time()
    for i, r in enumerate(rows):
        cols = store.stock_cols(int(r), train=False)
        if len(cols) < 10:
            continue
        b = store.make(int(r), train=False, k_steps=1, with_state=False, long_ctx=bool(model.cfg.long_context)).to(dev)
        e = embed_date(model, b, o_sec=b.n_stock + fab.n_ind, n_sec=fab.n_sec)
        e["row"], e["cols"] = int(r), np.asarray(b.meta["cols"], dtype=np.int32)
        per_row.append(e)
        if (i + 1) % 100 == 0 or i + 1 == len(rows):
            log.info("embedded %d/%d rows, %.2f s/row", i + 1, len(rows), (time.time() - t0) / (i + 1))
    ckpt = run_dir / "ckpt_best.pt"
    meta = {"run": run, "fold": fold, "checkpoint": ckpt.name, "checkpoint_sha256": _file_sha(ckpt) if ckpt.exists() else None,
            "code_hash": code_hash(), "horizons": list(getattr(model.hheads, "horizons", ())) if getattr(model, "hheads", None) else [],
            "d": int(model.cfg.d), "n_sec": int(fab.n_sec), "sectors": list(fab.tree["sectors"]),
            "seconds_per_row": round((time.time() - t0) / max(len(per_row), 1), 3), "device": str(dev),
            "first_date": str(dates[rows[0]].date()) if len(rows) else None, "last_date": str(dates[rows[-1]].date()) if len(rows) else None}
    if old is not None:
        if old.meta.get("checkpoint_sha256") != meta["checkpoint_sha256"]:
            raise ValueError("the existing cache was written by a different checkpoint; rebuild it instead of extending")
        prev = [{**old.at(int(r)), "row": int(r)} for r in old.rows]
        for e in prev:                                      # EmbCache.at returns float32 views; cast back on write
            e["cols"] = np.asarray(e["cols"], dtype=np.int32)
        meta["first_date"] = old.meta.get("first_date")
        meta["extended"] = {"from": str(dates[int(rows[0])].date()) if len(rows) else None, "previous_last_date": old.meta.get("last_date")}
        per_row = prev + per_row
    p = write_cache(per_row, Path(out) if out else run_dir / "emb", meta)
    log.info("cache written to %s (%d rows, %.1f min)", p, len(per_row), (time.time() - t0) / 60)
    return p


def main(run: str, device: str = "auto", max_rows: int | None = None, out: str | None = None, extend_to: str | None = None) -> int:
    cache_run(run, device, max_rows, out, extend_to)
    return 0
