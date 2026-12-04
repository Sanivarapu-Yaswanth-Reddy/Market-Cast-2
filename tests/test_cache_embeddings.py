"""Q4.2 embedding cache (written before train/cache_embeddings.py).

The cache must hold EXACTLY the states the hybrid's direct heads read: the one noise-free processor pass of
MarketCast.horizon. Feeding the cached stock states back through the heads must reproduce model.horizon, and the
sector / market rows must be the processed sector and market nodes.
"""
from __future__ import annotations

import numpy as np
import torch

from marketcast.horizons import ALL
from synth import make_batch, tiny_config


def _hybrid():
    torch.manual_seed(0)
    cfg = tiny_config("gen")
    cfg.node_noise_dim, cfg.head_style, cfg.long_context, cfg.horizon_heads = 4, "scale", True, list(ALL)
    from marketcast.model.marketcast import MarketCast
    from marketcast.targets.long_horizon import N_LONG

    m = MarketCast(cfg).eval()
    with torch.no_grad():                                              # trained-looking heads, so the check is not trivial
        for p in m.hheads.parameters():
            p.add_(0.05 * torch.randn_like(p))
    b = make_batch()
    b.x_long = torch.randn(b.n_stock, N_LONG)
    return m, b


def test_cached_states_reproduce_the_direct_heads():
    from marketcast.train.cache_embeddings import embed_date

    m, b = _hybrid()
    n_ind, n_sec = 4, 2                                                # synth.make_batch defaults
    e = embed_date(m, b, o_sec=b.n_stock + n_ind, n_sec=n_sec)
    assert e["stock"].shape == (b.n_stock, m.cfg.d) and e["sector"].shape == (n_sec, m.cfg.d) and e["market"].shape == (m.cfg.d,)
    with torch.no_grad():
        ref = m.horizon(m.encode(b), b)
        again = m.hheads(torch.from_numpy(e["stock"].astype(np.float32)), b.ln_sigma)
    for j, h in enumerate(m.hheads.horizons):
        assert np.allclose(e["hh_q"][:, j], ref["q"][h].numpy(), atol=1e-5)
        assert np.allclose(again["q"][h].numpy(), ref["q"][h].numpy(), atol=1e-4)
    assert np.allclose(e["hh_s"], ref["s"].numpy(), atol=1e-5)


def test_sector_and_market_rows_are_the_processed_nodes():
    from marketcast.train.cache_embeddings import embed_date, processed_states

    m, b = _hybrid()
    e = embed_date(m, b, o_sec=b.n_stock + 4, n_sec=2)
    with torch.no_grad():
        h = processed_states(m, b)
    assert np.allclose(e["sector"], h[b.n_stock + 4: b.n_stock + 6].numpy(), atol=1e-6)
    assert np.allclose(e["market"], h[b.market_idx].numpy(), atol=1e-6)


def test_cache_roundtrip(tmp_path):
    from marketcast.train.cache_embeddings import EmbCache, write_cache

    rng = np.random.default_rng(0)
    per_row = []
    for r, n in ((100, 5), (101, 7)):
        per_row.append({"row": r, "cols": np.arange(n, dtype=np.int32) * 2,
                        "stock": rng.standard_normal((n, 8)).astype(np.float32), "sector": rng.standard_normal((3, 8)).astype(np.float32),
                        "market": rng.standard_normal(8).astype(np.float32), "hh_s": rng.standard_normal((n, 2)).astype(np.float32),
                        "hh_q": rng.standard_normal((n, 2, 11)).astype(np.float32), "ln_sigma": rng.standard_normal(n).astype(np.float32)})
    write_cache(per_row, tmp_path, {"run": "x", "horizons": [20, 63], "d": 8, "n_sec": 3})
    c = EmbCache(tmp_path)
    got = c.at(101)
    assert got["cols"].tolist() == (np.arange(7) * 2).tolist()
    assert np.allclose(got["stock"], per_row[1]["stock"], atol=2e-3)       # fp16 storage
    assert np.allclose(got["hh_s"], per_row[1]["hh_s"])                     # variance heads kept in fp32
    assert c.rows.tolist() == [100, 101] and c.meta["horizons"] == [20, 63]
