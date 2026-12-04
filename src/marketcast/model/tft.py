"""B6  Temporal Fusion Transformer benchmark (Lim et al. 2021, "Temporal Fusion Transformers for interpretable
multi-horizon time series forecasting"), written in plain PyTorch (no pytorch-forecasting / Lightning, D-23).

WHAT IT IS FOR (decision D-36)
    A strong PER-STOCK benchmark: it reads each stock's own history with the TFT machinery and forecasts the
    1 / 5 / 20-day scaled return as 11 quantiles plus the variance level, exactly the outputs of LightGBM (B5).
    It has NO graph and no joint model: stocks are independent series sharing weights. If it beats B5 and
    MarketCast's marginals on identical cells, its winning parts (variable selection, static enrichment) are
    candidates for MarketCast's encoder (one at a time, each kept only if it helps).

INPUTS for stock i on decision date t (all from the same Batch MarketCast uses; nothing after t)
    past observed (t-59..t)  53 normalised stock channels, a valid-day flag, the calendar forcings, and the
                             16 global nodes (each node = one variable of F_g channels), shared by every stock
    known future (t+1..t+20) the calendar forcings of the target days and the step index k / 20
    static                   industry and sector (embeddings, from the fabric tree), ln sigma_hat_t, log
                             liquidity weight, share of valid days in the window

ARCHITECTURE (paper section 4, sizes for d = 64)
    variable selection networks (VSN) on static, past and future inputs: each variable is embedded to d, a GRN
        over all embeddings (with the static context c_s) gives softmax weights, each variable passes its own
        GRN, the output is the weighted sum. The weights say which inputs the forecast used.
    static covariate encoders: 4 GRNs -> c_s (selection), c_e (enrichment), c_h, c_c (LSTM initial state)
    sequence-to-sequence LSTM: encoder over the 60 past steps, decoder over the 20 future steps, gated skip
    static enrichment GRN (context c_e), then interpretable multi-head attention (heads share the value
        projection, attention averaged over heads), causal, queries at the future steps, masked invalid days
    position-wise GRN + gated skip to the LSTM output, read at future steps k = 1, 5, 20
    heads (per horizon h): 11 quantiles of Z_{t,h} = sum_{k<=h} ell_{t+k} / (sigma_hat_t sqrt h), monotone by
        construction (first quantile + cumulative softplus gaps, so they never cross); and the log-variance
        excess delta_h with s_h = 2 ln sigma_hat + ln h + delta_h (QLIKE, the Phase 3 quantity)

UNTRAINED = THE BASELINE: the quantile heads start at standard-normal quantiles and the variance heads at the
level-corrected EWMA (set by train/tft_loop.py from training dates), so training can only add skill and the
untrained copy is the yardstick (D-32 / D-35).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from scipy import stats
from torch import nn
from torch.nn import functional as F

QUANTILES = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99)     # same grid as B5
HORIZONS = (1, 5, 20)
HIST, FUT = 60, 20


@dataclass
class TFTConfig:
    f_stock: int
    f_global: int
    n_global: int
    f_forcing: int
    n_ind: int
    n_sec: int
    d: int = 64
    heads: int = 4
    dropout: float = 0.1
    # D-37 B6-long: horizons beyond the 20-step decoder (63 / 126 / 252), read from the LAST decoder step plus the
    # long-memory summary (targets/long_horizon.py) with their own heads. Empty = the original B6.
    long_horizons: list = field(default_factory=list)
    long_context: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- building blocks
class GLU(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin = nn.Linear(d_in, 2 * d_out)

    def forward(self, x):
        return F.glu(self.lin(x), dim=-1)


class GRN(nn.Module):
    """Gated residual network: LayerNorm(skip(a) + GLU(W1 ELU(W2 a + W3 c)))."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, d_ctx: int | None = None, dropout: float = 0.1):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.w2 = nn.Linear(d_in, d_hidden)
        self.w3 = nn.Linear(d_ctx, d_hidden, bias=False) if d_ctx else None
        self.w1 = nn.Linear(d_hidden, d_hidden)
        self.drop = nn.Dropout(dropout)
        self.gate = GLU(d_hidden, d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, a, c=None):
        h = self.w2(a)
        if self.w3 is not None and c is not None:
            h = h + self.w3(c)
        h = self.drop(self.w1(F.elu(h)))
        return self.norm(self.skip(a) + self.gate(h))


class VSN(nn.Module):
    """Variable selection network over V variables of given sizes (a variable may be a group of channels).
    x [..., sum(sizes)] -> (selected [..., d], weights [..., V]). Per-variable GRNs run as one batched einsum."""

    def __init__(self, sizes: list[int], d: int, d_ctx: int | None = None, dropout: float = 0.1):
        super().__init__()
        self.sizes, self.v, self.d = list(sizes), len(sizes), d
        self.embed = nn.ModuleList(nn.Linear(s, d) for s in sizes)
        self.select = GRN(self.v * d, d, self.v, d_ctx, dropout)
        # per-variable GRN (d -> d), weights stacked: [V, d, d]
        self.w2 = nn.Parameter(torch.randn(self.v, d, d) / math.sqrt(d))
        self.b2 = nn.Parameter(torch.zeros(self.v, d))
        self.w1 = nn.Parameter(torch.randn(self.v, d, d) / math.sqrt(d))
        self.b1 = nn.Parameter(torch.zeros(self.v, d))
        self.wg = nn.Parameter(torch.randn(self.v, d, 2 * d) / math.sqrt(d))
        self.bg = nn.Parameter(torch.zeros(self.v, 2 * d))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, c=None):
        parts = torch.split(x, self.sizes, dim=-1)
        e = torch.stack([emb(p) for emb, p in zip(self.embed, parts)], dim=-2)          # [..., V, d]
        w = torch.softmax(self.select(e.flatten(-2), c), dim=-1)                          # [..., V]
        h = F.elu(torch.einsum("...vd,vde->...ve", e, self.w2) + self.b2)
        h = self.drop(torch.einsum("...vd,vde->...ve", h, self.w1) + self.b1)
        g = F.glu(torch.einsum("...vd,vde->...ve", h, self.wg) + self.bg, dim=-1)
        h = self.norm(e + g)                                                              # per-variable GRN output
        return (h * w.unsqueeze(-1)).sum(-2), w


class InterpretableMHA(nn.Module):
    """Multi-head attention whose heads share the value projection; head outputs are averaged (paper eq. 14-16),
    so one attention pattern over time can be read off."""

    def __init__(self, d: int, heads: int, dropout: float = 0.1):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q = nn.Linear(d, heads * self.dk)
        self.k = nn.Linear(d, heads * self.dk)
        self.v = nn.Linear(d, self.dk)
        self.out = nn.Linear(self.dk, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, q_in, kv, mask):
        """q_in [B, Lq, d], kv [B, Lk, d], mask [B, Lq, Lk] bool (True = may attend) -> ([B, Lq, d], attn [B, Lq, Lk])."""
        b, lq, _ = q_in.shape
        q = self.q(q_in).view(b, lq, self.h, self.dk).transpose(1, 2)                     # [B, H, Lq, dk]
        k = self.k(kv).view(b, kv.shape[1], self.h, self.dk).transpose(1, 2)
        v = self.v(kv)                                                                    # [B, Lk, dk] shared
        s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
        s = s.float().masked_fill(~mask.unsqueeze(1), float("-inf"))
        a = torch.softmax(s, dim=-1).to(v.dtype).mean(1)                                  # [B, Lq, Lk]
        return self.out(self.drop(a @ v)), a


# --------------------------------------------------------------------------- the model
class TFT(nn.Module):
    def __init__(self, cfg: TFTConfig):
        super().__init__()
        self.cfg = cfg
        d, p = cfg.d, cfg.dropout
        self.n_past = cfg.f_stock + 1 + cfg.f_forcing                                     # channels + valid flag + forcings
        self.past_sizes = [1] * self.n_past + [cfg.f_global] * cfg.n_global
        self.fut_sizes = [1] * (cfg.f_forcing + 1)
        self.ind_emb = nn.Embedding(cfg.n_ind + 1, d)                                     # 0 = unknown
        self.sec_emb = nn.Embedding(cfg.n_sec + 1, d)
        self.static_cont = nn.ModuleList(nn.Linear(1, d) for _ in range(3))
        self.static_vsn = VSN([d] * 5, d, None, p)
        self.c_s, self.c_e, self.c_h, self.c_c = (GRN(d, d, d, None, p) for _ in range(4))
        self.past_vsn = VSN(self.past_sizes, d, d, p)
        self.fut_vsn = VSN(self.fut_sizes, d, d, p)
        self.enc = nn.LSTM(d, d, batch_first=True)
        self.dec = nn.LSTM(d, d, batch_first=True)
        self.lstm_gate, self.lstm_norm = GLU(d, d), nn.LayerNorm(d)
        self.enrich = GRN(d, d, d, d, p)
        self.attn = InterpretableMHA(d, cfg.heads, p)
        self.attn_gate, self.attn_norm = GLU(d, d), nn.LayerNorm(d)
        self.pos_grn = GRN(d, d, d, None, p)
        self.out_gate, self.out_norm = GLU(d, d), nn.LayerNorm(d)
        nq = len(QUANTILES)
        self.q_head = nn.ModuleList(nn.Linear(d, nq) for _ in HORIZONS)
        self.v_head = nn.ModuleList(nn.Linear(d, 1) for _ in HORIZONS)
        # untrained = baseline: standard-normal quantiles, variance at sigma_hat^2 * h (level set by the trainer)
        z = stats.norm.ppf(np.array(QUANTILES))
        gaps = np.log(np.expm1(np.diff(z)))                                               # softplus^-1 of the gaps
        for qh, vh in zip(self.q_head, self.v_head):
            nn.init.zeros_(qh.weight)
            with torch.no_grad():
                qh.bias.copy_(torch.tensor(np.concatenate([[z[0]], gaps]), dtype=torch.float32))
            nn.init.zeros_(vh.weight)
            nn.init.zeros_(vh.bias)
        self.register_buffer("ln_h", torch.tensor([math.log(h) for h in HORIZONS]), persistent=False)
        self.long_h = tuple(int(h) for h in cfg.long_horizons)
        if self.long_h:
            from marketcast.targets.long_horizon import N_LONG

            if cfg.long_context:
                self.long_in = nn.Sequential(nn.Linear(N_LONG, d), nn.GELU(), nn.Linear(d, d))
            self.lq_head = nn.ModuleList(nn.Linear(d, nq) for _ in self.long_h)
            self.lv_head = nn.ModuleList(nn.Linear(d, 1) for _ in self.long_h)
            for qh, vh in zip(self.lq_head, self.lv_head):
                nn.init.zeros_(qh.weight)
                with torch.no_grad():
                    qh.bias.copy_(torch.tensor(np.concatenate([[z[0]], gaps]), dtype=torch.float32))
                nn.init.zeros_(vh.weight)
                nn.init.zeros_(vh.bias)
            self.register_buffer("ln_hl", torch.tensor([math.log(h) for h in self.long_h]), persistent=False)

    # ------------------------------------------------------------------ inputs from a MarketCast Batch
    def static_inputs(self, b) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(industry id [N], sector id [N], continuous statics [N, 3]) from the fabric tree and the batch."""
        n = b.n_stock
        nt = b.node_type
        first_ind = int(torch.nonzero(nt == 1)[0]) if bool((nt == 1).any()) else n
        first_sec = int(torch.nonzero(nt == 2)[0]) if bool((nt == 2).any()) else n
        ind = torch.zeros(n, dtype=torch.long, device=nt.device)
        sec = torch.zeros(n, dtype=torch.long, device=nt.device)
        if "up0" in b.edges and "up0" in b.child_w:
            src, dst, _, _ = b.edges["up0"]
            k = b.child_w["up0"].numel()
            ind[src[:k]] = (dst[:k] - first_ind + 1).clamp(0, self.cfg.n_ind)
            if "up1" in b.edges and "up1" in b.child_w:
                s1, d1, _, _ = b.edges["up1"]
                k1 = b.child_w["up1"].numel()
                ind_to_sec = torch.zeros(self.cfg.n_ind + 1, dtype=torch.long, device=nt.device)
                ind_to_sec[(s1[:k1] - first_ind + 1).clamp(0, self.cfg.n_ind)] = (d1[:k1] - first_sec + 1).clamp(0, self.cfg.n_sec)
                sec = ind_to_sec[ind]
        w = b.targets.get("weight")
        lw = torch.log(w.clamp_min(1e-3)) if w is not None else torch.zeros(n, device=nt.device)
        cont = torch.stack([b.ln_sigma.float(), lw.float(), b.mask_s.float().mean(1)], dim=-1)
        return ind, sec, cont

    def forward(self, b) -> dict:
        n, t = b.x_s.shape[0], b.x_s.shape[1]
        ind, sec, cont = self.static_inputs(b)
        st = [self.ind_emb(ind), self.sec_emb(sec)] + [lin(cont[:, j: j + 1]) for j, lin in enumerate(self.static_cont)]
        s, s_w = self.static_vsn(torch.cat(st, dim=-1))                                   # [N, d]
        cs, ce, ch, cc = self.c_s(s), self.c_e(s), self.c_h(s), self.c_c(s)
        g = b.x_g.permute(1, 0, 2).reshape(t, -1)                                         # [T, G * F_g] (node-major)
        past = torch.cat([b.x_s * b.mask_s.unsqueeze(-1), b.mask_s.unsqueeze(-1).to(b.x_s.dtype),
                          b.f_hist.unsqueeze(0).expand(n, -1, -1).to(b.x_s.dtype),
                          g.unsqueeze(0).expand(n, -1, -1).to(b.x_s.dtype)], dim=-1)
        steps = torch.arange(1, FUT + 1, device=b.x_s.device, dtype=b.x_s.dtype).unsqueeze(-1) / FUT
        fut = torch.cat([b.f_fut.to(b.x_s.dtype), steps], dim=-1).unsqueeze(0).expand(n, -1, -1)
        xp, w_past = self.past_vsn(past, cs.unsqueeze(1).expand(-1, t, -1))
        xf, w_fut = self.fut_vsn(fut, cs.unsqueeze(1).expand(-1, FUT, -1))
        with torch.autocast(device_type=b.x_s.device.type, enabled=False):              # LSTMs in fp32 (no bf16 cuDNN path)
            hp, (hn, cn) = self.enc(xp.float(), (ch.float().unsqueeze(0), cc.float().unsqueeze(0)))
            hf, _ = self.dec(xf.float(), (hn, cn))
        seq_in = torch.cat([xp, xf], dim=1)
        seq = self.lstm_norm(seq_in + self.lstm_gate(torch.cat([hp, hf], dim=1).to(seq_in.dtype)))
        enr = self.enrich(seq, ce.unsqueeze(1).expand(-1, seq.shape[1], -1))
        L = t + FUT
        valid = torch.cat([b.mask_s, torch.ones(n, FUT, dtype=torch.bool, device=b.x_s.device)], dim=1)
        valid[:, t - 1] = True                                                            # "today" always visible
        causal = torch.ones(L, L, dtype=torch.bool, device=b.x_s.device).tril()[t:]       # queries = future steps
        mask = causal.unsqueeze(0) & valid.unsqueeze(1)                                   # [N, FUT, L]
        a_out, attn = self.attn(enr[:, t:], enr, mask)
        y = self.attn_norm(enr[:, t:] + self.attn_gate(a_out))
        y = self.out_norm(seq[:, t:] + self.out_gate(self.pos_grn(y)))                    # [N, FUT, d]
        qs, deltas = {}, []
        for j, h in enumerate(HORIZONS):
            r = self.q_head[j](y[:, h - 1].float())
            qs[h] = torch.cat([r[:, :1], r[:, :1] + torch.cumsum(F.softplus(r[:, 1:]), dim=-1)], dim=-1)   # monotone [N, Q]
            deltas.append(self.v_head[j](y[:, h - 1].float()).squeeze(-1))
        delta = torch.stack(deltas, dim=-1)                                               # [N, 3]
        s_var = 2.0 * b.ln_sigma.float().unsqueeze(-1) + self.ln_h + delta
        out = {"q": qs, "s": s_var, "w_past": w_past.detach(), "w_static": s_w.detach(), "w_fut": w_fut.detach(),
               "attn": attn.detach()}
        if self.long_h:                                                                   # D-37 B6-long
            yl = y[:, -1].float()
            if self.cfg.long_context:
                if getattr(b, "x_long", None) is None:
                    raise ValueError("B6-long with long_context needs batch.x_long")
                yl = yl + self.long_in(b.x_long.float())
            dl = []
            for j, h in enumerate(self.long_h):
                r = self.lq_head[j](yl)
                qs[h] = torch.cat([r[:, :1], r[:, :1] + torch.cumsum(F.softplus(r[:, 1:]), dim=-1)], dim=-1)
                dl.append(self.lv_head[j](yl).squeeze(-1))
            out["s_long"] = 2.0 * b.ln_sigma.float().unsqueeze(-1) + self.ln_hl + torch.stack(dl, dim=-1)
        return out

    def past_variable_names(self, stock_channels: list[str], forcing_names: list[str] | None = None,
                            global_names: list[str] | None = None) -> list[str]:
        fn = forcing_names or [f"forcing_{i}" for i in range(self.cfg.f_forcing)]
        gn = global_names or [f"global_{i}" for i in range(self.cfg.n_global)]
        return list(stock_channels) + ["valid_day"] + list(fn) + list(gn)


# --------------------------------------------------------------------------- loss
def _tau_weights() -> np.ndarray:
    """Share of probability each quantile level covers (midpoint rule on [0, 1]); sums to 1."""
    t = np.array(QUANTILES)
    edges = np.concatenate([[0.0], (t[1:] + t[:-1]) / 2, [1.0]])
    return np.diff(edges)


TAU_WEIGHTS = _tau_weights()


def pinball(q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Multi-quantile (pinball) loss: q [N, Q], y [N] -> [N].
    CRPS = 2 x the integral of the pinball loss over all levels in (0, 1). The grid is denser in the tails, so a
    plain mean would over-weight them (0.32 instead of 0.56 for a correct N(0, 1) forecast); each level is
    weighted by the probability it covers (TAU_WEIGHTS), so 2 x the weighted sum approximates the CRPS and the
    number is comparable with MarketCast's. Any positive weights keep each true quantile as the minimiser."""
    tau = torch.tensor(QUANTILES, device=q.device, dtype=q.dtype)
    w = torch.tensor(TAU_WEIGHTS, device=q.device, dtype=q.dtype)
    e = y.unsqueeze(-1) - q
    return 2.0 * (torch.maximum(tau * e, (tau - 1.0) * e) * w).sum(-1)


def tft_loss(out: dict, tg: dict, w_qlike: float = 1.0) -> tuple[torch.Tensor, dict]:
    """Pinball on Z_{t,h} (h = 1, 5, 20; a horizon counts only if every day of it is a valid target) + w_qlike x
    QLIKE on the realized variance. Both weighted like MarketCast's loss (liquidity weight, mean 1)."""
    from marketcast.train import losses as LS

    z, m, w = tg["z"], tg["mask"], tg["weight"]                                          # [K, N]
    parts, loss = {}, 0.0
    for h in HORIZONS:
        if z.shape[0] < h:
            continue
        ok = m[:h].all(0)
        y = torch.nan_to_num(z[:h]).sum(0) / math.sqrt(h)
        l_h = LS.masked_weighted_mean(pinball(out["q"][h].float(), y.float()), ok, w)
        parts[f"pinball_h{h}"] = l_h.detach()
        loss = loss + l_h / len(HORIZONS)
    l_q, q_parts = LS.det_loss({"s": out["s"].unsqueeze(0), "trend": None}, tg, w_trend=0.0)
    parts.update(q_parts)
    loss = loss + w_qlike * l_q
    if "s_long" in out and "zL" in tg:                                                    # D-37 B6-long
        long_h = [h for h in out["q"] if h not in HORIZONS]
        for j, h in enumerate(long_h):
            wh = LS.horizon_weight(h)
            m = tg["maskL"][:, j]
            if bool(m.any()):
                pb = LS.masked_weighted_mean(pinball(out["q"][h].float(), torch.nan_to_num(tg["zL"][:, j]).float()), m, w)
                parts[f"pinball_h{h}"] = pb.detach()
                loss = loss + wh * pb
            mr = tg["rvL_mask"][:, j]
            if bool(mr.any()):
                s = out["s_long"][:, j].float()
                rv = torch.nan_to_num(tg["rvL"][:, j], nan=1.0)
                ratio = rv * torch.exp(-s)
                parts[f"qlike_h{h}"] = LS.masked_weighted_mean(ratio - torch.log(ratio.clamp_min(1e-12)) - 1.0, mr, w).detach()
                loss = loss + wh * w_qlike * LS.masked_weighted_mean(LS.qlike_logvar(s, rv), mr, w)
    return loss, parts
