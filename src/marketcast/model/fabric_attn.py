"""L4  Edge attention with the significance prior (04 §L4).

For one edge set (src -> dst), per head h and relation r (e.g. the tree level):

    score_ij = q_i . k_j / sqrt(d_head)  +  lambda_{r,h} * log w_j  +  b_{r,h}  +  sum_f u_{r,f,h} * feat_ij,f
    alpha_ij = softmax over the senders j of receiver i
    hub cap  : for receivers with >= 3 senders, alpha <- min(alpha, 0.5), then renormalise once
    out_i    = W_o  sum_j alpha_ij * LayerNorm(v_j)

* log w_j is the sender's significance (traded-value share inside the parent) and enters as an additive
  prior, so with zero learned attention a parent simply takes the significance-weighted mean of its children.
* feat_ij is either one scalar per edge [E] (the shrunk correlation on `corr` edges, 0 elsewhere) or, with D-38
  edge features, a row [E, F_e] whose column 0 is that same scalar (graph/dependence.py). The weight u is
  [n_rel, n_edge_feat, heads], zero-initialised. With n_edge_feat = 1 (the default) it keeps the pre-D-38 layout
  [n_rel, heads], so default models have identical parameter shapes, state dicts and optimizer state (resuming an
  old run's AdamW moments needs that). A wider layer's load hook puts an old [n_rel, heads] u into column 0 and
  zero-pads a narrower 3-D u, so old checkpoints warm-start a model with edge features unchanged.
* Receivers with no senders get a zero message (their state passes through unchanged).

Implemented with plain index operations on an edge list (no PyTorch Geometric): tensors are [S, N, d] where
S = number of noise scenarios; the edge list is shared across scenarios.
"""
from __future__ import annotations

import math

import torch
from torch import nn

HUB_CAP, HUB_MIN_SENDERS = 0.5, 3


def scatter_softmax(score: torch.Tensor, dst: torch.Tensor, n: int) -> torch.Tensor:
    """Softmax of score [S, E, H] within groups of equal dst [E] (n receivers). float32 inside for stability."""
    score = score.float()
    idx = dst.view(1, -1, 1).expand_as(score)
    mx = score.new_full((score.shape[0], n, score.shape[2]), float("-inf")).scatter_reduce(1, idx, score, "amax", include_self=True)
    ex = (score - mx.gather(1, idx)).exp()
    den = score.new_zeros((score.shape[0], n, score.shape[2])).scatter_add(1, idx, ex)
    return ex / den.gather(1, idx).clamp_min(1e-20)


def _upgrade_feat(module: "EdgeAttention", state_dict: dict, prefix: str, *args) -> None:
    """load_state_dict pre-hook for the edge-feature weight. Into a wide layer (3-D weight): an old [n_rel, heads]
    weight becomes column 0 and a 3-D weight with fewer feature columns is zero-padded. Into a default layer (2-D
    weight): a [n_rel, 1, heads] weight is squeezed. Anything else is left for the normal shape check."""
    key = prefix + "feat"
    w = state_dict.get(key)
    if not torch.is_tensor(w):
        return
    if module.feat.dim() == 2:
        if w.dim() == 3 and w.shape[1] == 1:
            state_dict[key] = w[:, 0]
        return
    r, f, h = module.feat.shape
    if w.dim() == 2 and tuple(w.shape) == (r, h):
        w = w.unsqueeze(1)
    if w.dim() == 3 and w.shape[0] == r and w.shape[2] == h and w.shape[1] < f:
        w = torch.cat([w, w.new_zeros(r, f - w.shape[1], h)], dim=1)
    state_dict[key] = w


class EdgeAttention(nn.Module):
    def __init__(self, d: int, n_heads: int = 8, n_rel: int = 1, lambda_init: float = 0.5, hub_cap: bool = True,
                 n_edge_feat: int = 1):
        super().__init__()
        if d % n_heads:
            raise ValueError("d must be divisible by n_heads")
        if n_edge_feat < 1:
            raise ValueError("n_edge_feat must be >= 1")
        self.d, self.h, self.dh, self.hub_cap, self.n_edge_feat = d, n_heads, d // n_heads, hub_cap, n_edge_feat
        self.q, self.k, self.v = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d)
        self.msg_norm = nn.LayerNorm(d)
        self.lam = nn.Parameter(torch.full((n_rel, n_heads), float(lambda_init)))    # significance prior strength
        self.bias = nn.Parameter(torch.zeros(n_rel, n_heads))
        shape = (n_rel, n_heads) if n_edge_feat == 1 else (n_rel, n_edge_feat, n_heads)   # 1: the pre-D-38 layout
        self.feat = nn.Parameter(torch.zeros(*shape))                                # weights on the edge features (col 0 = old scalar)
        nn.init.zeros_(self.o.weight)        # every pass starts as the identity (residual branch = 0)
        nn.init.zeros_(self.o.bias)
        self.register_load_state_dict_pre_hook(_upgrade_feat)

    def feat_term(self, feat: torch.Tensor, rel: int) -> torch.Tensor:
        """Edge-feature part of the score, [E, heads], in float32. A 1-D feat takes exactly the pre-D-38 path."""
        ft = feat.float()
        if ft.dim() == 1:
            w0 = self.feat[rel] if self.feat.dim() == 2 else self.feat[rel, 0]
            return w0.float() * ft.unsqueeze(-1)
        if ft.dim() != 2 or ft.shape[1] > self.n_edge_feat:
            raise ValueError(f"edge feat has shape {tuple(feat.shape)}; this layer takes [E] or [E, <= {self.n_edge_feat}]")
        w = self.feat[rel].unsqueeze(0) if self.feat.dim() == 2 else self.feat[rel]          # [F, heads]
        # broadcast-multiply-sum, not a matmul: autocast would run a matmul in bf16
        return (ft.unsqueeze(-1) * w[: ft.shape[1]].float().unsqueeze(0)).sum(1)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, log_w: torch.Tensor, feat: torch.Tensor,
                rel: int = 0, return_alpha: bool = False):
        """h [S, N, d] (already normalised by the caller); src/dst [E] long; log_w [E]; feat [E] or [E, F_e].
        Returns [S, N, d]."""
        s, n, _ = h.shape
        if src.numel() == 0:
            out = torch.zeros_like(h)
            return (out, None) if return_alpha else out
        e = src.numel()
        q = self.q(h)[:, dst].view(s, e, self.h, self.dh)
        k = self.k(h)[:, src].view(s, e, self.h, self.dh)
        v = self.msg_norm(self.v(h))[:, src].view(s, e, self.h, self.dh)
        score = (q * k).sum(-1).float() / math.sqrt(self.dh)
        score = score + (self.lam[rel].float() * log_w.float().unsqueeze(-1) + self.bias[rel].float()
                         + self.feat_term(feat, rel)).unsqueeze(0)
        alpha = scatter_softmax(score, dst, n)                                       # [S, E, H]
        if self.hub_cap:
            deg = torch.bincount(dst, minlength=n)
            capped = torch.where((deg[dst] >= HUB_MIN_SENDERS).view(1, -1, 1), alpha.clamp(max=HUB_CAP), alpha)
            idx = dst.view(1, -1, 1).expand_as(capped)
            den = capped.new_zeros((s, n, self.h)).scatter_add(1, idx, capped)
            alpha = capped / den.gather(1, idx).clamp_min(1e-20)
        msg = (alpha.to(v.dtype).unsqueeze(-1) * v).reshape(s, e, self.d)
        agg = h.new_zeros((s, n, self.d)).index_add_(1, dst, msg)
        out = self.o(agg)
        return (out, alpha) if return_alpha else out
