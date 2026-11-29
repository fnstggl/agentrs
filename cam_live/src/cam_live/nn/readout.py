"""cam_live.nn.readout — a candidate-conditioned read of the experience window (EU).

Why. The experiential core summarises the window into one belief ``b`` that is the same for every candidate, and the
decision latent ``z = trunk(b, e_a, e_g)`` mixes the candidate in only afterwards. "What happened the last times I
did something like *this*" is then a membership query through a pooled vector: on CAM's real stores the
consequences that depend on the history (a write inside a refusal's retry window is refused again; an identical
action repeats an identical result) were not learned (EU, ``docs/EU.md``), and CT's diagnostic action-conditioned
read ranked repeats better than ``b`` (AUROC 0.71 vs 0.58, ``docs/CT.md`` §4.3 h5).

What. Multi-head attention from each candidate to the window's items:

    logit_{h,a,j} = s_h cos(c_a, c_j) + <W_q^h e_a, W_k^h h_j> / sqrt(d_h) + u_h(dt_j)
    read_{h,a}    = sum_j softmax_j(logit_{h,a,.}) (W_v^h RMSNorm(h_j) + W_x^h RMSNorm(x_j) + W_t^h phi(dt_j))
    r_a           = W_o [read_{1..H,a}, lse_{1..H,a} / 8, max_j cos(c_a, c_j)]

``c`` is the tokenizer's content channel (the fixed semantic projection, unit RMS) of the candidate's rendered action
and of each item, so two renderings of the same action match from the first step (cosine 1) without anything
learned; ``h_j`` is the core's output at item j (gradients reach the core); ``x_j`` the item's input token (kind,
value channel - e.g. ``action.ok`` - and content); ``dt_j`` = decision time - item time through the core's
elapsed-time basis ``phi`` (``nn.core.elapsed_features``), so retry windows and recency can be read; ``lse`` =
logsumexp of the logits over the window is a soft log-count of matching items ("how often did I do this recently").
Nothing names a task, a tool or a metric. Padded positions are masked; an empty window reads zeros.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as Fn
from torch import Tensor, nn

from .core import N_TIME_FEATS, RMSNorm, elapsed_features


class ActionHistoryReadout(nn.Module):
    """``forward(c_a [B, N, D], e_a [B, N, D], c [B, T, D], h [B, T, D], x [B, T, D], pad [B, T], dt [B, T]) -> r_a
    [B, N, D]`` (float32). ``sim_init`` sets the initial weight of the content similarity in every head's logits
    (cosines in [-1, 1]; 8 makes an identical rendering ~e^8 times more attended than an unrelated item)."""

    def __init__(self, d: int, n_heads: int = 8, d_head: int = 64, sim_init: float = 8.0,
                 learned_init_std: float = 0.002):
        super().__init__()
        self.d, self.nh, self.dh = int(d), int(n_heads), int(d_head)
        inner = self.nh * self.dh
        self.nq, self.nk, self.nv, self.nx = RMSNorm(d), RMSNorm(d), RMSNorm(d), RMSNorm(d)
        self.q = nn.Linear(d, inner, bias=False)
        self.k = nn.Linear(d, inner, bias=False)
        nn.init.normal_(self.q.weight, std=learned_init_std)          # the learned match starts near zero
        nn.init.normal_(self.k.weight, std=learned_init_std)
        self.sim_scale = nn.Parameter(torch.full((self.nh,), float(sim_init)))
        self.time_bias = nn.Linear(N_TIME_FEATS, self.nh, bias=False)
        nn.init.zeros_(self.time_bias.weight)
        self.v_h = nn.Linear(d, inner, bias=False)
        self.v_x = nn.Linear(d, inner, bias=False)
        self.v_t = nn.Linear(N_TIME_FEATS, inner, bias=False)
        for lin in (self.v_h, self.v_x):
            nn.init.normal_(lin.weight, std=1.0 / math.sqrt(d))
        nn.init.normal_(self.v_t.weight, std=1.0 / math.sqrt(N_TIME_FEATS))
        self.out = nn.Linear(inner + self.nh + 1, d)
        nn.init.normal_(self.out.weight, std=1.0 / math.sqrt(inner))
        nn.init.zeros_(self.out.bias)

    def logits(self, c_a: Tensor, e_a: Tensor, c: Tensor, h: Tensor, pad: Tensor, tf: Tensor) -> Tensor:
        """([B, H, N, T] attention logits, padded items -inf; [B, N, T] content cosines)."""
        dt_ = self.out.weight.dtype
        B, N, D = e_a.shape
        T = h.shape[1]
        sim = torch.einsum("bnd,btd->bnt", c_a.to(dt_), c.to(dt_)) / float(D)                     # cosines
        q = self.q(self.nq(e_a.to(dt_))).view(B, N, self.nh, self.dh).transpose(1, 2)            # [B, H, N, dh]
        k = self.k(self.nk(h.to(dt_))).view(B, T, self.nh, self.dh).transpose(1, 2)              # [B, H, T, dh]
        att = self.sim_scale.view(1, -1, 1, 1) * sim.unsqueeze(1) + q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        att = att + self.time_bias(tf).permute(0, 2, 1).unsqueeze(2)                              # [B, H, 1, T]
        return att.masked_fill(~pad.bool()[:, None, None, :], float("-inf")), sim

    def forward(self, c_a: Tensor, e_a: Tensor, c: Tensor, h: Tensor, x: Tensor, pad: Tensor, dt: Tensor) -> Tensor:
        dt_ = self.out.weight.dtype
        B, N, _ = e_a.shape
        T = h.shape[1]
        if T == 0:
            return self.out(torch.cat([torch.zeros(B, N, self.nh * self.dh + self.nh, device=e_a.device, dtype=dt_),
                                       torch.full((B, N, 1), -1.0, device=e_a.device, dtype=dt_)], -1))
        tf = elapsed_features(dt).to(dt_)                                                         # [B, T, F]
        att, sim = self.logits(c_a, e_a, c, h, pad, tf)
        any_item = pad.bool().any(-1)                                                             # [B]
        att = att.masked_fill(~any_item[:, None, None, None], 0.0)    # empty window: finite (zeroed below)
        keep = any_item[:, None, None].to(dt_)
        w = torch.softmax(att, -1) * any_item[:, None, None, None].to(dt_)                       # [B, H, N, T]
        v = (self.v_h(self.nv(h.to(dt_))) + self.v_x(self.nx(x.to(dt_))) + self.v_t(tf))
        v = v.view(B, T, self.nh, self.dh).transpose(1, 2)                                        # [B, H, T, dh]
        read = (w @ v).transpose(1, 2).reshape(B, N, self.nh * self.dh)
        lse = torch.logsumexp(att, -1).transpose(1, 2) * keep / 8.0                               # [B, N, H]
        smax = sim.masked_fill(~pad.bool()[:, None, :], -1.0).amax(-1, keepdim=True)            # [B, N, 1]
        smax = smax * keep - (1.0 - keep)
        return self.out(torch.cat([read, lse, smax], -1))


def window_inputs(model: object, tokens: object, now: Tensor) -> dict:
    """The readout's view of a tokenized window: content channel ``c``, input tokens ``x``, pad mask and the elapsed
    time ``dt`` of every item before ``now`` [B] (float64 seconds). Requires ``TokenBatch.content`` (filled by
    ``CamLiveModel.tokenize``)."""
    c = getattr(tokens, "content", None)
    if c is None:
        raise ValueError("the token batch carries no content channel (CamLiveModel.tokenize fills TokenBatch.content)")
    dt = (now.to(torch.float64)[:, None] - tokens.time.to(torch.float64)).clamp_min(0.0)
    return {"c": c, "x": tokens.x, "pad": tokens.pad_mask, "dt": dt}


__all__ = ["ActionHistoryReadout", "window_inputs"]
