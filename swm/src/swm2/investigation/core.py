"""Reasoning cores: evidence tokens (never changed) + working slots -> refined slots, in a variable number of passes, with an explicit carry.

hrm       the unmodified upstream HRM-Text class on [slots, evidence]; its high state starts at the input plus the carry
gated     slow state H and fast state L over the slots only; both read the evidence anew in every pass and are written through learned gates
flat      the same blocks once through, no recurrence (as many different blocks as the recurrent core has)
untied    as deep as the recurrent core with ``depth`` passes, but every pass has weights of its own
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import upstream as U


def norm(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


class Block(nn.Module):
    """Pre-normalised gated attention and SwiGLU, sizes as in HRM-Text. Queries from the state, keys and values from the state and a context."""

    def __init__(self, d, heads, expansion=4):
        super().__init__()
        self.h, self.hd = heads, d // heads
        m = int(math.ceil(expansion * d * 2 / 3 / 64) * 64)
        self.gq, self.kv, self.o = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, 2 * m, bias=False), nn.Linear(m, d, bias=False)
        for l in (self.gq, self.kv, self.o, self.up, self.down):
            nn.init.trunc_normal_(l.weight, std=1 / math.sqrt(l.in_features), a=-3, b=3)

    def forward(self, x, ctx=None, mask=None):
        a = norm(x)
        c = a if ctx is None else torch.cat([a, ctx], 1)
        B, n, d = x.shape
        sp = lambda t: t.reshape(B, -1, self.h, self.hd).transpose(1, 2)
        g, q = self.gq(a).chunk(2, -1)
        k, v = self.kv(c).chunk(2, -1)
        r = U.attend(sp(q), sp(k), sp(v), mask).transpose(1, 2).reshape(B, n, d)
        x = x + self.o(torch.sigmoid(g) * r)
        g, u = self.up(norm(x)).chunk(2, -1)
        return x + self.down(F.silu(g) * u)


class Gate(nn.Module):
    """next = normalise(state + g * change), g from both. Starts almost closed on the old state so that depth is stable."""

    def __init__(self, d):
        super().__init__()
        self.g = nn.Linear(2 * d, d)
        nn.init.zeros_(self.g.weight)
        nn.init.constant_(self.g.bias, 1.0)

    def forward(self, s, new):
        c = new - s
        return norm(s + torch.sigmoid(self.g(torch.cat([norm(s), norm(c)], -1))) * c)


class Core(nn.Module):
    def __init__(self, kind, d, blocks, depth, low=2, heads=None):
        super().__init__()
        self.kind, self.d, self.depth, self.low = kind, d, depth, low
        heads = heads or max(1, d // 64)
        if kind == "hrm":
            M = U.hrm()["hrm_nocarry_bp_warmup"].HierarchicalReasoningModel
            self.net = M(dict(max_seq_len=4096, n_layers=blocks, half_layers=True, hidden_size=d, num_heads=heads, expansion=4, init_type="lecun_normal", norm_type="pre", norm_eps=1e-6,
                              pos_emb_type="none", H_cycles=depth, L_cycles=low))
        elif kind == "gated":
            self.H, self.L = nn.ModuleList(Block(d, heads) for _ in range(blocks // 2)), nn.ModuleList(Block(d, heads) for _ in range(blocks // 2))
            self.gh, self.gl = Gate(d), Gate(d)
            self.l0 = nn.Parameter(torch.randn(d) * 0.5)
        elif kind in ("flat", "untied"):
            self.net = nn.ModuleList(Block(d, heads) for _ in range(blocks if kind == "flat" else blocks // 2 * depth * (low + 1)))
        else:
            raise ValueError(kind)
        self.carry = nn.Linear(d, d, bias=False)                                             # how much of the state of the previous decision enters
        nn.init.zeros_(self.carry.weight)

    def forward(self, S, E, mask, depth=None, carry=None, every=False, tamper=None, bp=None):
        """S [B,s,d] slots, E [B,n,d] evidence, mask [B,n] True = present. Returns (slots, states after each pass).
        ``tamper``: function (pass number, state) -> state, for interventions on the computation itself.
        ``bp`` (hrm): how many of the last module calls carry gradients, as in the upstream training recipe; None = all."""
        depth = depth or self.depth
        s, B = S.shape[1], S.shape[0]
        if carry is not None:
            S = S + self.carry(carry)
        full = torch.cat([torch.ones(B, s, dtype=torch.bool), mask], 1)[:, None, None]
        E, out = norm(E), []
        tam = tamper or (lambda i, x: x)
        if self.kind == "hrm":
            n = self.net
            keep, n.H_cycles = n.H_cycles, 1 if (every or tamper) else depth
            try:
                with U.reading(full):
                    if not (every or tamper):
                        z = n(None, torch.cat([S, E], 1), bp_steps=bp or 10 ** 6)[1]          # upstream forward
                    else:                                                                    # the same computation cycle by cycle, to look at or change the state in between
                        z, l = torch.cat([S, E], 1), n.zL_init
                        for i in range(depth):
                            for _ in range(self.low):
                                l = n.L_level(l, z)
                            z = tam(i, n.H_level(z, l))
                            out.append(z[:, :s])
            finally:
                n.H_cycles = keep
            return norm(z[:, :s]), out
        if self.kind == "gated":
            H, L = S, self.l0.expand_as(S)
            for i in range(depth):
                for _ in range(self.low):
                    x = L + H
                    for b in self.L:
                        x = b(x, E, full)
                    L = self.gl(L, x)
                x = H + L
                for b in self.H:
                    x = b(x, E, full)
                H = tam(i, self.gh(H, x))
                out.append(H)
            return norm(H), out
        x = torch.cat([S, E], 1)
        for b in self.net:
            x = b(x, None, full)
        return norm(x[:, :s]), out
