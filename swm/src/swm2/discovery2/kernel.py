"""A belief whose capacity grows with the evidence, and whose idea of "smooth" is itself revised by the evidence.

``limits.study`` shows what binds ``Basis``: neither better sensors nor four times the experiments help much. On its own evidence it leaves 30-40 % of slow or steep laws unexplained where a plain cubic leaves
10-15 %: the law must lie in the span of eight functions per pair that were fixed by practice. ``Kernel`` keeps these eight as the first guess and adds functions nobody fixed in advance: every measured
transition becomes a function of its own (Gaussian process) for pairs of nodes and for all nodes together.

    dy_i/dt = X_i c_i + sum_j g_ij(pair i,j) + h_i(all nodes);   c ~ N(0, V),  g_ij ~ GP(a k_pair),  h_i ~ GP(b k_all),   integrated exactly

Two levels of learning. Within a world: size and smoothness of the unforeseen part are chosen per channel by the probability of the evidence, among a few alternatives. Across worlds: practice teaches the
eight functions, where the alternatives lie, how likely each is beforehand, and the noise (through the whole prediction of the answers, not through the probability of the evidence).
"""
from __future__ import annotations

import math
import pickle

import torch
import torch.nn as nn

from . import nets as N
from .rec import art


class Kernel(N.Basis):
    def __init__(self, k=8, h=48, ways=8, joint=True, only=None, plain=False, **_):
        super().__init__(k, h)
        self.cfg = {"kind": "kernel", "k": k, "h": h, "ways": ways, "joint": joint, "only": only, "plain": plain}
        self.len = nn.Parameter(torch.tensor([0.0, 0.0, 1.0, 1.0, 1.5]))                       # log lengths for: receiver, sender, fast and slow memory of the sender, memory of the receiver
        self.kindv = nn.Parameter(torch.zeros(3))                                            # from another channel, from an actuator, from itself
        t = torch.tensor([[-9.0, -9.0, 0.0, 0.0], [-9.0, -9.0, 0.0, -3.0], [-3.0, -3.0, 0.0, 0.0], [-4.0, -4.0, 0.0, -3.0], [-4.0, -4.0, -1.0, -3.0], [-6.0, -6.0, 0.0, -5.0], [-5.0, -5.0, -1.0, -5.0], [-1.0, -1.0, 0.0, -1.0]])
        t = t[list(only)] if only else t[:ways]                                               # ablations: some of the alternatives only
        self.joint, self.ways = joint, len(t)
        ways = len(t)
        # the alternatives: log variance of the pair part and of the joint part, log length factor, log noise factor
        self.pair, self.all, self.short, self.quiet = (nn.Parameter(t[:, i].clone()) for i in range(4))
        self.odds = nn.Parameter(torch.zeros(ways))
        self.trust = nn.Parameter(torch.tensor(0.0))                                         # how sharply the probability of the evidence decides
        self.lall = nn.Parameter(torch.tensor(0.0))
        if plain:                                                                            # no learned functions at all: linear terms and the Gaussian process
            self.logv.data[:] = -9.0
            self.logv.requires_grad_(False)

    def geo(self, x, m, C):
        """[..., C, V, 5] scaled inputs of the pair part."""
        V, s = x.shape[-1], x.shape[:-1]
        l = torch.exp(-self.len)
        xi, xj = x[..., :C, None].expand(s + (C, V)), x[..., None, :].expand(s + (C, V))
        return torch.stack([xi * l[0], xj * l[1], m[..., None, :, 0].expand(s + (C, V)) * l[2], m[..., None, :, 1].expand(s + (C, V)) * l[3], m[..., :C, None, 0].expand(s + (C, V)) * l[4]], -1)

    def point(self, x, ev):
        """Scaled inputs of the joint part; the scale follows the number of nodes of this world, not of the batch it happens to be in."""
        return x * torch.exp(-self.lall) / ev.node.float().sum(1).sqrt()[:, None, None]

    @staticmethod
    def dist(a, b):
        """a [...,n,d], b [...,q,d] -> squared distances [...,n,q]"""
        return ((a ** 2).sum(-1)[..., :, None] + (b ** 2).sum(-1)[..., None, :] - 2 * a @ b.transpose(-1, -2)).clamp(min=0)

    def senders(self, ev):
        kind = torch.zeros(ev.C, ev.V, dtype=torch.long)
        kind[:, ev.C:] = 1
        kind[range(ev.C), range(ev.C)] = 2
        return torch.exp(self.kindv[kind])[None] * ev.node[:, None]                           # [W,C,V]

    def infer(self, ev, k, prior=None):
        W, C, V = ev.W, ev.C, ev.V
        x, m = self.nodes(ev.y[:, :k, :-1], ev.U[:, :k], ev.dt)
        n, T = k * x.shape[2], x.shape[2]
        X = self.feats(x, m, ev).flatten(1, 2).transpose(1, 2)                               # [W,C,n,P]
        r = ((ev.y[:, :k, 1:] - ev.y[:, :k, :-1]) / ev.dt[:, None, None, None]).flatten(1, 2).transpose(1, 2)
        sens = (2 * (ev.sig[:, :k] / ev.dt[:, None, None]) ** 2).transpose(1, 2).repeat_interleave(T, 2)      # [W,C,n]
        live = ev.step[:, :k].flatten(1)[:, None].float()                                     # [W,1,n]
        x, m = x.flatten(1, 2), m.flatten(1, 2)
        Z = self.geo(x, m, C).permute(0, 2, 3, 1, 4)                                         # [W,C,V,n,5]
        D = self.dist(Z, Z)
        node = self.point(x, ev)
        DJ = self.dist(node, node)[:, None]
        X, r = X * live[..., None], r * live
        mask, S = live[..., None] * live[:, :, None], self.senders(ev)
        lv = torch.cat([self.logv.repeat(V), self.logc[None]]).expand(W, C, X.shape[-1])
        eye = torch.eye(n, dtype=torch.double)
        out, base = [], None
        for it in range(2):
            K0 = (X * torch.exp(lv)[:, :, None]) @ X.transpose(-1, -2)
            for q in range(self.ways if it else 1):
                f = torch.exp(-2 * self.short[q])
                K = K0 + ((S[..., None, None] * torch.exp(-0.5 * f * D)).sum(2) * torch.exp(self.pair[q]) + (torch.exp(-0.5 * f * DJ) * torch.exp(self.all[q]) if self.joint else 0.0)) * mask
                s2 = torch.where(live.expand_as(sens) > 0, torch.exp(self.logs + self.quiet[q]) + sens, torch.ones_like(sens))
                Lc = torch.linalg.cholesky((K + torch.diag_embed(s2)).double() + 1e-6 * eye)
                a = torch.cholesky_solve(r[..., None].double(), Lc)[..., 0]
                if it:
                    ml = -0.5 * (a * r.double()).sum(-1) - torch.log(torch.diagonal(Lc, dim1=-2, dim2=-1)).sum(-1)
                    out.append((a.float() * live, ml.float()))
            if it == 0:
                c = torch.exp(lv) * (X * a.float()[..., None]).sum(2)
                e = torch.log((c[..., :-1].reshape(W, C, V, self.k) ** 2).mean(-1) + 1e-5)
                z = self.sparse(torch.stack([e, e - e.mean(-1, keepdim=True), torch.full_like(e, math.log(self.k))], -1))
                lv = lv + torch.cat([z.expand(W, C, V, self.k).flatten(-2), torch.zeros(W, C, 1)], -1).clamp(-8, 4)
        ml = torch.stack([v for _, v in out], -1)                                            # [W,C,ways]
        p = torch.softmax(self.odds + torch.exp(self.trust) * (ml - ml.max(-1, keepdim=True).values), -1)
        a = torch.stack([v for v, _ in out], -1) * p[:, :, None]                              # [W,C,n,ways]: mean of the predictions of all alternatives
        return {"c": torch.exp(lv) * (X * a.sum(-1)[..., None]).sum(2), "a": a, "Z": Z, "S": S, "node": node, "p": p}

    def rate(self, b, ev, x, m, h):
        d = (self.feats(x, m, ev) * b["c"][:, None, None]).sum(-1)
        W, B, T, V = x.shape
        z = self.geo(x, m, ev.C).flatten(1, 2).permute(0, 2, 3, 1, 4)                         # [W,C,V,q,5]
        D, extra = self.dist(z, b["Z"]), 0.0
        DJ = self.dist(self.point(x.flatten(1, 2), ev), b["node"])[:, None]
        for q in range(self.ways):
            f = torch.exp(-2 * self.short[q])
            K = (torch.exp(-0.5 * f * D) * b["S"][..., None, None]).sum(2) * torch.exp(self.pair[q])          # [W,C,q,n]
            if self.joint:
                K = K + torch.exp(-0.5 * f * DJ) * torch.exp(self.all[q])
            extra = extra + (K @ b["a"][..., q:q + 1])[..., 0]
        return (d + extra.transpose(1, 2).unflatten(1, (B, T))) * ev.dt[:, None, None, None] * ev.chan[:, None, None], h


N.KIND.update(kernel=Kernel)
measure = N.measure


def fit(tag, donor=None, cfg=None, **kw):
    """``donor``: a finished ``Basis`` goes on inside."""
    if donor is None:
        return N.fit(tag, cfg=cfg or dict(kind="kernel"), **kw)
    st = pickle.load(open(art(f"P_{donor}.pkl"), "rb"))
    net = Kernel(**{**{k: v for k, v in st["cfg"].items() if k != "kind"}, **{k: v for k, v in (cfg or {}).items() if k != "kind"}})
    net.load_state_dict(st["state"], strict=False)
    pickle.dump({"cfg": net.cfg, "state": net.state_dict(), "steps": 0, "seed": 0}, open(art(f"P_{tag}.start.pkl"), "wb"), 4)
    return N.fit(tag, init=f"{tag}.start", **kw)


def raw(tag):
    """Control without any practice: Gaussian process as written down by hand, never trained."""
    torch.manual_seed(0)
    net = Kernel(plain=True)
    pickle.dump({"cfg": net.cfg, "state": net.state_dict(), "steps": 0, "seed": 0}, open(art(f"P_{tag}.pkl"), "wb"), 4)
    return {"numbers": sum(p.numel() for p in net.parameters())}
