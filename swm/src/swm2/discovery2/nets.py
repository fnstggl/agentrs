"""Neural learners for the generic worlds. Nodes = channels (measured) and actuators (known); any number of either.

Basis   learned functions of node pairs + closed-form Bayesian regression per channel (what the first cycle's Law does, without entities and geometry): evidence enters by linear algebra
Slots   recurrent inference: a belief vector for every ordered pair of nodes, rewritten run after run from the prediction errors it makes; evidence enters by a learned update rule
Both    Basis plus a Slots correction whose output starts at exactly zero (matched start)
``latent``: the state carries learned hidden channels and is trained to predict a slowly moving encoder of the future (JEPA style) instead of the raw paths only.
"""
from __future__ import annotations

import copy
import math
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import packs
from .rec import art, rng, stable_seed

PREFIX = (1, 2, 3, 4, 6, 8, 10, 12)


def mlp(i, h, o, zero=False, layers=1):
    m = [nn.Linear(i, h), nn.SiLU()] + [z for _ in range(layers - 1) for z in (nn.Linear(h, h), nn.SiLU())] + [nn.Linear(h, o)]
    if zero:
        nn.init.zeros_(m[-1].weight), nn.init.zeros_(m[-1].bias)
    return nn.Sequential(*m)


class Ev:
    """A batch of evidence: tensors cut to the largest world in it."""

    def __init__(self, D, idx, runs=None, quest=None):
        C, A = int(D["N"][idx].max()), int(D["M"][idx].max())
        t = lambda a: torch.from_numpy(np.asarray(a))
        self.C, self.A, self.V, self.W = C, A, C + A, len(idx)
        self.y, self.U, self.n, self.sig = t(D["y"][idx][:, :runs, :, :C]), t(D["U"][idx][:, :runs, :, :A]), t(D["n"][idx][:, :runs]), t(D["sig"][idx][:, :runs, :C])
        self.K, self.T = self.y.shape[1], self.U.shape[2]
        self.dt = t(D["dt"][idx]).float()
        self.chan = torch.arange(C)[None] < t(D["N"][idx])[:, None]
        act = torch.arange(A)[None] < t(D["M"][idx])[:, None]
        self.node = torch.cat([self.chan, act], 1)                                          # [W,V]
        self.step = (torch.arange(self.T)[None, None] < self.n[..., None])                  # [W,K,T]
        if quest is not None:
            self.q, self.QU = t(D["q"][idx][:, quest][..., :C]), t(D["V"][idx][:, quest][..., :A])
            self.size, self.TL = t(D["size"][idx][:, :C]), t(D["TL"][idx])


def traces(x, dt, tau):
    """Exponential memories of the node values: x [...,T,V] -> [...,T,V,len(tau)]; value before the step at t."""
    a = 1 - torch.exp(-dt / tau)                                                            # broadcast [..., len(tau)]
    m = torch.zeros(x.shape[:-2] + (x.shape[-1], tau.shape[-1]))
    out = []
    for t in range(x.shape[-2]):
        m = m + a * (x[..., t, :, None] - m)
        out.append(m)
    return torch.stack(out, -3)


class Core(nn.Module):
    """What both learners share: node inputs, memories, rollouts, loss."""

    def __init__(self):
        super().__init__()
        self.ltau = nn.Parameter(torch.log(torch.tensor([0.5, 2.0])))

    def nodes(self, y, U, dt):
        """Node values and memories at every step: y [W,B,T,C], U [W,B,T,A] -> x [W,B,T,V], m [W,B,T,V,2]."""
        x = torch.cat([y, U], -1)
        return x, traces(x, dt[:, None, None, None], self.ltau.exp())

    def rollout(self, bel, ev, y0, U, T):
        """y0 [W,B,C], U [W,B,T,A] -> [W,B,T+1,C]."""
        W, B = y0.shape[:2]
        y, m, h, out = y0, torch.zeros(W, B, ev.V, 2), self.rest(W, B, ev), [y0]
        a = 1 - torch.exp(-ev.dt[:, None, None, None] / self.ltau.exp())
        for t in range(T):
            x = torch.cat([y, U[:, :, t]], -1)
            m = m + a * (x[..., None] - m)
            d, h = self.rate(bel, ev, x[:, :, None], m[:, :, None], h)
            y = 4 * torch.tanh((y + d[:, :, 0]) / 4)
            out.append(y)
        return torch.stack(out, 2)

    def rest(self, W, B, ev):
        return None


def pairs(x, m, C, node):
    """Inputs for every (receiver i, sender j): [W,B,T,C,V,9]."""
    W, B, T, V = x.shape
    xi, xj = x[..., :C, None].expand(W, B, T, C, V), x[..., None, :].expand(W, B, T, C, V)
    f = torch.stack([xi, xj, xi * xj], -1)
    kind = torch.zeros(C, V, 3)
    kind[:, :C, 0] = 1
    kind[:, C:, 1] = 1
    kind[range(C), range(C), 2] = 1
    return torch.cat([f, m[..., None, :, :].expand(W, B, T, C, V, 2), m[..., :C, :].unsqueeze(-2).expand(W, B, T, C, V, 2)[..., :1], kind.expand(W, B, T, C, V, 3)], -1)


class Basis(Core):
    def __init__(self, k=8, h=48, **_):
        super().__init__()
        self.cfg = {"kind": "basis", "k": k, "h": h}
        self.k = k
        self.phi = mlp(9, h, k, layers=2)
        self.logv, self.logs, self.logc = nn.Parameter(torch.zeros(k)), nn.Parameter(torch.tensor(-4.0)), nn.Parameter(torch.tensor(0.0))
        self.sparse = mlp(3, 16, 1, zero=True)

    def feats(self, x, m, ev):
        f = self.phi(pairs(x, m, ev.C, ev.node)) * ev.node[:, None, None, None, :, None]
        return torch.cat([f.flatten(-2), torch.ones(f.shape[:-2] + (1,))], -1)               # [W,B,T,C,P]

    def infer(self, ev, k, prior=None):
        W, C = ev.W, ev.C
        x, m = self.nodes(ev.y[:, :k, :-1], ev.U[:, :k], ev.dt)
        X = self.feats(x, m, ev)
        r = (ev.y[:, :k, 1:] - ev.y[:, :k, :-1]) / ev.dt[:, None, None, None]
        if prior is not None:
            r = r - prior(x, m) / ev.dt[:, None, None, None]
        s2 = torch.exp(self.logs) + 2 * (ev.sig[:, :k] / ev.dt[:, None, None]) ** 2
        w = (ev.step[:, :k, :, None] / s2[:, :, None]).float()                                       # [W,K,T,C]
        X, r, w = X.flatten(1, 2).transpose(1, 2), r.flatten(1, 2).transpose(1, 2), w.flatten(1, 2).transpose(1, 2)            # [W,C,n,P], [W,C,n]
        P = X.shape[-1]
        G, g = (X * w[..., None]).transpose(-1, -2) @ X, ((X * w[..., None]).transpose(-1, -2) @ r[..., None])
        lv = torch.cat([self.logv.repeat(ev.V), self.logc[None]]).expand(W, C, P)
        A = None
        for it in range(2):
            A = G + torch.diag_embed(torch.exp(-lv)) + 1e-4 * torch.eye(P)
            c = torch.cholesky_solve(g, torch.linalg.cholesky(A))[..., 0]
            if it == 0:                                                                     # second solve: groups of numbers that came out small get a tighter prior (learned rule)
                q = c[..., :-1].reshape(W, C, ev.V, self.k)
                e = torch.log((q ** 2).mean(-1) + 1e-5)
                z = self.sparse(torch.stack([e, e - e.mean(-1, keepdim=True), torch.full_like(e, math.log(k))], -1))[..., 0]
                lv = lv + torch.cat([z[..., None].expand(W, C, ev.V, self.k).flatten(-2), torch.zeros(W, C, 1)], -1).clamp(-8, 4)
        return c

    def rate(self, c, ev, x, m, h):
        d = (self.feats(x, m, ev) * c[:, None, None]).sum(-1) * ev.dt[:, None, None, None]
        return d * ev.chan[:, None, None], h


class Slots(Core):
    """b_ij [W,C,V,d]; ``mode``: "recurrent" = each run is read once (twice in a row) and then gone; "iterated" = all runs so far are read in every round."""

    def __init__(self, d=40, h=64, rounds=2, mode="recurrent", hid=6, zero=False, latent=False, **_):
        super().__init__()
        self.cfg = {"kind": "slots", "d": d, "h": h, "rounds": rounds, "mode": mode, "hid": hid, "latent": latent}
        self.d, self.rounds, self.mode, self.hid = d, rounds, mode, hid
        self.b0 = nn.Parameter(torch.randn(3, d) * 0.1)
        self.msg = mlp(9 + 2 * hid + d, h, h)
        self.out = mlp(h + d, h, 1 + hid, zero=zero)
        self.see = mlp(9 + d + 3, h, d + 1)
        self.gru = nn.GRUCell(2 * d + 1, d)

    def rest(self, W, B, ev):
        return torch.zeros(W, B, ev.V, self.hid)

    def rate(self, b, ev, x, m, h):
        W, B, T = x.shape[:3]
        C, V = ev.C, ev.V
        h_ = torch.zeros(W, B, T, V, self.hid) if h is None or T > 1 else h[:, :, None]
        z = torch.cat([pairs(x, m, C, ev.node), h_[..., :C, None, :].expand(W, B, T, C, V, self.hid), h_[..., None, :, :].expand(W, B, T, C, V, self.hid), b[:, None, None].expand(W, B, T, C, V, self.d)], -1)
        own = ev.node[:, None, None, None, :, None]
        s = (self.msg(z) * own).sum(-2)                                                    # [W,B,T,C,h]
        zi = (b * ev.node[:, None, :, None]).sum(2)[:, None, None].expand(W, B, T, C, self.d)
        o = self.out(torch.cat([s, zi], -1)) * ev.dt[:, None, None, None, None]
        if T == 1 and self.hid:
            h = torch.cat([torch.tanh(h[:, :, :C] + o[:, :, 0, :, 1:]), h[:, :, C:]], 2)
        return o[..., 0] * ev.chan[:, None, None], h

    def start(self, ev):
        kind = torch.zeros(ev.C, ev.V, dtype=torch.long)
        kind[:, ev.C:] = 1
        kind[range(ev.C), range(ev.C)] = 2
        return self.b0[kind].expand(ev.W, ev.C, ev.V, self.d)

    def rewrite(self, b, ev, x, m, D, step, base, count):
        """One round: prediction errors of the present belief on some runs, read by a learned rule."""
        p, _ = self.rate(b, ev, x, m, None)
        s = ev.dt[:, None, None, None]
        e = (D - p - base) / s
        W, B, T = x.shape[:3]
        z = torch.stack([e, D / s, torch.tanh(e)], -1)[..., None, :].expand(W, B, T, ev.C, ev.V, 3)
        q = self.see(torch.cat([pairs(x, m, ev.C, ev.node), b[:, None, None].expand(W, B, T, ev.C, ev.V, self.d), z], -1))
        w = torch.sigmoid(q[..., -1:]) * step[..., None, None, None]
        v = (q[..., :-1] * w).sum((1, 2)) / (w.sum((1, 2)) + 1.0)                              # [W,C,V,d]
        n = ev.node[:, None, :, None]
        a = (v * n).sum(2, keepdim=True) / n.sum(2, keepdim=True).clamp(min=1)
        i = torch.cat([v, a.expand_as(v), torch.full(v.shape[:-1] + (1,), math.log(count))], -1)
        return self.gru(i.flatten(0, 2), b.flatten(0, 2)).view_as(b)

    def infer(self, ev, k, base=None, start=None, first=0):
        x, m = self.nodes(ev.y[:, :k, :-1], ev.U[:, :k], ev.dt)
        D = ev.y[:, :k, 1:] - ev.y[:, :k, :-1]
        base = torch.zeros_like(D) if base is None else base(x, m)
        b = self.start(ev) if start is None else start
        if self.mode == "iterated":
            for s in range(3 * self.rounds):
                b = self.rewrite(b, ev, x, m, D, ev.step[:, :k], base, k)
            return b
        for r in range(first, k):
            for _ in range(self.rounds):
                b = self.rewrite(b, ev, x[:, r:r + 1], m[:, r:r + 1], D[:, r:r + 1], ev.step[:, r:r + 1], base[:, r:r + 1], r + 1)
        return b


class Both(Core):
    """A trained Basis and a Slots correction of its predictions; the correction starts at zero, so both arms of a comparison begin as the same learner."""

    def __init__(self, base=None, **kw):
        super().__init__()
        self.base = Basis(**(base or {}))
        self.slots = Slots(zero=True, **kw)
        self.cfg = {**self.slots.cfg, "kind": "both", "base": self.base.cfg}

    def rest(self, W, B, ev):
        return self.slots.rest(W, B, ev)

    def nodes(self, y, U, dt):
        return self.base.nodes(y, U, dt)

    def rollout(self, *a):
        with torch.no_grad():
            self.ltau.copy_(self.base.ltau)
        return super().rollout(*a)

    def infer(self, ev, k):
        c = self.base.infer(ev, k)
        return c, self.slots.infer(ev, k, base=lambda x, m: self.base.rate(c, ev, x, m, None)[0])

    def rate(self, bel, ev, x, m, h):
        a, _ = self.base.rate(bel[0], ev, x, m, None)
        b, h = self.slots.rate(bel[1], ev, x, m, h)
        return a + b, h


KIND = {"basis": Basis, "slots": Slots, "both": Both}


def make(cfg):
    c = dict(cfg)
    return KIND[c.pop("kind")](**c)


def share(P, ev, T=None):
    """Unexplained share per world and question: mean squared error over the course relative to the size of what happens, averaged over channels. P [W,Q,T+1,C]."""
    n = P.shape[2] - 1
    t = (torch.arange(1, n + 1)[None] <= ev.TL[:, None]).float()[:, None, :, None]
    e = (((P[:, :, 1:] - ev.q[:, :, 1:n + 1]) ** 2) * t).sum(2) / t.sum(2) / ev.size[:, None] ** 2
    c = ev.chan[:, None].float()
    return (e.clamp(max=9.0) * c).sum(-1) / c.sum(-1)


class Future(nn.Module):
    """JEPA part: an encoder of short stretches of the path, its slowly moving copy, and a predictor that must hit the copy's code from the rolled-out path and the belief-free context."""

    def __init__(self, d=24, L=6):
        super().__init__()
        self.L = L
        self.enc, self.pred = mlp(L, 48, d), mlp(d, 48, d)
        self.slow = copy.deepcopy(self.enc)
        for p in self.slow.parameters():
            p.requires_grad_(False)

    def cut(self, Y):
        return Y[:, :, 1:].transpose(2, 3).unfold(-1, self.L, self.L)                          # [W,Q,C,pieces,L]

    def loss(self, P, Q, ev):
        z = self.pred(self.enc(self.cut(P / ev.size[:, None, None])))
        with torch.no_grad():
            t = self.slow(self.cut(Q / ev.size[:, None, None]))
        e = self.enc(self.cut(Q / ev.size[:, None, None]))
        mask = ev.chan[:, None, :, None, None].float()
        inv = (((z - t) ** 2).clamp(max=25) * mask).sum() / (mask.sum() * z.shape[1] * z.shape[3] * z.shape[-1])
        f = e[mask.expand(e.shape) > 0].view(-1, e.shape[-1])
        f = f - f.mean(0)
        var = F.relu(1 - torch.sqrt(f.var(0) + 1e-4)).mean()
        cov = (f.T @ f / len(f))
        return inv + var + 0.04 * ((cov - torch.diag(torch.diag(cov))) ** 2).sum() / len(cov)

    @torch.no_grad()
    def follow(self, a=0.99):
        for p, q in zip(self.slow.parameters(), self.enc.parameters()):
            p.mul_(a).add_(q, alpha=1 - a)


def batches(D, steps, bs, seed, name, families=None):
    """Identical for every arm with the same seed and name. Worlds are drawn family first, so a family with more worlds is not favoured."""
    r = rng("plan2", name, seed)
    fam = D["family"]
    fs = sorted(set(fam)) if families is None else sorted(families)
    by = {f: np.where(fam == f)[0] for f in fs}
    for _ in range(steps):
        idx = np.array([r.choice(by[f]) for f in r.choice(fs, bs, replace=bs > len(fs))])
        lo, hi = r.choice(3), 3 + r.choice(len(PREFIX) - 3)
        yield idx, (PREFIX[lo], PREFIX[hi]), r.permutation(D["q"].shape[1])[:3], r.random(3)


def fit(tag, dataset="train", cfg=None, steps=1500, bs=12, lr=2e-3, seed=0, init=None, families=None, worlds=None, jepa=0.0, freeze_base=False, valid="dev", every=500, plan="plan", save=True, evidence="own", kinds=None):
    """Train a learner on worlds. ``worlds``: only the first so many per family. ``evidence``: "own" | "shuffled" (runs of another world) | "single" (always one run) - controls."""
    torch.manual_seed(stable_seed("init", tag, seed) % 2 ** 31)
    D = packs.load(dataset)
    if worlds:
        n, keep = {}, []
        for i, f in enumerate(D["family"]):
            n[f] = n.get(f, 0) + 1
            if n[f] <= worlds:
                keep.append(i)
        D = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in D.items()}
    if kinds:                                                                              # so many families, together always the same number of worlds (300)
        fs = sorted(set(D["family"]))
        families = [fs[i] for i in np.sort(rng("kinds", seed, kinds).permutation(len(fs))[:kinds])]
        keep = np.concatenate([np.where(D["family"] == f)[0][: max(1, 300 // kinds)] for f in families])
        D = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in D.items()}
    if init:
        st = pickle.load(open(art(f"P_{init}.pkl"), "rb"))
        if cfg is None or cfg["kind"] == st["cfg"]["kind"]:
            net = make(st["cfg"])
            net.load_state_dict(st["state"])
        else:                                                                              # grow: the finished learner inside, a correction that is zero at first
            net = make(dict(cfg, base={k: v for k, v in st["cfg"].items() if k != "kind"}))
            net.base.load_state_dict(st["state"])
    else:
        net = make(cfg)
    if freeze_base:
        for p in net.base.parameters():
            p.requires_grad_(False)
    fut = Future() if jepa else None
    ps = [p for p in list(net.parameters()) + (list(fut.parameters()) if fut else []) if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=1e-4)
    t0, curve, val = time.time(), [], []
    for s, (idx, ks, qs, rnd) in enumerate(batches(D, steps, bs, seed, plan, families)):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 50) * (0.5 * (1 + math.cos(math.pi * s / steps)) * 0.95 + 0.05)
        ev = Ev(D, idx, max(ks), qs)
        if evidence == "shuffled":
            alt = Ev(D, np.roll(idx, 1), max(ks), qs)
            if alt.y.shape == ev.y.shape:
                ev.y, ev.U, ev.sig, ev.step, ev.n = alt.y, alt.U, alt.sig, alt.step, alt.n
        T = int([12, 24, 36][int(rnd[0] * 3)]) if s < steps // 3 else 36
        loss, rep = 0.0, []
        for k in ((1, 1) if evidence == "single" else ks):
            P = net.rollout(net.infer(ev, k), ev, ev.q[:, :, 0], ev.QU, T)
            l = torch.log(share(P, ev) + 0.02)
            rep.append(float(l.mean()))
            loss = loss + l.mean() / 2
            if fut and T >= 12:
                loss = loss + jepa * fut.loss(P, ev.q[:, :, :T + 1], ev) / 2
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(ps, 1.0)
        if torch.isfinite(gn):
            opt.step()
        if fut:
            fut.follow()
        curve.append(rep)
        if (s + 1) % every == 0 or s + 1 == steps:
            val.append((s + 1, {n: float(np.mean(list(v["family"].values()))) for n, v in measure_net(net, (valid,), ks=(2, 8), limit=60).items()}))
            net.train()
    out = {"cfg": net.cfg, "state": net.state_dict(), "steps": steps, "seed": seed}
    if save:
        pickle.dump(out, open(art(f"P_{tag}.pkl"), "wb"), 4)
    c = np.array(curve)
    return {"tag": tag, "cfg": net.cfg, "params": sum(p.numel() for p in ps), "curve": [c[i:i + max(1, steps // 20)].mean(0).round(4).tolist() for i in range(0, steps, max(1, steps // 20))], "valid": val, "seconds": time.time() - t0, "worlds": len(D["family"]),
            "families": sorted(set(D["family"])) if families is None else list(families)}


def get(tag):
    st = pickle.load(open(art(f"P_{tag}.pkl"), "rb"))
    net = make(st["cfg"])
    net.load_state_dict(st["state"])
    return net.eval()


@torch.no_grad()
def table(net, D, ks=(1, 2, 3, 4, 6, 8, 10, 12), chunk=24, idx=None, alter=None):
    """Log unexplained share [world, k] with k runs of evidence; mean over the questions of a world inside the log."""
    idx = np.arange(len(D["family"])) if idx is None else idx
    out = np.zeros((len(idx), len(ks)))
    order = idx[np.argsort(D["N"][idx] + D["M"][idx], kind="stable")]
    pos = {w: i for i, w in enumerate(idx)}
    for a in range(0, len(order), chunk):
        w = order[a:a + chunk]
        ev = Ev(D, w, max(ks), np.arange(D["q"].shape[1]))
        if alter:
            alter(ev)
        for j, k in enumerate(ks):
            P = net.rollout(net.infer(ev, k), ev, ev.q[:, :, 0], ev.QU, 36)
            out[[pos[x] for x in w], j] = torch.log(share(P, ev).mean(1) + 0.01).numpy()
    return out


def measure_net(net, sets=("dev",), ks=(1, 2, 3, 4, 6, 8, 10, 12), limit=None, alter=None):
    net.eval()
    res = {}
    for n in sets:
        D = packs.load(n)
        idx = np.arange(len(D["family"]))
        if limit and len(idx) > limit:
            idx = np.sort(rng("limit", n).permutation(len(idx))[:limit])
        X = table(net, D, ks, idx=idx, alter=alter)
        f = D["family"][idx]
        res[n] = {"ks": ks, "x": X.round(4).tolist(), "fam": f.tolist(), "family": {q: float(X[f == q].mean()) for q in sorted(set(f))}, "mean": np.mean([X[f == q].mean(0) for q in sorted(set(f))], 0).round(4).tolist()}
    return res


def measure(tag, sets=("dev",), ks=(1, 2, 3, 4, 6, 8, 10, 12)):
    return measure_net(get(tag), sets, ks)
