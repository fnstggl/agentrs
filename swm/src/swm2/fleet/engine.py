"""Nested learning with everything side by side.

Level 1  ``Targets``: G = R * B small networks, each with a problem of its own. Forward and backward pass are written out (``child_grad``), so a derivative through a whole
         training run is ONE backward pass of the outer graph and no second derivative has to be asked of autograd.
Level 2  ``Controller``: a researcher. Its weights are one row of a matrix [R, N], so R different researchers run in one call. It reads statistics of a running training
         and writes the 12 numbers of ``investigation.rule`` per weight tensor every ``CHUNK`` steps.
Level 3  ``Pupils``: researchers as trainees; ``drive`` treats them exactly like networks, so an editor may be handed networks, researchers or its own kind.

The formulas of the update, the features and the controller are those of ``investigation.nested`` (tests: equal in 64 bits, loss and derivative), so results of the two
engines differ by problems and batch sizes, not by mechanism. No operation mixes two rows of the R or B dimension; tests change one row and compare all others bit by bit."""
from __future__ import annotations

import functools
import math

import numpy as np
import torch
import torch._dynamo
import torch.utils.checkpoint

from ..investigation import rule as R
from ..investigation import sources as S

CHUNK, NF, KEPT, D, C, WORST = 8, 13, 5, 20, 5, 20.0
hold = R.hold


# ------------------------------------------------------------------ layouts
class Layout:
    """Which numbers of a vector belong to which tensor. Means per tensor and their inverse are products with a membership matrix (deterministic on a GPU)."""

    def __init__(self, shapes, dep, isw, device, dtype=torch.float32):
        self.shapes, self.n = [tuple(x) for x in shapes], len(shapes)
        self.size = [int(np.prod(x)) for x in self.shapes]
        self.N = sum(self.size)
        seg = torch.repeat_interleave(torch.arange(self.n), torch.tensor(self.size))
        self.M = torch.nn.functional.one_hot(seg, self.n).to(device, dtype)                   # [N, n]
        self.A = self.M / torch.tensor(self.size, device=device, dtype=dtype)
        self.Mt = self.M.T.contiguous()
        self.count = torch.tensor(self.size, device=device, dtype=dtype)
        self.dep, self.isw = torch.tensor([float(x) for x in dep], device=device, dtype=dtype), torch.tensor([1.0 if x else 0.0 for x in isw], device=device, dtype=dtype)

    def split(self, x):
        return [t.reshape(x.shape[0], *k) for t, k in zip(x.split(self.size, 1), self.shapes)]

    def join(self, P):
        return torch.cat([p.reshape(p.shape[0], -1) for p in P], 1)

    def mean(self, x):
        return x @ self.A

    def spread(self, c):
        return c @ self.Mt


@functools.lru_cache(maxsize=256)
def net_layout(layers, hidden, device, dtype=torch.float32):
    s = [(D, hidden), (1, hidden)]
    for _ in range(layers - 1):
        s += [(hidden, hidden), (1, hidden)]
    s += [(hidden, C), (1, C)]
    k = len(s)
    return Layout(s, [2 * (i // 2) / max(1, k - 2) for i in range(k)], [i % 2 == 0 for i in range(k)], device, dtype)


def ctl_shapes(width, nf, out=R.D):
    return [(width, nf), (width,), (3 * width, 2 * width), (3 * width, width), (3 * width,), (3 * width,), (out, width), (out,)]


@functools.lru_cache(maxsize=64)
def ctl_layout(width, nf, device, dtype=torch.float32, out=R.D):
    s = ctl_shapes(width, nf, out)
    return Layout(s, [i / (len(s) - 1) for i in range(len(s))], [len(x) > 1 for x in s], device, dtype)


# ------------------------------------------------------------------ level 1: the small network, written out
def child_forward(W, X, act, hm=None):
    """W: list [W1, b1, ...] of [G, ...]; X [G, rows, D]. Returns logits and what the backward pass needs."""
    h, keep = X, []
    for i in range(0, len(W) - 2, 2):
        a = torch.baddbmm(W[i + 1], h, W[i])
        g = torch.relu(a) if act is None else torch.where(act, torch.relu(a), torch.tanh(a))
        g = g if hm is None else g * hm
        keep.append((h, a, g))
        h = g
    return torch.baddbmm(W[-1], h, W[-2]), h, keep


def child_loss(W, X, y, mask, act=None, hm=None, w=None):
    """Mean loss per network [G]. ``w`` [G, rows] weights of the rows."""
    z, _, _ = child_forward(W, X, act, hm)
    l = -torch.gather(torch.log_softmax(z.masked_fill(~mask[:, None], -1e9), -1), 2, y.unsqueeze(-1)).squeeze(-1)
    return l.mean(1) if w is None else (l * w).sum(1) / w.sum(1).clamp(min=1e-6)


def child_grad(W, X, y, mask, act=None, hm=None):
    """(loss [G], gradient of the loss per tensor), differentiable once more by ordinary autograd."""
    z, h, keep = child_forward(W, X, act, hm)
    lp = torch.log_softmax(z.masked_fill(~mask[:, None], -1e9), -1)
    l = -torch.gather(lp, 2, y.unsqueeze(-1)).squeeze(-1).mean(1)
    d = (lp.exp() - torch.nn.functional.one_hot(y, C).to(z.dtype)) / X.shape[1]
    G = [None] * len(W)
    G[-2], G[-1] = h.transpose(1, 2) @ d, d.sum(1, keepdim=True)
    up = W[-2]
    for i in range(len(keep) - 1, -1, -1):
        h0, a, g = keep[i]
        d = d @ up.transpose(1, 2)
        s = (a > 0).to(a.dtype)
        s = s if act is None else torch.where(act, s, 1 - torch.tanh(a) ** 2)
        d = d * (s if hm is None else s * hm)
        G[2 * i], G[2 * i + 1] = h0.transpose(1, 2) @ d, d.sum(1, keepdim=True)
        up = W[2 * i]
    return l, G


# ------------------------------------------------------------------ the update rule
def decode(z, lay, T):
    """z [G, tensors, 12] -> coefficients [G, tensors] (nested.decode)."""
    z = hold(z, -1.25, 1.25)
    u = (z + 1) / 2
    p = 0.5 * hold(u[..., 3])
    lr = -6.0 + 2.6 * z[..., 0] + (0.5 - p) * 7.6 + 1.5 * z[..., 7] * (2 * lay.dep - 1) + z[..., 8] * (1 - lay.isw)
    c = {"b1": 1 - torch.exp(-4.0 * hold(u[..., 1], 0.0, 2.0)), "b2": 1 - torch.exp(-2.0 - 5.0 * u[..., 2]), "p": p, "s": hold(u[..., 4]), "nu": 0.5 * hold(u[..., 5]),
         "wd": torch.exp(-9.0 + 7.0 * u[..., 9]) * lay.isw}
    wide = torch.stack(list(c.values()), 0)                                                   # one product for all spread coefficients
    c.update(lr=lr, q=hold(u[..., 6]), w=1 + 0.25 * T * hold(u[..., 10]), c=2.0 * hold(u[..., 11]), T=T, wide=dict(zip(c, (wide @ lay.Mt).unbind(0))))
    return c


# A learned update FUNCTION on top of the 12-number expression: for every tensor the researcher writes the weights of a small network that is applied to every single weight with a
# private memory s. It sees the normalised gradient, momentum, its memory, the weight and the relative size of the second moment; it adds to the update and rewrites the memory.
SEES, HID = 5, 4
EXT = HID * SEES + HID + 2 * HID + 2 + 1


def ext_base():
    """Where a new researcher starts: it adds nothing to the update, and the memory follows the squashed gradient. Hidden units look at one input each, so there is something to connect."""
    W1 = torch.zeros(HID, SEES)
    W1[0, 0] = W1[1, 1] = W1[2, 2] = W1[3, 3] = W1[3, 4] = 1.0
    W2 = torch.zeros(2, HID)
    W2[1, 0] = 1.0
    return torch.cat([W1.reshape(-1), torch.zeros(HID), W2.reshape(-1), torch.zeros(2), torch.tensor([-2.0])])


def written(x):
    """x [G, tensors, EXT] -> W1, b1, W2, b2, rate of the memory."""
    G, n = x.shape[:2]
    a, b, c, d, e = x.split([HID * SEES, HID, 2 * HID, 2, 1], -1)
    return a.reshape(G, n, HID, SEES), b, c.reshape(G, n, 2, HID), d, torch.sigmoid(e[..., 0])


def apply_written(x, size, spread, g, mh, vh, a, P, scale, s):
    """-> (what is added to the update, new memory). ``a``: log of the tensor's mean second moment, ``scale``: root mean square of its weights, both spread."""
    W1, b1, W2, b2, al = written(x)
    r = torch.sqrt(vh)
    f = torch.stack([g / r, mh / r, s, P / (scale + 1e-3), 0.3 * (torch.log(vh) - a)], -1).split(size, 1)
    o = torch.cat([torch.baddbmm(b2[:, i, None], torch.tanh(torch.baddbmm(b1[:, i, None], q, W1[:, i].transpose(1, 2))), W2[:, i].transpose(1, 2)) for i, q in enumerate(f)], 1)
    return o[..., 0], s + spread(al) * (torch.tanh(o[..., 1]) - s)


def step(c, lay, P, g, m, v, t, x=None, s=None):
    """nested.step on vectors [G, N], out of place. ``x``: a written update function, ``s`` its memory."""
    w = c["wide"]
    cool = max(1 - t / c["T"], 1e-3) ** c["c"]
    rate = torch.exp(c["lr"]) * torch.minimum((t + 1) / c["w"], torch.ones_like(c["w"])) * cool
    m = w["b1"] * m + (1 - w["b1"]) * g
    v = w["b2"] * v + (1 - w["b2"]) * g * g
    vh = v / lay.spread(1 - c["b2"] ** (t + 1)) + 1e-12
    size = torch.exp(c["q"] * lay.isw * 0.5 * torch.log(lay.mean(P * P) * 10 + 1e-3))
    a, b, k, e = (torch.stack([torch.log(lay.mean(vh)), 1 - c["b1"] ** (t + 1), rate * size, rate], 0) @ lay.Mt).unbind(0)
    den = torch.exp(w["p"] * (w["s"] * torch.log(vh) + (1 - w["s"]) * a))
    u = ((1 - w["nu"]) * m / b + w["nu"] * g) / (den + 1e-8)
    if x is not None:
        o, s = apply_written(x, lay.size, lay.spread, g, m / b, vh, a, P, lay.spread((lay.mean(P * P) + 1e-16).sqrt()), s)
        u = u + o
    return P - k * u - e * w["wd"] * P, m, v, s


def eight(P, m, v, x, mem, X, y, wsc, mask, act, hm, wide, lr, w, c, q, lb1, lb2, times, T, A, Mt, isw, shapes, size):
    """``CHUNK`` steps of learning as one pure function of tensors (X [steps, G, rows, D]); the same arithmetic as ``Targets.grad`` and ``step``. Compiled per shape."""
    b1, b2, p, s, nu, wd = wide.unbind(0)
    L = []
    for k in range(X.shape[0]):
        t = times[k]
        W = [z.reshape(P.shape[0], *n) for z, n in zip((P * wsc).split(size, 1), shapes)]
        l, G = child_grad(W, X[k], y[k], mask, act, hm)
        g = torch.cat([z.reshape(P.shape[0], -1) for z in G], 1) * wsc
        cool = (1 - t / T).clamp(min=1e-3) ** c
        rate = torch.exp(lr) * torch.minimum((t + 1) / w, torch.ones_like(w)) * cool
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        vh = v / ((1 - lb2 ** (t + 1)) @ Mt) + 1e-12
        big = torch.exp(q * isw * 0.5 * torch.log((P * P) @ A * 10 + 1e-3))
        a, b, r1, r2 = (torch.stack([torch.log(vh @ A), 1 - lb1 ** (t + 1), rate * big, rate], 0) @ Mt).unbind(0)
        den = torch.exp(p * (s * torch.log(vh) + (1 - s) * a))
        u = ((1 - nu) * m / b + nu * g) / (den + 1e-8)
        if x is not None:
            o, mem = apply_written(x, size, lambda z: z @ Mt, g, m / b, vh, a, P, ((P * P) @ A + 1e-16).sqrt() @ Mt, mem)
            u = u + o
        P = P - r1 * u - r2 * wd * P
        L.append(l)
    return P, m, v, mem, torch.stack(L, 1)


@functools.lru_cache(maxsize=None)
def number(x, device, dtype):
    return torch.tensor(x, device=device, dtype=dtype)


torch._dynamo.config.recompile_limit, torch._dynamo.config.accumulated_recompile_limit = 512, 4096   # all shapes share one code object; the default of 8 leaves later shapes uncompiled
FAST = {"on": False, "fn": {}, "again": False, "unroll": 1}                                                # compiled versions per shape; off = the reference path above. again: less memory, more work


def advance(tr, c, P, m, v, a, steps, graph, which, x=None, s=None):
    """``steps`` updates from step ``a`` -> (weights, both moments, memory of a written function, losses). One compiled call for networks where that is switched on, else step by step."""
    if FAST["on"] and isinstance(tr, Targets):
        lay, u, L = tr.layout, FAST["unroll"] or steps, []
        co = (torch.stack([c["wide"][k] for k in ("b1", "b2", "p", "s", "nu", "wd")]), c["lr"], c["w"], c["c"], c["q"], c["b1"], c["b2"])
        T = number(float(c["T"]), str(P.device), P.dtype)
        for i in range(a, a + steps, u):
            X, y = tr.batches(i, u, which)
            key = (lay.n, lay.N, P.shape, u, tr.act is None, graph, x is None)
            if key not in FAST["fn"]:
                FAST["fn"][key] = torch.compile(functools.partial(eight, shapes=lay.shapes, size=lay.size), dynamic=False)
            P, m, v, s, l = FAST["fn"][key](P, m, v, x, s, X, y, tr.wsc, tr.mask, tr.act, tr.hm, *co, torch.arange(i, i + u, device=P.device, dtype=P.dtype), T, lay.A, lay.Mt, lay.isw)
            L.append(l)
        return P, m, v, s, torch.cat(L, 1)
    L = []
    for t in range(a, a + steps):
        l, G = tr.grad(P, t, graph, which)
        P, m, v, s = step(c, tr.layout, P, G, m, v, t, x, s)
        L.append(l)
    return P, m, v, s, torch.stack(L, 1)


# ------------------------------------------------------------------ what every training shows (nested.look, nested.reading)
def look(P, m, v, old, L, l0, t, T, lay, probe, early=False):
    """``early``: before the first step the size of every weight tensor is shown already (it costs nothing to know), otherwise nothing but the schedule is."""
    one = torch.ones(P.shape[0], lay.n, dtype=P.dtype, device=P.device)
    f = [one * (t / T), one * (math.log(T) / 6), one * lay.isw, one * lay.dep, one * torch.log(lay.count) / 12, one * float(probe)]
    if L is None:
        w = (torch.log((lay.mean(P * P) + 1e-16).sqrt() + 1e-3) / 3).clamp(-3, 3) if early else one * 0
        return torch.stack(f + [one * 0] * 4 + [w] + [one * 0] * (NF - 11), -1)
    con = lambda x: x[:, None].expand(-1, lay.n)
    h = max(1, L.shape[1] // 2)
    a, b = L[:, :h].mean(1), L[:, -h:].mean(1)
    gm, gv, w = (lay.mean(m * m) + 1e-16).sqrt(), (lay.mean(v) + 1e-16).sqrt(), (lay.mean(P * P) + 1e-16).sqrt()
    agree = one * 0 if old is None else lay.mean(m * old) / (gm * (lay.mean(old * old) + 1e-16).sqrt() + 1e-12)
    f += [con(((b - a) / (a.abs() + 1e-3)).clamp(-1, 1) * 5), con(((b - l0) / (l0.abs() + 1e-3)).clamp(-2, 2)), torch.log(gm / gv).clamp(-6, 3), (torch.log(gv) / 5).clamp(-3, 3), (torch.log(w + 1e-3) / 3).clamp(-3, 3), agree, one]
    return torch.stack(f, -1)


def reading(k, n):
    r = lambda a, b, c: ((a - b) / (b.abs() + 1e-3)).clamp(-c, c)
    best = torch.stack(k).min(0).values
    f = torch.stack([r(k[-1], k[0], 2), r(k[-1], k[-2], 1) * 5 if len(k) > 1 else k[-1] * 0, r(k[-1], best, 1) * 5, k[-1].clamp(max=5) / 2, k[-1] * 0 + 1], -1)
    return torch.nan_to_num(f, nan=5.0)[:, None].expand(-1, n, -1)


# ------------------------------------------------------------------ level 2: researchers
class Controller:
    """R researchers of one shape. ``theta`` [R, N]; everything a researcher sees or remembers stays in its own row."""

    def __init__(self, width=48, sight=KEPT, device="cuda", dtype=torch.float32, lr=1e-3, write=False, early=False):
        self.early = early                                                                   # sees the size of the weights before the first step (see look)
        self.out = R.D + (EXT if write else 0)                                               # write: also writes an update function
        self.width, self.nf, self.sight, self.device, self.dtype = width, NF + sight, sight, device, dtype
        self.layout = ctl_layout(width, self.nf, device, dtype, self.out)
        self.base = torch.cat([R.inverse(lr=lr, wd=1e-4)] + ([ext_base()] if write else [])).to(device, dtype)

    def fresh(self, *keys):
        """One new researcher per key; the initial weights belong to the key, not to the order of creation. Same distribution as nested.Researcher."""
        out = []
        for k in keys:
            r, W = S.rng("fleet researcher", self.width, self.nf, k), []
            for i, s in enumerate(ctl_shapes(self.width, self.nf, self.out)):
                b = 1 / math.sqrt(self.nf if i < 2 else self.width)                            # enc: 1/sqrt(inputs); GRUCell: 1/sqrt(width); the output starts at zero
                W.append(np.zeros(s) if i >= 6 else r.uniform(-b, b, s))
            out.append(np.concatenate([w.reshape(-1) for w in W]))
        return torch.as_tensor(np.stack(out), dtype=self.dtype, device=self.device)

    def bind(self, theta, sees=None):
        """-> who(f [R*Q, tensors, features], h) -> (rules [R*Q, tensors, 12], h). Q trainees per researcher. ``sees`` [R, features]: 0 hides a feature from that row for good."""
        eW, eb, ih, hh, bi, bh, oW, ob = self.layout.split(theta)
        Rn, W = theta.shape[0], self.width

        def who(f, h=None):
            G, n = f.shape[:2]
            k = f.shape[-1]
            f = f[..., :self.nf] if k >= self.nf else torch.cat([f, f.new_zeros(G, n, self.nf - k)], -1)
            q = G // Rn
            x = f.reshape(Rn, q * n, self.nf)
            x = x if sees is None else x * sees[:, None]
            e = torch.tanh(torch.baddbmm(eb[:, None], x, eW.transpose(1, 2)))
            c = e.reshape(Rn, q, n, W).mean(2, keepdim=True).expand(-1, -1, n, -1).reshape(Rn, q * n, W)
            h = torch.zeros(Rn, q * n, W, dtype=f.dtype, device=f.device) if h is None else h
            i = torch.baddbmm(bi[:, None], torch.cat([e, c], -1), ih.transpose(1, 2)).chunk(3, -1)
            j = torch.baddbmm(bh[:, None], h, hh.transpose(1, 2)).chunk(3, -1)
            r, u = torch.sigmoid(i[0] + j[0]), torch.sigmoid(i[1] + j[1])                     # torch.nn.GRUCell
            new = torch.tanh(i[2] + r * j[2])
            h = (1 - u) * new + u * h
            z = torch.baddbmm(ob[:, None], h, oW.transpose(1, 2)).reshape(G, n, self.out)
            z = self.base + z
            return (hold(z, -1.25, 1.25) if self.out == R.D else torch.cat([hold(z[..., :R.D], -1.25, 1.25), hold(z[..., R.D:], -5.0, 5.0)], -1)), h
        who.early = self.early
        return who


SCHEDULE = (0, 1, 2, 3, 4, 5)                                                                 # what is known without looking at the training: time, horizon, kind, place and size of a tensor


def sight(flags, nf, device, dtype=torch.float32):
    """[R, features]: rows with a true flag see everything, the others only the schedule."""
    m = torch.zeros(len(flags), nf, device=device, dtype=dtype)
    m[:, list(SCHEDULE)] = 1
    m[torch.as_tensor(list(flags), dtype=torch.bool, device=device)] = 1
    return m


def through(who, see):
    """The same researchers looking through ``see(features) -> features``. What a researcher sees before its first step belongs to it and stays with it (R000009/F26); ``look`` has
    no default, so a wrapper that forgets it stops with an error."""
    def f(x, h=None):
        return who(see(x), h)
    f.early = who.early
    return f


def fixed(z):
    """Rules that look at nothing: z [R, 12], or [12] for everybody."""
    z = z if z.dim() == 2 else z[None]

    def who(f, h=None):
        return z.repeat_interleave(f.shape[0] // z.shape[0], 0)[:, None].expand(-1, f.shape[1], -1), h
    who.early = False
    return who


# ------------------------------------------------------------------ problems for the small networks
NOISE = {}


def noise(device, dtype, bits=25):
    """One block of normal and one of uniform numbers, drawn on the CPU, so that every device and every order of calls reads the same randomness by position."""
    k = (str(device), dtype)
    if k not in NOISE:
        r = np.random.default_rng(20261227)
        NOISE[k] = tuple(torch.as_tensor(f(2 ** bits, dtype=np.float32), device=device).to(dtype) for f in (r.standard_normal, r.random))
    return NOISE[k]


FAMILY = {"short": dict(layers=(1, 2), hidden=(12, 24), T=(16, 24, 32), scale=1.2, mb=32, tanh=0.0, n=(32, 64)),
          "short_new": dict(layers=(1, 2, 3), hidden=(16, 40), T=(24, 48), scale=1.6, mb=32, tanh=0.0, n=(48, 128)),
          "wide": dict(layers=(1, 2, 3), hidden=(8, 32), T=(32, 64), scale=2.0, mb=16, tanh=0.5, n=(32, 256)),
          "wide_new": dict(layers=(2, 3, 4), hidden=(16, 48), T=(48, 96), scale=2.5, mb=16, tanh=0.5, n=(32, 256))}
# Practice on many kinds of trainings (ledger G21): every call draws one member, the same for all rows. No member is deep, wide, long, badly scaled and noisy at once (condition ``changed`` of
# the second look), and none is wider than 64 (condition ``other``).
FAMILY["varied"] = dict(mix=(FAMILY["wide"], dict(layers=(1, 2), hidden=(32, 64), T=(64, 128), scale=1.0, mb=8, tanh=1.0, n=(32, 256)), dict(layers=(3, 4), hidden=(8, 32), T=(32, 64), scale=3.0, mb=32, tanh=0.0, n=(32, 256)),
                             dict(layers=(2, 3), hidden=(32, 64), T=(96, 128), scale=2.5, mb=4, tanh=0.5, n=(32, 256)), dict(layers=(4, 5), hidden=(16, 32), T=(48, 96), scale=1.5, mb=8, tanh=0.5, n=(32, 256)),
                             dict(layers=(1, 2), hidden=(8, 16), T=(16, 32), scale=2.0, mb=4, tanh=0.0, n=(32, 256))))


class Targets:
    """``streams``: one name per researcher; B problems each. The network's depth and the horizon belong to ``shape`` and are common to all rows of a call;
    everything else (problem, rows, width, activation, scales, initial weights, minibatches) is read by (stream) alone."""

    def __init__(self, pool, streams, shape, B=16, family="short", keep=0.25, cfg=None):
        c, r = cfg or FAMILY[family], S.rng("fleet shape", family, *shape)
        c = c["mix"][int(r.integers(len(c["mix"])))] if "mix" in c else c
        dev, dt = pool.t["X"].device, pool.t["X"].dtype
        self.layers, self.T, self.hmax, self.mb = int(r.choice(c["layers"])), int(r.choice(c["T"])), max(c["hidden"]), c["mb"]
        self.B, self.R, self.G = B, len(streams), B * len(streams)
        self.layout = net_layout(self.layers, self.hmax, str(dev), dt)
        k, L = self.layout.n, self.layout.N
        ix, hid, tanh, sc, off, cut = [], [], [], [], [], []
        ns = pool.cpu_n
        cache = {}
        for s in streams:
            if s not in cache:
                q = S.rng("fleet target", family, *(s if isinstance(s, tuple) else (s,)))
                i = pool.index(family, *(s if isinstance(s, tuple) else (s,)), shape=B, least=c["n"][0], most=c["n"][1])
                cache[s] = (i, q.integers(c["hidden"][0], c["hidden"][1] + 1, B), q.random(B) < c["tanh"], np.exp(q.uniform(-c["scale"], c["scale"], (B, k))), q.integers(0, 2 ** 24, (B, 2)))
            a = cache[s]
            ix.append(a[0]); hid.append(a[1]); tanh.append(a[2]); sc.append(a[3]); off.append(a[4])
        ix = np.concatenate(ix)
        n = ns[ix]
        ho = np.round(keep * n).astype(int)
        T = lambda x, d=None: torch.as_tensor(np.asarray(x), device=dev, dtype=d)
        self.ix, self.n, self.cut_ = T(ix), T(n), T(n - ho)
        t = pool.t
        self.X, self.y, self.Xq, self.yq = t["X"][self.ix], t["y"][self.ix], t["Xq"][self.ix], t["yq"][self.ix]
        self.new = t["fresh"][self.ix].to(dt) if "fresh" in t else None                        # judging banks: only rows that are new count (banks.py)
        self.mask = torch.arange(C, device=dev)[None] < t["k"][self.ix][:, None]
        self.act = None if c["tanh"] == 0 else ~T(np.concatenate(tanh))[:, None, None]          # True = relu
        self.hm = (torch.arange(self.hmax, device=dev)[None] < T(np.concatenate(hid))[:, None])[:, None].to(dt)
        self.hid = T(np.concatenate(hid), dt)
        self.sc = T(np.concatenate(sc), dt)
        self.wsc = self.layout.spread(self.sc)
        self.off = T(np.concatenate(off))
        self.keep, self.cut, self.guard = keep, (True if keep else None), None
        if keep:
            r_ = torch.arange(self.X.shape[1], device=dev)[None]
            self.kw = ((r_ >= self.cut_[:, None]) & (r_ < self.n[:, None])).to(dt)
        self.fan = [None] * k
        self.normal, self.uniform = noise(dev, dt)
        self.ar = torch.arange(self.G, device=dev)[:, None]
        self.r_mb = torch.arange(self.mb, device=dev)[None]

    def init(self, which=0):
        """Ordinary initial weights (He for hidden, 1/width for the output, zero bias), one independent draw per network and ``which``."""
        L = self.layout
        at = (self.off[:, :1] + 104729 * which) % (len(self.normal) - L.N) + torch.arange(L.N, device=self.off.device)[None]
        x = self.normal[at]
        s = []
        for i, sh in enumerate(L.shapes):
            if i % 2:
                s.append(torch.zeros_like(self.hid))
            else:
                last, fan = i == L.n - 2, (torch.full_like(self.hid, float(D)) if i == 0 else self.hid)
                s.append(1 / fan if last else (2 / fan).sqrt())
        return x * L.spread(torch.stack(s, 1)) / self.wsc

    def batch(self, t, which=0):
        """Rows of step t: drawn with replacement from the learning rows that are not kept out."""
        at = (self.off[:, 1:] + 7919 * which + self.mb * t) % (len(self.uniform) - self.mb) + self.r_mb
        i = (self.uniform[at] * self.cut_[:, None]).long().clamp(max=self.X.shape[1] - 1)
        return self.X[self.ar, i], self.y[self.ar, i]

    def batches(self, t, u, which=0):
        """``batch`` for the steps t .. t + u - 1 in one read [u, G, rows, ..]."""
        k = self.mb * torch.arange(t, t + u, device=self.off.device)[:, None, None]
        at = (self.off[None, :, 1:] + 7919 * which + k) % (len(self.uniform) - self.mb) + self.r_mb[None]
        i = (self.uniform[at] * self.cut_[None, :, None]).long().clamp(max=self.X.shape[1] - 1)
        return self.X[self.ar[None], i], self.y[self.ar[None], i]

    def grad(self, P, t, graph, which=0):
        X, y = self.batch(t, which)
        l, G = child_grad(self.layout.split(P * self.wsc), X, y, self.mask, self.act, self.hm)
        return l, self.layout.join(G) * self.wsc

    def judge(self, P):
        return child_loss(self.layout.split(P * self.wsc), self.Xq, self.yq, self.mask, self.act, self.hm, self.new)

    def kept(self, P):
        return child_loss(self.layout.split(P * self.wsc), self.X, self.y, self.mask, self.act, self.hm, self.kw)


# ------------------------------------------------------------------ the one mechanism
class Guard:
    """Keeps one bad training from ruining the lesson of all others; for learning signals only, never used in judging. ``limit``: the meta-gradient that reaches the rules of one network
    in one chunk has at most this norm (in units of the researcher's mean loss; the median is about 0.03, the largest of a fresh researcher 0.2); non-finite parts count as zero, also in
    the state that is handed from chunk to chunk. ``push``: weight of a loss on kept rows that got
    worse than at the start, because a training whose every later state is rejected gives no gradient at all."""

    def __init__(self, limit=0.3, push=0.1, log=None, of=1):
        """``of``: how many recipients' losses are averaged above the researcher's mean loss, so that the limit means the same for one recipient and for eight."""
        self.limit, self.push, self.log, self.of = limit, push, log, of

    def hook(self, B, what="", limit=None):
        B = B * self.of
        def f(g):
            n = g.flatten(1).norm(dim=1) * B
            if self.log is not None:
                self.log.append((what, n.detach().cpu()))
            g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
            if limit is None:
                return g
            n = g.flatten(1).norm(dim=1) * B
            return g * torch.clamp(limit / (n + 1e-12), max=1.0).reshape(-1, *[1] * (g.dim() - 1))
        return f

    def state(self, new, last, B):
        """A network whose state is no longer finite stays at its last finite state and is out of the graph from there on."""
        ok = torch.stack([torch.isfinite(x).all(1) for x in new]).all(0)[:, None]
        out = [torch.where(ok, x, y.detach()) for x, y in zip(new, last)]
        for x in out:
            if x.requires_grad:
                x.register_hook(self.hook(B, "state"))
        return out

    def loss(self, K):
        """[G] how far the kept loss rose above its start, mean over the checkpoints; finite ones only."""
        k = torch.stack([torch.where(torch.isfinite(x), x, x.detach() * 0 + K[0].detach()) for x in K[1:]])
        return self.push * torch.relu(torch.log(k.clamp(min=1e-6) / K[0].detach())).clamp(max=5).mean(0)


MADE = [0]                                                                                   # updates of small networks really made by this process, counted where they are made; every bill is reconciled with it


def drive(who, tr, P, T, h=None, probe=False, which=0, graph=False, seen=None, T0=None, state=None):
    """Train every row of ``tr`` from P for ``T`` steps under ``who`` (nested.drive). Returns (P, state of the researcher, record)."""
    m, v = torch.zeros_like(P), torch.zeros_like(P)
    MADE[0] += T * P.shape[0] if isinstance(tr, Targets) else 0
    old, L, l0, mem, rec = None, None, None, None, {"loss": [], "rules": []}
    K, points = [] if getattr(tr, "cut", None) else None, []
    guard = getattr(tr, "guard", None) if graph else None
    again = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False, preserve_rng_state=False, determinism_check="none") if graph and FAST["again"] and isinstance(tr, Targets) else None
    kept = None if K is None else tr.kept if again is None else functools.partial(again, tr.kept)      # the passes over the kept rows are a third of the memory
    with torch.set_grad_enabled(graph):
        for a in range(0, T, CHUNK):
            f = look(P, m, v, old, L, l0, a, T0 or T, tr.layout, probe, who.early)
            if K is not None:
                K.append(kept(P))
                points.append(P)
                f = torch.cat([f, reading(K, tr.layout.n)], -1)
            f = f if seen is None else seen(f)
            z, h = who(f if guard is None else torch.nan_to_num(f, nan=5.0, posinf=5.0, neginf=-5.0), h)
            if guard is not None and z.requires_grad:
                z.register_hook(guard.hook(tr.B, "rules", guard.limit))
            old, c = m, decode(z[..., :R.D], tr.layout, T0 or T)
            x = z[..., R.D:] if z.shape[-1] > R.D else None
            mem = torch.zeros_like(P) if x is not None and mem is None else mem
            rec["rules"].append(z.detach().mean(1))
            last = (P, m, v)
            go = functools.partial(advance, tr, c, a=a, steps=min(CHUNK, T - a), graph=graph, which=which, x=x)
            if again:                                                                        # keep only the state between chunks and compute each chunk again on the way back
                P, m, v, mem, L = again(go, P=P, m=m, v=v, s=mem)
            else:
                P, m, v, mem, L = go(P=P, m=m, v=v, s=mem)
            if guard is not None:
                P, m, v = guard.state((P, m, v), last, tr.B)
                if mem is not None:
                    mem = torch.where(torch.isfinite(mem), mem, torch.zeros_like(mem))
                    mem.register_hook(guard.hook(tr.B, "state")) if mem.requires_grad else None
                L = torch.nan_to_num(L, nan=10.0, posinf=10.0).clamp(max=1e4)
            l0 = L[:, 0] if l0 is None else l0
            rec["loss"].append(L.detach())
        if K is not None:
            K.append(kept(P))
            points.append(P)
            i = torch.nan_to_num(torch.stack(K).detach(), nan=9e9).argmin(0)
            rec["kept"], rec["chosen"] = K, i
            pick = torch.nn.functional.one_hot(i, len(points)).to(P.dtype).T[..., None]
            P = sum(torch.where(w > 0, p, torch.zeros_like(p)) for w, p in zip(pick, points))
        rec["loss"], rec["end"] = torch.cat(rec["loss"], 1), (points[-1] if points else P, m, v, L)
    return P, h, rec


def outcome(r):
    r = torch.nan_to_num(r, nan=WORST, posinf=WORST).clamp(max=WORST)
    return torch.where(r > 2, 2 + torch.log(r.clamp(min=2) / 2), r)


def investigate(who, tr, J, graph=False, seen=None, h=None):
    """J experiments of 8 steps on copies of the trainee, chosen in view of the earlier ones (nested.investigate)."""
    for _ in range(J):
        _, h, rec = drive(who, tr, tr.init(0), CHUNK, h, True, 0, graph, seen)
        with torch.set_grad_enabled(graph):
            P, m, v, L = rec["end"]
            f = look(P, m, v, None, L, L[:, 0], CHUNK, CHUNK, tr.layout, True)
            if "kept" in rec:
                f = torch.cat([f, reading(rec["kept"], tr.layout.n)], -1)
            _, h = who(f if seen is None else seen(f), h)
    return h


def updates(T):
    """How many updates a network of nominal length T really gets, experiments included, whatever checkpoint is kept in the end. "32" and "64" steps are 48 and 80 updates."""
    return T + 2 * CHUNK


def research(who, tr, J=0, graph=True, fresh=1, seen=None, record=False):
    """All of level 2: experiments, then the constructed algorithm trains FRESH networks for T + 16 - 8 J steps; independent loss relative to the start [G]."""
    h = investigate(who, tr, J, graph, seen) if J else None
    P = tr.init(fresh)
    with torch.no_grad():
        q0 = tr.judge(P)
    P, _, rec = drive(who, tr, P, updates(tr.T) - J * CHUNK, h, False, fresh, graph, seen)
    with torch.set_grad_enabled(graph):
        o = outcome(tr.judge(P) / q0)
        if graph and getattr(tr, "guard", None) is not None and "kept" in rec:
            x = tr.guard.loss(rec["kept"])
            o = o + x - x.detach()                                                           # teaches, but does not enter the loss that is reported or compared (audit 12)
    return (o, rec) if record else o


def clip(g, c=1.0):
    """Per row, so that one diverging row cannot touch another."""
    g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
    n = g.norm(dim=1, keepdim=True)
    return g * torch.clamp(c / (n + 1e-12), max=1.0)
