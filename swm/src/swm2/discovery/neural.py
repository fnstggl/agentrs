"""Learners whose features, hidden state and belief update are all trained across worlds. Nothing here knows a law; there is no term language.

Slow part (weights shared by all worlds): a network that looks at one *sender -> receiver* relation at a time (another entity, the entity itself, a control
channel, a clamp) and turns it into activations, some of which come from a gated hidden state that is carried through the run.
Fast part (one world): what the evidence so far says about every relation. Three ways to compute it, all trained by the error on future, disjoint interventions:

* ``rwm``   A. recurrent world model: the belief is a set of latent vectors; errors of predictions made *before* seeing a run are encoded and drive a recurrent update.
* ``fast``  B. fast weights: the belief is a set of temporary weights; a learned rule writes low-rank changes computed from activations and errors.
* ``sie``   C. structured inference: the evidence is kept as second moments of the learned activations; a recurrent message-passing network with latents for the world,
            every entity (as receiver and as sender) and every relation turns them into coefficients, for as many internal steps as wanted.
* ``solve`` reference: the same activations with a closed-form hierarchical ridge solution whose strengths are trained (conventional last step).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

F_IN = 15
TYPES = 4                                                                      # self, entity, control, clamp


# ---- relations ----------------------------------------------------------------------------------------------------------------------------
def exists(d):
    """Which relations occur anywhere in these runs (index lists: self, entity pairs, controls, clamps)."""
    adj, on, here = d["adj"].amax(1) > 0, d["on"].amax(1) > 0, d["pres"].amax(1) > 0
    M = d["u"].shape[2]
    ls, is_ = here.nonzero(as_tuple=True)
    le, ie, je = adj.nonzero(as_tuple=True)                                    # receiver i, sender j
    lk, ik = (on & here).nonzero(as_tuple=True)
    return ls, is_, le, ie, je, ls.repeat_interleave(M), is_.repeat_interleave(M), torch.arange(M).repeat(len(ls)), lk, ik


def relations(d, index=None):
    """d: y0, x0 [L,T,C,N], u [L,T,M,C,N], on, cl [L,T,N], adj [L,T,N,N], pres [L,T,N]. Only relations that exist are built.
    Returns inputs [T,R,C,F], activity [T,R], flat position (run, receiver, sender) of every relation [R], type ids [N,S].
    S = N entities (itself on the diagonal) + M controls + 1 clamp."""
    y, x = d["y0"].permute(1, 0, 3, 2), d["x0"].permute(1, 0, 3, 2)            # [T,L,N,C]
    u = d["u"].permute(1, 0, 4, 2, 3)                                          # [T,L,N,M,C]
    T, L, N, C = y.shape
    M = u.shape[3]
    S = N + M + 1
    adj, on, pres = d["adj"].transpose(0, 1), d["on"].transpose(0, 1), d["pres"].transpose(0, 1)
    ls, is_, le, ie, je, lc, ic, mc, lk, ik = index or exists(d)
    z = lambda n: torch.zeros(T, n, C)
    yi, yj = y[:, le, ie], y[:, le, je]
    k = torch.zeros(T, len(lk), C)
    k[..., 0] = on[:, lk, ik] * (d["cl"].transpose(0, 1)[:, lk, ik] - y[:, lk, ik, 0])
    A = torch.cat([y[:, ls, is_], yj - yi, u[:, lc, ic, mc], k], 1)
    B = torch.cat([x[:, ls, is_], x[:, le, je] - x[:, le, ie], z(len(lc)), z(len(lk))], 1)
    Q = torch.cat([z(len(ls)), yj, z(len(lc)), z(len(lk))], 1)
    Y = torch.cat([y[:, ls, is_], yi, y[:, lc, ic], y[:, lk, ik]], 1)
    act = torch.cat([pres[:, ls, is_], adj[:, le, ie, je], pres[:, lc, ic], on[:, lk, ik]], 1)
    if C == 2:
        sw = lambda v: v.flip(-1)
        nrm = lambda v: torch.sqrt((v * v).sum(-1, keepdim=True) + 1e-6).expand_as(v)
        h = torch.tensor([1.0, -1.0]).expand_as(A)
    else:
        sw, nrm, h = torch.zeros_like, torch.abs, torch.zeros_like(A)
    n = [len(ls), len(le), len(lc), len(lk)]
    ty = torch.repeat_interleave(torch.arange(4), torch.tensor(n))
    f = torch.cat([torch.stack([A, sw(A), B, sw(B), Q, sw(Q), Y, sw(Y), nrm(A), nrm(B), h], -1), nn.functional.one_hot(ty, TYPES).to(torch.get_default_dtype())[None, :, None].expand(T, -1, C, -1)], -1)
    snd = torch.cat([is_, je, N + mc, torch.full_like(ik, N + M)])
    pos = (torch.cat([ls, le, lc, lk]) * N + torch.cat([is_, ie, ic, ik])) * S + snd
    tt = torch.full((N, S), 1)
    tt[torch.arange(N), torch.arange(N)] = 0
    tt[:, N:N + M] = 2
    tt[:, N + M] = 3
    return f, act, pos, tt, (L, N, S)


class Slow(nn.Module):
    """Activations of every relation at every time. ``step`` form for rollouts, whole-run form for training."""

    def __init__(self, B=16, mem=8, width=48, logs=False, touch=False, code=0):
        super().__init__()
        self.B, self.mem, self.Bs, self.logs = B, mem, B - mem, logs
        if logs:                                                               # sizes also on a logarithmic scale, and activations that can be products of powers of them
            self.enc, self.expo = nn.Linear(2, width, bias=False), nn.Linear(2, self.Bs, bias=False)
            with torch.no_grad():
                self.enc.weight.zero_()
                self.expo.weight.zero_()
                if logs == "wide":                                             # start with many different exponents instead of none
                    self.expo.weight[:, 1] = torch.linspace(-3.0, 1.0, self.Bs)[torch.randperm(self.Bs)]
        self.l1, self.l2 = nn.Linear(F_IN, width), nn.Linear(width, width)
        self.gate, self.lin, self.add = nn.Linear(width, self.Bs), nn.Linear(F_IN, self.Bs), nn.Linear(width, self.Bs)
        self.inw = nn.Linear(width + F_IN, mem)                                # candidate content of the hidden state
        self.fg = nn.Linear(width + mem, mem)                                  # how fast it changes, depending on itself (allows latches)
        with torch.no_grad():
            self.fg.bias.uniform_(-3.0, 0.0)
            self.add.weight.mul_(0.3)
        self.touch = nn.Linear(mem, self.Bs, bias=False) if touch and mem else None     # hidden state also scales the present activations (last, so older seeds give the same weights)
        if code:                                                               # numbers that belong to a world and bend the functions themselves: thresholds (bend) and exponents (power)
            self.bend, self.power = nn.Linear(code, width, bias=False), nn.Linear(code, 2 * self.Bs, bias=False)
            with torch.no_grad():
                self.bend.weight.mul_(0.5)
                self.power.weight.mul_(0.5)

    def pre(self, f, code=None):
        """code [R,Z]: numbers of the world every relation belongs to."""
        if self.logs:
            z = torch.log(f[..., 8:10] + 0.05)                                 # size of the relative rate and of the relative position
            a, e = self.l1(f) + self.enc(z), self.expo(z)
            if code is not None:
                a = a + self.bend(code)[:, None]
                e = e + (self.power(code).view(-1, 1, self.Bs, 2) * z[..., None, :]).sum(-1)
            h = torch.tanh(a)
            h = h + torch.tanh(self.l2(h))
            st = self.gate(h) * torch.exp(e.clamp(-4, 4)) * self.lin(f) + self.add(h)
        else:
            h = torch.tanh(self.l1(f))
            h = h + torch.tanh(self.l2(h))
            st = self.gate(h) * self.lin(f) + self.add(h)
        return h, st, torch.tanh(self.inw(torch.cat([h, f], -1)))

    def cell(self, h, c, s, part=1.0):
        """``part``: which part of a measured step passes (the share that is replaced follows, so finer steps end in the same place)."""
        g = torch.sigmoid(self.fg(torch.cat([h, s], -1)))
        if part != 1.0:
            g = 1 - (1 - g).clamp(min=1e-6) ** part
        return s + g * (c - s)

    def join(self, st, s):
        """All activations: the present ones (multiplied by what the hidden state says, if ``touch``) and the hidden state itself."""
        return torch.cat([st if self.touch is None else st * (1 + self.touch(s)), s], -1)

    def forward(self, f, act, code=None, part=1.0, starts=False):
        """f [T,R,C,F], act [T,R] -> [T,R,C,B]. ``starts``: only the hidden state before every time instead."""
        h, st, c = self.pre(f) if code is None else self.pre(f, code)
        m = act[:, :, None, None]
        if not self.mem:
            return st * m
        s, out = torch.zeros(c.shape[1:]), []
        for hh, cc in zip(h.unbind(0), (c * m).unbind(0)):
            if starts:
                out.append(s)
            s = self.cell(hh, cc, s, part)
            if not starts:
                out.append(s)
        if starts:
            return torch.stack(out)
        return self.join(st * m, torch.stack(out))


# ---- belief updates ---------------------------------------------------------------------------------------------------------------------------
class SIE(nn.Module):
    """C. Learned inference on second moments. State: coefficient table w [W,N,S,B] decoded from latents plus a directly written part."""

    def __init__(self, B, D=48, iters=2, warm=True, width=None):
        super().__init__()
        self.B, self.D, self.iters, self.warm = B, D, iters, warm
        k = 7 * B + 6 + TYPES + 4 * D
        w = width or 2 * D
        self.msg = nn.Sequential(nn.Linear(k, w), nn.Tanh(), nn.Linear(w, w), nn.Tanh())
        self.up = nn.ModuleDict({n: nn.GRUCell(w, D) for n in ("e", "r", "s", "w")})
        self.dec = nn.Sequential(nn.Linear(4 * D + TYPES, w), nn.Tanh(), nn.Linear(w, B))
        self.step = nn.Linear(w, 2 * B)
        self.prior = nn.Parameter(torch.zeros(TYPES, B))
        self.lam = nn.Parameter(torch.full((2, TYPES, B), 1.0))
        with torch.no_grad():
            self.dec[2].weight.mul_(0.02)
            self.dec[2].bias.zero_()
            self.step.weight.mul_(0.02)
            self.step.bias.zero_()

    def init(self, W, N, S, ty):
        z = lambda *s: torch.zeros(W, *s, self.D)
        return {"e": z(N, S), "r": z(N), "s": z(S), "w": z(), "q": torch.zeros(W, N, S, self.B), "t": nn.functional.one_hot(ty, TYPES).to(torch.get_default_dtype()).expand(W, N, S, TYPES)}

    def ctx(self, st):
        W, N, S = st["e"].shape[:3]
        ex = lambda v, d: v.unsqueeze(d).expand(W, N, S, self.D)
        return torch.cat([st["e"], ex(st["r"], 2), ex(st["s"], 1), st["w"][:, None, None].expand(W, N, S, self.D)], -1)

    def coef(self, st):
        return st["t"] @ self.prior + st["q"] + self.dec(torch.cat([self.ctx(st), st["t"]], -1))

    def forward(self, st, ev, last, live, iters=None):
        """ev/last: (G [W,N,P,P], b [W,N,P], n [W]) in units of the target scale, divided by n; live [W,N,S] existing relations."""
        W, N, S = live.shape
        B = self.B
        lf = live[..., None]
        sol = solve2(ev, st["t"], self.lam, live, B) if self.warm else torch.zeros(W, N, S, B)
        dg = lambda e: torch.diagonal(e[0], dim1=-2, dim2=-1).view(W, N, S, B)
        g = lambda e, c: (e[1] - (e[0] @ c.reshape(W, N, S * B, 1))[..., 0]).view(W, N, S, B)
        da, dl = dg(ev), dg(last)
        ln = torch.log(ev[2] + 1).view(-1, 1, 1, 1).expand(W, N, S, 1) / 6
        for _ in range(iters or self.iters):
            c = self.coef(st) * lf
            ga, gl = g(ev, c), g(last, c)
            ra = (ev[3] - (c * (ev[1].view(W, N, S, B) + ga)).sum((2, 3))).clamp(min=0)   # unexplained share per receiver, all evidence and newest run
            rl = (last[3] - (c * (last[1].view(W, N, S, B) + gl)).sum((2, 3))).clamp(min=0)
            sc = [torch.sqrt(v + 1e-4)[:, :, None, None].expand(W, N, S, 1).clamp(max=3) for v in (ra, rl)]
            sq = lambda v: torch.asinh(4 * v)
            tk = torch.cat([sq(ga), sq(gl), torch.log(da + 1e-3) / 3, torch.log(dl + 1e-3) / 3, sq(c) / 2, sq(sol) / 2, sq(ga / (da + 0.02)) / 2, ln, *sc, live[..., None],
                            torch.zeros(W, N, S, 2), st["t"], self.ctx(st)], -1)
            m = self.msg(tk) * lf
            nz = lambda d: lf.sum(d).clamp(min=1)
            D = self.D
            e = self.up["e"](m.reshape(-1, m.shape[-1]), st["e"].reshape(-1, D)).view(W, N, S, D)
            r = self.up["r"]((m.sum(2) / nz(2)).reshape(-1, m.shape[-1]), st["r"].reshape(-1, D)).view(W, N, D)
            s = self.up["s"]((m.sum(1) / nz(1)).reshape(-1, m.shape[-1]), st["s"].reshape(-1, D)).view(W, S, D)
            w = self.up["w"](m.sum((1, 2)) / lf.sum((1, 2)).clamp(min=1), st["w"])
            a, k = self.step(m).chunk(2, -1)
            pull = (sol - self.coef(st)) if self.warm else ga / (da + 0.02)
            q = st["q"] + torch.sigmoid(k + (2.0 if self.warm else -1.0)) * pull + a          # written part: learned move toward the solved coefficients
            st = {"e": e, "r": r, "s": s, "w": w, "q": q * lf, "t": st["t"]}
        return st


class _Spd(torch.autograd.Function):
    """x = A^-1 b by Cholesky; the derivative reuses the factor (dA -> -A^-1 g x^T), which is far cheaper than differentiating the factorisation."""

    @staticmethod
    def forward(ctx, A, b):
        L, bad = torch.linalg.cholesky_ex(A)
        if bool((bad > 0).any()):
            L = torch.linalg.cholesky(A + 1e-3 * A.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * torch.eye(A.shape[-1]))
        x = torch.cholesky_solve(b, L)
        ctx.save_for_backward(L, x)
        return x

    @staticmethod
    def backward(ctx, g):
        L, x = ctx.saved_tensors
        y = torch.cholesky_solve(g, L)
        return -y @ x.transpose(-1, -2), y


def spd(A, b):
    """Solves A x = b for symmetric positive definite A."""
    return _Spd.apply(A, b)


def solve2(ev, t, lam, live, B, only_shared=False, only_own=False):
    """Two-level ridge: coefficients shared by all relations of a type, then deviations of single relations. ``lam`` = trained log strengths [2,TYPES,B]."""
    G, b, n = ev[:3]
    W, N, P = b.shape
    S = P // B
    Z = (t[..., None, :, None] * torch.eye(B)[None, None, None, :, None, :]).reshape(W, N, P, TYPES * B)      # relation columns -> shared columns
    Z = Z * live[..., None].expand(W, N, S, B).reshape(W, N, P, 1)
    GZ = G @ Z
    own = (live.sum(-1) > 0).to(b.dtype).sum(1).clamp(min=1)                     # entities of this world; padding to the largest world of the batch must not count
    A = (Z.transpose(-1, -2) @ GZ).sum(1) / own.view(-1, 1, 1)
    r = (Z * b[..., None]).sum(2).sum(1) / own.view(-1, 1)
    s0 = (1.0 / n.clamp(min=1.0)).view(-1, 1)
    if only_own:
        l1 = (t @ torch.exp(lam[1])).reshape(W, N, P) * s0[:, None] * 24 + 1e-4
        return spd(G + torch.diag_embed(l1), b[..., None])[..., 0].view(W, N, S, B) * live[..., None]
    c0 = spd(A + torch.diag_embed(torch.exp(lam[0]).reshape(1, -1) * s0 * 24 + 1e-4), r[..., None])
    cs = (Z @ c0[:, None])[..., 0]
    if only_shared:
        return cs.view(W, N, S, B) * live[..., None]
    rr = b - (G @ cs[..., None])[..., 0]
    l1 = (t @ torch.exp(lam[1])).reshape(W, N, P) * s0[:, None] * 24 + 1e-4
    d = spd(G + torch.diag_embed(l1), rr[..., None])[..., 0]
    return (cs + d).view(W, N, S, B) * live[..., None]


class Solve(nn.Module):
    """Reference belief: the two-level ridge with trained strengths; no learned computation at adaptation time."""

    def __init__(self, B, **_):
        super().__init__()
        self.B = B
        self.lam = nn.Parameter(torch.full((2, TYPES, B), 1.0))
        self.prior = nn.Parameter(torch.zeros(TYPES, B))

    def init(self, W, N, S, ty):
        return {"t": nn.functional.one_hot(ty, TYPES).to(torch.get_default_dtype()).expand(W, N, S, TYPES), "c": torch.zeros(W, N, S, self.B)}

    def coef(self, st):
        return st["t"] @ self.prior + st["c"]

    def forward(self, st, ev, last, live, iters=None):
        W, N, S = live.shape
        c0 = (st["t"] @ self.prior) * live[..., None]
        e = (ev[0], ev[1] - (ev[0] @ c0.reshape(W, N, -1, 1))[..., 0], ev[2])
        return dict(st, c=solve2(e, st["t"], self.lam, live, self.B))


class Fast(nn.Module):
    """B. Fast weights: w is a temporary weight table, changed only by learned low-rank writes; no evidence is stored.
    Write for a run: dw[i,s] = sum_r A_r(relation state) * mean_t[ err * key_r(activation, err) ] mapped back through value_r, plus a gated decay. Several sweeps per run."""

    def __init__(self, B, D=48, iters=4, rank=6, **_):
        super().__init__()
        self.B, self.D, self.iters, self.R = B, D, iters, rank
        self.key = nn.Sequential(nn.Linear(B + 3, 32), nn.Tanh(), nn.Linear(32, rank))
        self.val = nn.Linear(rank, B, bias=False)
        k = 3 * B + rank + 4 + TYPES + 3 * D
        self.msg = nn.Sequential(nn.Linear(k, 2 * D), nn.Tanh(), nn.Linear(2 * D, 2 * D), nn.Tanh())
        self.up = nn.ModuleDict({n: nn.GRUCell(2 * D, D) for n in ("e", "r", "w")})
        self.out = nn.Linear(2 * D, 2 * B + rank)
        self.prior = nn.Parameter(torch.zeros(TYPES, B))
        with torch.no_grad():
            self.out.weight.mul_(0.05)
            self.out.bias.copy_(torch.cat([torch.full((B,), -2.0), torch.full((B,), -4.0), torch.zeros(rank)]))

    def init(self, W, N, S, ty):
        z = lambda *s: torch.zeros(W, *s, self.D)
        return {"e": z(N, S), "r": z(N), "w": z(), "c": torch.zeros(W, N, S, self.B), "d": torch.zeros(W, N, S, self.B), "k": 0,
                "t": nn.functional.one_hot(ty, TYPES).to(torch.get_default_dtype()).expand(W, N, S, TYPES)}

    def coef(self, st):
        return st["t"] @ self.prior + st["c"]

    def forward(self, st, psi, r, wt, live, iters=None):
        """psi [W,Q,N,S,B] activations of the newest run (Q = time x component), r [W,Q,N] targets in scale units, wt [W,Q,N] weights."""
        W, Q, N, S, B = psi.shape
        nw = wt.sum(1).clamp(min=1)
        d = (psi ** 2 * wt[..., None, None]).sum(1) / nw[..., None, None]
        k = st["k"] + 1
        dd = st["d"] + (d - st["d"]) / min(k, 4)
        st = dict(st, k=k, d=dd)
        lf = live[..., None]
        for _ in range(iters or self.iters):
            c = self.coef(st) * lf
            err = (r - (psi * c[:, None]).sum((3, 4))) * wt
            ee = torch.sqrt((err ** 2).sum(1) / nw + 1e-6)
            e4 = err[..., None, None].expand(W, Q, N, S, 1)
            g = (e4 * psi).sum(1) / nw[..., None, None]
            ky = self.key(torch.cat([psi / torch.sqrt(dd[:, None] + 0.02), torch.tanh(e4), torch.tanh(e4.abs()), ee[:, None, :, None, None].expand(W, Q, N, S, 1)], -1))
            wr = (e4 * ky).sum(1) / nw[..., None, None]                         # [W,N,S,rank]
            ex = lambda v, a: v.unsqueeze(a).expand(W, N, S, self.D)
            sq = lambda v: torch.asinh(4 * v)
            tk = torch.cat([sq(g), torch.log(dd + 1e-3) / 3, sq(c) / 2, sq(wr), ee[:, :, None, None].expand(W, N, S, 1).clamp(max=3), torch.full((W, N, S, 1), np.log(k) / 3), lf,
                            torch.zeros(W, N, S, 1), st["t"], st["e"], ex(st["r"], 2), st["w"][:, None, None].expand(W, N, S, self.D)], -1)
            m = self.msg(tk) * lf
            D = self.D
            e = self.up["e"](m.reshape(-1, 2 * D), st["e"].reshape(-1, D)).view(W, N, S, D)
            rr = self.up["r"]((m.sum(2) / lf.sum(2).clamp(min=1)).reshape(-1, 2 * D), st["r"].reshape(-1, D)).view(W, N, D)
            w = self.up["w"](m.sum((1, 2)) / lf.sum((1, 2)).clamp(min=1), st["w"])
            o = self.out(m)
            eta, dec, amp = torch.sigmoid(o[..., :B]), torch.sigmoid(o[..., B:2 * B]), o[..., 2 * B:]
            tot = (d * lf).sum((2, 3), keepdim=True) + 0.02                    # a step of this size cannot overshoot
            dc = 1.5 * eta * g / tot * 4 + self.val(amp * wr) - 0.2 * dec * st["c"]
            st = dict(st, e=e, r=rr, w=w, c=(st["c"] + dc.clamp(-1.5, 1.5)) * lf)
        return st


class RWM(nn.Module):
    """A. Recurrent world model: belief = latents only. Prediction errors, activations and predictions of a run are encoded, pooled over time and drive GRUs.
    The coefficients that the decoder uses are a function of the latents, so everything known about the world has to live in them."""

    def __init__(self, B, D=48, iters=2, **_):
        super().__init__()
        self.B, self.D, self.iters = B, D, iters
        self.enc = nn.Sequential(nn.Linear(2 * B + 4, 64), nn.Tanh(), nn.Linear(64, 2 * D))
        self.msg = nn.Sequential(nn.Linear(2 * D + 4 * D + TYPES + 2, 2 * D), nn.Tanh(), nn.Linear(2 * D, 2 * D), nn.Tanh())
        self.up = nn.ModuleDict({n: nn.GRUCell(2 * D, D) for n in ("e", "r", "s", "w")})
        self.dec = nn.Sequential(nn.Linear(4 * D + TYPES, 2 * D), nn.Tanh(), nn.Linear(2 * D, B))
        self.prior = nn.Parameter(torch.zeros(TYPES, B))
        with torch.no_grad():
            self.dec[2].weight.mul_(0.1)

    init = SIE.init
    ctx = SIE.ctx
    coef = SIE.coef

    def forward(self, st, psi, r, wt, live, iters=None):
        W, Q, N, S, B = psi.shape
        nw = wt.sum(1).clamp(min=1)[..., None, None]
        lf = live[..., None]
        st = dict(st, k=st.get("k", 0) + 1)
        for _ in range(iters or self.iters):
            c = self.coef(st) * lf
            part = psi * c[:, None]
            pr = part.sum((3, 4))
            err = (r - pr) * wt
            z = lambda v: v[..., None, None].expand(W, Q, N, S, 1)
            tk = torch.cat([psi, torch.tanh(z(err)) * psi, z(torch.tanh(err)), z(torch.tanh(pr)), torch.tanh(part.sum(-1, keepdim=True)), z(err.abs().clamp(max=3))], -1)
            ev = (self.enc(tk) * wt[..., None, None]).sum(1) / nw
            m = self.msg(torch.cat([ev, self.ctx(st), st["t"], lf, torch.full((W, N, S, 1), np.log(st["k"]) / 3)], -1)) * lf
            D = self.D
            e = self.up["e"](m.reshape(-1, 2 * D), st["e"].reshape(-1, D)).view(W, N, S, D)
            rr = self.up["r"]((m.sum(2) / lf.sum(2).clamp(min=1)).reshape(-1, 2 * D), st["r"].reshape(-1, D)).view(W, N, D)
            s = self.up["s"]((m.sum(1) / lf.sum(1).clamp(min=1)).reshape(-1, 2 * D), st["s"].reshape(-1, D)).view(W, S, D)
            w = self.up["w"](m.sum((1, 2)) / lf.sum((1, 2)).clamp(min=1), st["w"])
            st = dict(st, e=e, r=rr, s=s, w=w)
        return st


class GD(nn.Module):
    """Baseline for B: ordinary gradient descent on the temporary weights (delta rule) with trained scalar rates, one per relation type and activation."""

    def __init__(self, B, iters=4, **_):
        super().__init__()
        self.B, self.iters = B, iters
        self.eta = nn.Parameter(torch.full((TYPES, B), 0.0))
        self.dec = nn.Parameter(torch.full((TYPES, B), -5.0))
        self.prior = nn.Parameter(torch.zeros(TYPES, B))

    init = Solve.init
    coef = Solve.coef

    def forward(self, st, psi, r, wt, live, iters=None):
        nw = wt.sum(1).clamp(min=1)
        d = (psi ** 2 * wt[..., None, None]).sum(1) / nw[..., None, None]
        lf = live[..., None]
        tot = (d * lf).sum((2, 3), keepdim=True) + 0.02
        eta, dec = st["t"] @ torch.exp(self.eta), st["t"] @ torch.sigmoid(self.dec)
        for _ in range(iters or self.iters):
            c = self.coef(st) * lf
            err = (r - (psi * c[:, None]).sum((3, 4))) * wt
            g = (err[..., None, None] * psi).sum(1) / nw[..., None, None]
            st = dict(st, c=(st["c"] + eta * g / tot - dec * st["c"]) * lf)
        return st


class Tied(nn.Module):
    """D. Structured closed-form inference: relations are not independent. Every entity gets a few numbers as a sender and as a receiver, and a relation's coefficients are
    products of them: c[i,s] = shared + sum_r p[i,r] * q[s,r] * D[r] + own deviation. Unrolled alternating least squares; every strength and the directions D are trained across
    worlds, so what is learned is *how knowledge about one relation constrains the others*. The deviation keeps the model complete when the structure is wrong."""

    def __init__(self, B, iters=3, rank=3, **_):
        super().__init__()
        self.B, self.iters, self.R = B, iters, rank
        self.lam = nn.Parameter(torch.full((2, TYPES, B), 1.0))
        self.prior = nn.Parameter(torch.zeros(TYPES, B))
        self.D = nn.Parameter(torch.randn(rank, TYPES, B) * 0.3)
        self.q0 = nn.Parameter(torch.ones(TYPES, rank) + 0.1 * torch.randn(TYPES, rank))
        self.p0 = nn.Parameter(torch.ones(rank))
        self.lp = nn.Parameter(torch.zeros(2, rank))
        self.trust = nn.Parameter(torch.tensor(-1.0))

    init = Solve.init
    coef = Solve.coef

    def forward(self, st, ev, last, live, iters=None):
        W, N, S = live.shape
        B, R = self.B, self.R
        G, b, n = ev[:3]
        lf = live[..., None]
        t = st["t"]
        s0 = (24.0 / n.clamp(min=1.0)).view(-1, 1, 1)
        c0 = (t @ self.prior) * lf
        res = lambda c: b - (G @ c.reshape(W, N, S * B, 1))[..., 0]
        shared = solve2((G, res(c0), n), t, self.lam, live, B, only_shared=True)               # what all relations of a type have in common
        base = c0 + shared
        r = res(base)
        E = torch.einsum("wnst,rtb->wnsrb", t, self.D) * lf[..., None]                       # [W,N,S,R,B]
        q = torch.einsum("wnst,tr->wnsr", t * lf, self.q0).sum(1) / lf.sum(1).clamp(min=1)    # sender numbers [W,S,R], over the relations that exist
        q0 = q
        p = self.p0.expand(W, N, R)
        lp, eye = torch.exp(self.lp), torch.eye(R)
        for _ in range(iters or self.iters):
            Z = (E * q[:, None, :, :, None]).transpose(-1, -2).reshape(W, N, S * B, R)        # receiver step
            A = Z.transpose(-1, -2) @ (G @ Z) + (lp[0] * eye) * s0[..., None] * 0.1 + 1e-4 * eye
            p = torch.linalg.solve(A, (Z.transpose(-1, -2) @ r[..., None])[..., 0] + lp[0] * self.p0 * s0 * 0.1 + 1e-4 * self.p0)
            Y = (E * p[:, :, None, :, None]).transpose(-1, -2)                                # sender step: [W,N,S,B,R]; unknowns q of all S senders together
            GY = torch.einsum("wnasb,wnsbr->wnasr", G.view(W, N, S * B, S, B), Y).reshape(W, N, S, B, S, R)
            H = torch.einsum("wnabr,wnabsq->warsq", Y, GY).reshape(W, S * R, S * R)
            g = torch.einsum("wnsbr,wnsb->wsr", Y, r.view(W, N, S, B)).reshape(W, S * R)
            pr = (lp[1].repeat(S)) * s0[:, 0] * 0.1 + 1e-4
            q = torch.linalg.solve(H + torch.diag_embed(pr.expand(W, S * R)), g + pr * q0.reshape(W, S * R)).view(W, S, R)
        low = torch.einsum("wnsrb,wnr,wsr->wnsb", E, p, q)
        k = 2 * torch.sigmoid(self.trust)
        c = base + k * low
        d = solve2((G, res(c), n), t, self.lam, live, B, only_own=True)
        return dict(st, c=(c + d) - (t @ self.prior), p=p, q=q)


class Refine(SIE):
    """C'. Closed-form belief plus a learned correction that starts at exactly zero. Anything gained over ``solve`` is therefore the work of the learned inference:
    recurrent messages between the world, the entities (as receivers and senders) and the relations, with latents that persist from run to run."""

    def __init__(self, B, D=48, iters=2, **_):
        super().__init__(B, D, iters, True)
        with torch.no_grad():
            self.dec[2].weight.zero_()
            self.step.weight.zero_()

    def init(self, W, N, S, ty):
        st = super().init(W, N, S, ty)
        return dict(st, a=torch.zeros(W, N, S, self.B))

    def forward(self, st, ev, last, live, iters=None):
        W, N, S = live.shape
        B, D, lf = self.B, self.D, live[..., None]
        c0 = (st["t"] @ self.prior) * lf
        res = (ev[0], ev[1] - (ev[0] @ c0.reshape(W, N, -1, 1))[..., 0], ev[2])
        sol = solve2(res, st["t"], self.lam, live, B)
        dg = lambda e: torch.diagonal(e[0], dim1=-2, dim2=-1).view(W, N, S, B)
        g = lambda e, c: (e[1] - (e[0] @ c.reshape(W, N, S * B, 1))[..., 0]).view(W, N, S, B)
        da, dl = dg(ev), dg(last)
        ln = torch.log(ev[2] + 1).view(-1, 1, 1, 1).expand(W, N, S, 1) / 6
        sq = lambda v: torch.asinh(4 * v)
        st = dict(st, q=(sol + st["a"]) * lf)
        for _ in range(iters or self.iters):
            c = self.coef(st) * lf
            ga, gl = g(ev, c), g(last, c)
            ra = (ev[3] - (c * (ev[1].view(W, N, S, B) + ga)).sum((2, 3))).clamp(min=0)
            rl = (last[3] - (c * (last[1].view(W, N, S, B) + gl)).sum((2, 3))).clamp(min=0)
            sc = [torch.sqrt(v + 1e-4)[:, :, None, None].expand(W, N, S, 1).clamp(max=3) for v in (ra, rl)]
            tk = torch.cat([sq(ga), sq(gl), torch.log(da + 1e-3) / 3, torch.log(dl + 1e-3) / 3, sq(c) / 2, sq(sol) / 2, sq(ga / (da + 0.02)) / 2, ln, *sc, lf,
                            torch.zeros(W, N, S, 2), st["t"], self.ctx(st)], -1)
            m = self.msg(tk) * lf
            nz = lambda d: lf.sum(d).clamp(min=1)
            e = self.up["e"](m.reshape(-1, m.shape[-1]), st["e"].reshape(-1, D)).view(W, N, S, D)
            r = self.up["r"]((m.sum(2) / nz(2)).reshape(-1, m.shape[-1]), st["r"].reshape(-1, D)).view(W, N, D)
            s = self.up["s"]((m.sum(1) / nz(1)).reshape(-1, m.shape[-1]), st["s"].reshape(-1, D)).view(W, S, D)
            w = self.up["w"](m.sum((1, 2)) / lf.sum((1, 2)).clamp(min=1), st["w"])
            u, k = self.step(m).chunk(2, -1)
            a = (torch.sigmoid(k + 2.0) * st["a"] + u) * lf                                   # the correction is remembered, and can be forgotten
            st = {"e": e, "r": r, "s": s, "w": w, "a": a, "q": (sol + a) * lf, "t": st["t"]}
        return st


class Recall(nn.Module):
    """E. Evidence with a memory of where it came from. The learner keeps what every single run said and decides anew, after each run, which of its past experience still applies:
    a learned network looks at how well each remembered run agrees with the present belief and with a belief built mostly from the newest runs, and weighs it before the belief is
    solved again. Old evidence that a changed law has made false can so be dropped, and taken up again. Starts as 'trust everything', which is exactly ``solve``."""

    def __init__(self, B, D=48, iters=2, **_):
        super().__init__()
        self.B, self.iters, self.said = B, iters, None
        self.lam = nn.Parameter(torch.full((2, TYPES, B), 1.0))
        self.prior = nn.Parameter(torch.zeros(TYPES, B))
        self.fade = nn.Parameter(torch.tensor(0.0))                            # how fast the comparison belief forgets
        self.net = nn.Sequential(nn.Linear(13, D), nn.Tanh(), nn.Linear(D, D), nn.Tanh(), nn.Linear(D, 1))
        with torch.no_grad():
            self.net[4].weight.zero_()
            self.net[4].bias.fill_(2.5)

    init = Solve.init
    coef = Solve.coef

    def forward(self, st, ev, live, iters=None):
        """ev: G [W,J,N,P,P], b [W,J,N,P], yy [W,J,N], n [W,J] of every remembered run (sums, rates in scale units)."""
        G, b, yy, n = ev
        W, J, N = yy.shape
        S = live.shape[2]
        c0 = (st["t"] @ self.prior) * live[..., None]
        z0 = c0.reshape(W, N, -1)
        Gz = (G @ z0[:, None, :, :, None])[..., 0]
        here = (live.sum(-1) > 0).to(b.dtype)
        cnt = here.sum(1).clamp(min=1)

        def solve(a):                                                          # a [W,J,N]
            m = ((a * here[:, None]).sum(2) / cnt[:, None] * n).sum(1).clamp(min=1)
            v = m.view(-1, 1, 1)
            A = torch.einsum("wjn,wjnpq->wnpq", a, G) / v[..., None]
            return solve2((A, torch.einsum("wjn,wjnp->wnp", a, b - Gz) / v, m), st["t"], self.lam, live, self.B)

        def miss(c):                                                           # mean squared error of every remembered run under coefficients c0 + c
            z = (c0 + c).reshape(W, N, -1)[:, None]
            Gc = (G @ z[..., None])[..., 0]
            return ((yy - 2 * (z * b).sum(-1) + (z * Gc).sum(-1)) / n[..., None]).clamp(min=0)

        age = torch.arange(J - 1, -1, -1, dtype=b.dtype)
        one = torch.ones(W, J, N)
        lg = lambda v: torch.log(v + 1e-3) / 3
        wm = lambda v: ((v * here[:, None]).sum(2, keepdim=True) / cnt.view(-1, 1, 1)).expand(W, J, N)
        base = yy / n[..., None]
        c = solve(one)
        if J > 1:
            new = miss(solve(torch.exp(-nn.functional.softplus(self.fade) * age).view(1, -1, 1) * one))
            ts = [lg(new), lg(wm(new)), lg(base), lg(wm(base)), (age / 8).view(1, -1, 1) * one, one * np.log(J) / 3, (age == 0).to(b.dtype).view(1, -1, 1) * one]
            for _ in range(iters or self.iters):
                e = miss(c)
                w = wm(e)
                last, lw = e[:, -1:].expand_as(e), w[:, -1:].expand_as(e)
                o = self.net(torch.stack([lg(e), lg(w), lg(last), lg(lw), lg(w) - lg(wm(base)), lg(w) - lg(wm(new)), *ts], -1))[..., 0]
                a = torch.sigmoid(o)
                if self.said is not None:
                    self.said.append((J, o, here))
                c = solve(a)
            st = dict(st, a=a)
        return dict(st, c=c)


class Revise(nn.Module):
    """G. Belief revision by competing histories. After every run the learner compares the hypotheses "everything before run s no longer holds" for all s, judging each one by
    how well a belief built without a recent run predicts that run (never by runs the belief already contains), and by how surprising run s was to a belief built from everything before
    it. What these signs mean, how much of the old evidence survives, and when to do nothing is learned across worlds; it starts as 'keep everything', which is ``solve``."""
    F = 11

    trace = None                                                               # a list here collects ``counted`` of every belief asked for

    def __init__(self, B, D=48, **_):
        super().__init__()
        self.B, self.said = B, None
        self.lam = nn.Parameter(torch.full((2, TYPES, B), 1.0))
        self.prior = nn.Parameter(torch.zeros(TYPES, B))
        self.net = nn.Sequential(nn.Linear(self.F, D), nn.Tanh(), nn.Linear(D, D), nn.Tanh(), nn.Linear(D, 1))
        self.lin, self.stay = nn.Linear(self.F, 1, bias=False), nn.Parameter(torch.tensor(4.0))
        self.left = nn.Linear(self.F, 1)                                       # weight that old evidence keeps when it is set aside
        with torch.no_grad():
            for w in (self.net[4].weight, self.net[4].bias, self.lin.weight, self.left.weight):
                w.zero_()
            self.left.bias.fill_(-3.0)

    init = Solve.init
    coef = Solve.coef

    def finish(self, st, solve, G, b, b0, yy, n, a, g, live):
        """The belief from the runs that still count, with weights a."""
        return solve((G * g[..., None]).sum(1), (b0 * g).sum(1), (n * a).sum(1))

    def forward(self, st, ev, live, iters=None):
        G, b, yy, n = ev
        W, J, N = yy.shape
        c0 = (st["t"] @ self.prior) * live[..., None]
        z0 = c0.reshape(W, N, -1)
        b0 = b - (G @ z0[:, None, :, :, None])[..., 0]
        here = (live.sum(-1) > 0).to(b.dtype)
        cnt = here.sum(1).clamp(min=1)

        def solve(Gs, bs, ns):                                                 # sums over the runs that count
            m = ns.clamp(min=1)
            return solve2((Gs / m.view(-1, 1, 1, 1), bs / m.view(-1, 1, 1), m), st["t"], self.lam, live, self.B)

        def miss(c, j):                                                        # unexplained share of run j under coefficients c0 + c
            z = (c0 + c).reshape(W, N, -1)
            e = yy[:, j] - 2 * (z * b[:, j]).sum(-1) + (z * (G[:, j] @ z[..., None])[..., 0]).sum(-1)
            return torch.log(((e.clamp(min=0) * here).sum(1) / ((yy[:, j] * here).sum(1) + 1e-6)).clamp(max=30) + 0.003)

        if J == 1:
            one = torch.ones(W, 1)
            self.counted = one
            if self.trace is not None:
                self.trace.append(one)
            return dict(st, c=self.finish(st, solve, G, b, b0, yy, n, one, one[:, :, None, None], live))
        with torch.no_grad():
            suf = [(G[:, s:].sum(1), b0[:, s:].sum(1), n[:, s:].sum(1)) for s in range(J)]
            out = lambda s, h: miss(solve(suf[s][0] - G[:, h], suf[s][1] - b0[:, h], suf[s][2] - n[:, h]), h)
            sc = torch.stack([out(s, J - 1) if s == J - 1 else 0.5 * (out(s, J - 1) + out(s, J - 2)) for s in range(J)], 1)                    # [W,J]
            su = torch.stack([miss(torch.zeros_like(c0) if s == 0 else solve(suf[0][0] - suf[s][0], suf[0][1] - suf[s][1], suf[0][2] - suf[s][2]), s) for s in range(J)], 1)
            mean = torch.cumsum(su, 1) / torch.arange(1, J + 1)
            one, k = torch.ones(W, J), torch.arange(J, dtype=b.dtype)
            f = torch.stack([sc[:, :1] - sc, sc.min(1, keepdim=True)[0] - sc, sc / 3, torch.cat([su[:, :1] * 0, su[:, 1:] - mean[:, :-1]], 1), (su - sc[:, :1]) / 3, su / 3, one * (J - k) / 8,
                             one * k / 8, one * (k == 0), one * (k == J - 1), one * np.log(J) / 3], -1)
        lg = (self.net(f) + self.lin(f))[..., 0] + self.stay * (k == 0)
        p = torch.softmax(lg, 1)
        keep = torch.sigmoid(self.left((p[..., None] * f).sum(1)))             # [W,1]
        a = torch.cumsum(p, 1).clamp(max=1.0)
        a = a + (1 - a) * keep
        self.counted = a.detach()                                              # how much each run counts, for those who want to build on the same evidence (``unseen``)
        if self.trace is not None:
            self.trace.append(self.counted)
        if self.said is not None:
            q = a.clamp(1e-4, 1 - 1e-4)
            self.said.append((J, torch.log(q / (1 - q))[..., None].expand(W, J, N), here))
        g = a[:, :, None, None]
        c = self.finish(st, solve, G, b, b0, yy, n, a, g, live)
        return dict(st, c=c, a=a[..., None].expand(W, J, N), p=p)


class Full(Refine):
    """F. ``recall`` and ``refine`` together: decide which remembered runs still count, solve the belief from them, then let the learned inference correct it."""

    WEIGH, OWN = Recall, ("fade", "net")

    def __init__(self, B, D=48, iters=2, **_):
        super().__init__(B, D, iters)
        z = self.WEIGH(B, D=D, iters=iters)
        for k in self.OWN:
            setattr(self, k, getattr(z, k))
        self.said = None

    def forward(self, st, ev, live, iters=None):
        G, b, yy, n = ev
        w = self.WEIGH.__new__(self.WEIGH)                                     # the weighing step alone, on this module's own parameters
        nn.Module.__init__(w)
        w.B, w.iters, w.said = self.B, self.iters, self.said
        for k in ("lam", "prior", *self.OWN):
            setattr(w, k, getattr(self, k))
        z = w({"t": st["t"]}, ev, live, iters)
        a = z.get("a")
        a = torch.ones_like(yy) if a is None else a
        here = (live.sum(-1) > 0).to(b.dtype)
        m = ((a * here[:, None]).sum(2) / here.sum(1).clamp(min=1)[:, None] * n).sum(1).clamp(min=1)
        v = m.view(-1, 1, 1)
        pooled = (torch.einsum("wjn,wjnpq->wnpq", a, G) / v[..., None], torch.einsum("wjn,wjnp->wnp", a, b) / v, m, (a * yy).sum(1) / v[..., 0])
        l = n[:, -1].clamp(min=1).view(-1, 1, 1)
        return super().forward(st, pooled, (G[:, -1] / l[..., None], b[:, -1] / l, l[:, 0, 0], yy[:, -1] / l[..., 0]), live, iters)


class Union(Full):
    """H. ``revise`` and ``refine`` together."""
    WEIGH, OWN = Revise, ("net", "lin", "stay", "left")


class Law(nn.Module):
    """H. A learned form of laws. Effects are not free numbers: a few hidden numbers of the world, of every entity and of every link (the same in both directions) appear in many effects at
    once. A decoder, learned across worlds, turns these numbers into all coefficients; inside a world only the numbers are inferred, by Gauss-Newton on the same sufficient statistics,
    against a prior whose weight follows how well the form fits so far. What the form cannot express is left to the two-level closed form on top. With a silent decoder this is ``solve``.
    What it can do that ``solve`` cannot: predict effects of relations that no run has tested from others that were."""
    Zw, Zi, Ze = 4, 4, 2

    def __init__(self, B, D=48, iters=4, **_):
        super().__init__()
        self.B, self.steps = B, max(iters, 4)
        self.lam = nn.Parameter(torch.full((2, TYPES, B), 1.0))
        self.prior = nn.Parameter(torch.zeros(TYPES, B))
        self.form(B, D)

    def form(self, B, D):
        X = self.Zw + 2 * self.Zi + self.Ze
        self.U, self.a = nn.Parameter(torch.randn(TYPES, D, X) * 0.4), nn.Parameter(torch.randn(TYPES, D) * 0.5)
        self.V, self.P = nn.Parameter(torch.randn(TYPES, B, D) * 0.01), nn.Parameter(torch.randn(TYPES, B, X) * 0.03)
        self.which = nn.Parameter(torch.randn(8, self.Zi) * 0.3)               # what a control is, the same in all worlds
        self.trust = nn.Parameter(torch.tensor([-1.0, 1.0]))                   # log weight of the prior on the hidden numbers: base, and per log of the share not yet explained
        self.off = False

    init = Solve.init
    coef = Solve.coef

    def places(self, N, S):
        """Which hidden numbers feed relation (receiver i, sender s): [N,S,X,L], and the fixed inputs [N,S,X]."""
        key = (N, S)
        memo = self.__dict__.setdefault("_places", {})
        if key not in memo:
            w, i_, e_ = self.Zw, self.Zi, self.Ze
            L, X = w + N * i_ + N * (N - 1) // 2 * e_, w + 2 * i_ + e_
            M = torch.zeros(N, S, X, L)
            pair = {}
            for i in range(N):
                for j in range(i + 1, N):
                    pair[i, j] = pair[j, i] = w + N * i_ + len(pair) // 2 * e_
            for i in range(N):
                for s in range(S):
                    M[i, s, range(w), range(w)] = 1
                    M[i, s, range(w, w + i_), range(w + i * i_, w + (i + 1) * i_)] = 1
                    if s < N and s != i:
                        M[i, s, range(w + i_, w + 2 * i_), range(w + s * i_, w + (s + 1) * i_)] = 1
                        M[i, s, range(w + 2 * i_, X), range(pair[i, s], pair[i, s] + e_)] = 1
            memo[key] = M
        return memo[key]

    def decode(self, z, t, M):
        """Effects [W,N,S,B] of hidden numbers z [W,L] and their derivative [W,N,S,B,L]."""
        W, N, S = t.shape[:3]
        x = torch.einsum("nsxl,wl->wnsx", M, z)
        c = S - 1 - N
        if c > 0:
            fix = torch.zeros(N, S, x.shape[-1])
            fix[:, N:N + c, self.Zw + self.Zi:self.Zw + 2 * self.Zi] = self.which[:c]
            x = x + fix
        U, a, V, P = (torch.einsum("wnst,t...->wns...", t[:1], q) for q in (self.U, self.a, self.V, self.P))       # types are the same in all worlds of a batch
        h = torch.tanh((U @ x[..., None])[..., 0] + a)
        out = ((V @ h[..., None]) + P @ x[..., None])[..., 0]
        J = (V * (1 - h * h)[..., None, :]) @ U + P
        return out, J @ M

    def forward(self, st, ev, last, live, iters=None):
        G, b, n, yy = ev
        W, N, S = live.shape
        c0 = (st["t"] @ self.prior) * live[..., None]
        b0 = b - (G @ c0.reshape(W, N, -1, 1))[..., 0]
        lat = torch.zeros_like(c0)
        if not self.off:
            M = self.places(N, S)
            on = live[..., None]
            z = torch.zeros(W, M.shape[-1])
            zero = self.decode(z, st["t"], M)[0]
            here = (live.sum(-1) > 0).to(b.dtype)
            tot = ((yy - 2 * (c0.reshape(W, N, -1) * b).sum(-1) + (c0.reshape(W, N, -1) * (b - b0)).sum(-1)) * here).sum(1).clamp(min=1e-3)
            for _ in range(self.steps):
                c, J = self.decode(z, st["t"], M)
                c, J = ((c - zero) * on).reshape(W, N, -1), (J * on[..., None]).reshape(W, N, S * self.B, -1)
                Gc = (G @ c[..., None])[..., 0]
                left = ((tot - 2 * (c * b0).sum((1, 2)) + (c * Gc).sum((1, 2))) / tot).clamp(1e-3, 1.5)      # share not yet explained
                lm = torch.exp(self.trust[0] + self.trust[1] * torch.log(left)) * 24 / n
                GJ = G @ J
                H = (J.transpose(-1, -2) @ GJ).sum(1) + lm.view(-1, 1, 1) * torch.eye(z.shape[1])
                g = (J * (b0 - Gc)[..., None]).sum((1, 2)) - lm[:, None] * z
                d = spd(H, g[..., None])[..., 0]
                z = z + d * (3.0 / d.norm(dim=1, keepdim=True).clamp(min=3.0))
            lat = (self.decode(z, st["t"], M)[0] - zero) * on
            b0 = b0 - (G @ lat.reshape(W, N, -1, 1))[..., 0]
            st = dict(st, z=z)
        return dict(st, c=lat + solve2((G, b0, n), st["t"], self.lam, live, self.B))


class Whole(Revise):
    """I. Both: ``revise`` decides which runs still count, ``law`` explains those that do."""
    Zw, Zi, Ze, form, places, decode = Law.Zw, Law.Zi, Law.Ze, Law.form, Law.places, Law.decode

    def __init__(self, B, D=48, iters=4, **_):
        super().__init__(B, D)
        self.steps = max(iters, 4)
        self.form(B, D)

    def finish(self, st, solve, G, b, b0, yy, n, a, g, live):
        m = (n * a).sum(1).clamp(min=1)
        return Law.forward(self, st, ((G * g[..., None]).sum(1) / m.view(-1, 1, 1, 1), (b * g).sum(1) / m.view(-1, 1, 1), m, (yy * a[..., None]).sum(1) / m[:, None]), None, live)["c"]


KINDS = {"law": Law, "whole": Whole, "union": Union, "revise": Revise, "full": Full, "recall": Recall, "refine": Refine, "gd": GD, "tied": Tied, "sie": SIE, "solve": Solve, "fast": Fast, "rwm": RWM}


class Belief(tuple):
    """(coefficients, scale, existing relations) after some runs; ``code``: the numbers found for this world that bend the activations (None: fixed activations)."""
    code = None


class Learner(nn.Module):
    def __init__(self, kind="sie", B=16, mem=8, width=48, D=48, iters=2, warm=True, seed=0, logs=False, trust=False, touch=False, code=0, infer=0, fine=0):
        """``code``: how many numbers of a world bend the activations. ``infer``: steps of finding them inside a world from its runs (0: they are given, a privileged diagnosis).
        ``fine``: points per measured step at which evidence is read, and midpoint steps per measured step when the model runs forward (0: one Euler step, evidence at the start of the step)."""
        super().__init__()
        torch.manual_seed(seed)
        self.cfg = dict(kind=kind, B=B, mem=mem, width=width, D=D, iters=iters, warm=warm, seed=seed, logs=logs, trust=trust, touch=touch, code=code, infer=infer, fine=fine)
        self.kappa = nn.Parameter(torch.tensor(-4.0)) if trust else None           # how much less a large rate counts as evidence (error of the model grows with the size of what it describes)
        self.slow = Slow(B, mem, width, logs, touch, code)
        self.fast = KINDS[kind](B, D=D, iters=iters, **({"warm": warm} if kind == "sie" else {}))
        self.kind = kind

    # ---- pieces ----
    def activations(self, d):
        """Dense activations [L,N,T*C,S,B], existing relations [L,N,S], type table [N,S]."""
        f, act, pos, ty, (L, N, S) = relations(d)
        q = d.get("fine", 0)
        psi = self.slow(f, act, d["code"][pos // (N * S)] if self.cfg.get("code") else None, 1.0 / max(q, 1))
        if q:
            psi = psi.view((-1, q) + psi.shape[1:]).mean(1)
        T, R, C, B = psi.shape
        out = torch.zeros(L * N * S, T * C, B).index_copy(0, pos, psi.permute(1, 0, 2, 3).reshape(R, T * C, B))
        live = torch.zeros(L * N * S).index_fill(0, pos, 1.0)
        return out.view(L, N, S, T * C, B).transpose(2, 3), live.view(L, N, S), ty

    def before(self, N, S, ty):
        """Coefficients [1,N,S,B] before any run of a world."""
        return self.fast.coef(self.fast.init(1, N, S, ty))

    def speaker(self, runs, dt):
        """The learner that speaks for this world (a library of learners chooses one of its members)."""
        return self

    @torch.no_grad()
    def bent(self, runs, dt, z0=None, steps=None):
        """The numbers of each world [W,Z] that let the closed form explain these runs best. For given numbers the best coefficients follow exactly, so only the numbers are searched:
        Gauss-Newton on the remaining error (variable projection), a prior that keeps them small, and no step that does not pay."""
        W, K = runs["y"].shape[:2]
        Z = self.cfg["code"]
        fl = {k: v.reshape((W * K,) + v.shape[2:]) for k, v in runs.items() if k not in ("spent", "code")}
        d, r, wt = prepare(fl, dt.repeat_interleave(K))
        w = (wt / (size(r, runs["y"].shape[3]) + 0.1 * ((wt * r * r).view(W, -1).sum(1) / wt.view(W, -1).sum(1).clamp(min=1)).repeat_interleave(K).view(-1, 1, 1) + 1e-9)) ** 0.5       # relative errors

        def rest(z):
            acts = self.activations(dict(d, code=z.repeat_interleave(K, 0)))
            c, s, _ = self.closed(runs, dt, acts)
            psi = acts[0]
            e = r - (psi * (c * s.view(-1, 1, 1, 1)).repeat_interleave(K, 0)[:, :, None]).sum((-1, -2)).transpose(1, 2)
            return (e * w).reshape(W, -1)
        rows = (w > 0).to(r.dtype).view(W, -1).sum(1).clamp(min=1)
        z = torch.zeros(W, Z) if z0 is None else z0.clone()
        e = rest(z)
        cost = lambda e, z, v: (e * e).sum(1) / v + 24 * (z * z).sum(1)
        for _ in range(steps or self.cfg["infer"]):
            v = (e * e).sum(1) / rows + 1e-6
            J = torch.stack([(rest(z + 0.3 * one) - e) / 0.3 for one in torch.eye(Z)], -1)                    # [W,rows,Z]
            H = J.transpose(1, 2) @ J + (24 * v).view(-1, 1, 1) * torch.eye(Z)
            step = -torch.linalg.solve(H, (J * e[..., None]).sum(1) + 24 * v[:, None] * z)
            step = step * (1.5 / step.norm(dim=1, keepdim=True).clamp(min=1.5))
            best, at, en = cost(e, z, v), z, e
            for a in (1.0, 0.3):
                y = (z + a * step).clamp(-3, 3)
                f = rest(y)
                c = cost(f, y, v)
                ok = c < best
                best, at, en = torch.where(ok, c, best), torch.where(ok[:, None], y, at), torch.where(ok[:, None], f, en)
            z, e = at, en
        return z

    def statistics(self, runs, dt):
        """What every run says, as sums that can be added in any combination: G [W,K,N,P,P], b, yy, rows, live [W,K,N,S], types."""
        W, K = runs["y"].shape[:2]
        fl = {k: v.reshape((W * K,) + v.shape[2:]) for k, v in runs.items() if k != "spent"}
        d, r, wt = prepare(fl, dt.repeat_interleave(K), self.cfg.get("fine", 0))
        psi, m, ty = self.activations(d)
        _, N, Q, S, B = psi.shape
        P = psi.reshape(W, K, N, Q, S * B)
        r, wt = r.view(W, K, Q, N), wt.view(W, K, Q, N)
        Pw = P * wt.permute(0, 1, 3, 2)[..., None]
        return {"G": Pw.transpose(-1, -2) @ P, "b": (Pw * r.permute(0, 1, 3, 2)[..., None]).sum(3), "yy": (wt * r * r).sum(2), "n": wt.sum((2, 3)) / wt.amax(2).sum(-1).clamp(min=1),
                "rows": wt.sum((2, 3)), "live": m.view(W, K, N, S), "ty": ty, "form": (W, N, S)}

    def settle(self, q, a):
        """Coefficients in units of rate from the runs with weights a [W,K]."""
        w = lambda v: a.view(a.shape + (1,) * (v.dim() - 2))
        G, b, yy, n = ((q[k] * w(q[k])).sum(1) for k in ("G", "b", "yy", "n"))
        s = torch.sqrt(yy.sum(1) / (q["rows"] * a).sum(1).clamp(min=1) + 1e-8)
        n = n.clamp(min=1)
        live = ((q["live"] * (a > 0)[..., None, None]).amax(1) > 0).to(b.dtype)
        v = lambda x, k: x.view((-1,) + (1,) * k)
        st = self.fast.init(*q["form"], q["ty"])
        f = Law.forward if isinstance(self.fast, (Law, Whole)) else Solve.forward
        st = f(self.fast, st, (G / v(n, 3), b / v(n, 2) / v(s, 2), n, yy / v(n, 1) / v(s, 1) ** 2), None, live)
        return self.fast.coef(st) * live[..., None] * v(s, 3)

    def settle_many(self, q, A):
        """``settle`` for many weightings at once, A [F,W,K] -> [F,W,N,S,B]. One batch of F*W solves instead of F passes."""
        F, W, _ = A.shape
        G, b, yy, n = (torch.einsum("fwk,wk...->fw...", A, q[k]).flatten(0, 1) for k in ("G", "b", "yy", "n"))
        s = torch.sqrt(yy.sum(1) / torch.einsum("fwk,wk->fw", A, q["rows"]).flatten().clamp(min=1) + 1e-8)
        n = n.clamp(min=1)
        live = (torch.einsum("fwk,wk...->fw...", (A > 0).to(b.dtype), q["live"]).flatten(0, 1) > 0).to(b.dtype)
        v = lambda x, k: x.view((-1,) + (1,) * k)
        st = self.fast.init(F * W, *q["form"][1:], q["ty"])
        f = Law.forward if isinstance(self.fast, (Law, Whole)) else Solve.forward
        st = f(self.fast, st, (G / v(n, 3), b / v(n, 2) / v(s, 2), n, yy / v(n, 1) / v(s, 1) ** 2), None, live)
        c = self.fast.coef(st) * live[..., None] * v(s, 3)
        return c.view((F, W) + c.shape[1:])

    @staticmethod
    def missed_many(q, c, A):
        """``missed`` for many beliefs c [F,W,N,S,B], each asked about the runs with weights A [F,W,K]."""
        z = c.flatten(3)
        G, b = (torch.einsum("fwk,wk...->fw...", A, q[k]) for k in ("G", "b"))
        yy = torch.einsum("fwk,wk->fw", A, q["yy"].sum(2))
        e = yy - 2 * (z * b).sum((2, 3)) + torch.einsum("fwnp,fwnpq,fwnq->fw", z, G, z)
        return e / (yy + 1e-9)

    @staticmethod
    def missed(q, c, a):
        """Share of the measured changes in the runs with weights a [W,K] that coefficients c leave unexplained."""
        z = c.reshape(c.shape[0], c.shape[1], -1)
        e = q["yy"] - 2 * torch.einsum("wnp,wknp->wkn", z, q["b"]) + torch.einsum("wnp,wknpq,wnq->wkn", z, q["G"], z)
        return (e.sum(2) * a).sum(1) / ((q["yy"].sum(2) * a).sum(1) + 1e-9)

    def closed(self, runs, dt, acts=None):
        """Belief of the closed form from all these runs together. ``acts``: their activations, if already known."""
        kind, self.kind = self.kind, "solve"
        try:
            return self._adapt(runs, dt, [runs["y"].shape[1]], acts=acts)[-1]
        finally:
            self.kind = kind

    def adapt(self, runs, dt, k_eval=None, iters=None):
        """Beliefs after 0..K runs (None where nobody asked). With ``infer`` every belief first finds the world's own numbers from the runs it may use, then learns with bent activations."""
        if not self.cfg.get("infer"):
            return self._adapt(runs, dt, k_eval, iters)
        W, K = runs["y"].shape[:2]
        runs = {k: v for k, v in runs.items() if k != "code"}
        cut = lambda k, z: {**{a: v[:, :k] for a, v in runs.items()}, "code": z[:, None].expand(W, k, -1)}
        z = torch.zeros(W, self.cfg["code"])
        out = [Belief(self._adapt(cut(1, z), dt, [1], iters)[0])]
        out[0].code = z
        for k in range(1, K + 1):
            if k_eval is not None and k not in k_eval:
                out.append(None)
                continue
            z = self.bent({a: v[:, :k] for a, v in runs.items()}, dt, z)
            b = Belief(self._adapt(cut(k, z), dt, [k], iters)[-1])
            b.code = z
            out.append(b)
        return out

    def _adapt(self, runs, dt, k_eval=None, iters=None, acts=None):
        """runs: dict of [W,K,...] arrays. Yields the belief after 0..K runs; ``coef`` tables in units of rate. Strictly causal in k."""
        W, K = runs["y"].shape[:2]
        fl = {k: v.reshape((W * K,) + v.shape[2:]) for k, v in runs.items() if k != "spent"}
        d, r, wt = prepare(fl, dt.repeat_interleave(K), self.cfg.get("fine", 0))
        psi, m, ty = acts or self.activations(d)
        _, N, Q, S, B = psi.shape
        if self.kappa is not None:
            mag, tot = size(r, runs["y"].shape[3]), wt.sum((1, 2), keepdim=True).clamp(min=1)
            v = wt / (1 + nn.functional.softplus(self.kappa) * mag / ((wt * mag).sum((1, 2), keepdim=True) / tot + 1e-8))
            wt = v * tot / v.sum((1, 2), keepdim=True).clamp(min=1e-3)
        psi = psi.reshape(W, K, N, Q, S, B)
        r, wt = r.view(W, K, Q, N), wt.view(W, K, Q, N)
        live = (m.view(W, K, N, S).cumsum(1) > 0).to(torch.get_default_dtype())
        st = self.fast.init(W, N, S, ty)
        out = [(self.fast.coef(st), torch.ones(W), live[:, 0])]
        ee, nn_ = 0.0, 0.0
        if self.kind in ("sie", "solve", "law", "tied", "refine", "recall", "full", "revise", "union", "whole"):
            P = psi.reshape(W, K, N, Q, S * B)
            Pw = P * wt.permute(0, 1, 3, 2)[..., None]
            Gk = Pw.transpose(-1, -2) @ P
            bk = (Pw * r.permute(0, 1, 3, 2)[..., None]).sum(3)
            yk = (wt * r * r).sum(2)
            nk = wt.sum((2, 3)) / wt.amax(2).sum(-1).clamp(min=1)              # rows per receiver
            G, b, yy, n = 0.0, 0.0, 0.0, 0.0
            if self.kind not in ("recall", "full", "revise", "union", "whole"):
                Gk, bk, yk, nk = Gk.unbind(1), bk.unbind(1), yk.unbind(1), nk.unbind(1)  # slicing in the loop would allocate full-size zeros in the backward pass
        else:
            psi = psi.unbind(1)
        skip = self.kind in ("solve", "tied", "law") and k_eval is not None               # these keep no state between runs: beliefs nobody asks for need no solving
        for k in range(K):
            ee = ee + (wt[:, k] * r[:, k] ** 2).sum((1, 2))
            nn_ = nn_ + wt[:, k].sum((1, 2))
            s = torch.sqrt(ee / nn_.clamp(min=1) + 1e-8)                       # scale of the rates seen so far; the only normaliser a learner may use
            if self.kind in ("recall", "full", "revise", "union", "whole"):
                if self.kind not in ("full", "union") and k_eval is not None and k + 1 not in k_eval:
                    out.append(None)
                    continue
                z = s.view(-1, 1, 1, 1)
                st = self.fast(st, (Gk[:, :k + 1], bk[:, :k + 1] / z, yk[:, :k + 1] / z[..., 0] ** 2, nk[:, :k + 1]), live[:, k], iters)
            elif self.kind in ("sie", "solve", "law", "tied", "refine"):
                G, b, yy, n = G + Gk[k], b + bk[k], yy + yk[k], n + nk[k]
                v = lambda q: q.view(-1, 1, 1)
                pack = lambda G, b, yy, n: (G / n.view(-1, 1, 1, 1), b / v(n) / v(s), n, yy / n[:, None] / s[:, None] ** 2)
                if skip and k + 1 not in k_eval:
                    out.append(None)
                    continue
                st = self.fast(st, pack(G, b, yy, n), pack(Gk[k], bk[k], yk[k], nk[k].clamp(min=1)), live[:, k], iters)
            else:
                st = self.fast(st, psi[k].transpose(1, 2), r[:, k] / s.view(-1, 1, 1), wt[:, k], live[:, k], iters)
            out.append((self.fast.coef(st), s, live[:, k]))
        return out

    def advance(self, y, x, s, us, co, rec, ix, h, part, bound=12.0):
        """One midpoint step of size h for states y, x [L,Z,C,N] at Z independent times, hidden state s [Z,R,C,mem] or None, conditions us [L,Z,...], coefficients co [R,B] of the relations."""
        kin = y.shape[2] == 2
        L, Z, C, N = y.shape

        def rate(yy, xx, p):
            f, act, _, _, _ = relations(dict(us, y0=yy, x0=xx), ix)
            hh, st, cc = self.slow.pre(f)
            m = act[:, :, None, None]
            v, s1 = st * m, s
            if self.slow.mem:
                s1 = self.slow.cell(hh, cc * m, s, p)
                v = self.slow.join(v, s1)
            q = (v * co[None, :, None]).sum(-1)                                # [Z,R,C]
            out = torch.zeros(L * N, Z, C).index_add(0, rec, q.transpose(0, 1)).view(L, N, Z, C).permute(0, 2, 3, 1)
            return out * us["pres"][:, :, None], s1
        k, _ = rate(y, x, 0.5 * part)
        ym, xm = (y + 0.5 * h * k).clamp(-bound, bound), (x + 0.5 * h * y + 0.125 * h * h * k if kin else x)
        k, s = rate(ym, xm, part)
        yn = (y + h * k).clamp(-bound, bound)
        if kin:
            x = (x + 0.5 * h * (y + yn) * us["pres"][:, :, None]).clamp(-30, 30)
        return yn, x, s

    def ahead(self, coef, fl, dt, times=None, memo=None):
        """Mean rate over the next measured step from every true state (or from ``times``), predicted by running the model forward from that state: [L,Z,C,N]. Nothing after the
        start of the step is used. The hidden state before a step comes from the true path up to there."""
        q = self.cfg["fine"]
        if memo is None or "ix" not in memo:
            memo = {} if memo is None else memo
            memo["ix"] = exists(fl)
            if self.slow.mem:
                d, _, _ = prepare(fl, dt, q)
                f, act, _, _, _ = relations(d, memo["ix"])
                memo["s"] = self.slow(f, act, None, 1.0 / q, starts=True)[::q]
        T = fl["u"].shape[1]
        t = torch.arange(T) if times is None else times
        us = {k: fl[k][:, t] for k in ("u", "on", "cl", "adj", "pres")}
        y, x = fl["y"][:, t], fl["x"][:, t]
        s = memo["s"][t] if self.slow.mem else None
        _, _, pos, _, (L, N, S) = relations(dict(us, y0=y, x0=x), memo["ix"])
        co, rec, h, y0 = coef.reshape(L * N * S, -1)[pos], pos // S, dt.view(-1, 1, 1, 1) / q, y
        for _ in range(q):
            y, x, s = self.advance(y, x, s, us, co, rec, memo["ix"], h, 1.0 / q)
        return (y - y0) / dt.view(-1, 1, 1, 1)

    def unroll(self, coef, c, T, dt, bound=12.0):
        """Predicted future of planned experiments, differentiable. coef [L,N,S,B] in units of rate, one table per experiment; c: y0, x0 [L,C,N], u, on, cl, adj, pres [L,T,...];
        dt number or [L]. Returns lists of x and y [L,C,N] at times 0..T. The hidden state of every relation runs along, from zero, on predicted inputs only."""
        y, x = c["y0"], c["x0"]
        kin = y.shape[1] == 2
        q = self.cfg.get("fine", 0)
        if q:
            L, N, S, B = coef.shape
            ix = exists(c)
            Y, X = [y], [x]
            h = (dt.view(-1, 1, 1, 1) if torch.is_tensor(dt) else dt) / q
            us = {k: c[k].split(1, 1) for k in ("u", "on", "cl", "adj", "pres")}
            y, x, s = y[:, None], (x[:, None] if x is not None else torch.zeros_like(y)[:, None]), None
            for t in range(T):
                u = {k: us[k][t] for k in us}
                if s is None:
                    _, _, pos, _, _ = relations(dict(u, y0=y, x0=x), ix)
                    co, rec = coef.reshape(L * N * S, -1)[pos], pos // S
                    s = torch.zeros(1, len(pos), y.shape[2], self.slow.mem)
                for _ in range(q):
                    y, x, s = self.advance(y, x, s, u, co, rec, ix, h, 1.0 / q, bound)
                Y.append(y[:, 0])
                X.append(x[:, 0])
            return X, Y
        dt = dt.view(-1, 1, 1) if torch.is_tensor(dt) else dt
        ix = exists(c)
        Y, X, s, co = [y], [x], None, None
        us = {k: c[k].unbind(1) for k in ("u", "on", "cl", "adj", "pres")}
        for t in range(T):
            d = {k: us[k][t][:, None] for k in us}
            d.update(y0=y[:, None], x0=(x + 0.5 * dt * y if kin else x)[:, None])
            f, act, pos, _, (L, N, S) = relations(d, ix)
            if co is None:
                co = coef.reshape(L * N * S, -1)[pos]                          # [R,B]
                rec = pos // S
                code = c["code"][pos // (N * S)] if self.cfg.get("code") else None
            h, st, cc = self.slow.pre(f) if code is None else self.slow.pre(f, code)
            m = act[0][:, None, None]
            v = st[0] * m
            if self.slow.mem:
                s = self.slow.cell(h[0], cc[0] * m, torch.zeros(cc.shape[1:]) if s is None else s)
                v = self.slow.join(v, s)
            q = (v * co[:, None]).sum(-1)                                      # [R,C]
            rate = torch.zeros(L * N, q.shape[1]).index_add(0, rec, q).view(L, N, -1).transpose(1, 2)
            pr = us["pres"][t][:, None]
            yn = (y + dt * rate * pr).clamp(-bound, bound)
            if kin:
                x = (x + 0.5 * dt * (y + yn) * pr).clamp(-30, 30)
            y = yn
            Y.append(y)
            X.append(x)
        return X, Y

    @torch.no_grad()
    def rollout(self, coef, c, T, dt, bound=12.0):
        """Long predictions as numpy arrays x, y [T+1,C,N,L] (x None for levels)."""
        X, Y = self.unroll(coef, c, T, dt, bound)
        g = lambda z: torch.stack(z).permute(0, 2, 3, 1).numpy().astype(float)
        return (g(X) if c["y0"].shape[1] == 2 else None), g(Y)

    def future(self, bt, beliefs, ks, H=None, which=None):
        """Error of whole predicted futures relative to a world in which nothing acts, [W, len(ks)]: root mean square over time, for speeds (levels) and positions.
        The queries start from their true initial state; everything later is predicted."""
        q = bt["q"]
        W, R, Q = q["y"].shape[:3]
        T = q["u"].shape[3]
        H = min(H or T, T)
        which = list(range(Q)) if which is None else which
        reg = torch.cat([bt["after"][:, :1] * 0, bt["after"]], 1)
        ix = torch.arange(W)
        out = []
        for k, bl in zip(ks, beliefs):
            c, s, _ = bl
            g = reg[:, k]
            z = {n: q[n][ix, g][:, which].reshape((W * len(which),) + q[n].shape[3:]) for n in q}
            if getattr(bl, "code", None) is not None:
                z["code"] = bl.code.repeat_interleave(len(which), 0)
            dt = bt["dt"].repeat_interleave(len(which))
            tab = (c * s.view(-1, 1, 1, 1)).repeat_interleave(len(which), 0)
            X, Y = self.unroll(tab, {"y0": z["y"][:, 0], "x0": z["x"][:, 0], "u": z["u"], "on": z["on"], "cl": z["cl"], "adj": z["adj"], "pres": z["pres"], **({"code": z["code"]} if "code" in z else {})}, H, dt)
            m = z["pres"][:, :H, None]
            err = lambda P, t: ((torch.stack(P[1:], 1) - t[:, 1:H + 1]) ** 2 * m).sum((1, 2, 3))
            y0, x0 = z["y"][:, :1], z["x"][:, :1]
            e = err(Y, z["y"]) / (((z["y"][:, 1:H + 1] - y0) ** 2 * m).sum((1, 2, 3)) + 1e-3)
            if bt["kin"]:
                free = x0 + torch.arange(1, H + 1).view(1, -1, 1, 1) * dt.view(-1, 1, 1, 1) * y0
                e = 0.5 * e + 0.5 * err(X, z["x"]) / (((z["x"][:, 1:H + 1] - free) ** 2 * m).sum((1, 2, 3)) + 1e-3)
            out.append(e.view(W, -1).clamp(max=20.0).mean(1))
        return torch.stack(out, 1)

    def loss(self, bt, k_from=0, credit=None, horizon=0, weight=1.0, rng=None, rel=0.0, hint=0.0, floor=0.01):
        """Log share of unexplained query variance after 0..K runs (mean over the learning curve). Returns loss, curve [W,K+1].
        ``floor``: share below which the training loss stops asking for precision (the reported score always uses 0.01).
        ``hint``: weight of a training-only signal for ``recall``: which remembered runs were made under the law that held in the newest run (known in training worlds)."""
        if hint:
            self.fast.said = []
        beliefs = self.adapt(bt["runs"], bt["dt"], credit)
        W, K = bt["runs"]["y"].shape[:2]
        ks = [k for k in range(K + 1) if beliefs[k] is not None]
        beliefs = [beliefs[k] for k in ks]
        q = bt["q"]                                                            # [W,2,Q,...]
        reg = torch.cat([bt["after"][:, :1] * 0, bt["after"]], 1)
        nr = int(reg.max()) + 1                                                # the second set of queries exists only for worlds whose law changes
        q = {k: v[:, :nr] for k, v in q.items()}
        R, Q = q["y"].shape[1:3]
        if self.cfg.get("fine"):
            curve, crel = self.errors_ahead(bt, q, reg, ks, beliefs, rel, rng if horizon else None)
            return self.total(bt, curve, crel, ks, beliefs, floor, rel, hint, horizon, weight, rng, q["y"].shape[2])
        fl = {k: v.reshape((W * R * Q,) + v.shape[3:]) for k, v in q.items()}
        d, r, wt = prepare(fl, bt["dt"].repeat_interleave(R * Q))

        def ask(d):
            psi, _, _ = self.activations(d)
            _, N, Z, S, B = psi.shape
            return psi.reshape(W, R, Q, N, Z, S * B).transpose(2, 3).reshape(W, R, N, Q * Z, S * B), N, Z, S, B
        own = self.cfg.get("infer")                                            # activations bent by the belief itself: one pass per belief
        psis = [ask(dict(d, code=b.code.repeat_interleave(R * Q, 0))) for b in beliefs] if own else [ask(d)]
        psi, N, Z, S, B = psis[0]
        mag = size(r, bt["q"]["y"].shape[4]) if rel else r
        r, wt, mag = (v.view(W, R, Q, Z, N).permute(0, 1, 4, 2, 3).reshape(W, R, N, Q * Z) for v in (r, wt, mag))
        base = (wt * r * r).sum((2, 3)) + 1e-9
        if rel:                                                                # the same errors relative to the local size of the rate: small lasting forces decide long futures
            wr = wt / (mag + 0.03 * (base / wt.sum((2, 3)).clamp(min=1))[..., None, None])
            br = (wr * r * r).sum((2, 3)) + 1e-9
        cs = torch.stack([(c * s.view(-1, 1, 1, 1)).reshape(W, N, S * B) for c, s, _ in beliefs], -1)          # [W,N,P,K+1]
        curve, ix, crel = [], torch.arange(W), []
        for g in range(R):
            said = torch.stack([(p[0][:, g] @ cs[..., j:j + 1])[..., 0] for j, p in enumerate(psis)], -1) if own else psi[:, g] @ cs
            e = r[:, g, :, :, None] - said
            curve.append((wt[:, g, :, :, None] * e * e).sum((1, 2)) / base[:, g, None])
            if rel:
                crel.append((wr[:, g, :, :, None] * e * e).sum((1, 2)) / br[:, g, None])
        curve = torch.stack(curve, 1)
        curve = [curve[ix, reg[:, k], j] for j, k in enumerate(ks)]
        curve = torch.stack(curve, 1)
        if rel:
            crel = torch.stack(crel, 1)
            crel = torch.stack([crel[ix, reg[:, k], j] for j, k in enumerate(ks)], 1)
        return self.total(bt, curve, crel, ks, beliefs, floor, rel, hint, horizon, weight, rng, q["y"].shape[2])

    def errors_ahead(self, bt, q, reg, ks, beliefs, rel, rng):
        """As the errors in ``loss``, but every measured step is predicted by running the model forward from its true start. While practising only some steps are asked."""
        W, _, Q = q["y"].shape[:3]
        T, ix = q["u"].shape[3], torch.arange(W)
        times = None if rng is None else torch.tensor(np.sort(rng.permutation(T)[:max(6, T // 4)]))
        dt = bt["dt"].repeat_interleave(Q)
        curve, crel, memo, was = [], [], {}, None
        for k, (c, s, _) in zip(ks, beliefs):
            g = reg[:, k]
            if was is None or bool((g != was).any()):                          # another law holds now: other true outcomes
                fl, memo, was = {n: v[ix, g].reshape((W * Q,) + v.shape[3:]) for n, v in q.items()}, {}, g
                r = (fl["y"][:, 1:] - fl["y"][:, :-1]) / dt.view(-1, 1, 1, 1)
                wt = fl["pres"][:, :, None].expand_as(r)
                mean = lambda z: z.reshape(W, -1).sum(1)
                base = mean(wt * r * r) + 1e-9
                wr = wt / ((r * r).mean(2, keepdim=True) + 0.03 * (base / mean(wt).clamp(min=1)).repeat_interleave(Q).view(-1, 1, 1, 1))
                br = mean(wr * r * r) + 1e-9
                pick = (lambda z: z) if times is None else (lambda z: z[:, times])
            e = pick(r) - self.ahead((c * s.view(-1, 1, 1, 1)).repeat_interleave(Q, 0), fl, dt, times, memo)
            up = 1.0 if times is None else T / len(times)
            curve.append(up * mean(pick(wt) * e * e) / base)
            crel.append(up * mean(pick(wr) * e * e) / br)
        return torch.stack(curve, 1), torch.stack(crel, 1)

    def total(self, bt, curve, crel, ks, beliefs, floor, rel, hint, horizon, weight, rng, Q):
        l = torch.log(curve[:, 1:] + floor).mean(1)
        l0 = torch.log(curve[:, 0] + 0.01)
        l = (l + 0.1 * l0).mean()
        if hint:
            h = []
            for J, o, here in self.fast.said:
                y = (bt["after"][:, :J] == bt["after"][:, J - 1:J]).to(o.dtype)[..., None].expand_as(o)
                w = here[:, None] * (1 + 3 * (1 - y))
                h.append((w * nn.functional.binary_cross_entropy_with_logits(o, y, reduction="none")).sum() / w.sum())
            self.fast.said = None
            l = l + hint * torch.stack(h).mean()
        if rel:
            l = l + rel * torch.log(crel[:, 1:] + floor).mean()
        if horizon:                                                            # whole futures from two of the beliefs (random amounts of evidence), one query each
            z = np.sort(rng.permutation(np.arange(1, len(ks)))[:2]) if len(ks) > 2 else np.array([len(ks) - 1])
            f = self.future(bt, [beliefs[i] for i in z], [ks[i] for i in z], horizon, [int(rng.integers(Q))])
            l = l + weight * 0.5 * torch.log(f + 0.3 * floor).mean()
        return l, curve


def size(r, C):
    """Squared size of the rate of every entity at every time, the same for all components. r [L,T*C,N]."""
    L, Q, N = r.shape
    return (r.view(L, Q // C, C, N) ** 2).mean(2, keepdim=True).expand(L, Q // C, C, N).reshape(L, Q, N)


def prepare(fl, dt, fine=0):
    """Measured run -> state at the middle of each step, target rates and weights [L, T*C, N].
    ``fine`` q: instead the states at q points on the path between two measurements (a measured change is the mean of the rate along the step, which stays linear in the coefficients).
    These states know the end of the step, so they may only be used to read evidence, never to test a prediction."""
    y, x = fl["y"], fl["x"]
    v = dt.view(-1, 1, 1, 1)
    if fine:
        T = fl["u"].shape[1]
        a, b, kin = y[:, :-1, None], y[:, 1:, None], (x.abs().sum((1, 2, 3)) > 0).view(-1, 1, 1, 1, 1)
        f = ((torch.arange(fine) + 0.5) / fine).view(1, 1, -1, 1, 1)
        w, g = v[:, :, None], 1 - f
        xx = 0.5 * (x[:, :-1, None] + w * (f * a + 0.5 * f * f * (b - a)) + x[:, 1:, None] - w * (g * b - 0.5 * g * g * (b - a)))
        flat = lambda z: z.reshape((len(z), T * fine) + z.shape[3:])
        d = {"y0": flat(a + f * (b - a)), "x0": flat(torch.where(kin, xx, torch.zeros(()))), "fine": fine, **{k: fl[k].repeat_interleave(fine, 1) for k in ("u", "on", "cl", "adj", "pres")}}
        r = (y[:, 1:] - y[:, :-1]) / v
        C = r.shape[2]
        wt = fl["pres"] * fl["seen"] if "seen" in fl else fl["pres"]           # an entity whose path is only imagined teaches nothing about itself
        return d, r.reshape(len(r), T * C, -1), wt[:, :, None].expand_as(r).reshape(len(r), T * C, -1)
    y0 = y[:, :-1]
    r = (y[:, 1:] - y[:, :-1]) / v
    d = {"y0": y0, "x0": x[:, :-1] + 0.5 * v * y0 * (x.abs().sum((1, 2, 3), keepdim=True) > 0), "u": fl["u"], "on": fl["on"], "cl": fl["cl"], "adj": fl["adj"], "pres": fl["pres"], **({"code": fl["code"]} if "code" in fl else {})}
    T, C = r.shape[1:3]
    wt = (fl["pres"] * fl["seen"] if "seen" in fl else fl["pres"])[:, :, None].expand_as(r)
    return d, r.reshape(len(r), T * C, -1), wt.reshape(len(r), T * C, -1)


# ---- batches ------------------------------------------------------------------------------------------------------------------------------------
ARR = ("y", "x", "u", "on", "cl", "adj", "pres")


def batch(g, ix, runs=None, nq=2, rng=None, scramble=None):
    """Worlds ``ix`` of one shape group as tensors, trimmed to the largest entity count present. ``runs``: which stored runs, in which order."""
    n = int(g["n"][ix].max())
    kin = g["kind"] == "kin"
    K = g["y"].shape[1]
    runs = np.arange(K) if runs is None else np.asarray(runs)
    cut = {"y": 5, "x": 5, "u": 6, "on": 4, "cl": 4, "adj": 5, "pres": 4}

    def get(k, pre=""):
        a = g[pre + k][ix]
        if not pre:
            a = a[:, runs]
        a = a[..., :n]
        if k == "adj":
            a = a[..., :n, :]
        return torch.tensor(np.ascontiguousarray(a), dtype=torch.float32)
    del cut
    R = {k: get(k) for k in ARR}
    q = np.arange(g["q_y"].shape[2]) if rng is None else rng.permutation(g["q_y"].shape[2])[:nq]
    Qr = {k: get(k, "q_")[:, :, q] for k in ARR}
    if "code" in g:                                                            # numbers of the world, the same for all its runs
        z = torch.tensor(np.asarray(g["code"][ix]), dtype=torch.float32)
        R["code"], Qr["code"] = z[:, None].expand(-1, len(runs), -1), z[:, None, None].expand(-1, Qr["y"].shape[1], Qr["y"].shape[2], -1)
    out = {"runs": R, "q": Qr, "dt": torch.tensor(g["dt"][ix]), "after": torch.tensor(g["after"][ix][:, runs]), "kin": kin}
    if scramble:
        out = SCRAMBLE[scramble](out, rng or np.random.default_rng(0))
    return out


def vary(bt, r, units=0.0, frame=0.0):
    """Training variation: the same worlds described differently. ``units``: spread of a random log scale of all positions, speeds and levels; ``frame``: share of worlds seen in a
    turned (and possibly mirrored) coordinate system, or with levels counted downwards. The physics is untouched, only its description changes."""
    W = bt["runs"]["y"].shape[0]
    a = torch.tensor(np.exp(units * r.normal(0, 1, W)), dtype=torch.float32)
    on = r.random(W) < frame
    th = r.uniform(0, 2 * np.pi, W) * on
    mir = np.where(on & (r.random(W) < 0.5), -1.0, 1.0)
    c, s_ = np.cos(th), np.sin(th)
    M = torch.tensor(np.stack([np.stack([c, -s_ * mir], -1), np.stack([s_, c * mir], -1)], -2), dtype=torch.float32)      # [W,2,2]
    down = torch.tensor(np.where(on, -1.0, 1.0), dtype=torch.float32)
    for part in ("runs", "q"):
        d = bt[part]
        sh = lambda v, z: z.view((W,) + (1,) * (v.dim() - 1))
        for k in ("y", "x", "u"):
            v = d[k]
            if bt["kin"]:
                v = torch.einsum("wab,w...bn->w...an", M, v)
            elif k != "x":
                v = v * sh(v, down)
            d[k] = v if k == "u" else v * sh(v, a)
        d["cl"] = d["cl"] * sh(d["cl"], a) * (1 if bt["kin"] else sh(d["cl"], down))
    return bt


def _outcomes(bt, r):
    """Outcomes of other runs of the same world attached to the interventions of this one (breaks cause and effect, keeps all marginals)."""
    K = bt["runs"]["y"].shape[1]
    p = np.roll(np.arange(K), 1)
    for k in ("y", "x"):
        bt["runs"][k] = bt["runs"][k][:, p]
    return bt


def _other_world(bt, r):
    W = bt["runs"]["y"].shape[0]
    p = np.roll(np.arange(W), 1)
    bt["runs"] = {k: v[p] for k, v in bt["runs"].items()}
    return bt


def _negated(bt, r):
    """Contradictory evidence: every measured response has the opposite sign."""
    y = bt["runs"]["y"]
    bt["runs"]["y"] = 2 * y[:, :, :1] - y
    return bt


SCRAMBLE = {"outcomes": _outcomes, "other_world": _other_world, "negated": _negated}


def adopt(model, rec, freeze=()):
    """Takes over every parameter of a checkpoint that has the same name and shape. ``freeze``: name prefixes that stay fixed."""
    own = model.state_dict()
    took = [k for k, v in rec["state"].items() if k in own and tuple(own[k].shape) == v.shape]
    model.load_state_dict({**own, **{k: torch.tensor(rec["state"][k]) for k in took}})
    for k, p in model.named_parameters():
        p.requires_grad_(not any(k.startswith(f) for f in freeze))
    return took


class Turn(torch.optim.Optimizer):
    """Orthogonalised momentum (Muon; K. Jordan, 2024) for weight matrices: every direction of a matrix moves by the same amount, also those the gradient hardly points to. Step size relative to
    the size of the matrix' own rows."""

    def __init__(self, ps, lr, momentum=0.95):
        super().__init__(ps, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                m = self.state[p].setdefault("m", torch.zeros_like(p))
                m.mul_(g["momentum"]).add_(p.grad)
                x = p.grad + g["momentum"] * m
                x = x.T if x.shape[0] > x.shape[1] else x
                x = x / (x.norm() + 1e-12)
                for _ in range(5):                                             # Newton-Schulz iteration towards the nearest matrix with orthonormal rows
                    y = x @ x.T
                    x = 3.4445 * x - 4.7750 * (y @ x) + 2.0315 * (y @ (y @ x))
                x = x.T if p.shape[0] > p.shape[1] else x
                p.add_(x, alpha=-g["lr"] * max(1.0, p.shape[0] / p.shape[1]) ** 0.5)


def train(model, G, steps, batch_size=12, lr=2e-3, seed=0, K=(4, 8), warmup=100, log=None, clip=1.0, valid=None, every=0, worlds=None, budget_s=None, units=0.0, frame=0.0, horizon=0, weight=1.0, rel=0.0, hint=0.0, floor=0.01, plan=None, half=None, turn=0.0):
    """G: groups from ``episodes.groups``. ``worlds``: use only the first n worlds of every family (nested experience). ``turn``: orthogonalised momentum for the weight matrices of the
    activations, with this multiple of the learning rate (0: AdamW for everything)."""
    import time
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    r = np.random.default_rng([seed, 21])
    ps = [p for p in model.parameters() if p.requires_grad]
    big = [p for n, p in model.named_parameters() if turn and p.requires_grad and n.startswith("slow.") and p.dim() == 2 and min(p.shape) > 2]
    opts = [torch.optim.AdamW([p for p in ps if not any(p is q for q in big)], lr=lr, weight_decay=1e-4)] + ([Turn(big, lr=lr * turn)] if big else [])
    ks = list(G)
    idx = {k: np.arange(len(G[k]["n"])) if worlds is None else worlds[k] for k in ks}
    pr = np.array([len(idx[k]) for k in ks], float)
    pr /= pr.sum()
    hist, diag, t0 = [], [], time.time()
    if plan is not None:
        fa = np.concatenate([G[k]["family"][idx[k]] for k in ks])
        size_of = {f: int((fa == f).sum()) for f in plan.fams}
    for s in range(steps):
        f = min(1.0, (s + 1) / warmup) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / steps)))
        for q, x in zip(opts, (1.0, turn)):
            for o in q.param_groups:
                o["lr"] = lr * x * (0.02 + 0.98 * f)
        if plan is None:
            k = ks[int(r.choice(len(ks), p=pr))]
            n = int(r.integers(K[0], K[1] + 1))
            ix = r.choice(idx[k], min(batch_size, len(idx[k])), replace=False)
        else:                                                                  # shares of the laws are set by a plan; worlds within a law stay equally likely
            sh = dict(zip(plan.fams, plan.shares(s / steps)))
            w = {q: np.array([sh[f] / size_of[f] for f in G[q]["family"][idx[q]]]) for q in ks}
            pk = np.array([w[q].sum() for q in ks])
            k = ks[int(r.choice(len(ks), p=pk / pk.sum()))]
            n = int(r.integers(K[0], K[1] + 1))
            ix = r.choice(idx[k], min(batch_size, int((w[k] > 0).sum())), replace=False, p=w[k] / w[k].sum())
        if half is not None and s == steps // 2:
            half(model)
        regs = bool((G[k]["after"][ix].max(1) > 0).any())
        runs = np.arange(n) if regs else r.permutation(G[k]["y"].shape[1])[:n]
        ask = None if model.kind not in ("solve", "tied", "recall", "revise", "law", "whole") else sorted(r.permutation(np.arange(1, n + 1))[:max(2, (n + 1) // 2)].tolist())
        if model.kind in ("revise", "law", "whole"):                                             # every belief costs three solves per remembered run: two beliefs per world, always the last one
            ask = sorted({int(r.integers(2, n + 1)), n})
        bt = batch(G[k], ix, runs, 2, r)
        if units or frame:
            bt = vary(bt, r, units, frame)
        l, cur = model.loss(bt, credit=ask, horizon=int(min(horizon, 4 + (horizon - 4) * 2 * (s + 1) / steps)) if horizon else 0, weight=weight, rng=r, rel=rel, hint=hint * max(0.0, 1 - 2 * s / steps), floor=floor)
        if plan is not None:
            plan.told(G[k]["family"][ix], torch.log(cur[:, 1:].detach() + 0.01).mean(1).tolist())
        for q in opts:
            q.zero_grad()
        l.backward()
        gn = float(nn.utils.clip_grad_norm_(ps, clip))
        if np.isfinite(gn):
            for q in opts:
                q.step()
        hist.append(float(l))
        if every and (s + 1) % every == 0:
            v = evaluate(model, valid) if valid is not None else None
            diag.append({"step": s + 1, "train": float(np.mean(hist[-every:])), "grad_norm": gn, "valid": v, "s": round(time.time() - t0)})
            if log:
                print(log, diag[-1], flush=True)
        if budget_s and time.time() - t0 > budget_s:
            break
    return hist, diag


def stored(G):
    """Evaluation runs through the worlds by size (little padding). Returns the stored position of the i-th evaluated world."""
    n = [len(g["n"]) for g in G.values()]
    return np.concatenate([np.argsort(g["n"], kind="stable") + a for g, a in zip(G.values(), np.cumsum([0] + n)[:-1])])


@torch.no_grad()
def curves(model, G, scramble=None, K=None, seed=0, bs=20, iters=None):
    """Per world, in the order in which the worlds are stored: family and unexplained share after 0..K runs."""
    torch.set_num_threads(1)
    fam, cur = [], []
    old = model.fast.__dict__.get("iters")
    if iters:
        model.fast.iters = iters
    for k, g in G.items():
        order = np.argsort(g["n"], kind="stable")
        for i in range(0, len(order), bs):
            ix = order[i:i + bs]
            _, c = model.loss(batch(g, ix, None if K is None else np.arange(K), scramble=scramble))
            fam += g["family"][ix].tolist()
            cur.append(c.numpy())
    if iters:
        model.fast.iters = old
    back = np.argsort(stored(G))
    return np.array(fam)[back], np.concatenate(cur)[back]


@torch.no_grad()
def futures(model, G, ks=(1, 3, 6, 10), bs=20):
    """Per world: family and error of whole predicted futures (0 = perfect, 1 = as bad as assuming that nothing acts) after ks runs."""
    fam, out = [], []
    for k, g in G.items():
        order = np.argsort(g["n"], kind="stable")
        for i in range(0, len(order), bs):
            ix = order[i:i + bs]
            b = batch(g, ix)
            z = model.adapt(b["runs"], b["dt"], list(ks))
            out.append(torch.sqrt(model.future(b, [z[j] for j in ks], ks)).numpy())
            fam += g["family"][ix].tolist()
    back = np.argsort(stored(G))
    return np.array(fam)[back], np.concatenate(out)[back]


def evaluate(model, G, **kw):
    f, c = curves(model, G, **kw)
    return round(float(np.log(c[:, 1:] + 0.01).mean()), 4)


def save(model):
    return {"cfg": model.cfg, "state": {k: v.numpy().copy() for k, v in model.state_dict().items()}}


def load(rec):
    if "library" in rec:
        from .library import unpack
        return unpack(rec)
    m = Learner(**rec["cfg"])
    m.load_state_dict({k: torch.tensor(v) for k, v in rec["state"].items()})
    return m
