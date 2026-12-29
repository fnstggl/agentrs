"""An investigator that invents a missing operation from paid replies (round 43).

A donor's readout of two quantities is known, the operation behind the first one is not. Every labelled row (a, b) says, through the readout, how likely each value u of the unknown operation is there: a curve over u.
  Inventor   recurrent state: 64 slots and 8 hypotheses, four shared blocks, any number of passes. A hypothesis is a function of (a, b): a mean and RANK directions of doubt, all read by one decoder that looks at the state and at the rows heard so far
  sampled    functions drawn from the hypotheses (the same draw for every point): forecasts, joint forecasts and the worth of a row all come from them
  episode    lots are chosen (own aim, chance, or given), forecasts are written down before the labels are opened, replies are read together with the error of every hypothesis on that row
  Practice   endless problems: operations drawn as in the experience (waves), readouts from a pool of donors solved by the same solver as in the examination
Nothing here sees a question's label before it is scored, or an open row's label before it is bought."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from . import streams as ST, tables as TB
from .workspace import Block, Gate, norm

C, BINS, RANK, FREQ = 4, 33, 6, (.5, 1., 2., 4.)
GRID = torch.linspace(-4, 4, BINS)
LOTS = (4, 4, 8, 8, 8, 16)                                                                   # 48 labels; prefixes 4, 8, 16, 24, 32, 48


def at(curve, v):
    """curve [.., BINS], v [..]: linear between the points"""
    z = (v.clamp(-4, 4) + 4) * (BINS - 1) / 8
    i = z.detach().long().clamp(max=BINS - 2)
    a = curve.gather(-1, i[..., None])[..., 0]
    return a + (z - i) * (curve.gather(-1, i[..., None] + 1)[..., 0] - a)


def points(x):
    f = torch.tensor(FREQ, device=x.device)
    z = x[..., None] * f
    return torch.cat([x / 2, torch.sin(z).flatten(-2), torch.cos(z).flatten(-2)], -1)


class Inventor(nn.Module):
    def __init__(self, d=384, blocks=4, K=8, slots=64, heads=6, reach=2):
        super().__init__()
        self.cfg = dict(d=d, blocks=blocks, K=K, slots=slots, heads=heads, reach=reach)
        self.d, self.K, P = d, K, 2 + 4 * len(FREQ)
        self.start = nn.Parameter(torch.randn(slots + K, d) * .5)
        self.row = nn.Sequential(nn.Linear(P + BINS + 3 * K + 2, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks, self.gate = nn.ModuleList(Block(d, heads) for _ in range(blocks)), Gate(d)
        self.point, self.reach = nn.Sequential(nn.Linear(P, d), nn.SiLU(), nn.Linear(d, d)), nn.ModuleList(Block(d, heads) for _ in range(reach))
        self.trunk, self.branch, self.belief = nn.Linear(d, d), nn.Linear(d, (1 + RANK) * d), nn.Linear(d, 1)
        with torch.no_grad():
            self.branch.weight.mul_(.5)

    def fresh(self, B):
        return SimpleNamespace(Z=self.start.expand(B, -1, -1), E=None)

    def read_(self, Z, E, *a):
        n = self.read(SimpleNamespace(Z=Z, E=E), *a)
        return n.Z, n.E

    def read(self, s, x, curve, said, depth):
        """New rows: points [B, n, 2], curves of their labels [B, n, BINS], ``said`` [B, n, 3 K + 2] what was forecast for them -> the next state"""
        e = self.row(torch.cat([points(x), (curve - curve.amax(-1, keepdim=True)).clamp(min=-5) / 2, said], -1))
        E = e if s.E is None else torch.cat([s.E, e], 1)
        Z = s.Z
        for _ in range(depth):
            new = Z
            for b in self.blocks:
                new = b(new, torch.cat([new, E], 1))
            Z = self.gate(Z, new)
        return SimpleNamespace(Z=Z, E=E)

    def functions(self, s, x):
        """-> mean and directions of every hypothesis at points x [B, q, 2]: [B, K, q, 1 + RANK]; log beliefs [B, K]"""
        q = self.point(points(x))
        kv = s.Z if s.E is None else torch.cat([s.Z, s.E], 1)
        for b in self.reach:
            q = b(q, kv)                                                                     # a point sees the state and the rows heard, never another point
        h = norm(s.Z[:, -self.K:])
        t, b, w = self.trunk(norm(q)).float(), self.branch(h).view(len(x), self.K, 1 + RANK, self.d).float(), self.belief(h)[..., 0].float()
        with torch.autocast("cuda", enabled=False):                                          # values and beliefs in full precision
            return torch.einsum("bqd,bkrd->bkqr", t, b) / math.sqrt(self.d), torch.log_softmax(w, 1)


def again(light, f, *a):
    """``light``: memory for time while practising, computed once more on the way back"""
    return checkpoint(f, *a, use_reentrant=False) if light and torch.is_grad_enabled() else f(*a)


def draws(B, K, S, dev, g=None):
    """[B, K, S, RANK] normal numbers in opposite pairs"""
    z = torch.randn(B, K, S // 2, RANK, device=dev, generator=g)
    return torch.cat([z, -z], 2)


def sampled(f, z):
    """f [B, K, q, 1 + RANK], z [B, K, S, RANK] -> values [B, K S, q]"""
    return (f[..., :1].transpose(2, 3) + z @ f[..., 1:].transpose(2, 3)).flatten(1, 2).clamp(-4, 4)


def forecast(u, curves):
    """Values [B, N, q], curves [B, q, C, BINS] -> log probabilities [B, N, q, C], with one percent of doubt"""
    p = torch.stack([at(curves[:, None, :, c].expand(-1, u.shape[1], -1, -1), u) for c in range(C)], 3)
    return torch.log_softmax(p, 3).clamp(min=TB.FLOOR)


DOUBT = .01


def decode(u, curves, k):
    """THE decoder of the examination, the same for listed functions, process and investigator (R000067/F115). Values u [B, N, n], curves [B, n, C, BINS], k [B] classes -> log probabilities [B, N, n, C]:
    linear between the points, valid classes only, normalised, one percent of doubt spread over the valid classes. Mixtures are made of these"""
    z = (u.clamp(-4, 4) + 4) * (BINS - 1) / 8
    i = z.long().clamp(max=BINS - 2)
    c, t = curves[:, None].expand(-1, u.shape[1], -1, -1, -1), (z - i)[..., None]
    pick = lambda i: c.gather(-1, i[..., None, None].expand(-1, -1, -1, C, 1))[..., 0]
    valid = (torch.arange(C, device=u.device)[None] < k[:, None])[:, None, None]
    p = torch.softmax(((1 - t) * pick(i) + t * pick(i + 1)).masked_fill(~valid, -torch.inf), -1)
    return ((1 - DOUBT) * p + DOUBT * valid / k[:, None, None, None]).clamp(min=1e-12).log()


def worth(P, w, A, free, lot, g=None):
    """P [B, N, open, C] and A [B, N, asked, C]: what each function says about the open rows and the questions, w [B, N] log weights -> [B, lot] rows. One after the other the row whose label says most about the labels of the questions; after each choice
    the functions are weighed by a label drawn from their own forecast (no label is opened)"""
    B, N, M, _ = P.shape
    p, a, out, free, r = P.exp(), A.exp().flatten(2), [], free.clone(), torch.arange(B, device=P.device)
    for _ in range(lot):
        v = torch.softmax(w, 1)
        both = torch.einsum("bnk,bnj->bkj", (p * v[..., None, None]).flatten(2), a).view(B, M, C, -1)      # [B, open, C, asked C]
        alone = both.view(B, M, C, -1, C).sum(-1).mean(-1)[..., None] * (v[:, None] @ a)[:, None]
        info = (both * (both.clamp(min=1e-9) / alone.clamp(min=1e-9)).log()).sum((2, 3))
        j = info.masked_fill(~free, -1e9).argmax(1)
        out.append(j)
        free[r, j] = False
        mine = P[r, :, j]                                                                    # [B, N, C]
        y = torch.multinomial(torch.logsumexp(mine + torch.log_softmax(w, 1)[..., None], 1).exp().clamp(min=1e-9), 1, generator=g)
        w = w + mine.gather(2, y[:, None].expand(-1, N, -1))[..., 0]
    return torch.stack(out, 1)


def episode(net, D, lots=LOTS, choose="own", depth=2, S=8, g=None, given=None, hear=None, autocast=True, light=False, clear=None, mute=None, shared=False):
    """D: x [B, M, 2] open rows with curves [B, M, C, BINS] and labels y [B, M] (opened only when bought), z [B, Q, 2] questions with curves. ``choose``: "own", "chance", or a mask [B] (True: own); ``given`` [B, labels]: rows somebody else chose;
    ``clear`` [B]: only while practising, a spread > 0 = replies of this problem say the value itself with this spread (0: they say what their label says);
    ``shared``: buys by forecasts of ``decode``, as the rivals do (examination);
    ``mute`` (examination only): "errors" = the single errors of the hypotheses are exchanged between the rows of a lot that got the same label, "beliefs" = nobody tells it any error;
    ``hear`` [B, M]: labels the state hears instead (crossed replies). -> per prefix (0, 2, 4, ..): functions of the questions, beliefs, the rows bought, the forecast of every lot before it was opened"""
    B, M, dev = len(D.x), D.x.shape[1], D.x.device
    r, heard = torch.arange(B, device=dev)[:, None], D.y if hear is None else hear
    with _amp(autocast):
        s = net.fresh(B)
        out, free, got, seen = [net.functions(s, D.z)], torch.ones(B, M, dtype=torch.bool, device=dev), [], []
    for t, lot in enumerate(lots):
        have = sum(lots[:t])
        j, note = ask(net, s, D, out[-1], free, lot, choose, None if given is None else given[:, have:have + lot], S, g, autocast, shared)
        free[r, j] = False
        s, miss = listen(net, s, D, j, heard[r, j], note, depth, g, autocast, light, clear, mute)
        with _amp(autocast):
            out.append(net.functions(s, D.z))
        got.append(j), seen.append(SimpleNamespace(forecast=note.mix, miss=miss))
    return out, torch.cat(got, 1), seen, s


def _amp(on=True):
    return torch.autocast("cuda", torch.bfloat16, enabled=on)


@torch.no_grad()
def ask(net, s, D, now, free, lot, choose="own", given=None, S=8, g=None, autocast=True, shared=False):
    """The next lot and what is forecast for it, from the state and public things alone (no label is touched). ``now``: functions of the questions in this state"""
    B, M, dev = len(D.x), D.x.shape[1], D.x.device
    r = torch.arange(B, device=dev)[:, None]
    with _amp(autocast):
        z = draws(B, net.K, S, dev, g)
        f, w = net.functions(s, D.x)
        with torch.autocast("cuda", enabled=False):
            P = forecast(sampled(f, z), D.curves)
        if given is not None:
            j = given
        else:
            j = torch.rand(B, M, device=dev, generator=g).masked_fill(~free, -1).topk(lot, 1).indices
            if not isinstance(choose, str) or choose != "chance":
                with torch.autocast("cuda", enabled=False):
                    see = (lambda f, c: decode(sampled(f, z), c, D.k)) if shared else (lambda f, c: forecast(sampled(f, z), c))
                    own = worth(see(f, D.curves), (w - math.log(S)).repeat_interleave(S, 1), see(now[0].detach(), D.asked), free, lot, g)
                j = own if isinstance(choose, str) else torch.where(choose[:, None], own, j)
        Pj, mu, sd = P[r, :, j].float(), f[r, :, j][..., 0].float(), f[r, :, j][..., 1:].float().square().sum(-1).sqrt()      # [B, lot, N, C], [B, lot, K]
        each = torch.logsumexp(Pj.view(B, j.shape[1], net.K, S, C), 3) - math.log(S)
        return j, SimpleNamespace(mu=mu, sd=sd, each=each, mix=torch.logsumexp(each + w[:, None, :, None], 2))


def listen(net, s, D, j, y, note, depth=2, g=None, autocast=True, light=False, clear=None, mute=None):
    """The labels y [B, lot] of the rows j are known now -> the next state, surprise of every label"""
    B, lot, dev = *j.shape, j.device
    r, K = torch.arange(B, device=dev)[:, None], net.K
    with torch.no_grad(), _amp(autocast):
        err = note.each.gather(3, y[..., None, None].expand(-1, -1, K, 1))[..., 0]
        miss = note.mix.gather(2, y[..., None])
        said = torch.cat([note.mu / 2, note.sd, err - miss, miss, -(note.mix.exp() * note.mix).sum(-1, keepdim=True)], -1)
        if mute == "beliefs":
            said = torch.cat([said[..., :2 * K], torch.zeros_like(said[..., 2 * K:])], -1)
        elif mute == "errors" and lot > 1:                                                   # sorted by label twice, with different chance orders inside a label
            a, b = ((y + torch.rand(B, lot, device=dev, generator=g) * .9).argsort(1) for _ in (0, 1))
            turn = torch.empty_like(a).scatter_(1, a, b)
            said = torch.cat([said[..., :2 * K], said[..., 2 * K:].gather(1, turn[..., None].expand(-1, -1, said.shape[-1] - 2 * K))], -1)
        curve = D.curves[r, j].gather(2, y[..., None, None].expand(-1, -1, 1, BINS))[:, :, 0]
        if clear is not None:
            sharp = -.5 * ((GRID.to(dev) - D.told[r, j][..., None]) / clear.clamp(min=.05)[:, None, None]) ** 2
            curve = torch.where(clear[:, None, None] > 0, sharp, curve)
    with _amp(autocast):
        return SimpleNamespace(**dict(zip("ZE", again(light, net.read_, s.Z, s.E, D.x[r, j], curve, said, depth)))), -miss[..., 0]


def scores(f, w, D, z, group=8, values=None, shared=False):
    """Loss of one prefix: joint log score of groups of questions, log score of single ones, log density of the true values where practice knows them (``values``)"""
    B, S = len(w), z.shape[2]
    u = sampled(f, z)
    if shared:                                                                               # log probability of the true label for every question, by the decoder everybody uses
        l = decode(u, D.asked, D.k).gather(3, D.asked_y[:, None, :, None].expand(-1, u.shape[1], -1, 1))[..., 0]
        return torch.logsumexp(l + (w - math.log(S)).repeat_interleave(S, 1)[..., None], 1)
    l = forecast(u, D.asked).gather(3, D.asked_y[:, None, :, None].expand(-1, u.shape[1], -1, 1))[..., 0]      # [B, N, Q]
    ww = (w - math.log(S)).repeat_interleave(S, 1)
    if group == 0:                                                                           # log probability of the true label for every question
        return torch.logsumexp(l + ww[..., None], 1)
    one = -torch.logsumexp(l + ww[..., None], 1).mean(1)
    joint = -torch.logsumexp(l.unflatten(2, (-1, group)).sum(3) + ww[..., None], 1).mean(1) / group
    near = -.5 * ((u - values[:, None]) / .4) ** 2
    near = -torch.logsumexp(near.unflatten(2, (-1, group)).sum(3) + ww[..., None], 1).mean(1) / group
    return one, joint, near


# ---------------------------------------------------------------- endless practice
class Waves:
    """Operations like those of streams.operation: ten waves of random direction, mean 0 and spread 1 on normal inputs"""

    def __init__(self, N, g, sample=2048):
        n = lambda *s: torch.randn(*s, device=g.device, generator=g)
        self.W, self.p, self.o, self.m, self.s = n(N, 10, 2) * .9, torch.rand(N, 10, device=g.device, generator=g) * 6.3, n(N, 10), torch.zeros(N, 1, device=g.device), torch.ones(N, 1, device=g.device)
        v = self(n(1, sample, 2).expand(N, -1, -1))
        self.m, self.s = v.mean(1, keepdim=True), v.std(1, keepdim=True)

    def __call__(self, x):
        """x [N, n, 2] -> [N, n]"""
        return (((torch.sin(x @ self.W.transpose(1, 2) + self.p[:, None]) @ self.o[..., None])[..., 0] - self.m) / self.s).clamp(-4, 4)


def truth(R, q):
    """Labels of quantities q [B, n, 2] under readouts R (W, p, o, cuts)"""
    s = (torch.sin(q @ R["W"].transpose(1, 2) + R["p"][:, None]) @ R["o"][..., None])[..., 0]
    return (s[..., None] > R["cuts"][:, None]).sum(-1)


@torch.no_grad()
def readouts(N, seed, rows=1024, chunk=4, note=None):
    """N donors: random readouts of the values of two random operations, and what the ordinary solver makes of the donor's rows: log probabilities on a grid of the two quantities, [N, C, BINS, BINS] (v, u)"""
    g, out, have = torch.Generator("cuda").manual_seed(seed), [], 0
    u = GRID.cuda()
    ask = torch.stack(torch.meshgrid(u, u, indexing="ij"), -1).flip(-1).reshape(1, -1, 2)    # rows: v, u
    while have < N:
        B = 256
        n = lambda *s: torch.randn(*s, device="cuda", generator=g)
        q = torch.stack([Waves(B, g)(n(B, rows, 2)) for _ in (0, 1)], 2)
        R = dict(W=n(B, 12, 2) * 1.2, p=torch.rand(B, 12, device="cuda", generator=g) * 6.3, o=n(B, 12), k=torch.randint(2, C + 1, (B,), device="cuda", generator=g))
        s = (torch.sin(q @ R["W"].transpose(1, 2) + R["p"][:, None]) @ R["o"][..., None])[..., 0].sort(1).values
        j = torch.arange(1, C, device="cuda")[None]
        R["cuts"] = torch.where(j < R["k"][:, None], s.gather(1, (j * rows / R["k"][:, None]).long().clamp(max=rows - 1)), torch.inf)
        y = truth(R, q)
        L = []
        classes = torch.arange(C, device="cuda")[None] < R["k"][:, None]
        for i in torch.arange(B, device="cuda").split(chunk):
            L.append(TB.solved(q[i], ask.expand(len(i), -1, -1), y[i], torch.ones(len(i), rows, dtype=torch.bool, device="cuda"), classes[i], chunk))
        R["table"] = torch.cat(L).transpose(1, 2).view(B, C, BINS, BINS).clamp(min=-12).half()
        out.append(R)
        have += B
        if note and have % 2048 == 0:
            note(have)
    return {k: torch.cat([o[k] for o in out])[:N] for k in out[0]}


def curves(table, v):
    """The readout's curves over u at the other quantity's values v: table [B, C, BINS, BINS], v [B, n] -> [B, n, C, BINS]"""
    z = (v.clamp(-4, 4) + 4) * (BINS - 1) / 8
    i = z.long().clamp(max=BINS - 2)
    t = table.float().transpose(1, 2)                                                        # [B, v, C, u]
    pick = lambda i: t.gather(1, i[..., None, None].expand(-1, -1, C, BINS))
    a = (z - i)[..., None, None]
    return (1 - a) * pick(i) + a * pick(i + 1)


def practice(R, B, g, open_=96, asked=64):
    """B fresh problems"""
    i = torch.randint(len(R["k"]), (B,), device="cuda", generator=g)
    r, n = {k: v[i] for k, v in R.items()}, open_ + asked
    x = torch.randn(B, n, 4, device="cuda", generator=g)
    u, v = Waves(B, g)(x[..., :2]), Waves(B, g)(x[..., 2:])
    y, c = truth(r, torch.stack([u, v], 2)), curves(r["table"], v)
    return SimpleNamespace(x=x[:, :open_, :2], curves=c[:, :open_], y=y[:, :open_], z=x[:, open_:, :2], asked=c[:, open_:], asked_y=y[:, open_:], value=u[:, open_:], told=u[:, :open_], k=r["k"])
