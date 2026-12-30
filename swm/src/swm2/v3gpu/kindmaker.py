"""One maker for many kinds: u(x) = net(x; z, w), z the code of the operation, w the code of its kind (a row of ``table`` for every kind lived with, free numbers with a normal prior). A NEW kind with H past problems: ``w`` is looked up among the kinds
lived with and then moved to make those problems' labels likely; ``tuned`` moves the net as well. What is carried from kind to kind is thus how kinds are learned: the net, the table, the start. No name of a form, no value of an operation is used; which past
problems belong to one kind IS used (one life, one kind) and said wherever a number is given."""
from __future__ import annotations

import copy
import math
import time

import torch
from torch import nn

from . import maker as MK


class Kindred(nn.Module):
    def __init__(self, kinds, z=8, w=16, **how):
        super().__init__()
        self.how = how
        self.z, self.code, self.w, self.net, self.table = z + how.get("rest", 0), z, w, MK.Maker(z=z + w, **how), nn.Parameter(.1 * torch.randn(kinds, max(w, 1)))
        self.rough = self.net.rough
        self.now = None                                                                      # [B or 1, w]: the kind the next problems are of

    def __deepcopy__(self, memo):                                                            # the fused net is made anew by whoever needs it
        N = Kindred(len(self.table), self.code, self.w, **self.how).to(self.table.device)
        N.load_state_dict(self.state_dict())
        return N

    def of(self, w):
        self.now = w
        return self

    def forward(self, z, x, net=None):
        net = net or self.net
        if not self.w:
            return net(z, x)
        w = self.now[:, None].expand(len(z), z.shape[1], -1)
        return net(torch.cat([z[..., :self.code], w, z[..., self.code:]], -1), x)          # the operation's code, the kind's, the small free field and the sign


class Fused:
    """The kind's code put in by hand, the net itself fused"""

    def __init__(self, M):
        self.M, self.rough = M, M.rough

    def __call__(self, z, x):
        return self.M(z, x, MK.quick(self.M.net))


def lift(M, d, g, codes, K):
    """Minus mean log probability of a label at codes drawn from what the labels say (its gradient is that of the problems' evidence), and the evidence per label"""
    like, z = MK.proof(M, d), torch.randn(len(d.k), codes, M.z + 1, device="cuda", generator=g)
    with torch.no_grad():
        l = MK.proof(Fused(M), d, points=1 << 21)(z)
        i = torch.multinomial(torch.softmax(l, 1), K, replacement=True, generator=g)
        ev = torch.logsumexp(l, 1) - math.log(codes)
    n = d.y.shape[1]
    return -like(z.gather(1, i[..., None].expand(-1, -1, z.shape[2]))).mean() / n, ev / n


def live(M, D, of, cut, its=20000, codes=1024, K=32, batch=96, lr=3e-3, seed=0, log=None, every=1000, prior=1.):
    """Learn net and table from the problems D of all kinds, ``of`` [problems]: the number of their kind"""
    g, t0, book, run = torch.Generator("cuda").manual_seed(seed), time.time(), [], []
    o = torch.optim.AdamW([dict(params=list(M.net.parameters()), weight_decay=1e-4, base=lr), dict(params=[M.table], weight_decay=0., base=lr * 3)], lr=lr, fused=True)
    share = 1 / (D.y.shape[1] * len(of) / len(M.table))                                      # the normal prior of a kind's code against all labels of the kind
    for it in range(1, its + 1):
        i = torch.randint(len(of), (batch,), device="cuda", generator=g)
        w = M.table[of[i]]
        l, ev = lift(M.of(w), cut(D, i), g, codes, K)
        run.append(-ev.mean())
        for q in o.param_groups:
            q["lr"] = q["base"] * min(1, it / 200) * (.02 + .98 * .5 * (1 + math.cos(math.pi * it / its)))
        (l + prior * share * w.square().sum(1).mean() / 2).backward()
        nn.utils.clip_grad_norm_(M.parameters(), 1.)
        o.step(), o.zero_grad(set_to_none=True)
        if it % every == 0:
            book.append((it, round(float(torch.stack(run).mean()), 4), round(time.time() - t0)))
            run.clear()
            if log:
                log(book[-1])
    return M, dict(book=book, seconds=round(time.time() - t0))


@torch.no_grad()
def evidence(M, D, of, cut, codes=8192, some=512, seed=5):
    """Minus log probability of a label when all labels of a problem are taken together, by many codes: what a maker is worth, comparable between ways to learn"""
    g, out = torch.Generator("cuda").manual_seed(seed), []
    for i in torch.arange(0, len(D.k), max(1, len(D.k) // some), device="cuda").split(32):
        if of is not None:
            M.of(M.table[of[i]])
        d = cut(D, i)
        l = MK.proof(M, d)(torch.randn(len(i), codes, M.z + 1, device="cuda", generator=g))
        out.append(-(torch.logsumexp(l, 1) - math.log(codes)) / d.y.shape[1])
    return float(torch.cat(out).mean())


@torch.no_grad()
def looked_up(M, past, cut, g, some=16, codes=256, keep=1):
    """The kinds lived with whose code makes the first problems of the new kind likeliest -> codes [keep, w]"""
    d, n = cut(past, torch.arange(min(some, len(past.k)), device="cuda")), len(M.table)
    z, ev = torch.randn(len(d.k), codes, M.z + 1, device="cuda", generator=g), []
    for w in M.table:
        ev.append((torch.logsumexp(MK.proof(M.of(w[None]), d)(z), 1) - math.log(codes)).sum())
    return M.table[torch.stack(ev).topk(min(keep, n)).indices]


def learned(M, past, cut, how="code", its=300, codes=1024, K=32, batch=64, lr=.03, tune=5e-4, seed=0, prior=1.):
    """A new kind from its past problems. how: "code" (only w moves), "doubt" (w, and how rough its operations are and how large the small free field: a new kind is one the net may be wrong about), "tuned" (then the net too), "net" (a maker without kinds, or from nothing: the net only) -> maker with ``now`` set, notes"""
    g, t0, M = torch.Generator("cuda").manual_seed(seed), time.time(), copy.deepcopy(M)
    w = looked_up(M, past, cut, g)[0].clone() if M.w else torch.zeros(1, device="cuda")
    H, n = len(past.k), past.y.shape[1]

    def go(steps, params, rate):
        o = torch.optim.AdamW(params, lr=rate, weight_decay=0., fused=True)
        for it in range(1, steps + 1):
            for q in o.param_groups:
                q["lr"] = rate * min(1, it / 20) * (.05 + .95 * .5 * (1 + math.cos(math.pi * it / steps)))
            l, _ = lift(M.of(w[None]), cut(past, torch.randint(H, (min(batch, H),), device="cuda", generator=g) if H > batch else torch.arange(H, device="cuda")), g, codes, K)
            (l + prior * w.square().sum() / (2 * H * n)).backward()
            nn.utils.clip_grad_norm_(params, 1.)
            o.step(), o.zero_grad(set_to_none=True)
    if M.w:
        w.requires_grad_(True)
        for p in M.parameters():
            p.requires_grad_(False)
        doubt = [M.net.rough] + ([M.net.size] if M.net.rest else []) if how in ("doubt", "tuned") else []
        for p in doubt:
            p.requires_grad_(True)
        go(its, [w, *doubt], lr)
        w = w.detach()
        for p in M.net.parameters():
            p.requires_grad_(True)
    if how not in ("code", "doubt"):
        go(its, list(M.net.parameters()), tune)
    return M.of(w[None]), dict(seconds=round(time.time() - t0, 1))


class Guess:
    """A life's net with one guess of what kind this is, and with a doubt of its own; behaves as a maker"""

    def __init__(self, M, w, rough=None, size=None):
        self.M, self.w, self.z, self.rough, self.size = M, w, M.z, M.rough if rough is None else rough, size

    def __call__(self, z, x):
        if self.size is not None:                                                            # the free numbers stand before the sign; their size is this guess's own
            r = self.M.net.rest
            z = torch.cat([z[..., :-r - 1], z[..., -r - 1:-1] * (self.size - self.M.net.size).exp(), z[..., -1:]], -1)
        return self.M.of(self.w[None])(z, x)


@torch.no_grad()
def worth(M, W, past, cut, codes=1024, part=16, seed=3):
    """log probability of all labels of the past problems under every guess W [G, w]: the same codes for all guesses -> [G]"""
    g, out = torch.Generator("cuda").manual_seed(seed), torch.zeros(len(W), device="cuda")
    for i in torch.arange(len(past.k), device="cuda").split(part):
        d, z = cut(past, i), torch.randn(len(i), codes, M.z + 1, device="cuda", generator=g)
        for j, w in enumerate(W):
            out[j] += (torch.logsumexp(MK.proof(M.of(w[None]), d)(z), 1) - math.log(codes)).sum()
    return out


def guessed(M, past, cut, many=8, its=200, codes=512, K=16, batch=16, lr=.03, seed=0, prior=1., doubt=True):
    """A new kind held as several guesses: the most plausible kinds lived with, each moved by its own noisy path towards the past problems (a normal prior as wide as the kinds lived with), each with its own roughness and size of the free field,
    weighed by what they say of all past problems -> guesses, log weights, notes"""
    g, t0, H, n, rest = torch.Generator("cuda").manual_seed(seed), time.time(), len(past.k), past.y.shape[1], M.net.rest
    first = worth(M, M.table, cut(past, torch.arange(min(16, H), device="cuda")), cut, codes=256)
    m, sd = M.table.detach().mean(0), M.table.detach().std(0).clamp(min=.05)
    W = M.table.detach()[(first + torch.distributions.Gumbel(0., 1.).sample(first.shape).cuda()).topk(min(many, len(first))).indices].clone().requires_grad_(True)
    R, Z = (v.detach()[None].expand(len(W), *v.shape).clone().requires_grad_(doubt) for v in (M.net.rough, M.net.size if rest else torch.zeros(1, device="cuda")))
    o = torch.optim.Adam([W] + ([R, Z] if doubt else []), lr=lr)
    keep = [p.requires_grad for p in M.parameters()]
    for p in M.parameters():
        p.requires_grad_(False)

    class All:                                                                               # all guesses side by side, each with its own doubt
        z, rough = M.z, None

        def __call__(self, z, x):
            if rest:
                z = torch.cat([z[..., :-rest - 1], z[..., -rest - 1:-1] * (Z[self.of] - M.net.size).exp()[:, None], z[..., -1:]], -1)
            return M.of(W[self.of])(z, x)
    A = All()
    for it in range(1, its + 1):
        for q in o.param_groups:
            q["lr"] = lr * min(1, it / 20) * (.05 + .95 * .5 * (1 + math.cos(math.pi * it / its)))
        i = torch.randint(H, (min(batch, H),), device="cuda", generator=g) if H > batch else torch.arange(H, device="cuda")
        A.of = torch.arange(len(W), device="cuda").repeat_interleave(len(i))                 # every guess meets the same problems
        d, z = cut(past, i.repeat(len(W))), torch.randn(len(A.of), codes, M.z + 1, device="cuda", generator=g)
        like, share = MK.proof(A, d, split=True, own=True), torch.log_softmax(R, 1)[A.of][:, None]
        with torch.no_grad():
            pick = torch.multinomial(torch.softmax(torch.logsumexp(like(z) + share, 2), 1), K, replacement=True, generator=g)
        l = -torch.logsumexp(like(z.gather(1, pick[..., None].expand(-1, -1, z.shape[2]))) + share, 2).mean() / n
        (l * len(W) + prior * (((W - m) / sd).square().sum() + ((R - M.net.rough) / 1.).square().sum() + (Z - (M.net.size if rest else 0)).square().sum() / .25) / (2 * H * n)).backward()
        o.step(), o.zero_grad(set_to_none=True)
    for p, k in zip(M.parameters(), keep):
        p.requires_grad_(k)
    W, R, Z = W.detach(), R.detach(), Z.detach()
    G = [Guess(M, W[j], R[j], Z[j] if rest else None) for j in range(len(W))]
    w = torch.stack([told(q, past, cut) for q in G]) - ((W - m) / sd).square().sum(1) / 2
    return G, torch.log_softmax(w, 0), dict(seconds=round(time.time() - t0, 1), weights=[round(float(v), 3) for v in torch.softmax(w, 0)], rough=[round(float(v), 2) for v in torch.softmax(R[w.argmax()], 0)])


@torch.no_grad()
def told(maker, past, cut, codes=1024, part=16, seed=3):
    """log probability of all labels of the past problems under one maker; the same codes for whoever asks"""
    g = torch.Generator("cuda").manual_seed(seed)
    return sum((torch.logsumexp(MK.proof(maker, cut(past, i))(torch.randn(len(i), codes, maker.z + 1, device="cuda", generator=g)), 1) - math.log(codes)).sum() for i in torch.arange(len(past.k), device="cuda").split(part))
