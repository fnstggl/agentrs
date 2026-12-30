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
        self.z, self.code, self.w, self.net, self.table = z + how.get("rest", 0), z, w, MK.Maker(z=z + w, **how), nn.Parameter(.1 * torch.randn(kinds, max(w, 1)))
        self.rough = self.net.rough
        self.now = None                                                                      # [B or 1, w]: the kind the next problems are of

    def of(self, w):
        self.now = w
        return self

    def forward(self, z, x):
        if not self.w:
            return self.net(z, x)
        w = self.now[:, None].expand(len(z), z.shape[1], -1)
        return self.net(torch.cat([z[..., :self.code], w, z[..., self.code:]], -1), x)          # the operation's code, the kind's, the small free field and the sign


def lift(M, d, g, codes, K):
    """Minus mean log probability of a label at codes drawn from what the labels say (its gradient is that of the problems' evidence), and the evidence per label"""
    like, z = MK.proof(M, d), torch.randn(len(d.k), codes, M.z + 1, device="cuda", generator=g)
    with torch.no_grad():
        l = like(z)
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


def lived(M, D, of, cut, its=8000, chains=4, fresh=64, batch=1024, lr=3e-3, seed=0, log=None, every=500, prior=1., held=None):
    """As ``live``, but every past problem KEEPS ``chains`` codes. In a step each kept code is weighed against ``fresh`` ones from the prior and redrawn among them by what the labels say (iterated sampling by importance: leaves the codes' distribution given the
    labels as it is), so a step learns from ten times as many problems for the same work. ``of`` None: one kind, no table"""
    g, t0, book, run, H, n = torch.Generator("cuda").manual_seed(seed), time.time(), [], [], len(D.k), D.y.shape[1]
    Z = torch.randn(H, chains, M.z + 1, device="cuda", generator=g)
    groups = [dict(params=list(M.net.parameters() if of is not None else M.parameters()), weight_decay=1e-4, base=lr)] + ([dict(params=[M.table], weight_decay=0., base=lr * 3)] if of is not None else [])
    o, best = torch.optim.AdamW(groups, lr=lr, fused=True), None
    own = torch.arange(H, device="cuda") if held is None else (~held).nonzero()[:, 0]
    share = 1 / (n * H / len(M.table)) if of is not None else 0.
    order, at = own[torch.randperm(len(own), device="cuda", generator=g)], 0
    for it in range(1, its + 1):
        if at + batch > len(order):
            order, at = own[torch.randperm(len(own), device="cuda", generator=g)], 0
        i, at = order[at:at + batch], at + batch
        d, w = cut(D, i), M.table[of[i]] if of is not None else None
        if of is not None:
            M.of(w)
        like = MK.proof(M, d)
        with torch.no_grad():
            new = torch.randn(len(i), fresh, M.z + 1, device="cuda", generator=g)
            l = like(torch.cat([Z[i], new], 1))
            old, l = l[:, :chains], l[:, chains:]
            j = torch.multinomial(torch.softmax(torch.cat([old[..., None], l[:, None].expand(-1, chains, -1)], 2), 2).flatten(0, 1), 1, generator=g).view(len(i), chains)
            Z[i] = torch.where((j == 0)[..., None], Z[i], new.gather(1, (j - 1).clamp(min=0)[..., None].expand(-1, -1, new.shape[2])))
            run.append(torch.stack([-(torch.logsumexp(l, 1) - math.log(fresh)).mean() / n, -old.mean() / n]))
        for q in o.param_groups:
            q["lr"] = q["base"] * min(1, it / 200) * (.02 + .98 * .5 * (1 + math.cos(math.pi * it / its)))
        l = -like(Z[i]).mean() / n
        (l + prior * share * w.square().sum(1).mean() / 2 if of is not None else l).backward()
        nn.utils.clip_grad_norm_([p for q in groups for p in q["params"]], 1.)
        o.step(), o.zero_grad(set_to_none=True)
        if it % every == 0:
            e = torch.stack(run).mean(0)
            book.append((it, round(float(e[0]), 4), round(float(e[1]), 4), round(time.time() - t0)))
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
    """A new kind from its past problems. how: "code" (only w moves), "tuned" (then the net too), "net" (a maker without kinds, or from nothing: the net only) -> maker with ``now`` set, notes"""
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
        go(its, [w], lr)
        w = w.detach()
        for p in M.net.parameters():
            p.requires_grad_(True)
    if how != "code":
        go(its, list(M.net.parameters()), tune)
    return M.of(w[None]), dict(seconds=round(time.time() - t0, 1))
