"""A stronger ordinary learner for a donor's 1024 rows: small networks, several starts each, trained together on the card; the exact solve stands beside them. Used by companions.py (round 37)."""
import math

import torch

from swm2.v3gpu import keyed as KE, relations as RL, solve as SO


def nets(X, y, k, Q, width=96, depth=2, starts=4, steps=400, lr=4e-3, wd=.02, drop=.1, batch=256, seed=0):
    """X [G, n, D] y [G, n] Q [G, q, D] -> log probabilities [G, q, C] of the averaged networks"""
    G, n, D = X.shape
    gen = torch.Generator(X.device).manual_seed(seed)
    M, sizes = G * starts, [D, *[width] * depth, RL.C]
    up = lambda v: v.repeat_interleave(starts, 0)
    m, s = X.mean(1, keepdim=True), X.std(1, keepdim=True) + 1e-6
    no = up(torch.arange(RL.C, device=X.device)[None] >= k[:, None])[:, None]
    W = [torch.randn(M, a, b, device=X.device, generator=gen).mul_(math.sqrt((2 if i else 1) / a)).requires_grad_() for i, (a, b) in enumerate(zip(sizes, sizes[1:]))]
    B = [torch.randn(M, 1, b, device=X.device, generator=gen).mul_(.5 if i < depth else 0.).requires_grad_() for i, b in enumerate(sizes[1:])]
    o = torch.optim.AdamW([dict(params=W, weight_decay=wd), dict(params=B, weight_decay=0.)], lr=lr, betas=(.9, .98), fused=True)

    def f(x, on):
        for i, (w, b) in enumerate(zip(W, B)):
            x = torch.baddbmm(b, x, w)
            if i < depth:
                x = torch.nn.functional.gelu(x)
                if on and drop:
                    x = x * (torch.rand(x.shape, device=x.device, generator=gen) > drop) / (1 - drop)
        return torch.log_softmax(x.masked_fill(no, -1e9), 2)
    Xn, Qn = up((X - m) / s), up(((Q - m) / s))
    yy = up(y)
    for t in range(steps):
        i = torch.randint(n, (M, batch), device=X.device, generator=gen)
        with torch.enable_grad():
            l = -f(Xn.gather(1, i[..., None].expand(-1, -1, D)), True).gather(2, yy.gather(1, i)[..., None]).mean((1, 2)).sum()
        for g in o.param_groups:
            g["lr"] = lr * min(1, (t + 1) / 20) * (.5 + .5 * math.cos(math.pi * t / steps))
        o.zero_grad()
        l.backward()
        o.step()
    with torch.no_grad():
        return torch.logsumexp(f(Qn, False).view(G, starts, -1, RL.C), 1) - math.log(starts)


@torch.no_grad()
def groups_with_donors(name, seed, G, fams, batch=48):
    """The same groups as revise.bank_of(name, seed, G, fams), once more with the donor's own rows"""
    got, t = [], 0
    while sum(len(b["k"]) for b in got) < G:
        g = RL.groups(KE.keys(f"relations {name} {seed} {t}", 2 * batch), fams)
        i = g["ok"].nonzero()[:batch, 0]
        got.append({f: g[f][i] for f in ("X", "k", "donor_X", "donor_y")})
        t += 1
    return {f: torch.cat([b[f] for b in got])[:G] for f in got[0]}


MANY = (dict(lr=1e-2), dict(depth=3), dict(width=192, steps=600))                            # tuned on 48 practice groups of seed 941 that decide nothing


@torch.no_grad()
def stronger(bank, name, seed, fams, chunk=48):
    """The same bank, the donor's forecasts by twelve networks fitted to the same 1024 rows and columns instead of the exact solve"""
    g, out = groups_with_donors(name, seed, len(bank), fams), []
    assert torch.equal(g["X"], bank.X) and torch.equal(g["k"], bank.k), "not the same groups"
    for i in torch.arange(len(bank), device=bank.k.device).split(chunk):
        keep = bank.keep[i, None]
        a = [nets(g["donor_X"][i] * keep, g["donor_y"][i].long(), g["k"][i], bank.X[i] * keep, seed=q, **c) for q, c in enumerate(MANY)]
        out.append(torch.logsumexp(torch.stack(a), 0) - math.log(len(a)))
    return RL.Bank(**{f: getattr(bank, f) for f in RL.Bank.F} | {"said": torch.cat(out).to(bank.said.dtype)})
