"""How quantities become labels, learned across problems. Every problem so far learned its readout from nothing; here a reader keeps what the readouts of past problems had in common: a net s = net(u; z) with a short code z a problem, as in ``maker.py``,
trained on the marginal probability of the labels of past problems. What the classes are called is summed out. Two forms: ``steps`` one score cut into as many steps as there are classes, at the quantiles the labels heard speak for;
``free`` a score for every class (results/swm3/v3cpu/DESIGN_NAMER.md)"""
import itertools

import numpy as np
import torch

from . import sharpen as SH

C, NOISE, DOUBT = 5, (.06, .2, .5, 1.2), .02
PERMS = {k: torch.tensor(list(itertools.permutations(range(k)))) for k in range(2, C + 1)}


class Namer(torch.nn.Module):
    def __init__(self, z=8, width=48, layers=3, seed=0, form="steps", start=.8, inputs=2):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        r = lambda *s, a=1.: torch.nn.Parameter(torch.randn(*s, generator=g) * a)
        self.z, self.form, out = z, form, 1 if form == "steps" else C
        d = [inputs] + [width] * layers
        self.W = torch.nn.ParameterList([r(a, b, a=start * (1.5 if i == 0 else 1 / a ** .5 * 1.2)) for i, (a, b) in enumerate(zip(d, d[1:]))])
        self.b = torch.nn.ParameterList([r(width, a=.7) for _ in range(layers)])
        self.S = torch.nn.ParameterList([r(z, width, a=.5 / z ** .5) for _ in range(layers)])
        self.A = torch.nn.ParameterList([r(z, width, a=1. / z ** .5) for _ in range(layers)])
        self.o = r(width, out, a=1.5 / width ** .5)
        self.noise = torch.nn.Parameter(torch.zeros(len(NOISE)))

    def forward(self, x, z):
        """x [B, n, inputs], z [B, S, code] -> scores [B, S, n, out]"""
        h = x[:, None]
        for W, b, S, A in zip(self.W, self.b, self.S, self.A):
            h = torch.sin((h @ W + b) * (1 + z @ S)[:, :, None] + (z @ A)[:, :, None])
        return h @ self.o


def classes(M, s, k, ref):
    """Log probability of every step (class before it has a name) at every row, for problems of ``k`` classes: s [B, S, n + ref, out]; the last ``ref`` rows only say how scores are spread -> [B, S, noise, n, k]"""
    n, sig = s.shape[2] - ref, torch.tensor(NOISE)[:, None, None]
    if M.form == "free":
        s = s[..., :k] - s[..., :k].mean(-1, keepdim=True)
        s = s / (s.std((2, 3), keepdim=True) + 1e-6)
        p = torch.softmax(s[:, :, None, :n] / sig, -1)
    else:
        s = s[..., 0]
        s = (s - s.mean(-1, keepdim=True)) / (s.std(-1, keepdim=True) + 1e-6)
        o, at = s.sort(-1).values, torch.arange(1, k) / k * s.shape[-1] - .5                 # classes are about equally frequent: so it was in every past problem
        lo, f = at.long(), at - at.long()
        cut = o[..., lo] * (1 - f) + o[..., lo + 1] * f                                      # [B, S, k - 1]
        c = torch.special.ndtr((cut[:, :, None, None] - s[:, :, None, :n, None]) / sig)
        c = torch.cat([torch.zeros_like(c[..., :1]), c, torch.ones_like(c[..., :1])], -1)
        p = (c[..., 1:] - c[..., :-1]).clamp(min=0)
    return ((1 - DOUBT) * p + DOUBT / k).log()


def heard(M, l, y, k):
    """Log probability of the labels y [B, n] under every code, noise and naming, priors in it: l from ``classes`` -> [B, S, noise, P]"""
    L = torch.einsum("bsenc,bnl->bsecl", l, torch.nn.functional.one_hot(y, k).float())       # step c, label l
    inv = PERMS[k]                                                                           # label l is step inv[P, l]
    return L[..., inv, torch.arange(k)].sum(-1) + torch.log_softmax(M.noise, 0)[:, None] - np.log(len(inv))


def turned(u, g):
    """Order and signs of the two quantities mean nothing (an operation is known up to its sign): one of eight turns a problem. u [B, n, 2]"""
    u = u * (1 - 2 * torch.randint(2, (len(u), 1, u.shape[-1]), generator=g).float())
    return torch.where(torch.rand(len(u), 1, 1, generator=g) < .5, u, u.flip(-1))


def schooled(P, steps=1500, codes=64, batch=24, sizes=(8, 16, 32, 64), ref=64, lr=7e-3, seed=0, held=.1, check=250, M=None, tell=None, decay=1e-4, **how):
    """Learn from past problems ``P`` = [(quantities [rows, 2], labels, classes)] by the marginal probability of the labels of random handfuls of their rows. A held part of the problems names the best state -> (namer, book)"""
    M, g, book = M or Namer(seed=seed, **how), torch.Generator().manual_seed(seed), []
    X = [torch.as_tensor(np.asarray(u), dtype=torch.float32) for u, _, _ in P]
    Y, k = [torch.as_tensor(np.asarray(y)).long() for _, y, _ in P], torch.tensor([k for *_, k in P])
    out = torch.randperm(len(P), generator=g)[:max(1, int(held * len(P)))]
    keep = torch.ones(len(P), dtype=torch.bool)
    keep[out] = False
    by = {q: torch.nonzero(keep & (k == q))[:, 0] for q in PERMS}
    odds = torch.tensor([float(len(by[q])) for q in PERMS])

    def some(J, n, g):
        at = [torch.randperm(len(X[j]), generator=g)[:n + ref] for j in J]
        return turned(torch.stack([X[j][a] for j, a in zip(J, at)]), g), torch.stack([Y[j][a[:n]] for j, a in zip(J, at)])

    def loss(J, q, n, g, codes):
        x, y = some(J, n, g)
        l = heard(M, classes(M, M(x, torch.randn(len(J), codes, M.z, generator=g)), q, ref), y, q)
        return -(torch.logsumexp(l.flatten(1), 1) - np.log(codes)) / n

    @torch.no_grad()
    def test():
        h, v = torch.Generator().manual_seed(99), []
        for q in PERMS:
            J = out[k[out] == q]
            v += [loss(J, q, 32, h, 512) for _ in range(4) if len(J)]
        return float(torch.cat(v).mean())
    o, best, state = torch.optim.AdamW(M.parameters(), lr=lr, weight_decay=decay), float("inf"), None
    for t in range(steps):
        for p in o.param_groups:
            p["lr"] = lr * min(1, (t + 1) / 50) * (.51 + .49 * np.cos(np.pi * t / steps))
        q = list(PERMS)[int(torch.multinomial(odds, 1, generator=g))]
        J = by[q][torch.randint(len(by[q]), (batch,), generator=g)]
        l = loss(J, q, sizes[int(torch.randint(len(sizes), (1,), generator=g))], g, codes).mean()
        o.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.)
        o.step()
        if (t + 1) % check == 0:
            e = test()
            book.append((t + 1, e))
            if tell:
                print("   ", t + 1, round(e, 4), flush=True)
            if e < best:
                best, state = e, {a: v.clone() for a, v in M.state_dict().items()}
    if state is not None:
        M.load_state_dict(state)
    return M.requires_grad_(False), book


@torch.no_grad()
def forecast(M, u, y, k, ask, seed=0, codes=4096, keep=64, steps=10, ref=192, out=False):
    """Probabilities of the labels at rows ``ask`` of one problem whose first len(y) rows are labelled: codes of the prior weighed by the labels, the likely ones moved on by elliptical slices -> ([q, k], log evidence of the labels), and with ``out``
    the mean loss of every label heard, foretold from the others"""
    g, u, y, n = torch.Generator().manual_seed(seed), torch.as_tensor(np.asarray(u), dtype=torch.float32), torch.as_tensor(np.asarray(y)).long()[None], len(y)
    r = torch.randperm(len(u), generator=g)[:ref]
    x = torch.cat([u[:n], u[r]])[None]
    say = lambda z: heard(M, classes(M, M(x, z), k, len(r)), y, k)                           # [1, S, noise, P]
    z = torch.randn(1, codes, M.z, generator=g)
    l = torch.cat([say(b).flatten(2).logsumexp(-1) for b in z.split(512, 1)], 1)[0]
    ev = float(torch.logsumexp(l, 0) - np.log(codes))
    at = torch.multinomial(torch.softmax(l, 0), keep, replacement=True, generator=g)
    z, l = z[:, at], l[at][None]
    for _ in range(steps):
        e, h = torch.randn(z.shape, generator=g), l + torch.rand(l.shape, generator=g).log()
        a = torch.rand(l.shape, generator=g) * 2 * np.pi
        lo, hi, todo = a - 2 * np.pi, a.clone(), torch.ones(l.shape, dtype=torch.bool)
        for _ in range(8):
            q = z * torch.cos(a)[..., None] + e * torch.sin(a)[..., None]
            m = say(q).flatten(2).logsumexp(-1)
            ok = todo & (m > h)
            z, l = torch.where(ok[..., None], q, z), torch.where(ok, m, l)
            todo = todo & ~ok
            if not todo.any():
                break
            lo, hi = torch.where(todo & (a < 0), a, lo), torch.where(todo & (a >= 0), a, hi)
            a = torch.where(todo, lo + torch.rand(l.shape, generator=g) * (hi - lo), a)
    w = torch.softmax(say(z).flatten(2), -1).reshape(keep, len(NOISE), -1) / keep           # code, noise, naming
    p = classes(M, M(torch.cat([u[ask], u[r]])[None], z), k, len(r))[0].exp()                # [code, noise, q, step]
    inv = PERMS[k]
    P = torch.stack([torch.einsum("sep,seqp->q", w, p[..., inv[:, c]]) for c in range(k)], 1).numpy()
    if not out:
        return P, ev
    l = classes(M, M(x, z), k, len(r))[0]                                                    # [code, noise, n, step]
    said = torch.stack([l[:, :, i, inv[:, int(c)]] for i, c in enumerate(y[0])])             # [n, code, noise, naming]
    return P, ev, float(torch.logsumexp(-said + w.clamp(min=1e-30).log(), (1, 2, 3)).mean())  # 1 / mean of 1 / p: the belief without this label


def spoken(M, U, Z, y, k, ask, seed=0, trust=1., ways=("words", "both", "learned"), **how):
    """The readout decides by its own evidence what it reads and how: the ordinary one on the words alone or with all inputs beside them, and the learned one on the words. U [rows, words], Z [rows, inputs], the first len(y) rows labelled.
    Their weights are what the labels heard, each foretold from the others, say for them -> (probabilities [q, k], {way: weight})"""
    n, P, l = len(y), {}, {}
    U, Z = np.asarray(U, np.float32), np.asarray(Z, np.float32)
    for a, V in (("words", U), ("both", np.c_[U, Z])):
        if a in ways:
            P[a], l[a] = SH.readout(V[:n], y, k, V[ask], told=True)
    if "learned" in ways and M is not None:
        P["learned"], _, l["learned"] = forecast(M, (U - U.mean(0)) / (U.std(0) + 1e-6), y, k, ask, seed=seed, out=True, **how)
    names = list(P)
    e = -trust * n * np.array([l[a] for a in names])
    w = np.exp(e - e.max())
    w /= w.sum()
    return sum(a * P[q] for a, q in zip(w, names)), dict(zip(names, np.round(w, 3).tolist())), P
