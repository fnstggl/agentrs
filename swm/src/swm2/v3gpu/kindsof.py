"""Kinds of operation found in ONE unmarked stream of past problems (R000083/F132; my own version of the CPU worker's sorted_out): a mixture of learned covariances over the functions of span.py.
A new operation is features(x) . w with w = m[c] + L[c] z, z normal, c the kind; which kind a problem is of is only ever inferred from its labels. No label says how many kinds there are: shares of kinds nobody needs go to zero."""
from __future__ import annotations

import copy
import math
import time

import torch

from . import inventor as I, span as SP


class Kinds:
    """m [G, D], L [G, D, D], share [G]; ``base``: the Span whose features are used"""

    def __init__(self, base, G):
        self.base, self.G, self.D = base, G, base.D
        self.m, self.L, self.share = base.m.expand(G, -1).clone(), base.L.expand(G, -1, -1).clone(), torch.full((G,), 1 / G, device="cuda")

    def maps(self, F):
        """Features [B, n, D] -> A [G, B, n, D], off [G, B, n]"""
        return torch.einsum("bnd,gde->gbne", F, self.L), torch.einsum("bnd,gd->gbn", F, self.m)

    def weights(self, z, c):
        """z [..., D], kinds c [...] -> w [..., D]"""
        return self.m[c] + torch.einsum("...de,...e->...d", self.L[c], z)


@torch.no_grad()
def proof(M, F, cu, draws=4096, seed=0, trust=1., part=256):
    """Log evidence of every problem's labels under every kind [B, G]; F [B, n, D], cu [B, n, BINS]"""
    B, n, _ = F.shape
    out = []
    for i in torch.arange(B, device="cuda").split(part):
        g = torch.Generator("cuda").manual_seed(seed * 7919 + int(i[0]))
        A, off = M.maps(F[i])
        H = torch.linalg.cholesky(A @ A.transpose(2, 3) + 1e-4 * torch.eye(n, device="cuda"))
        e, l = torch.randn(len(i), draws, n, device="cuda", generator=g), []
        for q in range(M.G):                                                                 # the same draws for every kind
            l.append(torch.logsumexp(trust * SP.fits(e @ H[q].transpose(1, 2) + off[q][:, None], cu[i]).clamp(min=1e-9).log().sum(2), 1) - math.log(draws))
        out.append(torch.stack(l, 1))
    return torch.cat(out)


@torch.no_grad()
def odds(M, F, cu, trust=1., seed=0, draws=4096):
    """Belief in every kind [B, G]"""
    l = M.share.clamp(min=1e-9).log()[None].expand(len(F), -1)
    return torch.softmax(l + proof(M, F, cu, draws, seed, trust), 1) if F.shape[1] else l.exp()


@torch.no_grad()
def read(M, D, n, K=48, steps=200, keep=4, seed=0, trust=1., part=64, w=None):
    """As span.read, the forecast is the mixture of all kinds. ``w`` [B, G]: routing from elsewhere (crossed, blind, told)"""
    out, F = [], M.base.see(D.x[:, :n])
    cu = SP.heard(D.curves[:, :n], D.k, D.y[:, :n]) if n else None
    w = odds(M, F, cu, trust, seed) if w is None else w
    for i in torch.arange(len(D.k), device="cuda").split(part):
        cq, z_ = SP.heard(D.asked[i], D.k[i], D.asked_y[i]), M.base.see(D.z[i])
        A, off = M.maps(F[i])
        Az, oz = M.maps(z_)
        tot = 0.
        for q in range(M.G):
            g = torch.Generator("cuda").manual_seed(seed + int(i[0]))                        # the same chance for every kind
            z, p = torch.randn(len(i), K, M.D, device="cuda", generator=g), 0.
            if n:
                z, _ = SP.slices(z, A[q], off[q], cu[i], steps // 2, g, trust)
            for _ in range(keep):
                z = SP.slices(z, A[q], off[q], cu[i], steps // (2 * keep), g, trust)[0] if n else torch.randn(z.shape, device="cuda", generator=g)
                p = p + SP.fits(z @ Az[q].transpose(1, 2) + oz[q][:, None], cq).mean(1) / keep
            tot = tot + w[i, q][:, None] * p
        out.append(tot.clamp(min=1e-6).log())
    return torch.cat(out)


@torch.no_grad()
def founders(base, F, cu, G, g, seeds=256, share=.5, steps=80, K=32):
    """First beliefs [N, G]. Every seed problem proposes a kind: half the pooled covariance, half the spread of its own function (either sign). Whom a proposal explains better than the pooled one supports it; G proposals are taken one after the
    other, each the one that adds most to what the taken ones explain already"""
    N = len(F)
    i = torch.randperm(N, device="cuda", generator=g)[:seeds]
    z, _ = SP.slices(torch.randn(len(i), K, base.D, device="cuda", generator=g), F[i] @ base.L, F[i] @ base.m, cu[i], steps, g)
    w, V0 = z @ base.L.T, base.L @ base.L.T
    M = Kinds(base, 1)
    pooled, gain = proof(M, F, cu, 2048)[:, 0], []
    for q in w:
        M.m[0], M.L[0] = base.m, torch.linalg.cholesky((1 - share) * V0 + share * q.T @ q / K + 1e-5 * torch.eye(base.D, device="cuda"))
        gain.append(proof(M, F, cu, 2048)[:, 0] - pooled)
    gain = torch.stack(gain, 1)                                                              # [N, seeds]
    have, taken = torch.zeros(N, device="cuda"), []
    for _ in range(G):
        add = (torch.maximum(gain, have[:, None]) - have[:, None]).mean(0)
        taken.append(int(add.argmax()))
        have = torch.maximum(have, gain[:, taken[-1]])
    return torch.softmax(gain[:, taken], 1), have


@torch.no_grad()
def sorted_out(base, past, cut, G=8, rounds=60, K=6, steps=8, weight=24., seed=0, check=10, heat=(.2, 1.), say=None, start="chance", over=1.):
    """EM for G kinds that all start as the pooled one, first beliefs by chance; the evidence is heated up. A tenth of the past, only forecast, says which round is kept (the pooled one is round 0)"""
    from types import SimpleNamespace
    g, H, t0 = torch.Generator("cuda").manual_seed(seed), len(past.k), time.time()
    held = torch.arange(H, device="cuda") % 10 == 0
    P, O, n = cut(past, (~held).nonzero()[:, 0]), cut(past, held.nonzero()[:, 0]), past.y.shape[1]
    half = SimpleNamespace(x=O.x[:, :n // 2], curves=O.curves[:, :n // 2], y=O.y[:, :n // 2], z=O.x[:, n // 2:], asked=O.curves[:, n // 2:], asked_y=O.y[:, n // 2:], k=O.k)
    look = lambda M: -float(read(M, half, n // 2, K=24, steps=80, seed=1).mean())
    F, cu, N, eye = base.see(P.x), SP.heard(P.curves, P.k, P.y), len(P.k), torch.eye(base.D, device="cuda")
    one, M, V0 = Kinds(base, 1), Kinds(base, G), base.L @ base.L.T
    R = torch.softmax(torch.randn(N, G, device="cuda", generator=g) * 1.5, 1) if start == "chance" else founders(base, F, cu, G, g)[0]
    Z, book = torch.randn(G, N, K, base.D, device="cuda", generator=g), [(0, look(one))]
    best = (book[0][1], 0, one)
    for t in range(1, rounds + 1):
        A, off = M.maps(F)
        for q in range(G):
            z, _ = SP.slices(Z[q], A[q], off[q], cu, steps, g)
            w, a = M.m[q] + z @ M.L[q].T, R[:, q]
            m = (weight / 4 * base.m + (a[:, None] * w.mean(1)).sum(0)) / (a.sum() + weight / 4)
            s = (w - m) * a[:, None, None].sqrt()
            V = (weight * V0 + s.flatten(0, 1).T @ s.flatten(0, 1) / K) / (weight + a.sum())
            if over > 1 and t <= .7 * rounds:                                                # a step beyond the EM step, as in span.practise
                Li = torch.linalg.solve_triangular(M.L[q], eye, upper=False)
                e, Q = torch.linalg.eigh(Li @ V @ Li.T)
                J = M.L[q] @ (Q * e.clamp(.1, 10.) ** (over / 2))
                V, m = J @ J.T, M.m[q] + over * (m - M.m[q])
            L = torch.linalg.cholesky(V + 1e-5 * eye)
            Z[q] = torch.linalg.solve_triangular(L, (w - m).reshape(-1, base.D).T, upper=False).T.reshape(z.shape)      # the functions stay, the coordinates change
            M.m[q], M.L[q] = m, L
        M.share = (R.sum(0) + 1) / (N + G)
        h = heat[0] + (heat[1] - heat[0]) * min(1, 2 * t / rounds)
        R = torch.softmax(M.share.log()[None] + h * proof(M, F, cu, 1024, seed=t), 1)
        if t % check == 0:
            book.append((t, look(M), [round(float(v), 2) for v in M.share.sort(descending=True).values]))
            if book[-1][1] < best[0]:
                best = (book[-1][1], t, copy.deepcopy(M))
            if say:
                say(book[-1], round(time.time() - t0), "s")
    return best[2], dict(kept=best[1], held_out=round(best[0], 4), book=book, seconds=round(time.time() - t0)), R
