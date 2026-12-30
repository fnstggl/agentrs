"""BOOK1, the CPU worker's closed packet (coordination/PROPOSALS.md, 09:46 UTC 2026-12-30), answered by search over programs with and without a memory of solved laws.
    book1.py practice PUBLIC PRIVATE          a packet of the same form out of volume I alone: three quarters of the formulas lived, the others asked twice, ten lived ones asked again
    book1.py answer PUBLIC OUT [million=1 arms=own,alien,search part=8 share=.5]
    book1.py read PUBLIC PRIVATE OUT          my own small judge, for practice packets only
Reads the public file and nothing else. Every asked problem is answered from the lived ones and its own rows; problems share the card, not a population. Rows 0-127 labelled, 128-255 inputs only, 256-511 asked."""
import itertools
import math
import os
import sys
import time

import numpy as np
import torch

import evidence
import fork57 as F57
import physics as PH
from swm2.v3gpu import contract, formulae as FM, records as RD, reviser as RE

AT, ONE, L = (16, 24, 32, 64, 128), (16, 32), RE.L


def common(X):
    """Units and zeros undone by the smallest and largest value of the rows given (no labels): [B, rows, d] -> 1..5, unused columns 1"""
    lo, hi = X.amin(1, keepdim=True), X.amax(1, keepdim=True)
    return torch.where(hi > lo, 1 + 4 * (X - lo) / (hi - lo).clamp(min=1e-12), 1.).float()


class Memory:
    """Laws kept as programs with named columns forgotten. As a prior: with chance ``share`` a new problem is one of them, its inputs any of the columns; else a new law at the plain price"""

    def __init__(self, laws, share):
        self.share, self.mult = share, torch.randint(-2 ** 62, 2 ** 62, (L,), device="cuda", generator=torch.Generator("cuda").manual_seed(5))
        p, k = RE.renamed(torch.tensor([list(q) + [0] * (L - len(q)) for q in laws], device="cuda"))
        key = (p * self.mult).sum(1)
        order = key.argsort()
        first = torch.cat([torch.ones(1, dtype=torch.bool, device="cuda"), key[order][1:] != key[order][:-1]])
        self.p, self.k, self.key = p[order][first], k[order][first], key[order][first]       # one entry a law, sorted by key

    def __call__(self, p, columns, which=None):
        p = torch.nn.functional.pad(p, (0, L - p.shape[1]))
        q, k = RE.renamed(p)
        key = (q * self.mult).sum(1)
        i = torch.searchsorted(self.key, key).clamp(max=len(self.key) - 1)
        ways = torch.lgamma(columns + 1.) - torch.lgamma((columns - k).clamp(min=0) + 1.)     # arrangements of its inputs among the columns
        return torch.logaddexp(math.log(1 - self.share) + FM.price(p, columns), torch.where(self.key[i] == key, math.log(self.share) - math.log(len(self.key)) - ways, -torch.inf))

    def laid(self, d, g, each=2000):
        """[Q, L] every law with its inputs laid on d columns, all ways or a random ``each`` of them"""
        out = []
        for p, k in zip(self.p, self.k.tolist()):
            if k > d:
                continue
            if math.perm(d, k) <= each:
                to = torch.tensor(list(itertools.permutations(range(d), k)), device="cuda")
            else:
                to = torch.rand(each, d, device="cuda", generator=g).argsort(1)[:, :k]
            out.append(torch.where(p >= FM.X0, FM.X0 + to[:, (p - FM.X0).clamp(min=0, max=k - 1)], p))
        return torch.cat(out)


def recalled(M, X, y, k, d, g, keep=512):
    """The best ``keep`` arrangements of remembered laws for every problem, by evidence on the labels -> [B, keep, L], programs tried a problem"""
    out, tried = [], 0
    for b in range(len(X)):
        q = M.laid(int(d[b]), g)
        read, e = FM.Reading(y[b:b + 1], k), []
        for i in q.split(8192):
            v, fine = FM.run(i, X[b:b + 1], torch.zeros(len(i), dtype=torch.long, device="cuda"))
            e.append(torch.where(fine, read(v[None])[0] + M(i, d[b].expand(len(i))), -1e9))
        o = torch.cat(e).topk(min(keep, len(q))).indices
        out.append(q[o][torch.arange(keep, device="cuda") % len(o)])
        tried += len(q)
    return torch.stack(out), tried / len(X)


@torch.no_grad()
def lived(pub, say, million, labels=512, part=4):
    """The solved laws of the lived problems, as found by plain search with half of their labels; kept if they foretell the other half better than the shares of the classes do"""
    laws, note = [], []
    N = len(pub["past_X"])
    for k in range(2, 6):
        I = [i for i in range(N) if int(pub["past_k"][i]) == k]
        for s in range(0, len(I), part):
            i = I[s:s + part]
            X, y, d = common(torch.tensor(pub["past_X"][i], device="cuda", dtype=torch.float64)), torch.tensor(pub["past_y"][i].astype(int), device="cuda"), torch.tensor(pub["past_d"][i].astype(int), device="cuda")
            S = FM.Search(X[:, :256], y[:, :256], k, d, 11, islands=16, wide=1024, probe=X[:, -64:]).go(int(million * 1e6 / 16384))
            for b in range(len(i)):
                p, _ = S.found(8)
                best = []
                for q in p[b]:
                    v, fine = FM.run(q[None], X[b:b + 1, :labels + 256], torch.zeros(1, dtype=torch.long, device="cuda"))
                    e, P = FM.whole(FM.scores(v[:, :128], v[:, 128:]), y[b, :128], k, FM.scores(v[:, labels:], v[:, 128:]))
                    best.append((float(PH.lost(P[0], y[b, labels:labels + 256])) if bool(fine[0]) else 9., [w for w in q.tolist() if w > 0]))
                l, q = min(best, key=lambda z: z[0])                                         # lived labels are paid for: they may choose
                share = torch.bincount(y[b, :labels], minlength=k).float() / labels
                flat = float(-share[y[b, labels:labels + 256]].log().mean())
                note.append((i[b], round(l, 3), round(flat, 3), FM.text(q)))
                if l < .9 * flat:
                    laws.append(q)
            say("  lived", len(note), note[-1])
    return laws, note


@torch.no_grad()
def answer(pub, out, kw, say):
    million, part, arms, t0 = float(kw.get("million", 1)), int(kw.get("part", 8)), kw.get("arms", "own,alien,search").split(","), time.time()
    laws, note = lived(pub, say, float(kw.get("study", 5)))
    say(len(laws), "laws kept of", len(note), round(time.time() - t0), "s")
    g = torch.Generator("cuda").manual_seed(21)
    M = {"own": Memory(laws, float(kw.get("share", .5)))}
    D, alien = RE.Dreams(FM.Habit(20.), g, many=2 ** 17), []
    for q, k in zip(M["own"].p, M["own"].k.tolist()):                                        # strangers with as many inputs and nearly as many symbols
        i = (D.k == k).nonzero()[:, 0]
        far = ((D.p[i] > 0).sum(1) - (q > 0).sum()).abs() + torch.rand(len(i), device="cuda", generator=g)
        alien.append([w for w in D.p[i[far.argmin()]].tolist() if w > 0])
    M["alien"], M["search"] = Memory(alien, float(kw.get("share", .5))), None
    N, A = len(pub["new_X"]), {}
    allX, allY = common(torch.tensor(pub["new_X"], device="cuda", dtype=torch.float64)), torch.tensor(pub["new_y"].astype(int), device="cuda")
    for k in range(2, 6):
        I = [i for i in range(N) if int(pub["new_k"][i]) == k]
        for s in range(0, len(I), part):
            i = I[s:s + part]
            X, y, d = allX[i], allY[i], torch.tensor(pub["new_d"][i].astype(int), device="cuda")
            for a in arms:
                S, seeds = None, 0
                for j, n in enumerate(AT):
                    start = None
                    if M[a] is not None:
                        start, tried = recalled(M[a], X[:, :n], y[:, :n], k, d, torch.Generator("cuda").manual_seed(n))
                        seeds += tried
                    kws = dict(islands=16, wide=1024, probe=X[:, 128:192], **({} if M[a] is None else dict(prior=M[a])))
                    if S is None:
                        S = FM.Search(X[:, :n], y[:, :n], k, d, 13, start=start, **kws)
                    else:
                        S.more(X[:, :n], y[:, :n])
                        if start is not None:                                                # what is remembered is asked again with the new labels, in place of the worst
                            p, v = S.p.view(S.B, -1, L), S.s.view(S.B, -1)
                            low, b = v.topk(start.shape[1], 1, largest=False).indices, torch.arange(S.B, device="cuda")[:, None]
                            p[b, low] = start
                            S.s = S.score(S.p)
                    S.go(max(1, int((million * 1e6 - (tried if start is not None else 0)) / 16384)))      # recalling is part of the same work
                    P, l = S.answer(X[:, 128:512], others=X, apart=True)
                    F = torch.einsum("bn,bnmk->bmk", l.exp(), P[:, :, 128:])
                    A.setdefault(f"arm:{a}", np.zeros((N, len(AT), 256, 5), np.float32))[i, j, :, :k] = F.cpu().numpy()
                    if n == AT[0]:
                        one = [[w for w in S.programs[b, int(t)].tolist() if w > 0] for b, t in enumerate(FM.locked(P[:, :, :128], l))]
                for b, q in enumerate(one):
                    A.setdefault(f"graph:{a}", np.zeros((N, L), np.int64))[i[b], :len(q)] = q
                    A.setdefault(f"text:{a}", np.full(N, "", "<U200"))[i[b]] = FM.text(q)
                    for f, n in enumerate(ONE):
                        P = read_one(q, X[b], y[b, :n], k)
                        C = [read_one(c, X[b], y[b, :n], k) for c in FM.severed(q)]
                        for name, v in ((f"one:{a}", P), (f"one:{a}, cut", torch.stack(C).mean(0) if C else torch.full_like(P, 1 / k)), (f"one:{a}, restored", read_one(q, X[b], y[b, :n], k))):
                            A.setdefault(name, np.zeros((N, 2, 256, 5), np.float32))[i[b], f, :, :k] = v.cpu().numpy()
                A.setdefault(f"work:{a}", np.zeros(N, np.float32))[i] = S.worked + seeds
            say(f"  k {k}: {s + len(i)} of {len(I)}, {time.time() - t0:.0f} s")
            np.savez_compressed(out + ".part.npz", **A)
    A["words"] = np.array(FM.NAMES)                                                          # graph: numbers of these words, 0 none, operations after their arguments; x0.. columns brought to 1..5 by smallest and largest of all 512 rows; the reading of a
    A["laws"] = np.array([FM.text(q) for q in laws])                                         # value: rank among the 512 rows, exact evidence of borders, order of names and three noises (formulae.whole)
    np.savez_compressed(out, **A)
    os.remove(out + ".part.npz")
    return note


def read_one(q, X, y, k):
    n = len(y)
    v, fine = FM.run(torch.tensor([q], device="cuda"), X[None], torch.zeros(1, dtype=torch.long, device="cuda"))
    P = FM.whole(FM.scores(v[:, :n], v), y, k, FM.scores(v[:, 256:], v))[1][0]
    P = P if bool(fine[0]) else torch.full_like(P, 1 / k)
    return P / P.sum(1, keepdim=True)


def practice(pub, prv, seed=61):
    names = PH.NAMES
    old, new = [z for i, z in enumerate(names) if i % 4], [z for i, z in enumerate(names) if i % 4 == 0]
    pad = lambda X: X[..., :14]
    r = np.random.default_rng(seed)
    P, Q = [PH.problem(z, seed) for z in old], [(z, PH.problem(z, seed + 1 + j)) for z in new for j in range(2)] + [(z, PH.problem(z, seed + 3)) for z in old[::3]]
    Q = [Q[i] for i in r.permutation(len(Q))]
    num = lambda v: np.array([int(q) for q in v])
    both = lambda p: torch.cat([p["X"], p["Z"]])
    np.savez_compressed(pub, past_X=np.stack([pad(both(p)[:1024]).cpu().numpy() for p in P]), past_y=np.stack([torch.cat([p["y"], p["yq"]])[:1024].cpu().numpy() for p in P]).astype(np.uint8), past_d=num(p["d"] for p in P), past_k=num(p["k"] for p in P),
                        new_X=np.stack([pad(p["X"]).cpu().numpy() for _, p in Q]), new_y=np.stack([p["y"][:128].cpu().numpy() for _, p in Q]).astype(np.uint8), new_d=num(p["d"] for _, p in Q), new_k=num(p["k"] for _, p in Q), labels=np.array(AT))
    np.savez_compressed(prv, asked_y=np.stack([p["y"][256:].cpu().numpy() for _, p in Q]), formula=np.array([z for z, _ in Q]), met=np.array([z in old for z, _ in Q]))


def judged(pub, prv, z, say):
    y, name, met = prv["asked_y"].astype(int), prv["formula"], prv["met"]
    fam = dict(zip(PH.NAMES, F57.families(PH.NAMES)))
    known = {fam[n] for n in name[met]} | {fam[z_] for i, z_ in enumerate(PH.NAMES) if i % 4}
    kin = np.array([fam[n] for n in name])
    old = np.array([f in known for f in kin])
    for title, W in (("orderings never lived", ~met & ~old), ("old orderings under new names", ~met & old), ("met again", met)):
        G = sorted(set(kin[W]))
        if len(G) < 2:
            continue
        T = {q: np.stack([(-np.log(np.maximum(np.take_along_axis(z[q].astype(float), y[:, None, :, None], 3)[..., 0], 1e-4)).mean(2))[W & (kin == f)].mean(0) for f in G]) for q in z.files if q[:4] in ("arm:", "one:")}
        say(title, len(G), "families", {q: np.round(v.mean(0), 3).tolist() for q, v in T.items()})
        for kind in ("arm:", "one:"):
            for b in ("alien", "search"):
                if kind + b in T and kind + "own" in T:
                    say(f"    {kind}own over {b}:", [[round(float(q), 3) for q in evidence.pair(torch.tensor(T[kind + b][:, j]), torch.tensor(T[kind + "own"][:, j]), len(G))] for j in range(T[kind + b].shape[1])])


if __name__ == "__main__":
    contract.check()
    what, *a = sys.argv[1:]
    a, kw, say = [q for q in a if "=" not in q], dict(q.split("=", 1) for q in a if "=" in q), (lambda *q: print(*q, flush=True))
    say("card", RD.cap(float(kw.get("gb", 5))), "GB")
    if what == "practice":
        practice(a[0], a[1])
    if what == "answer":
        for q in answer(dict(np.load(a[0])), a[1], kw, say):
            say("  ", q)
    if what == "read":
        judged(dict(np.load(a[0])), np.load(a[1]), np.load(a[2]), say)
