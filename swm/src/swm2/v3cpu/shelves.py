"""A life over several origins that nobody announces: a memory with shelves. Every shelf is a whole memory of origins.py (record of inputs, shared map, programs, track record). A new problem is begun by the fresh
population and by the populations of every shelf; what they forecast before each label decides who speaks. After the problem it is written to the one shelf that explained it best, or, if the fresh learner alone
did better than every shelf, to a new one. Old shelves are not overwritten by foreign problems, so an origin that comes back finds its memory as it was left.

Expectation before the first row: with 1 - hazard the origin of the last problem goes on; the rest is divided among the other shelves by the number of their problems and one new origin (weight ``new``).
With one shelf this is exactly origins.live_through(hazard=...)."""
import copy
import math

import numpy as np
import torch

from . import factors as FA
from . import memory as ME
from . import programs as PG
from . import relations as RE


def ln(x):
    return math.log(x) if x > 0 else -1e9


def courses(m, o, calls, cuts, most=48):
    """factors.course for many (problem, first expectations) at once -> the same per call, without the rows"""
    out = []
    for c in range(0, len(calls), most):
        some = calls[c:c + most]
        ep = {q: torch.cat([e[q] for e, _ in some]) for q in ("X", "y", "Xq", "k")}
        row, f, _ = FA.course(m, {q: torch.cat([f[q] for _, f in some]) for q in some[0][1]}, ep, cuts, m.tau.exp(), o.ledger.sharp.exp())
        out += [([(a[i:i + 1], e[i:i + 1]) for a, e in row], {q: v[i:i + 1] for q, v in f.items()}) for i in range(len(some))]
    return out


class Shelf:
    """The memory of one origin of ONE life"""

    def __init__(self, m, o, D, rest=None):
        self.m, self.o, self.D, self.n = m, o, D, 0
        self.kept = self.rec = self.u = self.G = None
        self.shared, self.library = FA.Shared(1, D, **(rest or {})), PG.Library(m)
        self.track = {n: torch.zeros(1, 1) for n in ("inputs", "directions", "programs")}

    def populations(self, ep):
        """-> [(name, problem as it sees it, first expectations, unnormalised log weights)] without the fresh one"""
        m, o, t = self.m, self.o, self.n
        w0, live = torch.log_softmax(m.w0, 0)[None], (ep["sd"] > 0).float()
        say = lambda n: o.temper.exp() * self.track[n]
        out = [("inputs", ep, self.kept, w0 + o.ledger.share(self.rec).squeeze(-1) + o.shift + say("inputs"))]
        V, l = o.turns.coordinates(self.G, ep["sd"], t)
        f, few = o.turns.expect(m, l, live.sum(1), t)
        out.append(("directions", FA.turned(ep, V), f, w0 + (o.turns.prior[0] + o.turns.prior[1] * math.log(1 + t) + o.turns.prior[2] * few.log())[:, None] + say("directions")))
        z = torch.as_tensor(self.library.quantities(np.concatenate([ep["raw"][0], ep["rawq"][0]]), self.D))[None]
        n = ep["X"].shape[1]
        out.append(("programs", dict(ep, X=z[:, :n], Xq=z[:, n:]), m.start(1), w0 + (o.worth[0] + o.worth[1] * math.log(1 + t) + o.worth[2] * torch.tensor([self.library.gain], dtype=torch.float32))[:, None] + say("programs")))
        return out

    def rest(self, ep, fresh, mine=None):
        """The problem is over and belongs here. ``fresh``: (final form, rows, evidence by itself); ``mine``: (log odds of the inputs' descendants over the fresh ones [1, K], their final form, {name: evidence by itself})"""
        m, o, f = self.m, self.o, {q: v.detach() for q, v in fresh[0].items()}
        R = fresh[1]
        if mine is not None:
            odds, a, seen = mine
            self.track = {n: torch.sigmoid(o.keep) * self.track[n] + (seen[n] - fresh[2]) for n in self.track}
            c = torch.sigmoid(odds)
            mix = lambda x, y: x * c.view(c.shape + (1,) * (x.dim() - 2)) + y * (1 - c).view(c.shape + (1,) * (x.dim() - 2))
            f = {q: mix(a[q], f[q]) for q in RE.FORM + ("h",)}
        self.G = self.shared.rest(m, ep)
        gain = ME.score(m, f, R) - ME.score(m, m.start(1), R)
        w = torch.log_softmax(gain * R["y"].shape[1], 1)
        self.rec = torch.stack([gain, w.clamp(min=-9) / 9, torch.full_like(gain, math.log(1 + self.n + 1) / 2), torch.full_like(gain, 1.0)], -1)
        self.kept, self.u = o.ledger.write(m, f, R["live"], self.rec, self.u)
        self.library.rest(ep["raw"][0], ep["y"][0].numpy(), int(ep["k"][0]), ep["sd"][0].numpy() > 0)
        self.n += 1


class Sorter:
    """Sorting at rest instead of once for all at the moment of writing. Every problem alone makes a small memory; how much better than the fresh learner it forecasts every other problem, in both directions, says how well
    two of them go together. The partition with the highest sum over pairs within its parts is looked for anew after every problem, and shelves whose problems have changed are written again from the kept raw problems.
    ``near``: nats in favour of two neighbours in time belonging together"""

    def __init__(self, m, o, D, cuts, hazard, near=1.0, rest=None):
        self.m, self.o, self.D, self.cuts, self.h, self.near, self.how = m, o, D, cuts, hazard, near, rest
        self.eps, self.fresh, self.by, self.e0, self.single, self.A, self.label, self.cache = [], [], [], [], [], torch.zeros(0, 0), [], {}

    def runs(self, shelf, ep):
        pops = shelf.populations(ep)
        return pops, courses(self.m, self.o, [(e, f) for _, e, f, _ in pops], self.cuts)

    def helps(self, pairs):
        """Nats by which the memory of problem i alone forecasts problem j better than the fresh learner, for every (i, j)"""
        pops = [self.single[i].populations(self.eps[j]) for i, j in pairs]
        r = iter(courses(self.m, self.o, [(e, f) for q in pops for _, e, f, _ in q], self.cuts))
        return [float(torch.logsumexp(torch.log_softmax(torch.cat([p[3] for p in q], 1), 1) + torch.cat([next(r)[0][-1][1] for _ in q], 1), 1)) - float(self.by[j]) for q, (_, j) in zip(pops, pairs)]

    def worth(self, label):
        return sum(float(self.pair[i, j]) for i in range(len(label)) for j in range(i) if label[i] == label[j])

    def sort(self):
        """Local search: one problem to another part or to one of its own, two parts into one, from the partition so far and from everything together"""
        n, best = len(self.eps), None
        for start in (self.label + [max(self.label, default=-1) + 1], [0] * n):
            l, v = list(start), self.worth(start)
            while True:
                tries = [l[:i] + [c] + l[i + 1:] for i in range(n) for c in {*l, max(l) + 1} if c != l[i]] + [[a if x == b else x for x in l] for a in set(l) for b in set(l) if a < b]
                w = [self.worth(q) for q in tries]
                if not w or max(w) <= v + 1e-9:
                    break
                v = max(w)
                l = tries[w.index(v)]
            if best is None or v > best[0] + 1e-9:
                best = (v, l)
        names = {}
        return [names.setdefault(x, len(names)) for x in best[1]]

    def shelf(self, who):
        """The memory that has lived through these problems, one after the other"""
        if who not in self.cache:
            i = who[-1]
            if len(who) == 1:
                s = Shelf(self.m, self.o, self.D, self.how)
                s.rest(self.eps[i], (*self.fresh[i], self.by[i]))
            else:
                old = self.shelf(who[:-1])
                s = copy.deepcopy(old, {id(self.m): self.m, id(self.o): self.o})
                pops, r = self.runs(old, self.eps[i])
                s.rest(self.eps[i], (*self.fresh[i], self.by[i]), learned(self.m, pops, r, self.e0[i], self.h))
            self.cache[who] = s
        return self.cache[who]

    def add(self, ep, fresh, by):
        """-> the shelves after this problem, and the place of its own"""
        n = len(self.eps)
        self.eps.append(ep)
        self.fresh.append((fresh[1], fresh[2]))
        self.by.append(by)
        self.e0.append(fresh[0][-1][1])
        self.single.append(self.shelf((n,)))
        A = torch.zeros(n + 1, n + 1)
        A[:n, :n] = self.A
        for (i, j), v in zip(both := [(i, n) for i in range(n)] + [(n, i) for i in range(n)], self.helps(both)):
            A[i, j] = v
        self.A = A
        self.pair = (A + A.T) / 2 + self.near * torch.tensor([[float(abs(i - j) == 1) for j in range(n + 1)] for i in range(n + 1)])
        self.label = self.sort()
        parts = [tuple(i for i, x in enumerate(self.label) if x == c) for c in range(max(self.label) + 1)]
        return [self.shelf(w) for w in parts], self.label[n]


def learned(m, pops, ran, e0, hazard):
    """What a shelf needs to know about a problem it has just helped with: odds of the descendants of its record of inputs over the fresh ones, their final form, evidence of its populations by themselves"""
    K, w0 = m.K, torch.log_softmax(m.w0, 0)[None]
    w = torch.log_softmax(torch.cat([w0] + [q[3] for q in pops], 1), 1)
    alone = torch.logaddexp(w[:, :K] + ln(1 - hazard), w0 + ln(hazard))
    return (w[:, K:2 * K] + ln(1 - hazard) + ran[0][0][-1][1]) - (alone + e0), ran[0][1], {q[0]: torch.logsumexp(w0 + x[0][-1][1], 1, keepdim=True) for q, x in zip(pops, ran)}


def one(ep, b):
    return {k: v[b:b + 1] for k, v in ep.items()}


@torch.no_grad()
def live(m, o, probs, cuts=(8, 16, 32), hazard=0.2, new=1.0, arm="shelves", tags=None, most=6, rest=None, near=1.0):
    """One life (problems of batch one). ``arm``: "shelves"; "one" (everything on one shelf); "sorted" (Sorter: written again at rest whenever the evidence sorts the problems otherwise); "told" (the shelf of every problem is given for writing and reading: ``tags``); "filed" (given for writing only); "dealt" (as many shelves as "told", but problems
    are written to them at random: ``tags`` shuffled) -> losses [T][cuts], shelf that each problem was written to, belief in every shelf before its rows and after them"""
    K, D, w0 = m.K, probs[0]["sd"].shape[1], torch.log_softmax(m.w0, 0)[None]
    S, L, put, belief, last, names = [], [], [], [], None, {}
    sorter = Sorter(m, o, D, cuts, hazard, near, rest) if arm == "sorted" else None
    for t, ep in enumerate(probs):
        fresh = FA.course(m, m.start(1), ep, cuts, m.tau.exp(), o.ledger.sharp.exp())
        if arm in ("told", "dealt"):
            here = names.get(tags[t])
            prior = [0.0 if i == here else -math.inf for i in range(len(S))] + [-math.inf if here is not None else 0.0]
            if here is not None:                                                             # a share for the fresh learner, as for everybody
                prior[here], prior[-1] = ln(1 - hazard), ln(hazard)
        elif not S:
            prior = [0.0]
        else:
            other = [0.0 if i == last else s.n for i, s in enumerate(S)]
            away = sum(other) + new
            prior = [ln(1 - hazard) if i == last else ln(hazard * other[i] / away) for i in range(len(S))] + [ln(hazard * new / away)]
        ran, first = [], [w0 + prior[-1]]
        for s, p in zip(S, prior):
            if p == -math.inf:
                ran.append(None)
                continue
            pops = s.populations(ep)
            r = courses(m, o, [(e, f) for _, e, f, _ in pops], cuts)
            w = torch.log_softmax(torch.cat([w0] + [q[3] for q in pops], 1), 1)              # within the shelf, its own share for the fresh population first
            ran.append((pops, r, w))
            first[0] = torch.logaddexp(first[0], w[:, :K] + p)
            first.append(w[:, K:] + p)
        first, every = torch.cat(first, 1), [fresh] + [q for r in ran if r for q in r[1]]
        row = []
        for i in range(len(cuts)):
            lw = torch.log_softmax(first + torch.cat([r[0][i][1] for r in every], 1), 1)
            row.append(float(-RE.right(torch.logsumexp(torch.cat([r[0][i][0] for r in every], 1) + lw[:, :, None, None], 1), ep["yq"]).mean()))
        L.append(row)
        e0, voice = fresh[0][-1][1], []                                                      # what the memory of every shelf explained of this problem, without help of the fresh population
        for r in ran:
            voice.append(-math.inf if r is None else float(torch.logsumexp(torch.log_softmax(r[2][:, K:], 1) + torch.cat([q[0][-1][1] for q in r[1]], 1), 1)))
        voice.append(float(torch.logsumexp(w0 + e0, 1)))
        post = torch.log_softmax(torch.tensor([p + v for p, v in zip(prior, voice)], dtype=torch.float64), 0)
        belief.append(([round(math.exp(p), 3) for p in prior], [round(float(x), 3) for x in post.exp()]))
        if sorter:
            if t < len(probs) - 1:
                S, last = sorter.add(ep, fresh, torch.logsumexp(w0 + e0, 1, keepdim=True))
            put = list(sorter.label)
            continue
        if arm in ("told", "dealt", "filed"):
            i = names.setdefault(tags[t], len(S))
        elif arm == "one":
            i = 0
        else:
            i = int(post.argmax())
            if i == len(S) and len(S) >= most:
                i = int(post[:-1].argmax())
        put.append(i)
        last = i
        if t == len(probs) - 1:
            break
        by = lambda e: torch.logsumexp(w0 + e, 1, keepdim=True)
        if i == len(S):
            S.append(Shelf(m, o, D, rest))
            S[i].rest(ep, (fresh[1], fresh[2], by(e0)))
        else:
            pops, r, _ = ran[i]
            S[i].rest(ep, (fresh[1], fresh[2], by(e0)), learned(m, pops, r, e0, hazard))
    return L, put, belief
