"""A life over several origins that nobody announces: a memory with shelves. Every shelf is a whole memory of origins.py (record of inputs, shared map, programs, track record). A new problem is begun by the fresh
population and by the populations of every shelf; what they forecast before each label decides who speaks. After the problem it is written to the one shelf that explained it best, or, if the fresh learner alone
did better than every shelf, to a new one. Old shelves are not overwritten by foreign problems, so an origin that comes back finds its memory as it was left.

Expectation before the first row: with 1 - hazard the origin of the last problem goes on; the rest is divided among the other shelves by the number of their problems and one new origin (weight ``new``).
With one shelf this is exactly origins.live_through(hazard=...)."""
import math

import numpy as np
import torch

from . import factors as FA
from . import memory as ME
from . import programs as PG
from . import relations as RE


def ln(x):
    return math.log(x) if x > 0 else -1e9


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


def one(ep, b):
    return {k: v[b:b + 1] for k, v in ep.items()}


@torch.no_grad()
def live(m, o, probs, cuts=(8, 16, 32), hazard=0.2, new=1.0, arm="shelves", tags=None, most=6, rest=None):
    """One life (problems of batch one). ``arm``: "shelves"; "one" (everything on one shelf); "told" (the shelf of every problem is given for writing and reading: ``tags``); "dealt" (as many shelves as "told", but problems
    are written to them at random: ``tags`` shuffled) -> losses [T][cuts], shelf that each problem was written to, belief in every shelf before its rows and after them"""
    K, D, w0 = m.K, probs[0]["sd"].shape[1], torch.log_softmax(m.w0, 0)[None]
    S, L, put, belief, last, names = [], [], [], [], None, {}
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
            r = [FA.course(m, f, e, cuts, m.tau.exp(), o.ledger.sharp.exp()) for _, e, f, _ in pops]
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
        if arm in ("told", "dealt"):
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
            pops, r, w = ran[i]
            alone = torch.logaddexp(w[:, :K] + ln(1 - hazard), w0 + ln(hazard))
            odds = (w[:, K:2 * K] + ln(1 - hazard) + r[0][0][-1][1]) - (alone + e0)
            S[i].rest(ep, (fresh[1], fresh[2], by(e0)), (odds, r[0][1], {q[0]: by(x[0][-1][1]) for q, x in zip(pops, r)}))
    return L, put, belief
