"""Research where trainings are what is scarce: many rows, children trained by minibatches, graphs invented from the outcomes of earlier ones.

    Notes    everything an episode has tried on every problem: graphs, held scores, whose child, operations. What is private (``loss``) is written by the host for later judgement and is read by no proposer.
    run      first graphs, then rounds of: a proposer names graphs from the notes, the host trains them on the rows that are not held back and writes down their held scores; every operation is charged
    deploy   fresh learners for the graphs with the best held scores, longer, on all rows; mixture by held scores; private judge

A proposer is a function (notes, round, key [B], m) -> (graphs [B * m], parent [B, m], cut [B, m], operations [B]). Evolution, chance, library, screening by cheap solves and the investigator differ in nothing else."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import torch

from . import graph as G
from . import keyed as KE
from . import learn as LE
from . import solve as SO

M = 1e6
RULE = dict(lr=0.01, wd=0.5, cool=0.1)                                                       # grow.py, mb: known mechanisms


@dataclasses.dataclass
class Plan:
    """How much a trial is: ``updates`` of ``batch`` rows. ``held``: share of the rows that score it. ``final``: updates of a deployed learner, ``top``: how many graphs are deployed together."""
    updates: int = 300
    batch: int = 128
    held: float = 0.25
    final: int = 1000
    top: int = 4
    purse: float = 200000.0                                                                  # millions of operations for proposals and trials; deployment is charged on top and is the same for all


class Notes:
    def __init__(self, env, n, key, plan):
        self.env, self.key, self.plan, self.B, self.n = env, key, plan, env.B, n
        self.X, self.y, _ = env.rows(torch.full((env.B,), n, device=env.dev))
        self.w = (KE.uniform(key, "held back", n).argsort(1).argsort(1) >= int(n * plan.held)).float()
        self.graphs, self.held, self.loss, self.parent, self.cut, self.born, self.spent = None, None, None, None, None, None, torch.zeros(env.B, device=env.dev)
        self.sizes = []

    @property
    def N(self):
        return 0 if self.held is None else self.held.shape[1]

    def at(self, j):
        """Positions in ``graphs`` (kept block after block) of the notes j [B, m]"""
        out, off, base, b = torch.zeros_like(j), 0, 0, torch.arange(self.B, device=j.device)[:, None]
        for s in self.sizes:
            inside = (j >= off) & (j < off + s)
            out = torch.where(inside, base + b * s + j - off, out)
            off, base = off + s, base + self.B * s
        return out

    def pick(self, j):
        return self.graphs.pick(self.at(j).flatten())

    def add(self, g, parent, cut, held, loss, work, t):
        m = len(g) // self.B
        cat = lambda a, b: b if a is None else torch.cat([a, b], 1)
        self.graphs = g if self.graphs is None else G.Graphs.cat([self.graphs, g])
        self.held, self.loss, self.parent, self.cut = cat(self.held, held.view(self.B, m)), cat(self.loss, loss.view(self.B, m)), cat(self.parent, parent), cat(self.cut, cut)
        self.born = cat(self.born, torch.full((self.B, m), t, device=held.device))
        self.spent = self.spent + work.view(self.B, m).sum(1) / M
        self.sizes.append(m)


def train(g, prob, X, y, w, classes, key, name, updates, batch, rule=None, chunk=1536):
    """Children of the graphs g [N] with fresh weights -> a list of trained batches (positions, child)"""
    for i in torch.arange(len(g), device=X.device).split(chunk):
        r = LE.rule(len(i), X.device, **{**RULE, **(rule or {})})
        c = LE.start(g.pick(i), prob[i], len(X), classes, KE.mix(key[prob[i]] + KE.phase(name) + 7919 * i), r, "lab")
        c.learn(X, y, w, r, updates, batch=batch, key=KE.mix(key + KE.phase(name)))
        yield i, c


def attempt(notes, g, parent, cut, t, J=None):
    """The host trains the proposed graphs and writes down what came out."""
    B, m, p = notes.B, len(g) // notes.B, notes.plan
    prob = torch.arange(B, device=notes.X.device).repeat_interleave(m)
    held, loss, work = (torch.zeros(len(g), device=notes.X.device) for _ in range(3))
    b = 1 - notes.w
    k = int(b.sum(1).max())
    back = b.argsort(dim=1, descending=True, stable=True)[:, :k]                                 # only the held rows are answered
    Xh, yh = (v.gather(1, back.view(B, k, *(1,) * (v.dim() - 2)).expand(-1, -1, *v.shape[2:])) for v in (notes.X, notes.y))
    for i, c in train(g, prob, notes.X, notes.y, notes.w, notes.env.classes, notes.key, f"trial {t}", p.updates, p.batch):
        held[i] = -c.nll(Xh, yh).mean(1)
        work[i] = c.work
        if J is not None:
            loss[i] = c.nll(J.X, J.y).mean(1)
    notes.add(g, parent, cut, held, loss, work, t)
    return held.view(B, m)


def run(env, n, key, plan, first, propose, kids=48, rounds=99, J=None, notes=None, watch=None):
    """``first`` [B * m] graphs that everybody starts from. Stops when the next round could not be paid by every problem. -> Notes"""
    notes = notes or Notes(env, n, key, plan)
    none = lambda m: torch.full((env.B, m), -1, device=env.dev)
    if notes.N == 0:
        m = len(first) // env.B
        attempt(notes, first, none(m), none(m) * 0, 0, J)
        notes.start = notes.spent.clone()
        if watch:
            watch(notes, 0)
    for t in range(1, rounds + 1):
        g, parent, cut, cost = propose(notes, t, KE.mix(key + KE.phase(("round", t))), kids)
        price = 3 * G.Plan(g, torch.arange(env.B, device=env.dev).repeat_interleave(kids), env.B, check=False).flops.view(env.B, kids).sum(1) * plan.updates * plan.batch / M
        if bool((notes.spent - notes.start + cost + price > plan.purse).any()):
            break
        notes.spent = notes.spent + cost
        attempt(notes, g, parent, cut, t, J)
        if watch:
            watch(notes, t)
    return notes


# ---------------------------------------------------------------- proposers
def children(notes, key, m, best=12, power=2.0, name="child"):
    """Graphs of the ``best`` held scores, better ones more often, rewritten by chance from some node on. -> graphs, parent, cut"""
    k = KE.sub(key, m)
    top = notes.held.topk(min(best, notes.N), 1).indices
    pick = top.gather(1, (KE.uniform(k, (name, "parent")).view(notes.B, m) ** power * top.shape[1]).long().clamp(max=top.shape[1] - 1))
    cut = 1 + KE.integers(k, (name, "cut"), G.N - 1)
    return G.randomly(k, name=name, base=notes.pick(pick), cut=cut), pick, cut.view(notes.B, m)


def evolution(best=12, power=2.0):
    def f(notes, t, key, m):
        g, p, c = children(notes, key, m, best, power)
        return g, p, c, torch.zeros(notes.B, device=key.device)
    return f


def chance(notes, t, key, m):
    none = torch.full((notes.B, m), -1, device=key.device)
    return G.randomly(KE.sub(key, m), name="search"), none, none * 0, torch.zeros(notes.B, device=key.device)


def shelf(graphs):
    """The graphs of a library in their order, the same for every problem; then chance"""
    def f(notes, t, key, m):
        g, off = chance(notes, t, key, m)[0], (t - 1) * m
        none = torch.full((notes.B, m), -1, device=key.device)
        j = torch.arange(m, device=key.device) + off
        both = G.Graphs.cat([graphs, g])
        i = torch.where(j < len(graphs), j, len(graphs) + torch.arange(m, device=key.device))
        at = i[None] + torch.where(j < len(graphs), 0, 1)[None] * torch.arange(notes.B, device=key.device)[:, None] * m
        return both.pick(at.flatten()), none, none * 0, torch.zeros(notes.B, device=key.device)
    return f


def screened(times=8, rows=128, starts=4, best=12):
    """Evolution with a cheap look first: ``times`` as many children are solved on ``rows`` rows (random inner weights), the best leave-one-out scores are trained"""
    def f(notes, t, key, m):
        B, big = notes.B, times * m
        g, p, c = children(notes, key, big, best)
        prob = torch.arange(B, device=key.device).repeat_interleave(big)
        i = (notes.w > 0).float().argsort(dim=1, descending=True, stable=True)[:, :rows]
        at = torch.arange(B, device=key.device)[:, None]
        X, y = notes.X[at, i], notes.y[at, i]
        on, s, w = torch.ones_like(y, dtype=torch.bool), [], []
        for j in torch.arange(len(g), device=key.device).split(2048):
            f_ = SO.Fit(g.pick(j), prob[j], X, y, on, notes.env.classes, KE.mix(key[prob[j]] + 7919 * j), "screen", X[:, :0], E=starts)
            s.append(f_.score)
            w.append(f_.work)
        j = torch.cat(s).view(B, big).topk(m, 1).indices
        return g.pick((at * big + j).flatten()), p.gather(1, j), c.gather(1, j), torch.cat(w).view(B, big).sum(1) / M
    return f


# ---------------------------------------------------------------- the end
def deploy(notes, J, top=None, name="deployment"):
    """Fresh learners on all rows for the graphs with the best held scores of every problem. -> loss of the first [B], of the mixture [B], operations [B]"""
    p, B = notes.plan, notes.B
    k = top or p.top
    h, j = notes.held.topk(k, 1)
    prob, a, work = torch.arange(B, device=notes.X.device).repeat_interleave(k), [], []
    for i, c in train(notes.pick(j), prob, notes.X, notes.y, torch.ones_like(notes.w), notes.env.classes, notes.key, name, p.final, p.batch):
        a.append(-c.nll(J.X, J.y))
        work.append(c.work)
    a = torch.cat(a).view(B, k, -1)
    return SimpleNamespace(one=-a[:, 0].mean(1), mix=-(torch.logsumexp(a, 1) - torch.log(torch.tensor(float(k)))).mean(1), each=-a.mean(2), chosen=j, work=torch.cat(work).view(B, k).sum(1) / M)
