"""A nameless bank of operations (R000051/F98), on the live path: episode.research_episode and episode.deploy hand over to this file.

A donor's law is a readout of two operations on two pairs of columns. A bank of T tables is open, nobody says which of them the donor used, in which order a table reads its inputs or whether it stands for an operation or for its negative.
On the other side of a border one of the two operations may be another one. Everything here is ordinary inference by listing; there is no learned part.
  Bank       tables.Bench with ``tables`` [B, T, 65, 65]
  donors     the donor's two nodes, read off his own rows: one node after the other, by the leave-one-out score of a readout
  episode    hypotheses: 0 the donor's nodes stay; 1 .. 8T one node replaced (node, table, order, sign) under the donor's readout; 8T + 1 another law. ONE fit of the donor's rows answers all of them.
             Before every lot the forecast of the mixture is written down; labels are bought while they are expected to tell at least ``gain`` nats each
  Grafted    the artifact: tables, columns, nodes, change. No weight, no belief
  deploy     a new readout from the artifact and the labelled rows; ``donor``: the donor's rows are fitted too"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch

from . import solve as SO, tables as TB

GRID = torch.linspace(-4, 4, 65)


def units(T):
    """Tables [..., 65, 65] with mean 0 and spread 1 where inputs are standard normal"""
    w = torch.exp(-GRID.to(T.device) ** 2 / 2)
    w = w[:, None] * w[None]
    w = w / w.sum()
    m = (T * w).sum((-2, -1), keepdim=True)
    return (T - m) / (((T - m) ** 2 * w).sum((-2, -1), keepdim=True).sqrt() + 1e-9)


@dataclass
class Rule(TB.Rule):
    keep: float = 0.4                                                                        # prior of "nothing changed"; the replacements share the rest
    prior: float = 0.2                                                                       # of another law
    gain: float = 0.02                                                                       # nats a label is expected to tell about the hypotheses; below it nothing more is bought
    trust: float = 1.0                                                                       # weight of a label in the belief: tables are not exact
    decide: object = None                                                                    # (bench, trace, state) -> change [B], asked BEFORE the artifact is made; None: the single likeliest hypothesis


class Bank(TB.Bench):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.tables = units(self.tables)
        self.T = self.tables.shape[1]


def readings(tables, slots, X):
    """Every table in both orders on both nodes: [B, 2 nodes, T, 2 orders, n]"""
    B, T, n = len(X), tables.shape[1], X.shape[1]
    t, out = tables.flatten(0, 1), []
    for q in (0, 1):
        a, b = (X.gather(2, slots[:, 2 * q + i, None, None].expand(-1, n, 1))[..., 0].repeat_interleave(T, 0) for i in (0, 1))
        out.append(torch.stack([TB.table(t, a, b), TB.table(t, b, a)], 1).view(B, T, 2, n))
    return torch.stack(out, 1).clamp(-4, 4)


def quantities(tables, slots, nodes, change, X, outside, far=None):
    """[B, n, 2]: the graph of an artifact on rows X. ``nodes`` [B, 2]: table * 2 + order; ``change`` [B]: hypothesis, used where ``outside``; ``far`` [B, 4]: the columns read there by the changed node, if not ``slots``"""
    B, T, n, r, out = len(X), tables.shape[1], X.shape[1], torch.arange(len(X), device=X.device), []
    c, on = (change - 1).clamp(0, 8 * T - 1), (change > 0) & (change <= 8 * T)
    for q in (0, 1):
        a, b = (X.gather(2, slots[:, 2 * q + i, None, None].expand(-1, n, 1))[..., 0] for i in (0, 1))
        read = lambda t, o, a=a, b=b: TB.table(tables[r, t], torch.where(o[:, None] == 1, b, a), torch.where(o[:, None] == 1, a, b)).clamp(-4, 4)
        old, m = read(nodes[:, q] // 2, nodes[:, q] % 2), c % (4 * T)
        new = read(m // 4, m % 4 // 2, *(() if far is None else (X.gather(2, far[:, 2 * q + i, None, None].expand(-1, n, 1))[..., 0] for i in (0, 1)))) * torch.where(m % 2 == 1, -1.0, 1.0)[:, None]
        out.append(torch.where((on & (c // (4 * T) == q))[:, None] & outside, new, old))
    return torch.stack(out, 2)


def named(T, node, table, order, sign):
    """Number of the hypothesis: ``node`` holds ``table`` read in ``order``, times -1 if ``sign``"""
    return 1 + node * 4 * T + table * 4 + order * 2 + sign


@torch.no_grad()
def donors(bench, rows=384):
    """[B, 2] table * 2 + order of the donor's nodes"""
    B, T, r = bench.B, bench.T, torch.arange(bench.B, device=bench.dev)
    X, y = bench.donor_X[:, :rows], bench.donor_y[:, :rows]
    V = readings(bench.tables, bench.slots, X).flatten(2, 3)                                 # [B, 2, 2T, n]
    raw = [X.gather(2, bench.slots[:, None, 2 * q:2 * q + 2].expand(-1, rows, -1)) for q in (0, 1)]
    best = torch.zeros(B, 2, dtype=torch.long, device=bench.dev)

    def node(q, other):
        F = torch.cat([V[:, q, :, :, None], other[:, None].expand(-1, 2 * T, -1, -1)], 3).flatten(0, 1)
        many = lambda x: x.repeat_interleave(2 * T, 0)
        yy, cc, s = many(y), many(bench.classes), []
        for i in torch.arange(len(F), device=bench.dev).split(96):
            s.append(SO.solve(F[i], F[i, :1], yy[i], torch.ones_like(yy[i], dtype=torch.bool), cc[i])[0].gather(2, yy[i][..., None])[..., 0].mean(1))
        return torch.cat(s).view(B, 2 * T).argmax(1)
    best[:, 0], best[:, 1] = node(0, raw[1]), node(1, raw[0])
    for q in (0, 1):
        best[:, q] = node(q, V[r, 1 - q, best[:, 1 - q]][..., None])
    return best


@dataclass
class Grafted:
    tables: torch.Tensor
    slots: torch.Tensor
    nodes: torch.Tensor
    change: torch.Tensor
    far: object = None                                                                       # [B, 4] columns of the changed node beyond the border; None: the donor's

    def swapped(self, change):
        return replace(self, change=change)


@torch.no_grad()
def episode(policy, bench, budget=None, rng=None, intervention=None, nodes=None, common=None):
    """-> (artifact, trace, state). The state is the belief [B, 8T + 2] and the lots; ``intervention``: a function (stage, belief) -> belief.
    ``common``: tables in the same places that read the DONOR's nodes; ``bench.tables`` then only score the candidates (R000061/F109)"""
    B, dev, T, r, n = bench.B, bench.dev, bench.T, torch.arange(bench.B, device=bench.dev), 8 * bench.T
    nodes, zero = donors(bench) if nodes is None else nodes, torch.zeros(B, dtype=torch.long, device=dev)
    Xl = bench.lots[r, bench.name]
    m = Xl.shape[1]
    common = bench.tables if common is None else units(common)
    base = quantities(common, bench.slots, nodes, zero, Xl, bench.outside(Xl))
    V = readings(bench.tables, bench.slots, Xl)                                              # [B, 2, T, 2, m]
    V = torch.stack([V, -V], 4)                                                              # [B, 2, T, 2, 2, m]
    Q = base[:, None].expand(-1, n + 1, -1, -1).clone()
    Q[:, 1:n // 2 + 1, :, 0], Q[:, n // 2 + 1:, :, 1] = V[:, 0].flatten(1, 3), V[:, 1].flatten(1, 3)
    donor = quantities(common, bench.slots, nodes, zero, bench.donor_X, torch.zeros(bench.donor_X.shape[:2], dtype=torch.bool, device=dev))
    kept = TB.solved(donor, Q.flatten(1, 2), bench.donor_y, torch.ones_like(bench.donor_y, dtype=torch.bool), bench.classes).view(B, n + 1, m, SO.C)      # no label of the recipient is used
    prior = torch.full((n + 2,), (1 - policy.keep - policy.prior) / n, device=dev)
    prior[0], prior[-1] = policy.keep, policy.prior
    s = SimpleNamespace(belief=prior.log().expand(B, -1).clone(), alive=torch.ones(B, dtype=torch.bool, device=dev), need=bench.outside(bench.asked).any(1), nodes=nodes)
    heard, trace = torch.full((B, m), -1, device=dev), []
    for t in range(policy.most):
        if intervention is not None:
            s.belief = intervention(t, s.belief)
        at = bench.sold.clamp(max=m // 4 - 1)[:, None] * 4 + torch.arange(4, device=dev)
        own = torch.cat([bench.first, Xl], 1)                                                # another law: what the recipient's own labels heard so far say, all columns
        far = TB.solved(own, Xl.gather(1, at[..., None].expand(-1, -1, Xl.shape[2])), torch.cat([bench.first_y, heard.clamp(min=0)], 1), torch.cat([torch.ones_like(bench.first_y, dtype=torch.bool), heard >= 0], 1), bench.classes, 64)
        says = torch.cat([kept.gather(2, at[:, None, :, None].expand(-1, n + 1, -1, SO.C)), far[:, None]], 1)
        w = torch.log_softmax(s.belief, 1)
        said = torch.logsumexp(says + w[:, :, None, None], 1)
        four = torch.stack([says[:, 0], torch.logsumexp(says[:, 1:-1] + torch.log_softmax(s.belief[:, 1:-1], 1)[:, :, None, None], 1), says[r, 1 + s.belief[:, 1:-1].argmax(1)], says[:, -1]], 1)      # keep, all edits, best edit, other law
        H = lambda p: -(p.exp() * p.clamp(min=-30)).sum(-1)
        tells = (H(said) - (w.exp()[:, :, None] * H(says)).sum(1)).mean(1)                   # what a label is expected to tell about the hypotheses
        go = s.alive & (s.need | policy.fixed)
        if not policy.fixed and not policy.cheap:
            go = go & (tells > policy.gain)
        s.alive = go
        if not bool(go.any()):
            break
        y, go = bench.buy(go)
        seen = -said.gather(2, y.clamp(min=0)[..., None])[..., 0].mean(1)
        s.belief = torch.where(go[:, None], s.belief + policy.trust * says.clamp(min=TB.FLOOR).gather(3, y.clamp(min=0)[:, None, :, None].expand(-1, n + 2, -1, 1))[..., 0].sum(2), s.belief)
        heard = torch.where(go[:, None], heard.scatter(1, at, y), heard)
        trace.append(SimpleNamespace(stage=t, bought=go, forecast=said, expected=H(said).mean(1), tells=tells, four=four, replies=y, seen=torch.where(go, seen, torch.nan), belief=torch.log_softmax(s.belief, 1)))
    return Grafted(bench.tables, bench.slots, nodes, s.belief.argmax(1) if policy.decide is None else policy.decide(bench, trace, s)), trace, s


def pooled(bench, trace, s):
    """Keep, edit or other law by the weight of ALL its hypotheses; inside the edits the likeliest. Does not depend on how often a table is listed (R000053/F100)"""
    w = torch.log_softmax(s.belief, 1)
    mass = torch.stack([w[:, 0], torch.logsumexp(w[:, 1:-1], 1), w[:, -1]], 1)
    return actions(s).gather(1, mass.argmax(1)[:, None])[:, 0]


def actions(s):
    """[B, 3] the three things that can be done: keep, the likeliest edit, other law"""
    return torch.stack([torch.zeros_like(s.nodes[:, 0]), 1 + s.belief[:, 1:-1].argmax(1), torch.full_like(s.nodes[:, 0], s.belief.shape[1] - 1)], 1)


@torch.no_grad()
def deploy(art, bench, judge=None, donor=False, chunk=8):
    """-> log probabilities [B, q, C] or, with ``judge``, the loss of every question. Another law: inside as the donor (his nodes), outside from all columns of the recipient's labelled rows.
    Two actions no episode proposes by itself (R000055/F103), change 8T + 2: the donor's nodes stay, but either side of the border gets a readout of its own; 8T + 3: as another law, outside from the rows bought outside alone"""
    X, y, on = bench.bought()
    o, far, last = bench.outside(X), bench.outside(bench.asked), 8 * art.tables.shape[1]
    none = art.change > last
    K, Q = quantities(art.tables, art.slots, art.nodes, art.change, X, o, art.far), quantities(art.tables, art.slots, art.nodes, art.change, bench.asked, far, art.far)
    on_ = on & ~(none[:, None] & o)
    if donor:
        K = torch.cat([K, quantities(art.tables, art.slots, art.nodes, art.change, bench.donor_X, torch.zeros_like(bench.donor_y, dtype=torch.bool))], 1)
        y_, on_ = torch.cat([y, bench.donor_y], 1), torch.cat([on_, torch.ones_like(bench.donor_y, dtype=torch.bool)], 1)
    a = TB.solved(K, Q, y_ if donor else y, on_, bench.classes, chunk)
    if bool(none.any()):
        for code, wide, rows in ((1, True, on), (2, False, on & o), (3, True, on & o)):
            j = (art.change == last + code).nonzero()[:, 0]
            if len(j):
                b = TB.solved((X if wide else K[:, :X.shape[1]])[j], (bench.asked if wide else Q)[j], y[j], rows[j], bench.classes[j], 64)
                a[j] = torch.where(far[j][..., None], b, a[j])
    return a if judge is None else -a.clamp(min=math.log(1e-4)).gather(2, judge[..., None])[..., 0]


@torch.no_grad()
def answers(art, bench, state, donor=False, most=6):
    """Hard choice and mixture from identical fits: the ``most`` likeliest hypotheses, each deployed for itself; the choice is the first of them -> (choice, mixture) log probabilities, share of the belief they hold"""
    w, h = torch.log_softmax(state.belief, 1).topk(most, 1)
    A = torch.stack([deploy(art.swapped(h[:, i]), bench, donor=donor) for i in range(most)], 1)
    return A[:, 0], torch.logsumexp(A + torch.log_softmax(w, 1)[:, :, None, None], 1), w.exp().sum(1)
