"""A recipient needs an operation NOBODY has, on the live path (R000066/F114, R000067/F115): episode.research_episode and episode.deploy hand over to this file

A donor's law reads two operations of two columns each (1024 rows, his operations and columns told). In the recipient one of them (which one: told) is replaced by a function that is in no bank; beyond the border column only that new law holds.
  Shop       the public environment: rows, inputs of open rows and questions, the donor's data. Labels are SOLD: ``buy`` opens the labels of the rows named and counts them; the answer sheet of questions is not in it
  view       what every policy may compute from public things: the donor's readout as a curve over the missing value at every open row and question
  episode    ask (forecast written down) -> buy -> listen, lot by lot -> export: bank.Grafted with ONE more table. No weight, no belief, no state in it
  Recurrent  the trained investigator (inventor.py)                       Listing    the ordinary whole: list and process, buying by the same information rule
  deploy     bank.deploy: fresh readout from the donor's rows and the recipient's fitted rows. ``fitted``: refit on other rows (the common ones) with the same artifact"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from . import bank as BK, inventor as I, solve as SO, tables as TB

GRID = torch.linspace(-4, 4, 65)


def grid(dev="cuda"):
    u = GRID.to(dev)
    return torch.stack(torch.meshgrid(u, u, indexing="ij"), -1).view(1, -1, 2)               # table index [a, b], as tables.table reads it


class Shop:
    """``labels`` [B, M]: true labels of the open rows, sold one by one. ``heard`` [B, M]: what the investigator is told instead (crossed replies); the fit always gets the true ones"""

    def __init__(self, first, first_y, open_, asked, donor_X, donor_y, k, slots, tables, missing, labels, heard=None):
        self.first, self.first_y, self.open, self.asked, self.donor_X, self.donor_y, self.k, self.slots, self.tables, self.missing = first, first_y, open_, asked, donor_X, donor_y, k, slots, tables, missing
        self.B, self.dev, self.classes = len(k), k.device, torch.arange(SO.C, device=k.device)[None] < k[:, None]
        self._true, self._heard = labels, labels if heard is None else heard
        self.taken = torch.zeros(self.B, open_.shape[1], dtype=torch.bool, device=self.dev)
        self.rows, self.other = torch.zeros(self.B, 0, dtype=torch.long, device=self.dev), None

    def outside(self, X):
        return X[..., -1] > 0                                                                # the border column is public and the last one

    def buy(self, j):
        r = torch.arange(self.B, device=self.dev)[:, None]
        if bool(self.taken[r, j].any()) or any(len(set(q)) < len(q) for q in j.tolist()):
            raise ValueError("a row is sold once")
        self.taken[r, j] = True
        self.rows = torch.cat([self.rows, j], 1)
        return self._heard[r, j]

    def bought(self):
        """Labelled rows for a fit: the first ones and those bought (or the other rows given by ``fitted``), true labels"""
        r = torch.arange(self.B, device=self.dev)[:, None]
        X, y = (self.open[r, self.rows], self._true[r, self.rows]) if self.other is None else self.other
        X, y = torch.cat([self.first, X], 1), torch.cat([self.first_y, y], 1)
        return X, y, torch.ones_like(y, dtype=torch.bool)

    def fitted(self, X, y, donor_rows=None):
        """For fits alone: other labelled rows of the recipient, the first ``donor_rows`` of the donor"""
        s = copy.copy(self)
        s.other, s._view = (X, y), None
        s.donor_X, s.donor_y = self.donor_X[:, :donor_rows], self.donor_y[:, :donor_rows]
        return s

    def times(self, n):
        """The same problems n times side by side, for fits alone (``fit_rows`` of the donor's rows)"""
        s, t = copy.copy(self), lambda v: v.repeat(n, *[1] * (v.ndim - 1))
        s.B, s._view = self.B * n, None
        for k in ("first", "first_y", "open", "asked", "donor_X", "donor_y", "k", "slots", "tables", "missing", "classes", "_true", "_heard", "taken", "rows"):
            setattr(s, k, t(getattr(self, k)))
        s.other = None if self.other is None else tuple(t(v) for v in self.other)
        return s

    def values(self, X, q):
        """The donor's operation ``q`` [B] (0, 1) on rows X"""
        r = torch.arange(self.B, device=self.dev)
        a, b = (X.gather(2, self.slots[r, 2 * q + i][:, None, None].expand(-1, X.shape[1], 1))[..., 0] for i in (0, 1))
        return TB.table(self.tables[r, q], a, b), torch.stack([a, b], 2)

    def view(self):
        """Public: points of the missing operation, curves over its value, classes. No label of the recipient is used"""
        if getattr(self, "_view", None) is None:
            own, known = self.missing, 1 - self.missing
            donor = torch.stack([self.values(self.donor_X, own)[0], self.values(self.donor_X, known)[0]], 2)      # (missing one's old values, the other's)
            u = I.GRID.to(self.dev)
            ask = torch.stack(torch.meshgrid(u, u, indexing="ij"), -1).flip(-1).reshape(1, -1, 2).expand(self.B, -1, -1)
            T = TB.solved(donor, ask, self.donor_y, torch.ones_like(self.donor_y, dtype=torch.bool), self.classes, 4).transpose(1, 2).view(self.B, SO.C, I.BINS, I.BINS).clamp(min=-12)
            c = I.curves(T, self.values(torch.cat([self.open, self.asked], 1), known)[0])
            M = self.open.shape[1]
            self._view = SimpleNamespace(x=self.values(self.open, own)[1], curves=c[:, :M], z=self.values(self.asked, own)[1], asked=c[:, M:], k=self.k)
        return self._view


@dataclass
class Budget:
    lots: tuple = (4, 4, 8, 8)                                                               # 24 labels


class Recurrent:
    def __init__(self, net, depth=2, choose="own", S=16, export="mean", given=None):
        self.net, self.depth, self.choose, self.S, self.how, self.given = net, depth, choose, S, export, given

    def begin(self, shop, rng):
        self.D, self.g, self.free, self.have = shop.view(), rng, ~shop.taken, 0
        with I._amp():
            self.s = self.net.fresh(shop.B)
            self.now = self.net.functions(self.s, self.D.z)

    @torch.no_grad()
    def ask(self, lot):
        j = None if self.given is None else self.given[:, self.have:self.have + lot]
        if self.choose == "unsure":                                                          # rows about whose label the own hypotheses disagree most, whatever the questions
            with I._amp():
                f, w = self.net.functions(self.s, self.D.x)
            P = I.decode(I.sampled(f, I.draws(len(f), self.net.K, self.S, f.device, self.g)), self.D.curves, self.D.k)
            v = torch.log_softmax(w.float(), 1).repeat_interleave(self.S, 1) - math.log(self.S)
            m = torch.logsumexp(P + v[..., None, None], 1)
            j = ((v.exp()[..., None] * (P.exp() * P).sum(-1)).sum(1) - (m.exp() * m).sum(-1)).masked_fill(~self.free, -torch.inf).topk(lot, 1).indices
        j, self.note = I.ask(self.net, self.s, self.D, self.now, self.free, lot, "own" if self.choose == "unsure" else self.choose, j, self.S, self.g, shared=True)
        self.free = self.free.scatter(1, j, False)
        self.have += lot
        return j, self.note.mix

    @torch.no_grad()
    def listen(self, j, y):
        self.s, _ = I.listen(self.net, self.s, self.D, j, y, self.note, self.depth, self.g)
        with I._amp():
            self.now = self.net.functions(self.s, self.D.z)

    @torch.no_grad()
    def tables(self):
        """-> every way to write the belief down as ONE table: [B, 65, 65]"""
        p = grid(self.D.x.device).expand(len(self.D.x), -1, -1)
        with I._amp():
            f, w = zip(*(self.net.functions(self.s, q) for q in p.split(1024, 1)))
        f, w = torch.cat([a[..., 0] for a in f], 2).clamp(-4, 4), w[0].exp()                 # [B, K, 65 * 65]
        r = torch.arange(len(w), device=w.device)[:, None]
        g = torch.Generator(w.device).manual_seed(self.have)                                 # its own chance: the path does not change by looking
        k, z = torch.multinomial(w.float(), DRAWN, replacement=True, generator=g), torch.randn(len(w), DRAWN, I.RANK, device=w.device, generator=g)
        with I._amp():
            some = torch.cat([(lambda a: a[r, k][..., 0] + (a[r, k][..., 1:] * z[:, :, None]).sum(-1))(self.net.functions(self.s, q)[0].float()) for q in p.split(1024, 1)], 2).clamp(-4, 4)
        return ways((f * w[..., None]).sum(1), f[r[:, 0], w.argmax(1)], some)


class Listing:
    """``believes``: (view, rows, labels) -> mean and likeliest [B, 65 * 65], and DRAWN functions drawn by the belief; ``buys``: (view, free, rows, labels so far, lot, g) -> rows, forecast"""

    def __init__(self, buys, believes, single=False, export="mean", given=None):
        self.buys, self.believes, self.single, self.how, self.given = buys, believes, single, export, given

    def begin(self, shop, rng):
        self.D, self.g, self.free, self.j, self.y = shop.view(), rng, ~shop.taken, torch.zeros(shop.B, 0, dtype=torch.long, device=shop.dev), torch.zeros(shop.B, 0, dtype=torch.long, device=shop.dev)

    def ask(self, lot):
        j, said = self.buys(self.D, self.free, self.j, self.y, lot, self.g, None if self.given is None else self.given[:, self.j.shape[1]:self.j.shape[1] + lot])
        self.free = self.free.scatter(1, j, False)
        return j, said

    def listen(self, j, y):
        self.j, self.y = torch.cat([self.j, j], 1), torch.cat([self.y, y], 1)

    def tables(self):
        return ways(*self.believes(self.D, self.j, self.y))


DRAWN = 16


def ways(mean, best, some):
    """The same belief written down as one operation, or as DRAWN of them (a bundle of graphs whose forecasts are averaged: doubt survives)"""
    t = lambda v: v.view(-1, 65, 65).float()
    return {"mean": t(mean), "mean, unit spread": BK.units(t(mean)), "likeliest": t(best), "drawn": some.view(len(some), DRAWN, 65, 65).float()}


TABLES = ("mean", "mean, unit spread", "likeliest")


class Bundle(list):
    """Several grafted graphs, each fitted by itself; the forecast is their even mixture"""


def deploy(art, shop, judge, **routes):
    many = []
    for i in range(0, len(art), 8):                                                          # eight graphs of every problem side by side
        some, n = art[i:i + 8], len(art[i:i + 8])
        if hasattr(some[0], "side_by_side"):                                                 # graphs of compose.py
            from . import compose as CO
            a = CO.deploy(type(some[0]).side_by_side(some), shop.times(n), **routes).view(n, shop.B, -1, SO.C)
            many.append(a if judge is None else -a.clamp(min=math.log(1e-4)).gather(3, judge[None, ..., None].expand(n, -1, -1, 1))[..., 0])
            continue
        cat = lambda k: torch.cat([getattr(a, k) for a in some])
        many.append(BK.deploy(BK.Grafted(cat("tables"), cat("slots"), cat("nodes"), cat("change")), shop.times(n), judge.repeat(n, 1), chunk=32, **routes).view(n, len(judge), -1))
    many = torch.cat(many)
    return torch.logsumexp(many, 0) - math.log(len(art)) if judge is None else math.log(len(art)) - torch.logsumexp(-many, 0)


@torch.no_grad()
def episode(policy, shop, budget, rng, intervention=None):
    """-> (artifact, trace, policy with its state). ``intervention``: function (labels bought, policy), called before every purchase; it may look and write down, the path must stay the same"""
    if hasattr(policy, "goes_on"):                                                           # a policy that may end before the budget does (stopping.py)
        from . import stopping
        return stopping.episode(policy, shop, budget, rng, intervention)
    policy.begin(shop, rng)
    trace, lots = [], budget.lots
    if getattr(policy, "single", False):
        lots = (1,) * sum(budget.lots)
    base = rng.initial_seed()
    for t, lot in enumerate(lots):
        if intervention is not None:
            intervention(shop.rows.shape[1], policy)
        rng.manual_seed(base * 1009 + shop.rows.shape[1])                                    # chance is keyed by the number of labels: the draws behind a forecast come first, so rows forced from outside meet the same draws as rows of its own (F120)
        j, said = policy.ask(lot)
        y = shop.buy(j)
        trace.append(SimpleNamespace(stage=t, rows=j, forecast=said, replies=y, seen=-said.gather(2, y[..., None])[..., 0].mean(1)))
        policy.listen(j, y)
    return policy.artifact(shop) if hasattr(policy, "artifact") else graft(shop, policy.tables()[policy.how]), trace, policy


def graft(shop, table):
    """The donor's graph with one more table in the bank, read in place of the missing operation beyond the border (or a bundle of such graphs)"""
    if table.ndim == 4:
        return Bundle(graft(shop, t) for t in table.unbind(1))
    T = torch.cat([shop.tables, table[:, None]], 1)
    nodes = torch.tensor([0, 2], device=shop.dev).expand(shop.B, -1)                         # table * 2 + order
    return BK.Grafted(T, shop.slots, nodes, BK.named(3, shop.missing, 2, 0, 0))
