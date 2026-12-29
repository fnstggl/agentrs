"""Problems whose operations over single columns are supplied as tables, on the live path (R000049/F96, R000050/F97): episode.research_episode and episode.deploy hand over to this file when the environment or the artifact is of its kind.

A donor's law is a readout of A(a, b) and B(c, d). Its graph is open: two tables of 65 x 65 values, four columns in an order, and which side of which column is the donor's. A recipient has eight labelled rows on the donor's side and may buy lots
of four on either side. Hypotheses about the other side: one of the four orders with the donor's readout, or "none of it".
  Bench       what may be touched: rows, tables, the donor's rows, questions without answers; labels are sold in lots and counted
  episode     before every purchase the forecast of the lot is written down; then the labels; then the belief. Stops by its own rule or after ``most`` lots
  Ordered     the artifact: tables, columns, order used on the other side, whether the donor's rows may be used there. No weight, no belief
  deploy      a new readout from artifact and bought rows alone. ``fit`` and ``ask`` override the order at the fitted rows and at the questions, one fit for both"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from . import solve as SO

ORDERS, NONE = ((0, 0), (1, 0), (0, 1), (1, 1)), 4
FLOOR = math.log(1e-2)                                                                       # one bought label in a hundred may be wrong


def table(t, x, y):
    """t [B, 65, 65], x and y [B, n]: the operation a table stands for, linear between its points"""
    u, v = (((z.clamp(-4, 4) + 4) * 8) for z in (x, y))
    i, j = u.long().clamp(max=63), v.long().clamp(max=63)
    p, q, g = u - i, v - j, t.flatten(1)
    at = lambda a, b: g.gather(1, a * 65 + b)
    return (1 - p) * (1 - q) * at(i, j) + p * (1 - q) * at(i + 1, j) + (1 - p) * q * at(i, j + 1) + p * q * at(i + 1, j + 1)


def quantities(tables, slots, X, outside, order):
    """The graph on rows X [B, n, D] -> [B, n, 2]. ``order`` [B]: index into ORDERS, used where ``outside`` [B, n]"""
    out, o = [], torch.tensor(ORDERS, device=X.device)[order.clamp(max=3)]
    for q in (0, 1):
        s = slots[:, 2 * q:2 * q + 2]
        a, b = (X.gather(2, s[:, i, None, None].expand(-1, X.shape[1], 1))[..., 0] for i in (0, 1))
        turn = outside & (o[:, q, None] == 1)
        out.append(table(tables[:, q], torch.where(turn, b, a), torch.where(turn, a, b)))
    return torch.stack(out, 2)


def solved(K, Q, y, on, classes, chunk=8):
    return torch.cat([SO.solve(K[i], Q[i], y[i], on[i], classes[i])[1] for i in torch.arange(len(K), device=K.device).split(chunk)])


@dataclass
class Rule:
    """When to stop buying, chosen on practice problems. ``sure``: enough belief in one order (its even twin counted with it) or in none; ``most``: lots at most; ``prior``: of "none of it" """
    sure: float = 0.99
    most: int = 6
    prior: float = 0.2
    fixed: bool = False                                                                      # buys ``most`` lots whatever happens (matched purchases)
    cheap: bool = False                                                                      # the control: ``most`` lots where somebody asks outside, none elsewhere


class Bench:
    """What an investigator may touch. ``replies``: labels of the lots [B, 2, lots * 4]; ``heard``: what the BELIEF hears instead (crossed feedback); the rows that are fitted later always carry the true labels"""

    def __init__(self, first, first_y, lots, asked, donor_X, donor_y, k, slots, tables, replies, heard=None):
        self.first, self.first_y, self.lots, self.asked, self.donor_X, self.donor_y, self.k, self.slots, self.tables = first, first_y, lots, asked, donor_X, donor_y, k, slots, tables
        self.B, self.dev, self.classes = len(k), k.device, torch.arange(SO.C, device=k.device)[None] < k[:, None]
        self._true, self._heard = replies, replies if heard is None else heard
        self.sold = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        self.name, self.column, self.side = self._side()

    def _side(self):
        """The one column whose sign separates the lots of one name from the first rows and the other lots; read off the inputs"""
        F, m = self.first.shape[1], self.lots.shape[2]
        s = torch.sign(torch.cat([self.first, self.lots.flatten(1, 2)], 1))
        i = torch.arange(s.shape[1], device=s.device)
        score = torch.stack([(s * torch.where((i >= F + j * m) & (i < F + (j + 1) * m), 1.0, -1.0)[None, :, None]).sum(1) for j in (0, 1)], 1)
        v, j = score.abs().flatten(1).max(1)
        if not bool((v == s.shape[1]).all()):
            raise ValueError("no column separates the lots")
        return j // s.shape[2], j % s.shape[2], torch.sign(score.flatten(1).gather(1, j[:, None])[:, 0])

    def outside(self, X):
        return X.gather(2, self.column[:, None, None].expand(-1, X.shape[1], 1))[..., 0] * self.side[:, None] > 0

    def lot(self):
        """Inputs [B, 4, D] of the next lot of the telling name (public), whether one is left"""
        r, n = torch.arange(self.B, device=self.dev), self.lots.shape[2] // 4
        at = self.sold.clamp(max=n - 1)[:, None] * 4 + torch.arange(4, device=self.dev)
        return self.lots[r, self.name].gather(1, at[..., None].expand(-1, -1, self.lots.shape[3])), self.sold < n

    def buy(self, go):
        """Labels of the next lot where ``go``: what the belief hears; the true ones are kept for the fit"""
        r = torch.arange(self.B, device=self.dev)
        go = go & (self.sold < self.lots.shape[2] // 4)
        at = self.sold.clamp(max=self.lots.shape[2] // 4 - 1)[:, None] * 4 + torch.arange(4, device=self.dev)
        y = self._heard[r, self.name].gather(1, at)
        self.sold = self.sold + go
        return torch.where(go[:, None], y, -1), go

    def bought(self):
        """All labelled rows: X, y (true), present"""
        r, F, m = torch.arange(self.B, device=self.dev), self.first.shape[1], self.lots.shape[2]
        on = torch.arange(m, device=self.dev)[None] < 4 * self.sold[:, None]
        return torch.cat([self.first, self.lots[r, self.name]], 1), torch.cat([self.first_y, torch.where(on, self._true[r, self.name], 0)], 1), torch.cat([torch.ones(self.B, F, dtype=torch.bool, device=self.dev), on], 1)


@dataclass
class Ordered:
    tables: torch.Tensor
    slots: torch.Tensor
    order: torch.Tensor                                                                      # [B] 0..3, or NONE: the other side has a law of its own
    donor: bool = True                                                                       # may the donor's rows be used (on the donor's side, and on the other one through the order)


@torch.no_grad()
def episode(policy, bench, budget=None, rng=None, intervention=None):
    """-> (artifact, trace, state). ``policy``: a Rule. The state is the belief [B, 5] and the lots; ``intervention``: a function (stage, belief) -> belief, applied before the stage"""
    B, dev = bench.B, bench.dev
    zero = torch.zeros(B, dtype=torch.long, device=dev)
    donor = quantities(bench.tables, bench.slots, bench.donor_X, torch.zeros(bench.donor_X.shape[:2], dtype=torch.bool, device=dev), zero)
    every = torch.ones(donor.shape[:2], dtype=torch.bool, device=dev)
    F, Xl = bench.first.shape[1], bench.lots[torch.arange(B, device=dev), bench.name]
    kept = torch.stack([solved(donor, quantities(bench.tables, bench.slots, Xl, bench.outside(Xl), zero + o), bench.donor_y, every, bench.classes) for o in range(4)], 1)      # [B, 4, all lots, C]: no label is used
    prior = torch.tensor([(1 - policy.prior) / 4] * 4 + [policy.prior], device=dev).log()
    s = SimpleNamespace(belief=prior.expand(B, -1).clone(), heard=torch.full((B, Xl.shape[1]), -1, device=dev), alive=torch.ones(B, dtype=torch.bool, device=dev), need=bench.outside(bench.asked).any(1))
    trace, k = [], torch.log(bench.k.float())
    for t in range(policy.most):
        if intervention is not None:
            s.belief = intervention(t, s.belief)
        go = s.alive & (s.need | policy.fixed)
        if not policy.fixed and not policy.cheap:                                            # the symmetric pair cannot be told apart and need not be: twins count together
            p = s.belief.softmax(1)
            go = go & (torch.stack([p[:, 0] + p[:, 2], p[:, 1] + p[:, 3], p[:, 4]], 1).amax(1) < policy.sure)
        s.alive = go
        if not bool(go.any()):
            break
        at = (bench.sold.clamp(max=Xl.shape[1] // 4 - 1)[:, None] * 4 + torch.arange(4, device=dev))
        h = kept.gather(2, at[:, None, :, None].expand(-1, 4, -1, SO.C))                     # what each order says about the lot
        even = torch.where(bench.classes, -k[:, None], -30.0)[:, None, None].expand(-1, 1, 4, -1)
        says = torch.cat([h, even], 1)
        said = torch.logsumexp(says + torch.log_softmax(s.belief, 1)[:, :, None, None], 1)   # the forecast, before a label is seen
        y, go = bench.buy(go)
        seen = -said.gather(2, y.clamp(min=0)[..., None])[..., 0].mean(1)
        s.belief = torch.where(go[:, None], s.belief + says.clamp(min=FLOOR).gather(3, y.clamp(min=0)[:, None, :, None].expand(-1, 5, -1, 1))[..., 0].sum(2), s.belief)
        s.heard = torch.where(go[:, None], s.heard.scatter(1, at, y), s.heard)
        trace.append(SimpleNamespace(stage=t, bought=go, forecast=said, expected=-(said.exp() * said.clamp(min=-30)).sum(2).mean(1), seen=torch.where(go, seen, torch.nan), belief=torch.log_softmax(s.belief, 1)))
    return Ordered(bench.tables, bench.slots, s.belief.argmax(1)), trace, s


@torch.no_grad()
def deploy(art, bench, judge=None, fit=None, ask=None, donor=False):
    """A new readout on the bought rows, from the artifact alone -> log probabilities [B, q, C] (one set for every order in ``ask`` if it is a list), or with ``judge`` (answers [B, q]) the loss of every question.
    ``fit``, ``ask`` [B]: other orders at the fitted rows and at the questions. ``donor``: the donor's rows are fitted too, his side as it is.
    An order NONE (another law): columns are read as the donor reads them; with ``donor`` the two sides get readouts of their own, inside from the donor's and the inside rows, outside from the rows bought there."""
    fit, asks = art.order if fit is None else fit, ask if isinstance(ask, (list, tuple)) else [art.order if ask is None else ask]
    none, plain = fit == NONE, lambda o: torch.where(o == NONE, 0, o)
    X, y, on = bench.bought()
    o, own = bench.outside(X), on
    K = quantities(art.tables, art.slots, X, o, plain(fit))
    Q = torch.cat([quantities(art.tables, art.slots, bench.asked, bench.outside(bench.asked), plain(a)) for a in asks], 1)
    if donor:
        K2 = torch.cat([K, quantities(art.tables, art.slots, bench.donor_X, torch.zeros_like(bench.donor_y, dtype=torch.bool), plain(fit))], 1)
        a = solved(K2, Q, torch.cat([y, bench.donor_y], 1), torch.cat([on & ~(none[:, None] & o), torch.ones_like(bench.donor_y, dtype=torch.bool)], 1), bench.classes)
        if bool(none.any()):
            j = none.nonzero()[:, 0]
            k = torch.log(bench.k.float())[j]
            has = (own & o)[j].any(1)
            b = solved(K[j], Q[j], y[j], (own & o)[j] | ~has[:, None], bench.classes[j])      # nothing bought there: even odds instead
            b = torch.where(has[:, None, None], b, torch.where(bench.classes[j], -k[:, None], -30.0)[:, None])
            far = torch.cat([bench.outside(bench.asked)] * len(asks), 1)[j]
            a[j] = torch.where(far[..., None], b, a[j])
    else:
        a = solved(K, Q, y, on, bench.classes)
    a = list(a.chunk(len(asks), 1))
    if judge is not None:
        a = [-v.clamp(min=math.log(1e-4)).gather(2, judge[..., None])[..., 0] for v in a]
    return a if isinstance(ask, (list, tuple)) else a[0]


def candidates(art, bench, donor=True):
    """The answers of all five hypotheses, each deployed for itself: [B, 5, q, C]. A choice picks one, a mixture weighs them; the fits are the same"""
    z = torch.zeros(bench.B, dtype=torch.long, device=bench.dev)
    return torch.stack([deploy(Ordered(art.tables, art.slots, z + o), bench, donor=donor) for o in range(5)], 1)
