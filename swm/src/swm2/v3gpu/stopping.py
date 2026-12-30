"""An episode that can really end (R000088/F137). Before every lot the policy writes down what it expects of the rows, what they should be worth, and whether it goes on. A problem that stops is closed: the shop refuses to sell it another label, it leaves the
batch, so no later work is done for it, and its graph is written down and fitted from what it has been sold. The SHOP keeps the book of what was released (``released``) and of what a fit has read (``read``); nobody derives it from the decision."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import torch

from . import compose as CO

FIELDS = ("first", "first_y", "open", "asked", "donor_X", "donor_y", "k", "slots", "tables", "missing", "classes", "_true", "_heard", "taken", "rows", "columns", "count")


class Ledger(CO.Shop):
    """A shop with a book: ``released`` [B, M] the lot (1, 2, ..) with which a label left it, 0 never; ``read`` [B, M] whether a fit has used it. The true labels leave it by ``buy`` and ``paid`` only"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.closed, self.lot, self.at = torch.zeros(self.B, dtype=torch.bool, device=self.dev), 0, torch.arange(self.B, device=self.dev)
        self.book = SimpleNamespace(released=torch.zeros_like(self.taken, dtype=torch.int8), read=torch.zeros_like(self.taken), closed=self.closed.clone())

    def buy(self, j):
        if bool(self.book.closed[self.at].any()):
            raise ValueError("a stopped problem buys nothing")
        self.lot += 1
        said = super().buy(j)
        self.book.released[self.at[:, None], j] = self.lot
        return said

    def paid(self, j):
        """A shop for a fit on the rows ``j`` [B, n] of the lots (and the first eight); refuses a row that was not sold"""
        b = torch.arange(self.B, device=self.dev)[:, None]
        if j.shape[1] and not bool((self.book.released[self.at[:, None], j] > 0).all()):
            raise ValueError("a label nobody has paid for")
        self.book.read[self.at[:, None], j] = True
        return self.fitted(self.open[b, j], self._true[b, j], donor_rows=512)

    def close(self):
        self.book.closed[self.at] = True

    def only(self, i):
        """The problems ``i`` alone, with the same book"""
        s = copy.copy(self)
        for k in FIELDS:
            if hasattr(self, k):
                setattr(s, k, getattr(self, k)[i])
        s.B, s.at, s.closed, s.other = len(i), self.at[i], self.closed[i], None
        s._view = {k: v[i] for k, v in self.view().items()}
        return s


@torch.no_grad()
def episode(policy, shop, budget, rng, intervention=None):
    """-> (list of (problems, policy at its end, shop) , trace, None). ``policy.goes_on(rows, lot)``: [B] bool, written down before anything is sold; ``policy.only(i, shop)``: the policy for some of the problems"""
    assert intervention is None and isinstance(shop, Ledger)
    policy.begin(shop, rng)
    ends, trace, base = [], [], rng.initial_seed()
    for t, lot in enumerate(budget.lots):
        rng.manual_seed(base * 1009 + policy.j.shape[1])
        j, said = policy.ask(lot)
        go = policy.goes_on(j, t)
        trace.append(SimpleNamespace(stage=t, problems=shop.at, rows=j, forecast=said, goes_on=go, worth=getattr(policy, "worth", None)))
        halt, on = (~go).nonzero()[:, 0], go.nonzero()[:, 0]
        if len(halt):
            s = shop.only(halt)
            ends.append((s.at, policy.only(halt, s), s))
            s.close()
        if not len(on):
            return ends, trace, None
        shop, j = shop.only(on), j[on]
        policy = policy.only(on, shop)
        policy.listen(j, shop.buy(j))
    ends.append((shop.at, policy, shop))
    shop.close()
    return ends, trace, None
