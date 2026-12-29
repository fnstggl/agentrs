"""A graph with one more level, u = g(f(a, b), c), as data: two tables, three columns, which of the donor's two quantities it replaces beyond the border. No weight, no belief, no state in it. Fitted afresh by episode.deploy."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import forge as FO, inventor as I, solve as SO, tables as TB


@dataclass
class Composed:
    inner: torch.Tensor                                                                      # [B, 65, 65] table of f
    outer: torch.Tensor                                                                      # [B, 65, 65] table of g, read at (value of f, third column)
    place: torch.Tensor                                                                      # [B, 4]: quantity replaced (0, 1; -1: none, the donor's graph stays), columns a, b, c
    tables: torch.Tensor                                                                     # [B, 2, 65, 65] the donor's operations
    slots: torch.Tensor                                                                      # [B, 4] their columns

    @staticmethod
    def side_by_side(some):
        return Composed(*(torch.cat([getattr(a, k) for a in some]) for k in ("inner", "outer", "place", "tables", "slots")))

    def values(self, X, outside):
        """[B, n, 2]: the two quantities of the graph on rows X"""
        at = lambda c: X.gather(2, c[:, None, None].expand(-1, X.shape[1], 1))[..., 0]
        q, a, b, c = self.place.clamp(min=0).unbind(1)
        new = TB.table(self.outer, TB.table(self.inner, at(a), at(b)).clamp(-4, 4), at(c)).clamp(-4, 4)
        old = [TB.table(self.tables[:, i], at(self.slots[:, 2 * i]), at(self.slots[:, 2 * i + 1])).clamp(-4, 4) for i in (0, 1)]
        return torch.stack([torch.where(((q == i) & (self.place[:, 0] >= 0))[:, None] & outside, new, old[i]) for i in (0, 1)], 2)


@torch.no_grad()
def deploy(art, shop, donor=False, chunk=32):
    """A fresh readout of the graph's two quantities from the labelled rows of the shop (and the donor's) -> log probabilities of the questions [B, q, C]"""
    X, y, on = shop.bought()
    K, Q = art.values(X, shop.outside(X)), art.values(shop.asked, shop.outside(shop.asked))
    if donor:
        K = torch.cat([K, art.values(shop.donor_X, torch.zeros_like(shop.donor_y, dtype=torch.bool))], 1)
        y, on = torch.cat([y, shop.donor_y], 1), torch.cat([on, torch.ones_like(shop.donor_y, dtype=torch.bool)], 1)
    return TB.solved(K, Q, y, on, shop.classes, chunk)


class Shop(FO.Shop):
    """As forge.Shop, but nobody says which of the donor's quantities has changed: the view holds the readout as a curve over either of them"""

    def view(self):
        if getattr(self, "_view", None) is None:
            old = lambda X: torch.stack([self.values(X, torch.full((self.B,), q, device=self.dev))[0] for q in (0, 1)], 2)
            u = I.GRID.to(self.dev)
            ask = torch.stack(torch.meshgrid(u, u, indexing="ij"), -1).reshape(1, -1, 2).expand(self.B, -1, -1)      # (quantity 0, quantity 1)
            T = TB.solved(old(self.donor_X), ask, self.donor_y, torch.ones_like(self.donor_y, dtype=torch.bool), self.classes, 4).transpose(1, 2).view(self.B, SO.C, I.BINS, I.BINS).clamp(min=-12)
            v = old(torch.cat([self.open, self.asked], 1))
            both = torch.stack([I.curves(T.transpose(2, 3), v[..., 1]), I.curves(T, v[..., 0])], 1)                 # [B, changed quantity, row, C, its value]
            M = self.open.shape[1]
            self._view = dict(open=both[:, :, :M], asked=both[:, :, M:])
        return self._view


def places(slots, d):
    """[B, 24, 4]: which quantity, and three columns (inside, inside, beside): the quantity's two and one of the two columns nobody read so far, every order that matters"""
    out = []
    for s in slots.tolist():
        more = [c for c in range(d) if c not in s]
        out.append([(q, *(t[i] for i in o)) for q in (0, 1) for e in more for t in [(s[2 * q], s[2 * q + 1], e)] for o in ((0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 0, 1), (1, 2, 0), (2, 1, 0))])
    return torch.tensor(out, device=slots.device)
