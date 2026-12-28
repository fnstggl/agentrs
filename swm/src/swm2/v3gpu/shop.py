"""Labels that have to be bought one by one: a pool of inputs everybody may look at, answers only for the rows that were paid. The place of ``worlds.Public`` in every program that calls ``rows``."""
import torch

from . import worlds as W


class Shop:
    def __init__(self, world, pool=16384, name="pool"):
        self.X, self._y = world.rows(name, pool)
        self.B, self.dev, self.classes, self.k, self.pool = world.B, world.dev, world.classes, world.k, pool
        self.bought = torch.zeros(self.B, 0, dtype=torch.long, device=self.dev)              # in the order of buying; its length is the price paid
        self.chance = torch.zeros(self.B, 0, dtype=torch.bool, device=self.dev)              # which of them were taken blindly
        self.back = None

    @property
    def most(self):
        return self.bought.shape[1]

    def buy(self, j, blind=False):
        """j [B, m]: different rows of the pool that nobody has bought yet"""
        every = torch.cat([self.bought, j], 1).sort(1).values
        if every.shape[1] > 1 and bool((every[:, 1:] == every[:, :-1]).any()):
            raise ValueError("a row is bought once")
        self.bought = torch.cat([self.bought, j], 1)
        self.chance = torch.cat([self.chance, torch.full_like(j, blind, dtype=torch.bool)], 1)

    def free(self):
        """[B, pool]: still without an answer"""
        return torch.ones(self.B, self.pool, dtype=torch.bool, device=self.dev).scatter(1, self.bought, False)

    def rows(self, n):
        m = int(n.max())
        j = self.bought[:, :m]
        if j.shape[1] < m:
            raise ValueError("more rows than were bought")
        on = torch.arange(m, device=self.dev)[None] < n[:, None]
        X = self.X.gather(1, j.view(*j.shape, *(1,) * (self.X.dim() - 2)).expand(-1, -1, *self.X.shape[2:]))
        return X * on[..., None, None], torch.where(on, self._y.gather(1, j), 0), on

    def hold(self, share, key):
        """Keeps back ``share`` of the bought rows to judge trials, all from the blindly taken ones (at most half of them): chosen rows are not a sample of the problem"""
        from . import keyed as KE
        m = min(int(self.most * share), int(self.chance.sum(1).min()) // 2)
        u = KE.uniform(key, ("held back", self.most), self.most).masked_fill(~self.chance, 2.0)
        self.back = (u.argsort(1).argsort(1) < m).float()


def disagreement(a):
    """a [B, m, rows, classes]: log answers of m learners -> [B, rows]: entropy of their mean minus their mean entropy (what an answer would tell about which of them is right; random answers add nothing to it)"""
    p = a.float().exp()
    h = lambda q: -(q * q.clamp(min=1e-12).log()).sum(-1)
    return (h(p.mean(1)) - h(p).mean(1)).clamp(min=0)


def drawn(score, free, m, key, name):
    """m different free rows, by chance with a weight in proportion to the score: a whole batch of the best rows would be a batch of twins"""
    from . import keyed as KE
    u = KE.uniform(key, name, score.shape[1]).clamp(1e-7, 1 - 1e-7)
    return (torch.log(score + 1e-6) - torch.log(-torch.log(u))).masked_fill(~free, -1e9).topk(m, 1).indices
