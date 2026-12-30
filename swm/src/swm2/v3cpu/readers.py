"""How a number becomes an answer (DESIGN_READERS.md): the classes lie along the number one after another, each on one stretch, with blurred borders. Where the borders are, how the classes are named and in which order they lie is not known and is summed
out exactly; so is the blur, whose usual size is counted over the problems lived through (``Blur``): it also carries the error of a number that was recalled and only nearly fits. Nothing is fitted to the labels. That classes are stretches of a line is
built in, not learned"""
import math

import numpy as np
import torch

BINS, GRID, SOFT = 64, 24, (.04, .1, .2, .35, .6, 1.)
MID = torch.special.ndtri((torch.arange(BINS) + .5) / BINS).double()
EDGE = torch.cat([torch.tensor([-1e6]).double(), torch.special.ndtri(torch.arange(1, GRID).double() / GRID), torch.tensor([1e6]).double()])      # borders of the first and last class are the ends


def _table():
    up = torch.special.ndtr((EDGE[None, None] - MID[None, :, None]) / torch.tensor(SOFT).double()[:, None, None])      # [soft, bins, edges]
    p = (up[:, :, None, :] - up[:, :, :, None]).clamp(min=0)                                 # [soft, bins, from, to]
    return ((1 - .02) * p + .02 / 4).log()                                                   # a label in fifty is a slip


TABLE = _table()                                                                             # log chance of a class that lies on a stretch, by place
LATER = torch.triu(torch.ones(GRID + 1, GRID + 1, dtype=torch.float64), 1)


def place(v):
    """Normal scores -> place on the line of ranks"""
    return (torch.special.ndtr(torch.as_tensor(v)) * BINS).long().clamp(0, BINS - 1)


class Blur:
    """Usual size of the blur, counted over a life"""

    def __init__(self, learn=True):
        self.n, self.learn = np.ones(len(SOFT)), learn

    def note(self, w):
        if self.learn:
            self.n = self.n + np.asarray(w)

    def log(self):
        return torch.tensor(np.log(self.n / self.n.sum()))


class Heard:
    """Labels y of n rows for k classes"""

    def __init__(self, y, k, blur=None):
        self.k, self.y, self.blur = k, torch.as_tensor(np.asarray(y)).long(), (blur or Blur()).log()
        self.Y = torch.nn.functional.one_hot(self.y, k).double()
        self.ways = -math.lgamma(k + 1) - math.log(math.comb(GRID - 1, k - 1))               # every order of the classes and every set of borders alike

    def stretches(self, b):
        """Places b [H, n] -> chances of the labels of each class on each stretch [H, soft, class, from, to], the part taken out [H, soft]"""
        H, n = b.shape
        N = torch.zeros(H, BINS, self.k, dtype=torch.float64).scatter_add_(1, b[:, :, None].expand(-1, -1, self.k), self.Y[None].expand(H, -1, -1))
        F = torch.einsum("hbk,sbij->hskij", N, TABLE)
        m = F.masked_fill(LATER == 0, -1e300).amax((-1, -2))
        return (F - m[..., None, None]).exp() * LATER, m.sum(-1)

    def forward(self, M):
        """Classes laid from the left, all orders: A[set of classes laid][border reached]"""
        A = {0: torch.zeros(*M.shape[:2], GRID + 1, dtype=torch.float64)}
        A[0][..., 0] = 1.
        for s in range(1, 1 << self.k):
            A[s] = sum((A[s ^ (1 << a)][:, :, None] @ M[:, :, a])[:, :, 0] for a in range(self.k) if s >> a & 1)
        return A

    def score(self, V):
        """V [H, n] normal scores -> log chance of the labels with each blur [H, soft]"""
        M, m = self.stretches(place(V))
        return self.forward(M)[(1 << self.k) - 1][..., -1].clamp(min=1e-300).log() + m + self.blur + self.ways

    def evidence(self, V, chunk=64):
        return torch.cat([self.score(v).logsumexp(1) for v in V.split(chunk)]).float()

    def tell(self, v, a):
        """Classes at numbers a [m] from labelled numbers v [n], and the weight of every blur"""
        M, m = self.stretches(place(v)[None])
        A, full = self.forward(M), (1 << self.k) - 1
        B = {full: torch.zeros(1, len(SOFT), GRID + 1, dtype=torch.float64)}                 # the same from the right
        B[full][..., -1] = 1.
        for s in range(full - 1, -1, -1):
            B[s] = sum((M[:, :, c] @ B[s | (1 << c)][..., None])[..., 0] for c in range(self.k) if not s >> c & 1)
        W = torch.stack([sum(A[s][0, :, :, None] * B[s | (1 << c)][0, :, None] for s in range(full + 1) if not s >> c & 1) * M[0, :, c] for c in range(self.k)], 1)      # [soft, class, from, to]
        z = W.sum((-1, -2)).mean(1)
        w = torch.softmax(z.clamp(min=1e-300).log() + m[0] + self.blur, 0)
        W = W / z.clamp(min=1e-300)[:, None, None, None]
        p = torch.einsum("s,skij,sbij->bk", w, W, TABLE.exp())[place(a)]
        return (p / p.sum(1, keepdim=True)).float(), w
