"""Operations nobody gave the learner. Over several origins of one part of the world the same unknown operation of two inputs may return, on other inputs, in other units, behind other questions. What it is can only be
told from answers. An invented operation is a small function u(a, b; theta) of two inputs in the frame of their origin (memory for one operation: about a hundred numbers).

  propose    for every origin lived through: the pairs of inputs whose known programs explain most (a wrong operation on the right pair explains something); several starts of theta
  fit        theta by gradient on the evidence log sum_pairs p(pair) exp(gain(pair, theta)) summed over origins: which pair it is in which origin is not known and stays a probability
  validate   on the last origins, which took no part in the fit: does it explain more than the best operation known so far, by more than its price?
  keep       as a word: later origins try it on all pairs from their first problem on, at the price their taste gives it"""
import math

import numpy as np
import torch

from . import programs as PG

C = 5


def evidence(Z, y, k):
    """Like programs.alone, for many quantities on many problems at once and with a gradient. Z [Q, n] or, for several quantities
    together, [Q, n, q]; y [Q, n], k [Q] -> gain in nats over no quantity, summed over the rows [Q]"""
    n, on = Z.shape[1], torch.arange(C)[None] < k[:, None]
    Z = (Z - Z.mean(1, keepdim=True)) / (Z.std(1, keepdim=True) + 1e-4)
    Y = torch.nn.functional.one_hot(y, C).to(Z.dtype) - on[:, None] / k[:, None, None]
    d, out, eye = (Z[:, :, None] - Z[:, None]) ** 2, [], PG.NOISE * torch.eye(n)
    d = d if d.dim() == 3 else d.sum(3)

    def score(G):
        A = torch.linalg.inv(G + eye)
        z = (Y - (A @ Y) / torch.diagonal(A, dim1=-2, dim2=-1)[..., None])
        for t in PG.SHARP:
            yield torch.log_softmax((z * t).masked_fill(~on[:, None], -1e9), -1).gather(2, y[..., None])[..., 0].sum(1)
    for w in PG.WIDTH:
        out += list(score(torch.exp(-d / (2 * w * w))))
    with torch.no_grad():
        zero = torch.logsumexp(torch.stack(list(score(torch.ones_like(d))) * len(PG.WIDTH)), 0)
    return torch.logsumexp(torch.stack(out), 0) - zero


class Operation(torch.nn.Module):
    """u(a, b): two inputs, ``width`` ridges, one number. Odd and even parts are both within reach (tanh and its square)"""

    def __init__(self, seed, width=16):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.A, self.b, self.c = (torch.nn.Parameter(torch.randn(*s, generator=g) * f) for s, f in (((2, width), 1.2), ((width,), 1.0), ((2 * width,), 1 / width ** 0.5)))

    def forward(self, x):
        h = torch.tanh(x @ self.A + self.b)
        return torch.cat([h, h * h], -1) @ self.c

    def __call__(self, a, b=None):
        if b is None:
            return super().__call__(a)
        with torch.no_grad():                                                                # as a word of the programs: two columns -> one
            return super().__call__(torch.as_tensor(np.stack([a, b], -1), dtype=torch.float32)).double().numpy()


class Origin:
    """What is kept of an origin that was lived through: rows of its problems in its frame, and the pairs worth trying with their weight"""

    def __init__(self, library, pairs=6):
        self.X = torch.as_tensor(np.stack([x for x, _, _ in library.past]), dtype=torch.float32)      # [problems, rows, inputs]
        self.y, self.k = torch.as_tensor(np.stack([y for _, y, _ in library.past])).long(), torch.as_tensor([k for _, _, k in library.past])
        best, self.known = {}, {}                                                           # what an operation fitted to this very origin explains there says which pairs matter, but is no knowledge
        for p, g in library.record.items():
            if PG.size(p) == 1 and len(PG.uses(p)) == 2:
                q = tuple(sorted(PG.uses(p)))
                best[q] = max(best.get(q, -1e9), sum(g))
                if p[0] != "here":
                    self.known[q] = max(self.known.get(q, -1e9), sum(g))
        self.pairs = sorted(best, key=lambda q: -best[q])[:pairs]
        self.named = {}                                                                      # word -> its evidence on its best pair

    def best(self):
        return max([*self.known.values(), *self.named.values()])

    def columns(self, pairs):
        return torch.stack([self.X[:, :, list(q)] for q in pairs])                           # [pairs, problems, rows, 2]


def gains(op, origin, pairs):
    """Evidence of the operation on every ordered pair, summed over the problems of the origin"""
    x = origin.columns(pairs)
    P, T, n, _ = x.shape
    g = evidence(op(x.flatten(0, 1)), origin.y[None].expand(P, -1, -1).flatten(0, 1), origin.k[None].expand(P, -1).flatten())
    return g.view(P, T).sum(1)


def both(pairs):
    return [q for p in pairs for q in (p, p[::-1])]


def fit(origins, seed, steps=60, lr=0.03, batch=4, start=None, pairs=None, decay=1e-3, rest=None):
    """One proposal: theta from one start. ``pairs``: the true ones, one list per origin (privileged: existence). ``rest`` [origins]: evidence of what is known already, with which the proposal competes, so that it
    turns to the origins that are not explained yet"""
    op = Operation(seed)
    if start is not None:
        op.load_state_dict(start.state_dict())
    o, r = torch.optim.Adam(op.parameters(), lr=lr), np.random.default_rng(seed)
    for s in range(steps):
        for g in o.param_groups:
            g["lr"] = lr * (0.5 + 0.5 * math.cos(math.pi * s / steps))
        loss = 0.0
        for i in r.choice(len(origins), min(batch, len(origins)), replace=False):
            q = both(origins[i].pairs) if pairs is None else pairs[i]
            g = torch.logsumexp(gains(op, origins[i], q), 0) - math.log(len(q))
            loss = loss - (g if rest is None else torch.logaddexp(g, torch.tensor(float(rest[i]), dtype=g.dtype))) / origins[i].y.numel()
        loss = loss / min(batch, len(origins)) + decay * sum((p * p).sum() for p in op.parameters()) / 10
        o.zero_grad()
        loss.backward()
        o.step()
    return op


@torch.no_grad()
def worth(op, origins):
    """Evidence of the operation on its best pair less that of the best known operation on any pair, nats an origin [origins]"""
    return np.array([float(gains(op, o, both(o.pairs)).max()) - o.best() for o in origins])


class Vocabulary:
    """The operations invented over the origins of one part of the world, and what happened to every proposal. ``space`` (space.py): an operation is a point of a learned space; None: a hundred free weights (Operation).
    A proposal is fitted without the last ``back`` origins and has to explain more there than everything known, by more than the choice among the starts could give"""

    def __init__(self, space=None, seed=0, starts=6, back=1, least=2, look=4):
        self.words, self.origins, self.log, self.seed, self.starts, self.back, self.space, self.least, self.look = {}, [], [], seed, starts, back, space, least, look

    def live(self, library):
        o = Origin(library)
        with torch.no_grad():
            o.named = {n: self._on(w, o) for n, w in self.words.items()}
        self.origins.append(o)

    @staticmethod
    def _on(op, o):
        return float(gains(op, o, both(o.pairs)).max())

    @torch.no_grad()
    def _judge(self, op, old=None):
        held = self.origins[-self.back:]
        w = float(sum(self._on(op, o) - (o.best() if old is None else o.named[old]) for o in held))
        return w, w > (0.0 if old else math.log(self.starts) + 1)

    def _propose(self, origins, seed):
        rest = [o.best() for o in origins]
        if self.space is not None:
            from . import space as SP
            return SP.find(self.space, origins, seed=seed, rest=rest)[0]
        P = [fit(origins, seed + i, rest=rest) for i in range(self.starts)]
        with torch.no_grad():
            v = [np.logaddexp([float(torch.logsumexp(gains(p, o, both(o.pairs)), 0)) - math.log(2 * len(o.pairs)) for o in origins], rest).sum() for p in P]
        return fit(origins, seed, steps=120, start=P[int(np.argmax(v))], rest=rest, lr=0.02)

    def _again(self, op, origins):
        if self.space is None:
            return fit(origins, self.seed, steps=60, start=op, lr=0.01)
        from . import space as SP
        return SP.find(self.space, origins, start=op.z, steps=20, lr=0.03)[0]

    def consolidate(self, most=2):
        """Revise every word with the origins that have come since, then propose new ones until a proposal fails"""
        if len(self.origins) < self.least:
            return
        fresh = self.origins[-self.back - self.look:-self.back]                              # the latest ones; older ones are kept in what the word is by now (a revision starts from it)
        for n in list(self.words):
            op = self._again(self.words[n], fresh)
            w, ok = self._judge(op, old=n)
            self.log.append(dict(stage="revise", word=n, origins=len(self.origins), worth=round(w, 1), kept=ok))
            if ok:
                self._take(n, op)
        for _ in range(most):
            op = self._propose(fresh, self.seed * 1000 + 10 * len(self.origins) + 100 * len(self.words))
            w, ok = self._judge(op)
            self.log.append(dict(stage="propose", origins=len(self.origins), worth=round(w, 1), kept=ok))
            if not ok:
                break
            self._take(f"new{len(self.words) + 1}", op)

    @torch.no_grad()
    def _take(self, name, op):
        self.words[name] = op
        for o in self.origins:
            o.named[name] = self._on(op, o)
