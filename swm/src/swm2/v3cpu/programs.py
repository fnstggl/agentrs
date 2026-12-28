"""Quantities the learner computes for itself: small programs over the inputs, proposed at rest, judged by the evidence of ALL earlier problems of an origin, kept as executable memory and handed to the next
problem as further inputs.

  propose    programs of one or two operations over the inputs that the record holds for relevant and over programs accepted before; which operations are tried first is learned from origins lived through earlier
  validate   gain in summed leave-one-out log score over all earlier problems when the quantity joins the inputs, less the price of the program (Taste)
  retain     accepted programs with their evidence, rejected ones with theirs (they are not tried again until there is new evidence)
  apply      in the next problem the quantities stand beside the inputs; this population competes with the others and has a track record of its own
  revise     every rest judges the accepted programs anew against all problems; what no longer pays is dropped

Given by people: the operations. Not given: which quantity an origin is made of, how many there are, or that there are any."""
import itertools
import math

import numpy as np
import torch

from . import memory as ME
from . import relations as RE

UNARY = {"abs": np.abs, "square": np.square, "sign": np.sign}
BINARY = {"mul": np.multiply, "max": np.maximum, "min": np.minimum, "add": np.add, "sub": np.subtract, "ratio": lambda a, b: a / (0.3 + b * b)}
BOTH = ("mul", "max", "min", "add")                                                          # the order does not matter


def run(p, X, more=()):
    """A program: number of an input, or (operation, program[, program]) -> its values on the rows X [n, d]. ``more``: further operations (worlds have some that the learner has no word for)"""
    if isinstance(p, int):
        return X[:, p]
    a = [run(q, X, more) for q in p[1:]]
    return np.clip((UNARY[p[0]] if len(a) == 1 else BINARY[p[0]] if p[0] in BINARY else more[p[0]])(*a), -1e6, 1e6)


def uses(p):
    return {p} if isinstance(p, int) else set().union(*(uses(q) for q in p[1:]))


def size(p):
    return 0 if isinstance(p, int) else 1 + sum(size(q) for q in p[1:])


def tidy(p):
    """One spelling for programs that are the same but for the order"""
    if isinstance(p, int):
        return p
    a = [tidy(q) for q in p[1:]]
    return (p[0], *(sorted(a, key=repr) if p[0] in BOTH else a))


def one_step(parts, words=()):
    """``words``: names of operations of two inputs the learner has invented (invent.py)"""
    out = [(o, a) for o in UNARY for a in parts]
    for a, b in itertools.permutations(parts, 2):
        out += [(o, a, b) for o in BINARY if o not in BOTH or repr(a) < repr(b)] + [(o, a, b) for o in words]
    return out


WIDTH, NOISE, SHARP = (0.4, 1.2), 0.3, (2.0, 5.0)


def alone(Z, y, k):
    """What a single quantity says about the labels by itself: log score of every row forecast by the others (one-dimensional similarity, exact), four settings mixed by their evidence, against no quantity at all.
    Z [programs, rows], standardized -> gain in nats, summed over the rows [programs]"""
    Z = torch.as_tensor(np.concatenate([np.zeros((1, Z.shape[1])), Z]), dtype=torch.float32)
    n, Y = Z.shape[1], torch.nn.functional.one_hot(torch.as_tensor(y), int(k)).float() - 1 / int(k)
    d, out = (Z[:, :, None] - Z[:, None]) ** 2, []
    for w in WIDTH:
        A = torch.linalg.inv(torch.exp(-d / (2 * w * w)) + NOISE * torch.eye(n))
        z = Y - (A @ Y) / torch.diagonal(A, dim1=1, dim2=2)[..., None]
        for t in SHARP:
            out.append(torch.log_softmax(z * t, -1)[:, torch.arange(n), torch.as_tensor(y)].sum(1))
    s = torch.logsumexp(torch.stack(out), 0) - math.log(len(out))
    return (s[1:] - s[0]).double().numpy()


def standard(z, first=8):
    """Rows 1 to 8 give mean and scale, as everywhere; a quantity that is constant there takes the scale of all rows"""
    a = z[..., :first]
    s = a.std(-1, keepdims=True)
    return np.clip((z - a.mean(-1, keepdims=True)) / np.where(s > 1e-6, s, np.maximum(z.std(-1, keepdims=True), 1e-6)), -6, 6)


class Taste:
    """How probable a program is before any evidence from its origin: number of operations, which operations, which inputs (all alike). ``learn`` counts what was kept in an origin that has been lived through,
    so that later origins need less evidence for programs of the kind that proved right before. Its logarithm is the price of a program."""

    def __init__(self):
        self.sizes, self.ops = {0: 1.0, 1: 1.0, 2: 1.0}, {o: 0.5 for o in (*UNARY, *BINARY)}

    def learn(self, kept):
        for p in kept:
            self.sizes[size(p)] += 1
            self._count(p)

    def _count(self, p):
        if not isinstance(p, int):
            self.ops[p[0]] = self.ops.get(p[0], 0.5) + 1
            for q in p[1:]:
                self._count(q)

    def price(self, p, d):
        """-log probability of ``p`` for an origin with ``d`` inputs"""
        return -math.log(self.sizes[size(p)] / sum(self.sizes.values())) + self._price(p, d)

    def _price(self, p, d):
        if isinstance(p, int):
            return math.log(d)
        same = math.log(2) if p[0] in BOTH else 0.0                                           # both orders are the same program
        return -math.log(self.ops.get(p[0], 0.5) / sum(self.ops.values())) + sum(self._price(q, d) for q in p[1:]) - same


class Library:
    """The programs of ONE origin: evidence of every program ever tried, over all its problems. The inputs are read in a frame of the origin, mean and scale of all rows of its problems so far, which is set anew
    (and the evidence with it) whenever the number of problems has doubled: a product of two inputs means nothing without a zero."""

    def __init__(self, m, beam=10, most=4, wide=12, taste=None, words=None, space=None, at=(2, 4, 8), like=None, effort=None):
        """``words``: operations invented in earlier origins, name -> function. ``space`` (space.py): the learner also invents one of its own for this origin, after ``at`` problems; its name is "here". ``like``: another library of the same origin that has already made this proposal (saves the search). ``effort``: settings of the search (space.find: tries, best, steps) and ``warm``: it also goes on from the operation it had"""
        self.m, self.beam, self.most, self.wide, self.taste = m, beam, most, wide, taste or Taste()
        self.space, self.at, self.extra, self.like, self.effort = space, at, 0.0, like, dict(effort or {})
        self.words = dict(words or {})                                                             # name -> invented operation
        self.raw, self.past, self.record, self.kept, self.log, self.frame = [], [], {}, [], [], None

    def view(self, X):
        return np.clip((X - self.frame[0]) / self.frame[1], -8, 8)

    def quantities(self, X, D, kept=None, words=None):
        """Raw rows (the first eight give mean and scale) -> [rows, D], the kept quantities first, zeros behind them. ``words``: those of the library the programs come from"""
        Z, x = np.zeros((len(X), D), np.float32), self.view(X)
        for j, p in enumerate(self.kept if kept is None else kept):
            Z[:, j] = standard(run(p, x, words or self.words))
        return Z

    def _weigh(self, programs):
        """Evidence of the programs by themselves on every problem they have not been tried on"""
        todo = {}
        for p in programs:
            for t in range(len(self.record.setdefault(p, [])), len(self.past)):
                todo.setdefault(t, []).append(p)
        for t in sorted(todo):
            X, y, k = self.past[t]
            Z = standard(np.stack([run(p, X, self.words) for p in todo[t]]))
            for p, g in zip(todo[t], alone(Z, y, k)):
                self.record[p].append(float(g))

    def _best(self, programs, n):
        return sorted(programs, key=lambda p: (-sum(self.record[p]) + self._price(p), repr(p)))[:n]

    def _price(self, p):
        return self.taste.price(p, self.d) + (self.extra if "here" in repr(p) else 0.0)

    def _here(self, inputs):
        """The operation of this origin: a point of the space found from its own problems. It pays for what it was fitted with: its distance from the middle of the prior and half a nat a coordinate"""
        if self.space is not None and len(self.raw) in self.at:
            if self.like is not None:
                op = self.like.words["here"]
            else:
                from . import invent as IN
                from . import space as SP
                o = IN.Origin(self)
                last = self.words.get("here") if self.effort.get("warm") else None
                op, _ = SP.find(self.space, [o], seed=len(self.raw), rest=[o.best()], also=None if last is None else last.z[None], **{k: v for k, v in self.effort.items() if k != "warm"})
            self.words["here"], self.extra = op, 0.5 * float((op.z ** 2).sum()) + 0.5 * self.space.d
            self.record = {p: v for p, v in self.record.items() if "here" not in repr(p)}
        if "here" not in self.words:
            return []
        new = [("here", a, b) for a, b in itertools.permutations(inputs, 2)]
        self._weigh(new)
        return new

    def _together(self, sets):
        """Summed leave-one-out score of the sequential learner's first expectations when it sees just the quantities of a set, for every set, over all problems [sets]"""
        total = np.zeros(len(sets))
        for X, y, k in self.past:
            Z = np.zeros((len(sets), len(X), self.m.D), np.float32)
            for i, s in enumerate(sets):
                for j, p in enumerate(s):
                    Z[i, :, j] = standard(run(p, X, self.words))
            B = len(sets)
            R = self.m.rows(torch.as_tensor(Z), torch.as_tensor(y)[None].expand(B, -1), torch.full((B,), int(k)))
            f = self.m.start(B)
            e = torch.gather(self.m.left_out(f, R), 3, R["y"][:, None, :, None].expand(-1, self.m.K, -1, 1))[..., 0].sum(2)
            total += torch.logsumexp(e + torch.log_softmax(self.m.w0, 0)[None], 1).double().numpy()
        return total

    @torch.no_grad()
    def rest(self, X, y, k, live):
        """One more solved problem (raw rows) -> the quantities the next problem will be seen in"""
        self.raw.append((np.asarray(X, float), np.asarray(y), int(k)))
        T = len(self.raw)
        if T & (T - 1) == 0:
            Z = np.concatenate([x for x, _, _ in self.raw])
            s = Z.std(0)
            self.frame, self.record = (Z.mean(0), np.where(s > 1e-9, s, 1.0)), {}
            self.past = [(self.view(x), y, k) for x, y, k in self.raw]
        else:
            self.past.append((self.view(self.raw[-1][0]), *self.raw[-1][1:]))
        inputs = [int(i) for i in np.flatnonzero(live)]
        self.d = len(inputs)
        self._weigh(inputs)
        inputs = sorted(self._best(inputs, self.wide))
        first = [tidy(p) for p in one_step(inputs, [w for w in self.words if w != "here"])]
        self._weigh(first)
        first += self._here(inputs)
        beam = self._best(first, self.beam)
        second = {tidy(q) for p in beam for i in inputs for o in BINARY for q in ((o, p, i), (o, i, p))} - set(first)
        second = [p for p in second if size(p) == 2]
        self._weigh(second)
        tried = inputs + first + second
        pool = list(dict.fromkeys(self._best(tried, 2 * self.beam) + self._best(inputs, 4)))
        have, best = [], self._together([()])[0]
        while len(have) < self.most:
            c = [p for p in pool if p not in have]
            s = self._together([(*have, p) for p in c])
            s, price = np.array(s), np.array([self._price(p) for p in c])
            i = int(np.argmax(s - price))
            if s[i] - best < price[i]:
                break
            have, best = have + [c[i]], s[i]
        self.kept, self.gain = have, (best - self._together([()])[0]) / T / len(self.past[0][1])      # gain in nats a row
        self.log.append(dict(tried=len(tried), kept=[repr(p) for p in have]))
        return have


def renamed(p, names):
    return names[p] if isinstance(p, int) else (p[0], *(renamed(q, names) for q in p[1:]))


def written(m, probs, D, others=True, **how):
    """The libraries of all lives after every problem but the last, applied to the next problem. -> list per problem (None for the first) of {"own", "shuffled" (programs of another life on the own inputs),
    "misleading" (own programs with the inputs exchanged)}: [B, rows + questions, D], gain a row the library expects [B], and the kept programs"""
    B = len(probs[0]["raw"])
    L, out = [Library(m, **how) for _ in range(B)], [None]
    for t, ep in enumerate(probs[:-1]):
        for b, l in enumerate(L):
            l.rest(ep["raw"][b], ep["y"][b].numpy(), int(ep["k"][b]), ep["sd"][b].numpy() > 0)
        nx, z = probs[t + 1], {"own": [], "shuffled": [], "misleading": []}
        for b, l in enumerate(L):
            x, d = np.concatenate([nx["raw"][b], nx["rawq"][b]]), max(2, int((nx["sd"][b] > 0).numpy().nonzero()[0].max()) + 1)
            z["own"].append(l.quantities(x, D))
            if others:
                z["shuffled"].append(l.quantities(x, D, [renamed(p, {i: i % d for i in range(D)}) for p in L[(b + 1) % B].kept], L[(b + 1) % B].words))
                z["misleading"].append(l.quantities(x, D, [renamed(p, {i: (i + 1) % d for i in range(D)}) for p in l.kept]))
        out.append({k: torch.as_tensor(np.stack(v)) for k, v in z.items() if v} | {"gain": torch.tensor([l.gain for l in L], dtype=torch.float32), "kept": [list(l.kept) for l in L]})
        if t == 0:
            out[-1]["frames"] = [Frame(l.frame) for l in L]
    return out


class Frame:
    """A frame of an origin that stays as it is"""

    def __init__(self, frame):
        self.frame, self.kept, self.words = frame, [], {}

    view, quantities = Library.view, Library.quantities
