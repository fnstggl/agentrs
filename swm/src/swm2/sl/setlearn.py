"""The learner of ops.py on tasks that are sets (integers, logic circuits). What it stores, builds, retries and revises is inherited unchanged.

What differs is the task: one set of objects, some labelled for the learner (`fit`), some revealed as practice feedback after the answer (`fb`), some hidden
and only scored (`hid`). A query shows many labels, so every learner, the one without memory included, may also build a rule from the
query's own visible labels when search fails. An answer counts as solved if it holds on the feedback labels, as right if it holds on the hidden ones.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .goals import Goal
from .ops import OpsLearner, Out, grow


@dataclass
class SetCase:
    uid: str
    feats: np.ndarray
    goals: list                                  # one Goal; pos / neg are the visible labels
    alt: list                                    # one list: the visible labels, the feedback labels
    demo_in: list
    pairs: list


def make_case(uid: str, on: int, fit: int, fb: int, feats) -> SetCase:
    return SetCase(uid, np.asarray(feats, dtype=float), [Goal("set", "set", None, [on & fit], [fit & ~on])], [[(on & fit, fit & ~on), (on & fb, fb & ~on)]], [None], [(None, None)] * 2)


def ok(v: int, lab) -> bool:
    return not v & lab[1] and not lab[0] & ~v


def _sample(s: int, k: int, rng) -> int:
    """At most k random members of a set."""
    n = bin(s).count("1")
    if n <= k:
        return s
    b = np.unpackbits(np.frombuffer(s.to_bytes(s.bit_length() // 8 + 1, "little"), dtype=np.uint8), bitorder="little")
    m = np.flatnonzero(b)
    out = np.zeros(len(b), dtype=np.uint8)
    out[m[rng.permutation(n)[:k]]] = 1
    return int.from_bytes(np.packbits(out, bitorder="little").tobytes(), "little")


class SetLearner(OpsLearner):
    def __init__(self, domain, shape=(6, 6), labels: int = 192, rounds: int = 4, query_build: bool = True, plain_first: bool = False, **kw):
        super().__init__(domain=domain, **kw)
        self.shape, self.labels, self.rounds, self.query_build = shape, labels, rounds, query_build
        self.plain_first = plain_first           # build from the query without memory first; use own rules only if that fails
        self.query_evals = 0

    def _construct(self, P: int, Q: int, feats, plain: bool = False):
        """A rule that separates P (must) from Q (must not): grown on a sample of the labels, which is extended by the mistakes found on the rest.
        plain = as the learner without memory would do it."""
        R, names, V, pool = self.R, {} if plain else self.names, self.R.View(), []
        W = {n: v for n, v in R.costs({**R.INNATE} if plain else self.weights(feats), names).items() if n not in ("and", "or", "not")}
        n, _ = R.search([V], W, names, self.pool, lambda e, v, ev: pool.append((e, v, len(R.symbols(e)))))
        rng = np.random.default_rng([13, bin(P).count("1"), bin(Q).count("1")])
        p, q = _sample(P, self.labels, rng), _sample(Q, self.labels, rng)
        for _ in range(self.rounds):
            e = grow([p], [q], pool, *self.shape)
            if e is None:
                return None, n
            v = R.value(e, V, names)
            miss, extra = P & ~v, Q & v
            if not miss and not extra:
                return e, n
            p, q = p | _sample(miss, self.labels // 4, rng), q | _sample(extra, self.labels // 4, rng)
        return None, n

    def solve(self, c: SetCase, budget: int) -> Out:
        A, R, names, V = Out(evals=budget), self.R, self.names, self.R.View()
        g, fit, fb = c.goals[0], c.alt[0][0], c.alt[0][1]
        self.value_, self.built_at_query = None, False

        def hit(e, vals, ev) -> bool:
            if not ok(vals[0], fit):
                return False
            A.checks += 1
            if ok(vals[0], fb):
                A.solved, A.evals, A.expr, A.goal, self.value_ = True, ev, e, g, vals[0]
            return A.solved
        R.search([V], R.costs(self.weights(c.feats), names), names, budget, hit)
        for plain in (True, False) if self.plain_first and self.mem else (False,):
            if A.solved or not self.query_build:
                break
            e, n = self._construct(*fit, c.feats, plain)
            A.evals += n
            self.query_evals += n
            if e is not None:
                A.checks += 1
                v = R.value(e, V, names)
                if ok(v, fb):
                    A.solved, A.expr, A.goal, self.value_, self.built_at_query = True, e, g, v, True
        return A

    def _build(self, c: SetCase) -> dict:
        """After the answer: visible labels plus half of the feedback labels; adopted only if the rule holds on the other half."""
        (p, q), (a, b) = c.alt[0]
        if self.permute is not None:                                          # control: the same numbers of labels on random objects
            p, q, a, b = self._shuffled(p, q, a, b)
        half = self._half(a | b)
        e, n = self._construct(p | a & half, q | b & half, c.feats)
        self.build_evals += n
        if e is None or not ok(self.R.value(e, self.R.View(), self.names), (a & ~half, b & ~half)):
            return {}
        return self._adopt(e, c, "built", ("set", [(None, (p | a, q | b))]))

    @staticmethod
    def _half(s: int) -> int:
        return _sample(s, bin(s).count("1") // 2, np.random.default_rng([14, bin(s).count("1")]))

    def _shuffled(self, p, q, a, b):
        rng, pc = np.random.default_rng([15, len(self.F)]), lambda s: bin(s).count("1")
        f, h = p | q, a | b
        x, y = _sample(f, pc(p), rng), _sample(h, pc(a), rng)
        return x, f & ~x, y, h & ~y
