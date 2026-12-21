"""Learned update rule (writer) and learned reading rule (reader).

Writer: U_theta chooses what a verified success leaves in the store. It is a ridge action-value model: for each action,
predicted downstream utility (measured on DIFFERENT later tasks after forking the same state) from information that is
available at the moment of the update: the program found, how it was found, what is already stored, what earlier tasks
looked like, and how much structure the new program shares with earlier successes.

Reader: orders stored programs by predicted success per evaluation and stops reading when the best remaining candidate
is worth less than the base search. A logistic model on (hypothesis, task) features, trained from executed candidates.
Both are deliberately small; every input is a permitted observation (no ids, families or generator metadata).
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from . import templates as T
from .learner import SUCCESS_ACTIONS, n_ops, useful_fragments

W_NAMES = ("bias", "ops", "slots", "color_slots", "dir_slots", "log_evals", "from_template", "from_macro", "template_known",
           "template_support", "tasks_sharing_fragment", "tasks_sharing_root_op", "near_any", "near_solved",
           "near_unsolved_recent", "store_size", "successes", "success_rate", "conflicts", "lgg_partner")


class Trace:
    """What the writer remembers about earlier tasks: features, outcome, and the ordered structure of solutions. It is
    never executed and never enters the search."""

    def __init__(self):
        self.F: list = []
        self.solved: list = []
        self.templates: Counter = Counter()
        self.frag: Counter = Counter()
        self.root: Counter = Counter()
        self.shape: Counter = Counter()

    def add(self, feats, e) -> None:
        self.F.append(np.asarray(feats))
        self.solved.append(e is not None)
        if e is not None:
            t = T.abstract(e)[0]
            self.templates[t] += 1
            for f in {t2 for t2, _ in useful_fragments(e, 99)}:
                self.frag[f] += 1
            self.root[e[0]] += 1
            for k in shape_keys(t):
                self.shape[k] += 1


def shape_keys(t) -> set:
    """Template with one non-grid argument blanked: equal keys mean the two programs differ in one typed part."""
    out = set()

    def go(e, path):
        for i, c in enumerate(e[1:], 1):
            if len(c) >= 1 and T.ret(c[0]) not in ("G",):
                out.add((path + (i,), blank(t, path + (i,))))
            go(c, path + (i,))

    def blank(e, path):
        if not path:
            return ("*",)
        i = path[0]
        return e[:i] + (blank(e[i], path[1:]),) + e[i + 1:]
    go(t, ())
    return out


def writer_features(S, tr: Trace, A, scale) -> np.ndarray:
    e, f = A.expr, A.feats
    t, _ = T.abstract(e)
    ss = T.slots(t)
    d = np.array([float((((g - f) * scale) ** 2).mean()) for g in tr.F]) if tr.F else np.array([])
    sol = np.array(tr.solved, dtype=bool)
    recent = np.arange(len(d)) >= len(d) - 40
    near = lambda m: math.exp(-float(d[m].min())) if m.any() else 0.0           # noqa: E731
    key = ("template", t)
    known = S.items[S.index[key]] if key in S.index else None
    fr = [t2 for t2, _ in useful_fragments(e, 99)]
    return np.array([
        1.0, n_ops(e), len(ss), sum(s[1] == "C" for s in ss), sum(s[1] == "D" for s in ss), math.log1p(A.evals) / 10,
        A.source == "template", A.source == "macro", known is not None, math.log1p(len(known.support)) if known else 0.0,
        math.log1p(max((tr.frag[x] for x in fr), default=0)), math.log1p(tr.root[e[0]]),
        near(np.ones(len(d), bool)) if len(d) else 0.0, near(sol) if len(d) else 0.0,
        float((np.exp(-d[~sol & recent])).sum()) / 5 if len(d) else 0.0, math.log1p(len(S)) / 5,
        math.log1p(int(sol.sum())) / 5, float(sol.mean()) if len(d) else 0.0, len(A.conflicts),
        math.log1p(max((tr.shape[k] for k in shape_keys(t)), default=0))], dtype=float)


class Writer:
    """argmax_a Q(phi, a), Q ridge per action on advantages over `ignore`. Ties go to the simplest action."""

    def __init__(self, actions=SUCCESS_ACTIONS, l2: float = 3.0):
        self.actions, self.l2 = tuple(actions), l2
        self.w: dict = {}
        self.mu = self.sd = None
        self.n = 0

    def fit(self, X: np.ndarray, R: np.ndarray):
        """X: (events, features); R: (events, actions) downstream utility of each action from the same fork."""
        X = np.asarray(X, float)
        R = np.asarray(R, float) - np.asarray(R, float)[:, [self.actions.index("ignore")]]
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.mu[0], self.sd[0] = 0.0, 1.0
        Z = (X - self.mu) / self.sd
        reg = self.l2 * np.eye(Z.shape[1])
        reg[0, 0] = 1e-6
        G = np.linalg.solve(Z.T @ Z + reg, Z.T)
        self.w = {a: G @ R[:, i] for i, a in enumerate(self.actions)}
        self.n = len(X)
        return self

    def q(self, phi) -> np.ndarray:
        z = (np.asarray(phi) - self.mu) / self.sd
        return np.array([float(z @ self.w[a]) for a in self.actions])

    def choose(self, phi) -> str:
        q = self.q(phi)
        return self.actions[int(np.argmax(q + 1e-9 * -np.arange(len(q))))]


class LearnedPolicy:
    """Plugs a Writer into StructureLearner; keeps its own trace of earlier tasks."""

    def __init__(self, writer: Writer, conflict: str = "keep"):
        self.writer, self.conflict = writer, conflict

    def on_success(self, S, A, ctx) -> str:
        return self.writer.choose(writer_features(S, ctx["trace"], A, ctx["scale"]))

    def on_conflict(self, S, h, A, ctx) -> str:
        return self.conflict


R_NAMES = ("bias", "nearness", "support", "hit_rate", "hits", "ops", "log_bindings", "slots", "typed_holes", "exact",
           "probation", "counterexamples")


def reader_features(h, d: float, n_bind: int) -> np.ndarray:
    return np.array([1.0, math.exp(-d), math.log1p(len(h.support)), h.hits / (h.tries + 2.0), math.log1p(h.hits),
                     n_ops(h.tree) / 3, math.log1p(n_bind) / 5, len(T.slots(h.tree)) / 3, float(bool(h.values)),
                     float(h.kind == "exact"), float(h.status == "probation"), math.log1p(len(h.counter))], dtype=float)


class Reader:
    """P(success | hypothesis, task) by regularised logistic regression; order = probability per expected evaluation."""

    def __init__(self, l2: float = 1.0):
        self.l2 = l2
        self.w = None
        self.stop_rate = 0.0                            # successes per evaluation of the base search (fitted)

    def fit(self, X, y, cost, base_rate: float, iters: int = 60):
        X, y = np.asarray(X, float), np.asarray(y, float)
        w = np.zeros(X.shape[1])
        R = self.l2 * np.eye(len(w))
        R[0, 0] = 1e-6
        for _ in range(iters):
            p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
            H = (X * (p * (1 - p) + 1e-6)[:, None]).T @ X + R
            step = np.linalg.solve(H, X.T @ (y - p) - R @ w)
            w += step
            if np.abs(step).max() < 1e-8:
                break
        self.w = w
        self.stop_rate = base_rate
        return self

    def rate(self, h, d: float, n_bind: int) -> float:
        p = 1 / (1 + math.exp(-float(np.clip(reader_features(h, d, n_bind) @ self.w, -30, 30))))
        return p / max(1.0, n_bind * max(1, n_ops(h.tree)) * 0.6)
