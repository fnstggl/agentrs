"""Continual structure learner: solve with the current store, then apply an update action to the store.

    S_next = update(S, observed task, attempt, permitted feedback)

The update menu is explicit so that a writer (fixed or learned, cycle 4) chooses what survives into the next task:

  after a verified success    ignore | exact | template | template+fragments | fragments
  after a refuted hypothesis  keep | specialize | retire

Feature scaling is fitted on tasks observed so far only (identity with fewer than two).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import templates as T
from .context import EdgeCounts, edges
from .solver import Attempt, Solver, SolverConfig
from .store import Store, color_roles
from ..ng import prior as PR
from ..ws.dsl import PRIMS
from ..ws.program import LIT, names
from ..ws.recognition import counts_of

SUCCESS_ACTIONS = ("ignore", "exact", "template", "fragments", "template+fragments", "generalize")
CONFLICT_ACTIONS = ("keep", "specialize", "retire")


def n_ops(e) -> int:
    """Concrete operations with arguments (constants, slots and the hole do not count)."""
    return sum(1 for n in names(e) if n[0] != "?" and n != "x" and T.slot_type(n) is None) if len(e) > 1 else 0


def useful_fragments(e, max_n: int = 6) -> list:
    """Ordered parts worth storing: at least two concrete operations, smaller than the whole program, distinct."""
    out, seen = [], set()
    for ctx, inner in T.fragments(e):
        t, b = T.abstract(ctx)
        if t in seen or n_ops(t) < 2:
            continue
        seen.add(t)
        out.append((t, b))
    out.sort(key=lambda tb: -n_ops(tb[0]))
    return out[:max_n]


@dataclass
class Policy:
    """A fixed writer: the same action whenever the situation arises."""
    success: str = "template"
    conflict: str = "keep"

    def on_success(self, S: Store, A: Attempt, ctx: dict) -> str:
        return self.success

    def on_conflict(self, S: Store, h, A: Attempt, ctx: dict) -> str:
        return self.conflict


def apply_success(S: Store, action: str, e, uid: str, feats, roles: dict, prov: dict, types: dict | None = None) -> list:
    """Write a verified program. Returns the touched entries."""
    out = []
    if action == "ignore":
        return out
    if action == "exact":
        out.append(S.add("exact", e, {}, uid, feats, roles, prov))
    if action in ("template", "template+fragments", "generalize"):
        t, b = T.abstract(e)
        h = S.add("template", t, b, uid, feats, roles, prov)
        out.append(h)
        if action == "generalize":
            out += S.generalize(h, uid, feats, types or {n: p.ret for n, p in PRIMS.items()})
    if action in ("fragments", "template+fragments"):
        for t, b in useful_fragments(e):
            out.append(S.add("fragment", t, b, uid, feats, roles, prov))
    return out


def apply_conflict(S: Store, action: str, h, uid: str, feats) -> None:
    S.conflict(h, uid, feats)
    if action == "specialize":
        if not S.specialize(h) and len(h.counter) > 2 * len(h.support):
            S.retire(h, "refuted more often than supported and inseparable")
    elif action == "retire":
        S.retire(h, "refuted")


class StructureLearner:
    def __init__(self, solver_cfg: SolverConfig | None = None, policy=None, slow=None, count_read: bool = False,
                 lang=None, edge_read: str | None = None):
        self.store = Store()
        self.solver = Solver(solver_cfg, self.store, slow, None, lang)
        self.policy = policy or Policy()
        self.F: list = []                               # features of every observed task (solved or not)
        self.progs: list = []                           # (feats, counts) of verified programs, for the count reader
        self.count_read = count_read
        self.n = 0
        self.trace = None                               # writer's memory of earlier tasks (policy.Trace), optional
        self.types = {n: p.ret for n, p in (lang().prims if lang is not None else PRIMS).items()}
        self.edge_read, self.edge_mem, self._pool = edge_read, [], {}        # "true" | "broken" (control) | None
        self.rule = None                                # learned or tuned reading rule (cycle 8), see set_rule
        if count_read:
            self.solver.evidence = self._counts
        if edge_read:
            self.solver.edges = self._edges

    def set_rule(self, theta: dict | None) -> None:
        """theta: log kernel width lt, log trust in the prior la (counts) and le (edges), log forgetting rate lr, optional log
        feature weights s. None restores the hand-set rule."""
        self.rule = theta
        self.solver.count_a = 2.0 if theta is None else float(np.exp(theta["la"]))
        self.solver.edge_a = 1.0 if theta is None else float(np.exp(theta["le"]))

    def _weights(self, f, mem) -> np.ndarray:
        """How much each remembered program (features first) counts for a task with features f."""
        th = self.rule or {"lt": np.log(0.25), "lr": -np.inf}
        X = ((np.array([m[0] for m in mem]) - f) * self.scale()) ** 2
        if th.get("s") is not None:
            X = X * np.exp(th["s"])
        return np.exp(-X.mean(1) / np.exp(th["lt"]) - np.exp(th["lr"]) * np.arange(len(mem))[::-1])

    def _counts(self, f):
        """Phase 7's reading rule (operation counts, kernel tau 0.25) over this learner's own verified programs."""
        if not self.progs:
            return None
        ev: dict = {}
        for w, (_, c) in zip(self._weights(f, self.progs).tolist(), self.progs):
            for n, k in c.items():
                ev[n] = ev.get(n, 0.0) + w * k
        return ev

    def _edges(self, f):
        """The same reading rule over the relations (parent operation, argument position, child) of the same programs."""
        ev = EdgeCounts()
        if self.edge_mem:
            for w, (_, es) in zip(self._weights(f, self.edge_mem).tolist(), self.edge_mem):
                ev.add(es, w)
        return ev

    def _remember_edges(self, f, e) -> None:
        es = list(edges(e))
        if self.edge_read == "broken":                  # control: every operation keeps its count but gets the place of another one
            rng = np.random.default_rng([11, len(self.edge_mem)])
            typ = lambda n: "G" if n == "x" else "C" if n == LIT else self.types[n]
            for ctx, n in es:
                self._pool.setdefault(typ(n), []).append(ctx)
            es = [(self._pool[typ(n)][int(rng.integers(len(self._pool[typ(n)])))], n) for _, n in es]
        self.edge_mem.append((f, es))

    def scale(self) -> np.ndarray:
        d = 51 if not self.F else len(self.F[0])
        if len(self.F) < 2:
            return np.ones(d)
        sd = np.array(self.F).std(0)
        return np.where(sd > 1e-3, 1.0 / np.maximum(sd, 1e-3), 0.0)

    def solve(self, task, budget: int, verify: bool = False) -> Attempt:
        self.solver.store = self.store
        self.solver.scale = self.scale()
        return self.solver.solve(task, budget, verify)

    def observe(self, task, A: Attempt, ctx: dict | None = None) -> dict:
        """Update after one practice task. Only the demonstrations and the alternative supports were used."""
        S, ctx = self.store, dict(ctx or {})
        if self.trace is not None:
            ctx.update(trace=self.trace, scale=self.scale())
        S.clock += 1
        self.n += 1
        self.F.append(A.feats)
        uid = task.uid
        done = {"success": None, "conflict": []}
        for hid in A.tried:
            S.items[hid].tries += 1
        for hid, _ in A.conflicts:
            h = S.items[hid]
            act = self.policy.on_conflict(S, h, A, ctx)
            apply_conflict(S, act, h, uid, A.feats)
            done["conflict"].append((hid, act))
        if A.verified:
            if A.hid is not None:
                h = S.items[A.hid]
                h.hits += 1
                S.relax(h, A.feats)
                if h.values and uid not in h.support:          # a typed-hole parent worked on a task it was not built from
                    h.support.append(uid)
                    h.feats.append(np.asarray(A.feats))
                    if h.status == "probation" and uid not in h.proposers:
                        h.status = "active"
                        S.note("promote", h, uid=uid, how="solved an independent task")
            act = self.policy.on_success(S, A, ctx)
            apply_success(S, act, A.expr, uid, A.feats, color_roles(task), {"source": A.source, "evals": A.evals},
                          self.types)
            done["success"] = act
            if self.count_read:
                self.progs.append((A.feats, {n: k for n, k in counts_of(names(A.expr)).items() if n[1:2] != ":"}))   # no layout constants
            if self.edge_read:
                self._remember_edges(A.feats, A.expr)
        if self.trace is not None:
            self.trace.add(A.feats, A.expr if A.verified else None)
        return done
