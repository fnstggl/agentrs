"""Trivial and reference provers (contract v4 5.7, 5.6 T1, 7.3) - evaluator-side, untrusted, kernel-checked.

Both work on **most-general derivations** (condensed-detachment style lifting): an item is a `|-` statement with
its cheapest known derivation, combined with others by unification, never by enumerating substitution instances.
Every Metamath proof tree of a statement S is an instance sigma(T) of a most-general tree T of the same shape with
cost(T) <= cost(sigma(T)), so enumerating most-general items by cost and matching S against them finds S's cheap
proofs without enumerating every instance (exact up to the dedup rule below).

* `Saturation(fd, beta)` - the **trivial prover** (contract 5.7) and matched-compute baseline: uniform-cost
  (breadth-first by kernel cost) saturation over items, deduplicated by canonical statement (variables renamed in
  first-occurrence order) keeping the cheapest derivation. `find(stmt)` returns the cheapest instance proof with
  cost <= beta, verified by the kernel; a theorem with such a proof is **trivial** at beta. Integer caps
  (`max_items`, `max_work` unification attempts) make it bounded; `complete` says whether a cap was hit.
* `derive(...)` / `reference_theorems(...)` - the **reference prover**: seeded forward random derivation (same item
  machinery) plus selection of non-trivial unconditional theorems, each verified by the kernel.

Cost bookkeeping is exact: an item stores its kernel cost and, per variable v, A_v (occurrences of v in the
non-float pushes of its proof) and F_v (float leaves of v); then for any substitution sigma
cost(sigma T) = cost(T) + sum_v A_v (|sigma v| - 1) + F_v (syn(sigma v) - 3). Tests compare it with the kernel.
Only unconditional statements are handled (conditional theorems come from the hand-written F0 corpus).
"""
from __future__ import annotations

import heapq

from .kernel import Budget, Foundation, Theorem, verify
from .logic import Grammar, Node, apply, match, node_theorem, resolve, rules_of, unify
from .rand import PH_DERIVE, PH_SELECT, Draws, hash4, STREAM_FORMAL
from .registry import RegistryView


class _Stop(Exception):
    pass


class Item:
    __slots__ = ("rule", "stmt", "key", "cost", "A", "F", "dv", "vars", "phi", "prem", "idx")

    def __init__(self, rule, stmt, key, cost, A, F, dv, vars_, phi, prem):
        self.rule, self.stmt, self.key, self.cost, self.A, self.F = rule, stmt, key, cost, A, F
        self.dv, self.vars, self.phi, self.prem, self.idx = dv, vars_, phi, prem, -1


def _print_vars(g: Grammar, t, out: list) -> list:
    """Variables in printed (left-to-right) order of first occurrence."""
    if isinstance(t, tuple):
        r = g.by_label[t[0]]
        m = dict(zip(r.args, t[1:]))
        for s in r.pattern:
            if s in m:
                _print_vars(g, m[s], out)
    elif t not in out:
        out.append(t)
    return out


def _all_vars(t, out: list) -> list:
    if isinstance(t, tuple):
        for c in t[1:]:
            _all_vars(c, out)
    elif t not in out:
        out.append(t)
    return out


def inst_cost(g: Grammar, it: Item, sigma: dict):
    """(cost, A, F) of the item's derivation under sigma (variables not in sigma are kept)."""
    cost, A, F = it.cost, {}, {}
    for v in it.vars:
        n, syn, occ, inner = g.info(sigma.get(v, v))
        a, f = it.A.get(v, 0), it.F.get(v, 0)
        cost += a * (n - 1) + f * (syn - 3)
        for w, k in occ.items():
            A[w] = A.get(w, 0) + a * k
            F[w] = F.get(w, 0) + f * k
        for w, k in inner.items():
            A[w] = A.get(w, 0) + f * k
    return cost, A, F


def materialize(it: Item, sigma: dict) -> Node:
    sub = tuple((v, apply(t, sigma)) for v, t in zip(it.rule.vars, it.phi))
    prem = tuple(materialize(p, {pv: apply(t, sigma) for pv, t in psi.items()}) for p, psi in it.prem)
    return Node(it.rule.label, sub, prem, apply(it.stmt, sigma))


class _Engine:
    """Shared item machinery: rules, combination by unification, canonical naming, index."""

    def __init__(self, fd: Foundation, registry=None, grammar=None):
        self.fd = fd
        self.g = grammar or Grammar(fd)
        self.registry = registry if registry is not None else RegistryView(fd.hash, ())
        self.rules = rules_of(self.g, registry)
        self.rule_by_label = {r.label: r for r in self.rules}
        self.items: list = []
        self.seen: dict = {}
        self.index: dict = {}          # root label -> {first-child root or '*': [item idx]}
        self.work = 0
        self._isort: list = []

    # -- fresh variables
    def _fresh(self, names) -> dict:
        m = {}
        for v in names:
            m[v] = len(self._isort)
            self._isort.append(self.fd.sort[v])
        return m

    def _combine(self, rule, rfresh, theta, prem):
        """New item from rule (variables renamed by rfresh) under mgu theta with premises [(item, ren)]."""
        g = self.g
        body = resolve(apply(rule.concl, rfresh), theta)
        naming, used = {}, {}
        for x in _print_vars(g, body, []):
            s = self._isort[x]
            k = used.get(s, 0)
            pool = g.vars_of[s]
            if k >= len(pool):
                return None
            naming[x] = pool[k]
            used[s] = k + 1
        phi = [resolve(rfresh[v], theta) for v in rule.vars]
        psis = [{v: resolve(ren[v], theta) for v in it.vars} for (it, ren) in prem]
        extra = []
        for t in phi + [t for ps in psis for t in ps.values()]:
            for x in _all_vars(t, []):
                if x not in naming and x not in extra:
                    extra.append(x)
        for x in extra:                 # dummies: unused names of the sort, then merged into the last one
            s = self._isort[x]
            pool = g.vars_of[s]
            k = used.get(s, 0)
            naming[x] = pool[min(k, len(pool) - 1)]
            used[s] = k + 1
        body = apply(body, naming)
        phi = tuple(apply(t, naming) for t in phi)
        psis = [{v: apply(t, naming) for v, t in ps.items()} for ps in psis]
        vi = self.fd.var_index
        dv = set()
        pm = dict(zip(rule.vars, phi))
        pairs = [(_all_vars(pm[x], []), _all_vars(pm[y], [])) for (x, y) in rule.dv]
        for (it, _r), ps in zip(prem, psis):
            pairs += [(_all_vars(ps[a], []), _all_vars(ps[b], [])) for (a, b) in it.dv]
        for xs, ys in pairs:
            for a in xs:
                for b in ys:
                    if a == b:
                        return None
                    dv.add((a, b) if vi[a] < vi[b] else (b, a))
        key = g.ser(body)
        cost, A, F = 2 + len(key), {}, {}
        for t in phi:
            n, syn, occ, inner = g.info(t)
            cost += syn
            for w, k in occ.items():
                F[w] = F.get(w, 0) + k
            for w, k in inner.items():
                A[w] = A.get(w, 0) + k
        for (it, _r), ps in zip(prem, psis):
            c, a, f = inst_cost(g, it, ps)
            cost += c
            for w, k in a.items():
                A[w] = A.get(w, 0) + k
            for w, k in f.items():
                F[w] = F.get(w, 0) + k
        for w, k in g.info(body)[2].items():
            A[w] = A.get(w, 0) + k
        names = sorted(set(F), key=vi.__getitem__)
        return Item(rule, body, key, cost, A, F, frozenset(dv), tuple(names), phi,
                    tuple((it, ps) for (it, _r), ps in zip(prem, psis)))

    def _axiom_items(self):
        out = []
        for r in self.rules:
            if not r.hyps:
                self._isort = []
                it = self._combine(r, self._fresh(r.vars), {}, [])
                if it is not None:
                    out.append(it)
        return out

    def _add(self, it: Item):
        it.idx = len(self.items)
        self.items.append(it)
        self.seen[it.key] = it.idx
        root = it.stmt[0] if isinstance(it.stmt, tuple) else "*"
        c = it.stmt[1] if isinstance(it.stmt, tuple) and len(it.stmt) > 1 else None
        sub = c[0] if isinstance(c, tuple) else "*"
        self.index.setdefault(root, {}).setdefault(sub, []).append(it.idx)

    def _candidates(self, pat, theta) -> list:
        """Item indices (ascending) whose statement may unify with pat under theta."""
        p = walk_top(pat, theta)
        if not isinstance(p, tuple):
            return list(range(len(self.items)))
        lists = []
        by = self.index.get(p[0], {})
        if "*" in self.index:
            lists.append(self.index["*"].get("*", []))
        c = walk_top(p[1], theta) if len(p) > 1 else None
        if isinstance(c, tuple):
            lists += [by.get(c[0], []), by.get("*", [])]
        else:
            lists += list(by.values())
        out = sorted(set(i for lst in lists for i in lst))
        return out


def walk_top(t, s):
    while not isinstance(t, tuple) and t in s:
        t = s[t]
    return t


class Saturation(_Engine):
    """The trivial prover: all most-general items with derivation cost <= beta, cheapest first."""

    def __init__(self, fd: Foundation, beta: int, registry=None, max_items: int = 20000,
                 max_work: int = 3_000_000, grammar=None):
        super().__init__(fd, registry, grammar)
        self.beta, self.max_items, self.max_work = int(beta), int(max_items), int(max_work)
        self.complete = True
        self._heap: list = []
        self._seq = 0
        for it in self._axiom_items():
            self._push(it)
        try:
            self._run()
        except _Stop:
            self.complete = False

    def _push(self, it):
        if it.cost <= self.beta and it.key not in self.seen:
            heapq.heappush(self._heap, (it.cost, it.key, self._seq, it))
            self._seq += 1

    def _run(self):
        multi = [r for r in self.rules if r.hyps]
        while self._heap:
            _c, key, _s, it = heapq.heappop(self._heap)
            if key in self.seen:
                continue
            if len(self.items) >= self.max_items:
                raise _Stop()
            self._add(it)
            for r in multi:
                for i in range(len(r.hyps)):
                    self._combos(r, i, it)

    def _combos(self, r, i, new):
        # Lower bound on the result's cost: premise costs (instances never cost less) + one float leaf per rule
        # variable + the rule push. Items are finalized in cost order, so candidate lists (ascending index) are
        # ascending in cost and the scan can stop at the first one over the bound.
        base = 3 * len(r.vars) + 2 + len(self.g.ser(r.concl))
        if new.cost + base > self.beta:
            return
        self._isort = []
        rf = self._fresh(r.vars)
        hyps = [apply(h, rf) for h in r.hyps]
        ren = self._fresh(new.vars)
        theta: dict = {}
        self.work += 1
        if not unify(hyps[i], apply(new.stmt, ren), theta):
            return
        order = [j for j in range(len(hyps)) if j != i]
        chosen = {i: (new, ren)}

        def rec(k, th, lb):
            if self.work > self.max_work:
                raise _Stop()
            if k == len(order):
                it = self._combine(r, rf, th, [chosen[j] for j in range(len(hyps))])
                if it is not None:
                    self._push(it)
                return
            j = order[k]
            limit = new.idx if j < i else new.idx + 1
            for idx in self._candidates(hyps[j], th):
                cand = self.items[idx]
                if idx >= limit or lb + cand.cost > self.beta:
                    break
                rn = self._fresh(cand.vars)
                t2 = dict(th)
                self.work += 1
                if unify(hyps[j], apply(cand.stmt, rn), t2):
                    chosen[j] = (cand, rn)
                    rec(k + 1, t2, lb + cand.cost)
        rec(0, theta, new.cost + base)

    def matches(self, stmt):
        """[(instance cost, item idx, sigma)] for items with an instance equal to stmt, cheapest first."""
        body = self.g.parse_stmt(tuple(stmt))
        if body is None:
            return []
        out = []
        for idx in self._candidates(body, {}):
            it = self.items[idx]
            s: dict = {}
            if match(it.stmt, body, s):
                out.append((inst_cost(self.g, it, s)[0], idx, s))
        out.sort(key=lambda x: (x[0], x[1]))
        return out

    def find(self, stmt, dv=None, beta=None):
        """Cheapest kernel-verified instance proof of stmt with cost <= beta: (steps, Theorem) or None.
        dv: the target's $d set (None = any)."""
        beta = self.beta if beta is None else int(beta)
        for cost, idx, s in self.matches(stmt):
            if cost > beta:
                break
            thm = node_theorem(self.g, self.rule_by_label, materialize(self.items[idx], s))
            if dv is not None and not set(thm.dv) <= set(dv):
                continue
            v = verify(self.fd, self.registry, thm, Budget(steps=beta))
            if v.accepted:
                return v.steps, thm
        return None

    def is_trivial(self, stmt, dv=None) -> bool:
        return self.find(stmt, dv) is not None


def derive(fd: Foundation, seed: int, n_steps: int, cost_cap: int, registry=None, grammar=None,
           tries: int = 8):
    """Reference prover, forward phase: seeded random most-general derivation. Returns the engine (items)."""
    e = _Engine(fd, registry, grammar)
    for it in e._axiom_items():
        if it.key not in e.seen:
            e._add(it)
    multi = [r for r in e.rules if r.hyps]
    if not multi:
        return e
    d = Draws(seed, PH_DERIVE)
    for _t in range(n_steps):
        r = multi[d.below(len(multi))]
        e._isort = []
        rf = e._fresh(r.vars)
        hyps = [apply(h, rf) for h in r.hyps]
        th: dict = {}
        chosen = []
        for h in hyps:
            cands = e._candidates(h, th)
            if not cands:
                break
            got = None
            for _k in range(tries):
                # half the draws from the newest quarter (deeper items), half uniform
                if d.below(2) == 0:
                    lo = (3 * len(cands)) // 4
                    idx = cands[lo + d.below(len(cands) - lo)]
                else:
                    idx = cands[d.below(len(cands))]
                cand = e.items[idx]
                rn = e._fresh(cand.vars)
                t2 = dict(th)
                e.work += 1
                if unify(h, apply(cand.stmt, rn), t2):
                    got = (cand, rn, t2)
                    break
            if got is None:
                break
            chosen.append((got[0], got[1]))
            th = got[2]
        if len(chosen) != len(hyps):
            continue
        it = e._combine(r, rf, th, chosen)
        if it is not None and it.cost <= cost_cap and it.key not in e.seen:
            e._add(it)
    return e


def reference_theorems(fd: Foundation, seed: int, k: int, beta_triv: int, n_steps: int = 600,
                       cost_cap: int = 6000, sat: Saturation = None, registry=None):
    """Up to k kernel-verified unconditional theorems from derive(), each with derivation cost > beta_triv and
    not trivial at beta_triv (no instance of a trivial-saturation item within beta_triv). Deterministic in seed.
    Returns [(Theorem, steps)] ordered by selection."""
    sat = sat or Saturation(fd, beta_triv, registry)
    e = derive(fd, seed, n_steps, cost_cap, registry, sat.g)
    reg = registry if registry is not None else RegistryView(fd.hash, ())
    order = sorted(e.items, key=lambda it: (hash4(seed, PH_SELECT, STREAM_FORMAL, it.idx), it.idx))
    out = []
    for it in order:
        if len(out) >= k:
            break
        if it.cost <= beta_triv or not it.rule.hyps:
            continue
        thm = node_theorem(e.g, e.rule_by_label, materialize(it, {}))
        if sat.find(thm.stmt) is not None:
            continue
        v = verify(fd, reg, thm, Budget())
        if v.accepted:
            out.append((thm, v.steps))
    return out
