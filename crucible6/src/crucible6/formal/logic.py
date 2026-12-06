"""Evaluator-side term machinery for crucible6.formal (NOT part of the trusted kernel).

* `Grammar`: parses expressions with a foundation's syntax axioms (`$a` with a non-`|-` typecode and no
  hypotheses) into trees, prints trees back, builds syntax proofs and their exact kernel costs.
  A tree is a variable (a foundation variable name, or an int for a temporary variable) or a tuple
  `(syntax_label, child_1, ..., child_n)` with the children in the syntax axiom's mandatory-`$f` order.
* typed first-order unification and one-way matching over trees;
* `Rule`: a `|-` axiom or registry theorem viewed as an inference rule over statement-body trees;
* `Node`: a concrete derivation; `node_proof` turns it into a kernel proof (label sequence), `node_dv` into the
  `$d` pairs it needs, `node_theorem` into a submission.

Every proof produced from this module is checked by `kernel.verify`; a bug here can only cost completeness.
Statement bodies (what follows `|-`) are parsed with typecode `wff` (both F0 and the generated foundations have it).
"""
from __future__ import annotations

from dataclasses import dataclass

from .kernel import HYP, PROVABLE, THM, Foundation, Theorem

BODY_TC = "wff"


@dataclass(frozen=True)
class Syntax:
    label: str
    tc: str
    pattern: tuple
    args: tuple          # pattern variables in mandatory $f order (the tree's child order)
    argsorts: tuple


class Grammar:
    def __init__(self, fd: Foundation):
        self.fd = fd
        self.rules: dict = {}
        self.by_label: dict = {}
        for ax in fd.axioms:
            if ax.stmt[0] == PROVABLE or ax.ehyps:
                continue
            fr = fd.labels[ax.label][1]
            args = tuple(v for (_tc, v) in fr.floats)
            if any(ax.stmt[1:].count(v) != 1 for v in args):
                raise ValueError(f"syntax axiom {ax.label}: each variable must occur exactly once")
            syn = Syntax(ax.label, ax.stmt[0], ax.stmt[1:], args, tuple(fd.sort[v] for v in args))
            self.rules.setdefault(syn.tc, []).append(syn)
            self.by_label[ax.label] = syn
        self.float_label = {v: lab for (lab, _tc, v) in fd.floats}
        self.vars_of = {}
        for (_l, tc, v) in fd.floats:
            self.vars_of.setdefault(tc, []).append(v)
        self._ser: dict = {}
        self._info: dict = {}

    # ---- parsing and printing
    def parse(self, tc: str, toks):
        toks, sort, memo = tuple(toks), self.fd.sort, {}

        def span(t, i, j):
            key = (t, i, j)
            if key in memo:
                return memo[key]
            memo[key] = None
            res = None
            if j == i + 1 and sort.get(toks[i]) == t:
                res = toks[i]
            else:
                for r in self.rules.get(t, ()):
                    b = _m(r.pattern, 0, i, j, {})
                    if b is not None:
                        res = (r.label,) + tuple(b[v] for v in r.args)
                        break
            memo[key] = res
            return res

        def _m(pat, k, pos, j, b):
            if k == len(pat):
                return b if pos == j else None
            s = pat[k]
            if s not in sort:
                return _m(pat, k + 1, pos + 1, j, b) if pos < j and toks[pos] == s else None
            for end in range(pos + 1, j - (len(pat) - k - 1) + 1):
                sub = span(sort[s], pos, end)
                if sub is not None:
                    got = _m(pat, k + 1, end, j, dict(b, **{s: sub}))
                    if got is not None:
                        return got
            return None

        return span(tc, 0, len(toks)) if toks else None

    def parse_stmt(self, stmt):
        """`|- body` -> body tree (or None)."""
        if len(stmt) < 2 or stmt[0] != PROVABLE:
            return None
        return self.parse(BODY_TC, stmt[1:])

    def ser(self, t) -> tuple:
        if not isinstance(t, tuple):
            return (t,)
        got = self._ser.get(t)
        if got is None:
            r = self.by_label[t[0]]
            m = dict(zip(r.args, t[1:]))
            out = []
            for s in r.pattern:
                out.extend(self.ser(m[s]) if s in m else (s,))
            got = self._ser[t] = tuple(out)
        return got

    def stmt(self, body) -> tuple:
        return (PROVABLE,) + self.ser(body)

    def sort_of(self, t, isort=None):
        if isinstance(t, tuple):
            return self.by_label[t[0]].tc
        return self.fd.sort[t] if isinstance(t, str) else isort[t]

    # ---- syntax proofs and costs
    def syn_proof(self, t, out: list) -> list:
        if isinstance(t, tuple):
            for c in t[1:]:
                self.syn_proof(c, out)
            out.append(t[0])
        else:
            out.append(self.float_label[t])
        return out

    def info(self, t):
        """(len of printed body, kernel cost of its syntax proof, occurrences {var: n}, internal-node occurrences
        {var: n}). For a variable: (1, 3, {v: 1}, {})."""
        if not isinstance(t, tuple):
            return 1, 3, {t: 1}, {}
        got = self._info.get(t)
        if got is None:
            r = self.by_label[t[0]]
            n, cost, occ, inner = len(r.pattern) - len(r.args), 0, {}, {}
            for c in t[1:]:
                cn, cc, co, ci = self.info(c)
                n += cn
                cost += cc
                for v, k in co.items():
                    occ[v] = occ.get(v, 0) + k
                for v, k in ci.items():
                    inner[v] = inner.get(v, 0) + k
            for v, k in occ.items():
                inner[v] = inner.get(v, 0) + k
            got = self._info[t] = (n, cost + 2 + n, occ, inner)
        return got


# ---- trees, unification, matching
def tree_vars(t, out: list) -> list:
    """Variables of a tree, each once, in child order (not necessarily print order)."""
    if isinstance(t, tuple):
        for c in t[1:]:
            tree_vars(c, out)
    elif t not in out:
        out.append(t)
    return out


def walk(t, s):
    while not isinstance(t, tuple) and t in s:
        t = s[t]
    return t


def _occurs(v, t, s) -> bool:
    t = walk(t, s)
    if not isinstance(t, tuple):
        return t == v
    return any(_occurs(v, c, s) for c in t[1:])


def unify(a, b, s: dict) -> bool:
    """Robinson unification with occurs check; extends s in place (callers copy s to backtrack)."""
    todo = [(a, b)]
    while todo:
        x, y = todo.pop()
        x, y = walk(x, s), walk(y, s)
        if x is y or x == y:
            continue
        if not isinstance(x, tuple):
            if _occurs(x, y, s):
                return False
            s[x] = y
        elif not isinstance(y, tuple):
            if _occurs(y, x, s):
                return False
            s[y] = x
        elif x[0] != y[0] or len(x) != len(y):
            return False
        else:
            todo.extend(zip(x[1:], y[1:]))
    return True


def resolve(t, s):
    t = walk(t, s)
    if not isinstance(t, tuple):
        return t
    return (t[0],) + tuple(resolve(c, s) for c in t[1:])


def apply(t, m: dict):
    """One-pass substitution (no chasing): variables in m are replaced, others kept."""
    if not isinstance(t, tuple):
        return m.get(t, t)
    return (t[0],) + tuple(apply(c, m) for c in t[1:])


def match(pat, t, s: dict) -> bool:
    """One-way matching: variables of pat bind to subtrees of t; t's variables are rigid."""
    if not isinstance(pat, tuple):
        if pat in s:
            return s[pat] == t
        s[pat] = t
        return True
    if not isinstance(t, tuple) or pat[0] != t[0] or len(pat) != len(t):
        return False
    return all(match(p, c, s) for p, c in zip(pat[1:], t[1:]))


# ---- rules and derivations
@dataclass(frozen=True)
class Rule:
    label: str
    hyps: tuple          # body trees of the essential hypotheses
    concl: tuple         # body tree of the conclusion
    vars: tuple          # mandatory variables in $f order
    dv: tuple            # mandatory $d pairs


def rules_of(g: Grammar, registry=None) -> list:
    """|- axioms of the foundation, then registry theorems (as thm.k), whose statements parse as bodies."""
    fd, out = g.fd, []
    cands = [(ax.label, fd.labels[ax.label][1]) for ax in fd.axioms if ax.stmt[0] == PROVABLE]
    if registry is not None:
        from .kernel import _frame
        for e in registry.entries:
            cands.append((f"{THM}{e.index}", _frame(fd.var_index, fd.floats, f"{THM}{e.index}", tuple(e.ehyps),
                                                   tuple(e.dv), tuple(e.stmt))))
    for lab, fr in cands:
        hyps = tuple(g.parse_stmt(h) for h in fr.ehyps)
        concl = g.parse_stmt(fr.stmt)
        if concl is None or any(h is None for h in hyps):
            continue
        out.append(Rule(lab, hyps, concl, tuple(v for (_tc, v) in fr.floats), fr.dv))
    return out


@dataclass(frozen=True)
class Node:
    """A concrete derivation step: rule `label` with substitution `sub` ((var, tree) in rule.vars order) applied
    to premise derivations `prem`; `stmt` is the derived body. A hypothesis is Node("h.<i>", (), (), body)."""
    label: str
    sub: tuple
    prem: tuple
    stmt: object


def node_proof(g: Grammar, n: Node, out: list) -> list:
    if n.label.startswith(HYP):
        out.append(n.label)
        return out
    for (_v, t) in n.sub:
        g.syn_proof(t, out)
    for p in n.prem:
        node_proof(g, p, out)
    out.append(n.label)
    return out


def node_dv(g: Grammar, rules: dict, n: Node, out: set) -> set:
    """The $d pairs the kernel will check for this derivation (canonical (a, b), a before b)."""
    vi = g.fd.var_index
    if not n.label.startswith(HYP):
        sub = dict(n.sub)
        for (x, y) in rules[n.label].dv:
            for a in tree_vars(sub[x], []):
                for b in tree_vars(sub[y], []):
                    out.add((a, b) if vi[a] <= vi[b] else (b, a))
        for p in n.prem:
            node_dv(g, rules, p, out)
    return out


def node_theorem(g: Grammar, rules: dict, n: Node, ehyps=()) -> Theorem:
    """Submission for a derivation (ehyps: body trees of the theorem's own hypotheses, cited as h.<i>).
    The $d set is exactly the pairs the proof needs; a needed pair (a, a) cannot be stated, so it is dropped and
    the kernel rejects the proof as dv_violation."""
    vi = g.fd.var_index
    dv = tuple(sorted(node_dv(g, rules, n, set()), key=lambda p: (vi[p[0]], vi[p[1]])))
    return Theorem(g.fd.hash, g.stmt(n.stmt), tuple(g.stmt(h) for h in ehyps),
                   tuple(p for p in dv if p[0] != p[1]), tuple(node_proof(g, n, [])))


class Builder:
    """Write derivations by hand (the F0 corpus): `app(label, *premises, **sub)` infers the substitution for
    variables occurring in the rule's hypotheses from the premises and takes the others from `sub` (expression
    strings of the right sort)."""

    def __init__(self, fd: Foundation, registry=None):
        self.g = Grammar(fd)
        self.registry = registry
        self.refresh()

    def refresh(self):
        self.rules = {r.label: r for r in rules_of(self.g, self.registry)}

    def expr(self, tc: str, text: str):
        t = self.g.parse(tc, text.split())
        if t is None:
            raise ValueError(f"cannot parse {tc} {text!r}")
        return t

    def hyp(self, i: int, body: str) -> Node:
        return Node(f"{HYP}{i}", (), (), self.expr(BODY_TC, body))

    def app(self, label: str, *prem: Node, **sub) -> Node:
        r = self.rules[label]
        s: dict = {}
        if len(prem) != len(r.hyps):
            raise ValueError(f"{label}: {len(r.hyps)} premises expected")
        for h, p in zip(r.hyps, prem):
            if not match(h, p.stmt, s):
                raise ValueError(f"{label}: premise {self.g.ser(p.stmt)} does not match {self.g.ser(h)}")
        for v, text in sub.items():
            t = self.expr(self.g.fd.sort[v], text)
            if v in s and s[v] != t:
                raise ValueError(f"{label}: {v} given twice inconsistently")
            s[v] = t
        missing = [v for v in r.vars if v not in s]
        if missing:
            raise ValueError(f"{label}: no substitution for {missing}")
        return Node(label, tuple((v, s[v]) for v in r.vars), tuple(prem), apply(r.concl, s))
