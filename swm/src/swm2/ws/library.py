"""Library learning by compression of solved programs (a simplified DreamCoder/Stitch refactoring step).

Candidates are anti-unifications (least general generalisations) of pairs of sub-expressions taken from the
solutions of DIFFERENT tasks: shared structure stays concrete, differing sub-expressions become typed parameters
(the input grid `x` is always a parameter, so abstractions are closed functions). A candidate is scored by the
description-length reduction (in nodes) of the whole corpus when every match is rewritten as one call, minus the
size of its definition; it must be used by >= 2 different tasks. The best candidates are added greedily, the corpus
is rewritten after each, and new candidates may build on earlier abstractions.

Every abstraction keeps provenance (round, supporting tasks, uses, score). Versions are snapshots of the
abstraction list; `rollback(v)` restores one. Behavioural dedupe: a candidate whose type signature matches an
existing abstraction is compared on probe arguments (real grids + simple closed arguments); if it agrees on every
probe it is recorded as a probe-alias (with the agreement count) instead of being added — we never claim the two are
the same function, only that `n` probes did not separate them; if a probe separates them, the witness is recorded.
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from . import dsl
from .grid import EvalError, gkey
from .program import Registry, eval_body, names, parse, run, size, subtrees, to_str


@dataclass
class Abstraction:
    name: str
    args: tuple
    ret: str
    body: tuple
    round: int = 0
    tasks: list = field(default_factory=list)
    uses: int = 0
    score: float = 0.0
    aliases: list = field(default_factory=list)      # [(candidate body text, probes agreed)]
    witnesses: list = field(default_factory=list)    # [(other abstraction name, probe index)]

    def to_dict(self) -> dict:
        return {"name": self.name, "args": list(self.args), "ret": self.ret, "body": to_str(self.body),
                "round": self.round, "tasks": self.tasks, "uses": self.uses, "score": self.score,
                "aliases": self.aliases, "witnesses": self.witnesses}

    @staticmethod
    def from_dict(d: dict) -> "Abstraction":
        return Abstraction(d["name"], tuple(d["args"]), d["ret"], parse(d["body"]), d.get("round", 0),
                           d.get("tasks", []), d.get("uses", 0), d.get("score", 0.0),
                           [tuple(a) for a in d.get("aliases", [])], [tuple(w) for w in d.get("witnesses", [])])


# ----------------------------------------------------------------------------------------------- tree utils


def ret_type(e, reg: Registry) -> str:
    return reg.ret(e[0])


def anti_unify(a, b, reg: Registry):
    """Least general generalisation of two expressions of the same type. Returns (pattern, holes) where holes is a
    list of types; `x` leaves always map to one shared parameter. Returns None if the roots differ."""
    holes: list = []
    hole_of: dict = {}

    def hole(t, key):
        if key in hole_of:
            return hole_of[key]
        v = (f"${len(holes)}",)
        holes.append(t)
        hole_of[key] = v
        return v

    def go(a, b, t):
        if a == ("x",) and b == ("x",):
            return hole("G", "x")
        if a[0] != b[0] or len(a) != len(b) or a[0] == "x" or b[0] == "x":
            return hole(t, ("d", to_str(a), to_str(b)))
        p = reg.prims[a[0]]
        return (a[0],) + tuple(go(ca, cb, at) for ca, cb, at in zip(a[1:], b[1:], p.args))

    if a[0] != b[0]:
        return None
    pat = go(a, b, ret_type(a, reg))
    return pat, holes


def n_concrete(pat) -> int:
    return sum(1 for n in names(pat) if n[0] != "$")


def match(pat, e, bind: dict) -> bool:
    n = pat[0]
    if n[0] == "$":
        if n in bind:
            return bind[n] == e
        bind[n] = e
        return True
    if n != e[0] or len(pat) != len(e):
        return False
    return all(match(p, c, bind) for p, c in zip(pat[1:], e[1:]))


def rewrite(e, pat, name: str, nparams: int):
    """Replace every (outermost-first) match of pat in e by (name, *bound params)."""
    b: dict = {}
    if match(pat, e, b) and len(b) == nparams:
        return (name,) + tuple(rewrite(b[f"${i}"], pat, name, nparams) for i in range(nparams))
    if len(e) == 1:
        return e
    return (e[0],) + tuple(rewrite(c, pat, name, nparams) for c in e[1:])


def count_uses(e, pat, nparams: int) -> int:
    b: dict = {}
    if match(pat, e, b) and len(b) == nparams:
        return 1 + sum(count_uses(b[f"${i}"], pat, nparams) for i in range(nparams))
    return sum(count_uses(c, pat, nparams) for c in e[1:])


def inline(e, lib: dict):
    """Expand abstraction calls into base primitives. lib: name -> Abstraction."""
    if e[0] in lib:
        a = lib[e[0]]
        args = [inline(c, lib) for c in e[1:]]
        return inline(_subst(a.body, args), lib)
    if len(e) == 1:
        return e
    return (e[0],) + tuple(inline(c, lib) for c in e[1:])


def _subst(body, args):
    n = body[0]
    if n[0] == "$":
        return args[int(n[1:])]
    if len(body) == 1:
        return body
    return (n,) + tuple(_subst(c, args) for c in body[1:])


def canonical(pat):
    """Renumber parameters in order of first occurrence (left-to-right)."""
    order: dict = {}

    def go(e):
        if e[0][0] == "$":
            if e[0] not in order:
                order[e[0]] = f"${len(order)}"
            return (order[e[0]],)
        return (e[0],) + tuple(go(c) for c in e[1:])
    out = go(pat)
    return out, order


# ----------------------------------------------------------------------------------------------- library


class Library:
    def __init__(self):
        self.items: list[Abstraction] = []
        self.versions: list[list[dict]] = [[]]
        self.counter = 0
        self.round = 0
        self.log: list[dict] = []

    # ---- registry / persistence
    def registry(self) -> Registry:
        reg = Registry()
        for a in self.items:
            reg.add(a.name, a.args, a.ret, a.body)
        return reg

    def by_name(self) -> dict:
        return {a.name: a for a in self.items}

    def to_dict(self) -> dict:
        return {"items": [a.to_dict() for a in self.items], "versions": self.versions, "counter": self.counter,
                "round": self.round, "log": self.log}

    @staticmethod
    def from_dict(d: dict) -> "Library":
        L = Library()
        L.items = [Abstraction.from_dict(x) for x in d["items"]]
        L.versions = d["versions"]
        L.counter = d["counter"]
        L.round = d["round"]
        L.log = d.get("log", [])
        return L

    def snapshot(self) -> int:
        self.versions.append([a.to_dict() for a in self.items])
        return len(self.versions) - 1

    def rollback(self, version: int) -> None:
        self.items = [Abstraction.from_dict(x) for x in self.versions[version]]
        self.versions = self.versions[:version + 1]
        self.log.append({"rollback_to": version})

    # ---- compression
    def rewrite_corpus(self, corpus: list) -> list:
        """corpus: [(task, expr in base form)] -> [(task, expr rewritten with current abstractions, in order)]."""
        out = []
        for t, e in corpus:
            for a in self.items:
                e = rewrite(e, a.body, a.name, len(a.args))
            out.append((t, e))
        return out

    def compress(self, corpus: list, max_new: int = 3, min_tasks: int = 2, max_params: int = 4,
                 min_score: float = 1.0, probes=None, verify=None, bits: dict | None = None) -> list[Abstraction]:
        """One consolidation round. corpus: [(task_uid, expr in BASE form)]. Returns the new abstractions.

        Score (description length, bits): every use replaces the abstraction's concrete nodes (each costing
        bits[name] under the current grammar; 1 bit per node if `bits` is None) by one call whose cost is estimated
        as -log2((uses + 1) / (n_T + 1)) (n_T = corpus nodes of the return type); the definition costs its concrete
        nodes once: score = uses * (concrete_bits - call_bits) - concrete_bits.
        `verify(task_uid, expr_rewritten, reg)` (optional) must return True if the rewritten program reproduces the
        original's demo outputs; an abstraction that breaks any program is rejected."""
        self.round += 1
        cur = self.rewrite_corpus(corpus)
        new: list[Abstraction] = []
        for _ in range(max_new):
            reg = self.registry()
            cands = self._candidates(cur, reg, max_params)
            n_type: dict = defaultdict(int)
            for _, e in cur:
                for s in subtrees(e):
                    n_type[reg.ret(s[0])] += 1
            scored = []
            for pat, holes in cands.values():
                uses_by_task = defaultdict(int)
                for t, e in cur:
                    k = count_uses(e, pat, len(holes))
                    if k:
                        uses_by_task[t] += k
                if len(uses_by_task) < min_tasks:
                    continue
                uses = sum(uses_by_task.values())
                conc = [n for n in names(pat) if n[0] != "$"]
                if len(conc) < 2:
                    continue
                cb = sum((bits or {}).get("LIT" if dsl.is_color_lit(n) else n, 1.0 if bits is None else 4.0)
                         for n in conc)
                call = -np.log2((uses + 1) / (n_type[ret_type(pat, reg)] + 1)) if bits is not None else 1.0
                score = uses * (cb - call) - cb
                if score >= min_score:
                    scored.append((score, -size(pat), to_str(pat), pat, holes, dict(uses_by_task)))
            if not scored:
                break
            scored.sort(key=lambda s: (-s[0], -s[1], s[2]))
            added = False
            for score, _, txt, pat, holes, ubt in scored[:20]:
                name = f"f{self.counter}"
                a = Abstraction(name, tuple(holes), ret_type(pat, reg), pat, self.round, sorted(ubt),
                                sum(ubt.values()), float(score))
                if probes is not None:
                    alias = self._probe_alias(a, reg, probes)
                    if alias is not None:
                        continue
                trial = [(t, rewrite(e, pat, name, len(holes))) for t, e in cur]
                if verify is not None:
                    reg2 = self.registry()
                    reg2.add(name, a.args, a.ret, a.body)
                    ok = all(verify(t, e2, reg2) for (t, e), (_, e2) in zip(cur, trial) if e2 != e)
                    if not ok:
                        self.log.append({"round": self.round, "rejected": txt, "why": "rewrite changed outputs"})
                        continue
                self.counter += 1
                self.items.append(a)
                new.append(a)
                cur = trial
                self.log.append({"round": self.round, "added": name, "body": txt, "score": score,
                                 "tasks": len(ubt), "uses": a.uses})
                added = True
                break
            if not added:
                break
        # refresh use counts of every abstraction on the final rewritten corpus
        for a in self.items:
            a.uses = sum(1 for _, e in cur for n in names(e) if n == a.name)
        self.snapshot()
        return new

    def _candidates(self, cur, reg, max_params) -> dict:
        subs = defaultdict(list)            # root name -> [(task, subtree)]
        for t, e in cur:
            for s in subtrees(e):
                if len(s) > 1:
                    subs[s[0]].append((t, s))
        cands: dict = {}
        for root, lst in subs.items():
            uniq = {}
            for t, s in lst:
                uniq.setdefault(to_str(s), (t, s))
            items = list(uniq.values())
            if len(items) > 120:
                items = items[:120]
            for (t1, s1), (t2, s2) in itertools.combinations_with_replacement(items, 2):
                if t1 == t2 and s1 != s2:
                    continue
                au = anti_unify(s1, s2, reg)
                if au is None:
                    continue
                pat, holes = au
                if len(holes) > max_params or n_concrete(pat) < 2:
                    continue
                pat2, order = canonical(pat)
                holes2 = [None] * len(holes)
                for old, newn in order.items():
                    holes2[int(newn[1:])] = holes[int(old[1:])]
                k = to_str(pat2)
                if k not in cands:
                    cands[k] = (pat2, holes2)
        return cands

    def _probe_alias(self, a: Abstraction, reg: Registry, probes) -> str | None:
        """Compare `a` with existing abstractions of the same signature on probe arguments. Returns the name of an
        existing abstraction that agrees on every probe (and records the alias), else None (recording witnesses)."""
        for b in self.items:
            if b.args != a.args or b.ret != a.ret:
                continue
            agree, witness = 0, None
            for i, args in enumerate(probes(a.args)):
                try:
                    va = eval_body(a.body, args, reg)
                except Exception:
                    va = None
                try:
                    vb = eval_body(b.body, args, reg)
                except Exception:
                    vb = None
                if va is None and vb is None:
                    continue
                if _same(va, vb):
                    agree += 1
                else:
                    witness = i
                    break
            if witness is None and agree > 0:
                b.aliases.append((to_str(a.body), agree))
                return b.name
            if witness is not None:
                b.witnesses.append((to_str(a.body), witness))
        return None


def _same(a, b) -> bool:
    """Behavioural equality of two probe results (grids, ints, objects); closures and mixed kinds never compare
    equal (one side failing while the other succeeds is a disagreement)."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape
                and bool((a == b).all()))
    if callable(a) or callable(b) or a is None or b is None:
        return False
    if hasattr(a, "rows") or hasattr(b, "rows"):
        return (hasattr(a, "rows") and hasattr(b, "rows") and a.rows.tobytes() == b.rows.tobytes()
                and a.cols.tobytes() == b.cols.tobytes() and a.colors.tobytes() == b.colors.tobytes())
    try:
        return bool(a == b)
    except Exception:
        return False


class ProbeSet:
    """Probe arguments for behavioural comparison: real grids for G, simple closed values for the other types."""

    def __init__(self, grids: list, n: int = 24, seed: int = 0):
        self.grids = grids[:n]
        rng = np.random.default_rng(seed)
        self.rng = rng

    def __call__(self, argtypes):
        vals = {
            "C": [1, 2, 3, 5], "I": [1, 2, 3], "D": list(dsl.DIRS.values())[:4], "S": ["cc4", "mc8"],
            "P": [dsl.PRIMS["p_true"].fn(), dsl.PRIMS["p_largest"].fn(), dsl.PRIMS["p_size_lt"].fn(3)],
            "A": [dsl.PRIMS["a_delete"].fn(), dsl.PRIMS["a_recolor"].fn(4), dsl.PRIMS["a_move"].fn((1, 0))],
        }
        for g in self.grids:
            for k in range(3):
                args = []
                for t in argtypes:
                    if t == "G":
                        args.append(g)
                    elif t == "O":
                        try:
                            args.append(dsl.PRIMS["the_obj"].fn(g, "mc8", vals["P"][0]))
                        except EvalError:
                            args.append(None)
                    else:
                        v = vals[t]
                        args.append(v[(k + len(args)) % len(v)])
                yield tuple(args)


def program_outputs(e, inputs, reg) -> bytes | None:
    try:
        return b"".join(gkey(run(e, x, reg)) for x in inputs)
    except EvalError:
        return None
