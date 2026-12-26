"""Training worlds, privileged functional test: compose the learner's OWN practice solutions (constants and predicates
re-bound) with the query's true extra step. If this works, the knowledge was acquired and only search is missing."""
import collections
import itertools
import time

import numpy as np

import p8_worlds as W
from swm2.sl import templates as T
from swm2.sl.learner import Policy, StructureLearner
from swm2.sl.solver import SolverConfig
from swm2.ws.dsl import PRIMS
from swm2.ws.program import Registry, parse, run_safe

REG = Registry()
PR0 = [n for n, p in PRIMS.items() if p.ret == "P" and not p.args]


def open_p(e):
    """Constants and nullary predicates become slots."""
    t, b = T.abstract(e)
    k = {}

    def go(e):
        if len(e) == 1 and e[0] in PR0:
            k.setdefault(e[0], f"?P{len(k)}")
            return (k[e[0]],)
        return (e[0],) + tuple(go(c) for c in e[1:])
    return go(t)


def grid_steps(e):
    """Grid pipeline of a generator program, outermost first: [(step with hole)]."""
    out = []
    while e != ("x",):
        out.append((e[0], ("?G",)) + e[2:])
        e = e[1]
    return out


t0 = time.time()
c = collections.Counter()
for w in [x for x in W.worlds("train").values() if x.kind == "compose"]:
    L = StructureLearner(SolverConfig(tpl_share=0.2, macro_share=0.0), Policy("ignore"))
    L.solver.cache = W.base_cache()
    progs = collections.defaultdict(dict)
    for t in w.tasks:
        if t.phase == "learn":
            A = L.solve(t.task, W.BP, verify=True)
            if A.verified:
                progs[t.family][open_p(A.expr)] = A.expr
    for t in w.tasks:
        if t.phase != "test" or t.family < 0 or t.repeat or time.time() - t0 > 50:
            continue
        c["queries"] += 1
        if not progs[t.family]:
            c["family never solved"] += 1
            continue
        st = grid_steps(parse(t.program))
        g_out, g_in = st[0], st[-1]
        ys = list(t.task.demo_out)
        hit = None
        for tpl in progs[t.family]:
            dom = T.domains(t.task)
            dom["P"] = PR0
            for b in T.bindings(tpl, dom, cap=3000):
                f = T.fill(tpl, b)
                for nm, e in (("g after f", T.fill(g_out, {}, hole=f)), ("g before f", None)):
                    if e is None:
                        def sub(z):
                            return T.fill(g_in, {}, hole=("x",)) if z == ("x",) else (z[0],) + tuple(sub(k) for k in z[1:])
                        e = sub(f)
                    if all((v := run_safe(e, x, REG)) is not None and v.shape == y.shape and bool((v == y).all()) for x, y in zip(t.task.demo_in, ys)):
                        hit = nm
                        break
                if hit:
                    break
            if hit:
                break
        c["composition with own solution fits" if hit else "own solution does not compose"] += 1
print(dict(c))
