"""Training worlds, privileged analysis: which abstraction of the learner's own solutions covers later compositions?"""
import collections

import p8_worlds as W
from swm2.sl import templates as T
from swm2.sl.learner import Policy, StructureLearner
from swm2.sl.solver import SolverConfig
from swm2.ws.dsl import PRIMS
from swm2.ws.program import names, parse


def blur(e, kinds):
    """Replace leaves of the given types by one symbol per type."""
    n = e[0]
    if n[0] == "?" or n == "x":
        return (n[:2],) if n != "x" and n != "?G" else (n,)
    if len(e) == 1:
        t = T.slot_type(n) or PRIMS[n].ret
        return ("?" + t,) if t in kinds else e
    return (n,) + tuple(blur(c, kinds) for c in e[1:])


c = collections.Counter()
eq = collections.Counter()
for w in [x for x in W.worlds("train").values() if x.kind == "compose"]:
    L = StructureLearner(SolverConfig(tpl_share=0.2, macro_share=0.0), Policy("ignore"))
    L.solver.cache = W.base_cache()
    progs = collections.defaultdict(list)
    for t in w.tasks:
        if t.phase == "learn":
            A = L.solve(t.task, W.BP, verify=True)
            if A.verified:
                progs[t.family].append(A.expr)
                eq["same text" if T.text(A.expr) == t.program else "different program"] += 1
    allp = [p for v in progs.values() for p in v]
    for t in w.tasks:
        if t.phase != "test" or t.family < 0 or t.repeat:
            continue
        c["queries"] += 1
        c["family solved in practice"] += bool(progs[t.family])
        q = [ctx for ctx, _ in T.fragments(parse(t.program))]
        for nm, k in (("constants", "CDI"), ("constants+predicates", "CDIP"), ("constants+predicates+segmenter", "CDIPS")):
            stored = {blur(ctx, k) for p in allp for ctx, _ in T.fragments(p) if sum(1 for n in names(ctx) if n[0] != "?" and PRIMS[n].args) >= 2}
            need = {blur(ctx, k) for ctx in q if sum(1 for n in names(ctx) if n[0] != "?" and PRIMS[n].args) >= 2}
            c["covered with open " + nm] += bool(stored & need)
print(dict(eq))
print(dict(c))
