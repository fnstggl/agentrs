"""Diagnosis on TRAINING worlds only: does a compose query fail because its operation was never acquired, or because a
stored operation is not exploited? Uses generator programs for analysis (privileged), never inside a learner."""
import collections
import sys

import p8_worlds as W
from swm2.sl import templates as T
from swm2.sl.learner import Policy, StructureLearner
from swm2.sl.solver import SolverConfig
from swm2.ws.program import parse


def main(share, logw, nw=4, B=5000, maxm=24):
    c = collections.Counter()
    for w in [x for x in W.worlds("train").values() if x.kind == "compose"][:nw]:
        L = StructureLearner(SolverConfig(tpl_share=0.2, macro_share=share, macro_logw=logw, max_macros=maxm), Policy("template+fragments"))
        L.solver.cache = W.base_cache()
        sol = collections.Counter()
        for t in w.tasks:
            if t.phase == "learn":
                A = L.solve(t.task, W.BP, verify=True)
                L.observe(t.task, A)
                sol[(t.family, A.verified)] += 1
        have = {h.tree for h in L.store.items if h.kind == "fragment"}
        for t in w.tasks:
            if t.phase != "test" or t.family < 0 or t.repeat:
                continue
            fr = {T.abstract(ctx)[0] for ctx, _ in T.fragments(parse(t.program))}
            known = bool({f for f in fr if sum(n[0] != "?" for n in names_(f)) >= 2} & have)
            A = L.solve(t.task, B)
            c[("family solved in practice", sol[(t.family, True)] > 0)] += 1
            c[("known fragment" if known else "unknown", W.right(A, t.test_out), A.source if W.right(A, t.test_out) else "-")] += 1
    return dict(c)


def names_(e):
    from swm2.ws.program import names
    return names(e)


if __name__ == "__main__":
    s, l = float(sys.argv[1]), float(sys.argv[2])
    print("macro share", s, "logw", l, main(s, l))
