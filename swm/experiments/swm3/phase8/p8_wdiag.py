"""TRAINING worlds only: how should one query budget be split to exploit acquired operations? Engineering screen.

    python p8_wdiag.py <tpl_share> <macro_share> <macro_logw> <writer>
"""
import json
import sys

import p8_worlds as W
from swm2.sl.learner import Policy, StructureLearner
from swm2.sl.solver import SolverConfig

if __name__ == "__main__":
    tp, ms, lw, wr = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    out = {}
    for kind in ("compose", "rebind"):
        ok = n = pv = 0
        for w in [x for x in W.worlds("train").values() if x.kind == kind][:int(sys.argv[5]) if len(sys.argv) > 5 else 6]:
            L = StructureLearner(SolverConfig(tpl_share=tp, macro_share=ms, macro_logw=lw), Policy(wr))
            L.solver.cache = W.base_cache()
            log = []
            W.practise(L, w, 24, 0, log)
            pv += sum(p["verified"] for p in log)
            q = [q for q in W.frozen_queries(L, w, (5000,)) if q["family"] >= 0 and not q["repeat"]]
            ok, n = ok + sum(x["correct"] for x in q), n + len(q)
        out[kind] = {"correct": ok, "of": n, "practice verified": pv}
    print(json.dumps({"tpl": tp, "macro": ms, "logw": lw, "writer": wr, **out}), flush=True)
