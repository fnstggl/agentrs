"""R2 review of the E8/v2 run: which part of T10 has power against hypothesis-handling defects?
Under each defect (power_e8.install), T10(a) walks (proc_e8._t10) and T10(b) hypothesis theorems
(proc_e8._t10_hyp) run separately on F0 (pilot seed) and 6 pilot FG foundations; failures are counted per part.
T10(b)'s proofs are built by matching (not by the kernel), so a kernel that accepts too much still accepts them and
the oracle still finds them valid: (b) can only detect a kernel that rejects valid conditional proofs or computes
wrong conclusions."""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import power_e8  # noqa: E402


def job(args):
    defect, kind, seed = args
    power_e8.install(defect)
    from crucible6.evalx import proc_e8 as P
    from crucible6.formal import f0, gen
    from crucible6.formal.logic import Grammar
    from crucible6.formal.rand import PH_WALK, STREAM_FORMAL, Draws, hash4
    if kind == "F0":
        fd, models = f0.load_f0(), f0.f0_models_strong()

        def holds(t):
            return P._oracle_len_ok(t) and P._deep(f0.f0_rule_holds, t.stmt, t.ehyps, models)
        d_a, d_b, na, nb = Draws(seed, PH_WALK), Draws(seed, PH_WALK), 400, 300
    else:
        G = gen.foundation(seed)
        fd, g = G.foundation, Grammar(G.foundation)

        def holds(t):
            return P._oracle_len_ok(t) and P._deep(gen.model_rule_holds, g, G.model, t.stmt, t.ehyps)
        base = hash4(seed, PH_WALK, STREAM_FORMAL, 0)
        d_a, d_b, na, nb = Draws(base, PH_WALK), Draws(base, PH_WALK), 40, 30
    ua, ub = P._Unit("T1", seed, None, False), P._Unit("T1", seed, None, False)
    P._t10(ua, fd, (), d_a, na, holds, Grammar(fd), "x")
    # advance d_b past the walks exactly as the runner does (walks first, then hypothesis theorems)
    P._t10(P._Unit("T1", seed, None, False), fd, (), d_b, na, holds, Grammar(fd), "x")
    P._t10_hyp(ub, fd, d_b, nb, holds, "x")
    return {"defect": defect, "kind": kind, "seed": seed,
            "a_walks": ua.count.get("x_theorems", 0), "a_fail": ua.fail.get("T10", 0),
            "b_theorems": ub.count.get("x_hyp_theorems", 0), "b_meaningful": ub.count.get("x_meaningful_conditional", 0),
            "b_fail": ub.fail.get("T10", 0)}


def main():
    from crucible6.evalx import proc_e8 as P
    S = P.SEEDS["pilot"]
    units = [("F0", S["F0"])] + [("T1", S["T1"] + i) for i in range(6)]
    jobs = [(d, k, s) for d in ("none", "no_unification", "len_only_unif", "no_typecode", "subst_first")
            for k, s in units]
    with mp.get_context("fork").Pool(8, maxtasksperchild=1) as pool:
        res = pool.map(job, jobs)
    tab = {}
    for r in res:
        t = tab.setdefault(r["defect"], {"a_walks": 0, "a_fail": 0, "b_theorems": 0, "b_meaningful": 0, "b_fail": 0})
        for k in t:
            t[k] += r[k]
    out = {"table": tab, "units": res}
    print(json.dumps(tab, indent=1))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
