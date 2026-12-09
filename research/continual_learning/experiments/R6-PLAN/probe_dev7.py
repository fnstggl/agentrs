"""Unregistered planning probe (R6-CONFIRM, dev seed 7, in-process, NOT a result): do the layout-given baselines
learn at all? Output: experiments/R6-PLAN/logs/smoke_dev7.txt. Seen before the R6 predictions were frozen (PLAN.md)."""
import sys, time, numpy as np
sys.path.insert(0, "experiments/R6-PLAN"); sys.path.insert(0, "experiments/R6-PLAN/learners")
import r6lb, r6sizing
from clr.baselines import build as bbuild
from clr.baselines.sizing import size_for_budget
from clr.bench import make
from clr.evalx.episodes import public_spec
from clr.core import score
MIB = 1 << 20
for fam in ["E-B4", "E-B3"]:
    ep = make(fam, {}, seed=7); ps = public_spec(ep); xl = ep.public_info["x_layout"]
    nrows = sum(len(e["x"]) for e in ep.train_events)
    arms = [("replay", bbuild, {"arm":"replay", **size_for_budget(ps,"replay",MIB), "lr":3e-3, "replay_batch":64, "steps_per_batch":4}),
            ("ridge", bbuild, {"arm":"ridge", **size_for_budget(ps,"ridge",MIB), "lam":1.0, "scale":0.5}),
            ("ridgeL", r6lb.build, {"arm":"ridgeL","x_layout":xl, **r6sizing.size_for_budget_L(ps,"ridgeL",MIB,xl), "lam":1.0}),
            ("replayL", r6lb.build, {"arm":"replayL","x_layout":xl, **r6sizing.size_for_budget_L(ps,"replayL",MIB,xl), "lr":3e-3, "replay_batch":64, "steps_per_batch":4})]
    if fam == "E-B4":
        arms.append(("knnL", r6lb.build, {"arm":"knnL","x_layout":xl, **r6sizing.size_for_budget_L(ps,"knnL",MIB,xl), "k":5}))
        arms.append(("knn", bbuild, {"arm":"knn", **size_for_budget(ps,"knn",MIB), "k":5}))
    for name, f, kw in arms:
        t = time.time()
        L = f(ps, seed=0, **kw)
        for e in ep.train_events:
            L.observe(e["x"], e["y"])
        sc = [score("regression", L.predict(c.splits["dev_anchor"][0]), c.splits["dev_anchor"][1]) for c in ep.capabilities if c.learned_at is not None]
        print(fam, nrows, name, "final dev R2 %.3f" % np.mean(sc), "%.1fs" % (time.time()-t), flush=True)
