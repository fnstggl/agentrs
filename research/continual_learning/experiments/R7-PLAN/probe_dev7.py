"""Unregistered planning probe (R7 coordinator, dev seed 7, in-process, NOT a result): do the R7 layout-given learners
learn at all, and what do the mechanism learner's time and bytes look like on a long E-B4 stream? Output:
experiments/R7-PLAN/logs/probe_dev7_<which>.txt. Seen before the R7 predictions were frozen (reviews/R7/PLAN.md).
    PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/probe_dev7.py calib|long [arm ...]"""
import sys, time, numpy as np
sys.path.insert(0, "experiments/R7-PLAN"); sys.path.insert(0, "experiments/R6-PLAN"); sys.path.insert(0, "experiments/R6-PLAN/learners"); sys.path.insert(0, "experiments/R7-PLAN/learners")
import r6lb, r6sizing, r7lb, r7sizing
from clr.baselines import build as bbuild
from clr.bench import make
from clr.evalx.episodes import public_spec
from clr.evalx.accounting import measure_state
from clr.core import score
MIB = 1 << 20
which = sys.argv[1]; only = sys.argv[2:]
cfg = {"calib": {}, "long": {"n_tasks": 480}, "hard_cue": {"cue_noise": 0.35}}[which]
ep = make("E-B4", cfg, seed=7); ps = public_spec(ep); xl = ep.public_info["x_layout"]
nrows = sum(len(e["x"]) for e in ep.train_events)
rs = r7sizing.size_for_budget_R7(ps, "routeL", 2 * MIB, xl)
arms = {
  "replayL": (r6lb.build, {"arm": "replayL", "x_layout": xl, **r6sizing.size_for_budget_L(ps, "replayL", 2 * MIB, xl), "lr": 3e-3, "replay_batch": 64, "steps_per_batch": 4}),
  "derppL": (r7lb.build, {"arm": "derppL", "x_layout": xl, **r7sizing.size_for_budget_R7(ps, "derppL", 2 * MIB, xl), "lr": 3e-3, "alpha": 0.3, "beta": 1.0, "steps_per_batch": 4}),
  "routeL-t0.5": (r7lb.build, {"arm": "routeL", "x_layout": xl, **rs, "lam": 1.0, "scale": 1.0, "tau": 0.5}),
  "routeL-t0.8": (r7lb.build, {"arm": "routeL", "x_layout": xl, **rs, "lam": 1.0, "scale": 1.0, "tau": 0.8}),
  "pooledL": (r7lb.build, {"arm": "pooledL", "x_layout": xl, **rs, "lam": 1.0, "scale": 1.0}),
  "mech-layout": (bbuild, {"arm": "mech", "x_layout": xl}),
  "mech-norefit": (bbuild, {"arm": "mech", "x_layout": xl, "struct": False, "resplit": False, "merge_every": 10 ** 9}),
}
for name, (f, kw) in arms.items():
    if only and name not in only:
        continue
    t = time.process_time()
    L = f(ps, seed=0, **kw)
    for e in ep.train_events:
        L.observe(e["x"], e["y"])
    cpu = time.process_time() - t
    sc = [score("regression", L.predict(c.splits["dev_anchor"][0]), c.splits["dev_anchor"][1]) for c in ep.capabilities if c.learned_at is not None]
    nv = [score("regression", L.predict(c.splits["dev_anchor"][0]), c.splits["dev_anchor"][1]) for c in ep.capabilities if c.learned_at is None]
    b = measure_state(L.state_dict())["state_bytes"]
    try:
        dg = L.diagnostics()
    except TypeError:
        dg = {}
    dg = {k: dg[k] for k in ("n_modules", "n_modules_confirmed", "route_counts") if k in dg}
    print(which, nrows, name, "trained %.3f novel %.3f" % (np.mean(sc), np.mean(nv)), "cpu %.1fs" % cpu, "KiB %d" % (b // 1024), dg, flush=True)
