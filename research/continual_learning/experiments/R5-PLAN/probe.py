"""Timing / sanity probe of baseline arms through clr.evalx on ONE dev seed (EVAL-P5 planning; not a result).

    PYTHONPATH=src taskset -c <cpu> python experiments/R5-PLAN/probe.py <family> <config-json> <arm> [<extra-kwargs-json>]
Writes one JSON line to experiments/R5-PLAN/logs/probe.jsonl (wall time, learner CPU, measured bytes, key metrics).
"""
import json
import os
import sys
import time

from clr.baselines import NEEDS_BOUNDARIES
from clr.baselines.grids import GRIDS
from clr.baselines.sizing import size_for_budget
from clr.bench import make
from clr.evalx.episodes import public_spec
from clr.evalx.evaluator import EvalConfig, Evaluator, LearnerSpec
from clr.evalx.metrics import compute

fam, cfgj, arm = sys.argv[1], sys.argv[2], sys.argv[3]
extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
evj = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
ep = make(fam, json.loads(cfgj), seed=7)
ps = public_spec(ep)
kw = {"arm": arm, **size_for_budget(ps, arm, 1 << 20), **GRIDS[arm][-1], **extra}
ev = dict(setting="boundaries" if arm in NEEDS_BOUNDARIES else "task_free", schedule="segments",
          single_per_cap=4, canaries_per_row=16, persistence=("mid", "final"),
          fresh_reference=arm not in NEEDS_BOUNDARIES, curve_points=4, budget_bytes=1 << 20)
ev.update(evj)
t = time.time()
rec = Evaluator(ep, LearnerSpec("clr.baselines:build", kw), EvalConfig(**ev), eval_seed=1).run()
m = compute(rec)
out = {"family": fam, "config": cfgj, "arm": arm, "kw": kw, "ev": {k: ev[k] for k in ("schedule", "setting")},
       "wall_s": round(time.time() - t, 1), "M": m["M"], "final_mean": m["C"]["final_mean"],
       "forgetting_mean": m["C"]["forgetting_mean"], "acq": m["D"]["acquisition_mean"],
       "flags": {k: v for k, v in m["flags"].items() if v}}
with open(os.path.join(os.path.dirname(__file__), "logs", "probe.jsonl"), "a") as f:
    f.write(json.dumps(out, default=str) + "\n")
print(json.dumps(out, default=str)[:1500])
