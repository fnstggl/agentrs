"""Populate the read-only learner bytecode cache (evalx v1.4, $CLR_LEARNER_PYCACHE_PREFIX). Run as the EVALUATOR's
user with PYTHONPYCACHEPREFIX=<dir> (outside the repository and the venv; the venv itself is never written):
    PYTHONPYCACHEPREFIX=<dir> PYTHONPATH=src python experiments/R5-PLAN/warm_pycache.py && chmod -R go-w <dir>
It exercises every import path a baseline / candidate learner child uses (learner_proc, torch optimiser, mech)."""
import importlib
import os
import sys
import tempfile

import numpy as np

for m in ("clr.evalx.learner_proc", "clr.evalx.codec", "clr.verify", "clr.baselines", "clr.baselines.learners",
          "clr.baselines.memory", "clr.baselines.layouts", "clr.neural", "clr.mech.learner", "clr.analytic",
          "clr.evalx.learners", "scipy.stats"):
    importlib.import_module(m)
from clr.baselines import build  # noqa: E402
from clr.verify import load_state, save_state, tree_digest, numerical_env  # noqa: E402

numerical_env()
ps = {"in_dim": 21, "out_dim": 3, "kind": "regression"}
for arm, kw in [("replay", {"hidden": [16, 16], "budget": 50}), ("derpp", {"hidden": [16, 16], "budget": 50}),
                ("fresh", {"hidden": [16, 16]}), ("joint", {"hidden": [16, 16]}), ("ridge", {"width": 16}),
                ("knn", {"capacity": 10}), ("mech", {"x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"})]:
    L = build(ps, arm=arm, seed=0, **kw)
    rng = np.random.default_rng(0)
    for _ in range(3):
        L.observe(rng.standard_normal((16, 21)), rng.standard_normal((16, 3)))
    L.end_task()
    L.predict(rng.standard_normal((4, 21)))
    d = tempfile.mkdtemp()
    save_state(L.state_dict(), os.path.join(d, "s.npz"))
    L.load_state_dict(load_state(os.path.join(d, "s.npz")))
    tree_digest(L.state_dict())
    L.resources()
print("warmed", sys.pycache_prefix)
