"""Populate the read-only learner bytecode cache for R7 ($CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7; speed only,
results unaffected; evalx v1.4 item 8): the R6 warm-up plus r7lb.
    env -u PYTHONDONTWRITEBYTECODE PYTHONPYCACHEPREFIX=/tmp/clr-pycache-r7 PYTHONPATH=src \
        python experiments/R7-PLAN/warm_pycache7.py && chmod -R go-w /tmp/clr-pycache-r7"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
runpy.run_path(os.path.join(ROOT, "experiments", "R6-PLAN", "warm_pycache6.py"), run_name="__main__")
sys.path.insert(0, os.path.join(HERE, "learners"))
import numpy as np  # noqa: E402
import r7lb  # noqa: E402
ps = {"in_dim": 21, "out_dim": 3, "kind": "regression"}
xl = "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
for arm, kw in (("routeL", {"width": 8}), ("derppL", {"hidden": [16, 16], "budget": 20})):
    L = r7lb.build(ps, arm=arm, x_layout=xl, **kw)
    L.observe(np.zeros((4, 21)), np.zeros((4, 3)))
print("warmed R7", sys.pycache_prefix)
