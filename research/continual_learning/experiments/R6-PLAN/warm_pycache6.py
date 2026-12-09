"""Populate the read-only learner bytecode cache for R6 ($CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r6; speed only,
results unaffected; evalx v1.4 item 8). Runs the R5 warm-up (baselines, mech) and additionally imports the candidates
and the layout-given baselines:
    env -u PYTHONDONTWRITEBYTECODE PYTHONPYCACHEPREFIX=/tmp/clr-pycache-r6 PYTHONPATH=src \
        python experiments/R6-PLAN/warm_pycache6.py && chmod -R go-w /tmp/clr-pycache-r6"""
import importlib
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
runpy.run_path(os.path.join(ROOT, "experiments", "R5-PLAN", "warm_pycache.py"), run_name="__main__")
sys.path.insert(0, os.path.join(HERE, "learners"))
for m in ("clr.candidates.vcen", "clr.candidates.crisp", "clr.candidates.certgate", "clr.candidates.rex", "r6lb",
          "clr.neural_replay", "clr.baselines.memory"):
    importlib.import_module(m)
import numpy as np  # noqa: E402
import r6lb  # noqa: E402
L = r6lb.build({"in_dim": 21, "out_dim": 3, "kind": "regression"}, arm="replayL",
               x_layout="[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]", hidden=[16, 16], budget=20)
L.observe(np.zeros((4, 21)), np.zeros((4, 3)))
print("warmed R6", sys.pycache_prefix)
