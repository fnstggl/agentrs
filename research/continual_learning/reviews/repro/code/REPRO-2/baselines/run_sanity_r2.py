"""REPRO-2 item 8: rerun selected learners of the builder's results/baselines_sanity/run_sanity.py with its own
run_job() (unchanged code path: same streams, learner specs, RunConfig, hyper-parameters from the builder's
hp_choice.json), writing into the REPRO-2 directory instead of the builder's runs/.

Usage: python run_sanity_r2.py <stream: cls|comp|comp_nodesc> <learner_label> <seed> <outdir>
  comp_nodesc = privileged-information ablation: compositional_nonlinear(..., descriptor=False), i.e. the learner no
  longer sees the task's mechanism-coefficient vector c_t (the 8 descriptor inputs); everything else identical.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "results", "baselines_sanity"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import run_sanity as RS  # noqa: E402  (builder's module; importing it has no side effects)
from clr import streams  # noqa: E402

stream_arg, label, seed, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
hp_all = json.load(open(os.path.join(ROOT, "results", "baselines_sanity", "hp_choice.json")))
sname = "comp" if stream_arg.startswith("comp") else "cls"
hp = {k: v for k, v in hp_all[sname].items() if not k.startswith("_") and v is not None}
if stream_arg == "comp_nodesc":
    def _mk(name, s):
        return streams.split_heldout(streams.compositional_nonlinear(n_tasks=50, seed=s, descriptor=False))
    RS.make_stream = _mk
msg = RS.run_job((sname, label, seed, hp, outdir))
print(msg)
if msg.startswith("FAIL"):
    sys.exit(1)
