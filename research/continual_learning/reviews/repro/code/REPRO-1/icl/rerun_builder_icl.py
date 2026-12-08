#!/usr/bin/env python
"""REPRO-1 builder-code rerun of ICL-IMPL experiments (experiments/icl/run_icl.py), UNMODIFIED builder functions.

Only the output directory is redirected (module global RES) so the builder's committed results/icl/*.json are never
overwritten. Usage (from research root):
  PYTHONPATH=src OMP_NUM_THREADS=1 ... taskset -c 98 python reviews/repro/code/REPRO-1/icl/rerun_builder_icl.py E1 --seeds 0 1 2 --tag orig
Writes reviews/repro/code/REPRO-1/out/icl_<tag>/<EXP>.json|md + env.json.
"""
import argparse, importlib.util, json, os, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch  # noqa: F401  (so numerical_env records torch flags too)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
from clr.verify import numerical_env
spec = importlib.util.spec_from_file_location("run_icl", os.path.join(ROOT, "experiments", "icl", "run_icl.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
ap = argparse.ArgumentParser(); ap.add_argument("exp"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--tag", default="orig"); a = ap.parse_args()
out = os.path.join(ROOT, "reviews", "repro", "code", "REPRO-1", "out", f"icl_{a.tag}")
os.makedirs(out, exist_ok=True)
mod.RES = out
t0 = time.time()
mod.EXPS[a.exp](a.seeds)
with open(os.path.join(out, f"{a.exp}_env.json"), "w") as f:
    json.dump({"env": numerical_env(), "seeds": a.seeds, "wall_s": time.time() - t0, "cmd": sys.argv}, f, indent=1)
print("DONE", a.exp, a.seeds, time.time() - t0)
