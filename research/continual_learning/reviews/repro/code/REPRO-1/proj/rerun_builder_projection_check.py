#!/usr/bin/env python
"""REPRO-1 builder-code rerun of results/baselines_sanity/projection_check.py (IMPL-N), unmodified main();
only HERE (output dir) is redirected and set_threads(2) is replaced by 1 thread (REPRO lane rule; recorded deviation).
Optional --seeds replaces range(3) by monkeypatching builtins.range inside the module ONLY for the seed loop."""
import argparse, importlib.util, json, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
sys.path.insert(0, os.path.join(ROOT, "src"))
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--tag", default="orig")
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("pc", os.path.join(ROOT, "results", "baselines_sanity", "projection_check.py"))
pc = importlib.util.module_from_spec(spec); spec.loader.exec_module(pc)
out = os.path.join(ROOT, "reviews", "repro", "code", "REPRO-1", "out", f"projection_check_{a.tag}")
os.makedirs(out, exist_ok=True)
pc.HERE = out
_st = pc.set_threads
pc.set_threads = lambda n: _st(1)
if a.seeds != [0, 1, 2]:
    seeds = list(a.seeds)
    import builtins
    pc.range = lambda *args: seeds if args == (3,) else builtins.range(*args)  # only main()'s `range(3)` seed loop
pc.main()
from clr.verify import numerical_env
json.dump({"env": numerical_env(), "seeds": a.seeds}, open(os.path.join(out, "env.json"), "w"), indent=1)
print("DONE")
