#!/usr/bin/env python
"""REPRO-1 builder-code rerun of H3 exp_exact.py part1 (optimiser x projection mode), part1b (OGD vs layer-wise) and
part3 (floating-point drift / bitwise), UNMODIFIED builder functions imported from proposals/H3/proto/exp_exact.py.
Output redirected to reviews/repro/code/REPRO-1/out/h3_exact_<tag>.json (the builder's results/exact.json is untouched).
Usage: PYTHONPATH=src taskset -c 98 python .../rerun_builder_h3_exact.py --seeds 0 1 2 --tag orig [--parts 1 1b 3]
"""
import argparse, json, os, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "proposals", "H3", "proto"))
import torch
torch.set_num_threads(1)
import exp_exact as X  # builder module (its OUT global is never used here)
from clr.verify import numerical_env
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--tag", default="orig"); ap.add_argument("--parts", nargs="+", default=["1", "1b"]); a = ap.parse_args()
out = os.path.join(ROOT, "reviews", "repro", "code", "REPRO-1", "out", f"h3_exact_{a.tag}.json")
res = {"part1": [], "part1b": [], "part3": []}
t0 = time.time()
for seed in a.seeds:
    if "1" in a.parts:
        for ok in ("sgd", "momentum", "adam", "adamw"):
            for pj in ("none", "grad", "disp", "both"):
                res["part1"].append(X.part1(seed, ok, pj))
        res["part1"].append({**X.part1(seed, "adam", "disp", dtype=torch.float32), "note": "float32"})
    if "1b" in a.parts:
        for lr in (1e-3, 1e-2, 1e-1):
            for mth in ("ogd", "layerwise"):
                res["part1b"].append(X.part1b(seed, lr, mth))
    if "3" in a.parts:
        for mode, dt in (("exact", torch.float64), ("exact", torch.float32), ("slot", torch.float64), ("slot", torch.float32)):
            res["part3"].append(X.part3(seed, mode, dt))
    print("seed", seed, "done", round(time.time() - t0, 1), flush=True)
res.update(wall_s=time.time() - t0, env=numerical_env(), seeds=a.seeds, cmd=sys.argv)
tmp = out + ".tmp"
json.dump(res, open(tmp, "w"), indent=1, default=str); os.replace(tmp, out)
print("DONE", time.time() - t0)
