"""Does the b30608a42 evidence still describe the integration head? Re-run 3 E2 worlds and 2 E10 worlds with the
CURRENT head code (c6/r after merging feat) and compare with the raw evidence rows."""
import json, sys, os
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import crucible6.evalx as EV
print("code:", EV.__file__)
from crucible6.evalx import proc_e2, proc_e10, worlds as W
RAW2 = "/workspace/crucible6-runs/acceptance/E2/20261206T051512Z-b30608a42"
RAW10 = "/workspace/crucible6-runs/acceptance/E10/20261206T051626Z-b30608a42"
def jl(p): return [json.loads(l) for l in open(p)]
def strip(d, keys):
    if isinstance(d, dict): return {k: strip(v, keys) for k, v in d.items() if k not in keys}
    if isinstance(d, list): return [strip(v, keys) for v in d]
    return d
tasks = [{"config": "default", "seed": 2000001, "ticks": 2000, "power": True},
         {"config": "dense", "seed": 2100000, "ticks": 2000, "power": True},
         {"config": "ood_chem", "seed": 2200003, "ticks": 2000, "power": False}]
with get_context("fork").Pool(3) as p:
    res = p.map(proc_e2.world_task, tasks)
raw_runs, raw_w = jl(f"{RAW2}/runs.jsonl"), jl(f"{RAW2}/worlds.jsonl")
for t, r in zip(tasks, res):
    rw = [w for w in raw_w if w["seed"] == t["seed"]][0]
    rr = [x for x in raw_runs if x["seed"] == t["seed"]]
    same_world = json.dumps(strip(r["world"], {"generate_s"}), sort_keys=True) == json.dumps(strip(rw, {"generate_s"}), sort_keys=True)
    print("E2", t["config"], t["seed"], "world_equal", same_world,
          "final_hash_equal", [a["final_state_hash"] == b["final_state_hash"] for a, b in zip(r["runs"], rr)],
          "violations", [a["violations"] for a in r["runs"]])
OUT = Path("/workspace/crucible6-work/tmp-r-data/head10"); (OUT / "worlds").mkdir(parents=True, exist_ok=True); (OUT / "trajectories").mkdir(exist_ok=True)
for cfgname, seed in (("default", 3000000), ("dense", 3100000)):
    r = proc_e10.traj_task({"config": cfgname, "seed": seed, "ticks": 1000, "raw_dir": str(OUT)})
    raw_tr = {x["file"]: x for x in jl(f"{RAW10}/trajectories.jsonl")}
    for t in r["trajectories"]:
        a, b = np.load(OUT / t["file"]), np.load(Path(RAW10) / t["file"]) if (Path(RAW10) / t["file"]).exists() else None
        print("E10", t["file"], "raw_exists", b is not None, "digests_equal", b is not None and np.array_equal(a["state_digest"], b["state_digest"]))
