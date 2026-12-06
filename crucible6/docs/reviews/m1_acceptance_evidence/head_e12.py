import json
from pathlib import Path
import crucible6.evalx as EV
print("code:", EV.__file__)
from crucible6.evalx import proc_e12 as M, worlds as W, provenance as P
RAW = Path("/workspace/crucible6-runs/acceptance/E12/20261206T052713Z-b30608a42")
OUT = Path("/workspace/crucible6-work/tmp-r-data/head12"); (OUT / "worlds").mkdir(parents=True, exist_ok=True)
g = M._gen_task({"config": "dense", "seed": 5100001, "raw_dir": str(OUT)})
t = dict(raw_dir=str(OUT), config=g["config"], seed_used=g["seed_used"], world_file=g["world_file"], ticks=1500,
         checkpoint_every=100, chunk_ticks=25, plan=M.kill_plan(g["seed_used"]))
r = M.run_task(t)
rr = [json.loads(l) for l in open(RAW / "runs.jsonl") if json.loads(l)["seed_used"] == g["seed_used"]][0]
print("compare", {k: r["compare"][k] for k in ("final_hash_equal", "history_equal", "learner_equal", "log_identical", "checkpoints_identical", "verify")})
print("ref sha equal raw", r["reference"]["sha"] == rr["reference"]["sha"], "history equal raw", r["reference"]["history"] == rr["reference"]["history"])
for sub in ("log", "checkpoints"):
    print(sub, "ref tree equal raw ref:", P.tree_digest(OUT / r["store_base"] / "ref/runs/run" / sub) == P.tree_digest(RAW / rr["store_base"] / "ref/runs/run" / sub))
print("kills", [(a["kill"]["mode"], a["kill"].get("stage"), a["landed"]) for a in r["attempts"]])
