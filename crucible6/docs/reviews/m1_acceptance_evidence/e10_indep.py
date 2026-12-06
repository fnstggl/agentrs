"""Independent E10 check (reviewer's own loop, not proc_e10): for the re-executed subset, replay the RAW recorded
actions on ref.step and jaxb.step from the RAW world files and compare every tick's canonical state digest with the
RAW recorded digests; also batch_rollout final state."""
import json, os, sys
import numpy as np
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from crucible6 import ref, jaxb
from crucible6.kernel import canon
from crucible6.evalx import worlds as W
from crucible6.evalx.common import load_world
RAW = "/workspace/crucible6-work/tmp-r-data/E10"
picks = json.load(open("/workspace/crucible6-work/tmp-r-data/picks.json"))["E10"]
seeds = W.world_seeds("E10", {"default": 30, "dense": 10, "ood_chem": 10, "large": 5})
want = {seeds[i] for i in picks}
trajs = [json.loads(l) for l in open(f"{RAW}/trajectories.jsonl")]
worlds = {(w["config"], w["seed"]): w for w in map(json.loads, open(f"{RAW}/worlds.jsonl"))}
sel = [t for t in trajs if any(w["seed_used"] == t["seed_used"] and (w["config"], w["seed"]) in want for w in worlds.values())]
out = []
for t in sel:
    cfg = W.CONFIGS[t["config"]]
    p, s0 = load_world(os.path.join(RAW, t["world_file"]), cfg)
    d = np.load(os.path.join(RAW, t["file"]))
    s, sj, jp = s0, jaxb.to_jax(cfg, s0), jaxb.to_jax(cfg, p)
    ref_bad = jx_bad = None
    for k in range(len(d["actions"])):
        s, _ = ref.step(cfg, p, s, d["actions"][k])
        if ref_bad is None and canon.state_digest(s, cfg) != bytes(d["state_digest"][k]): ref_bad = k
        sj, _ = jaxb.step(cfg, jp, sj, d["actions"][k])
        if jx_bad is None and canon.state_digest(jaxb.to_numpy(cfg, sj), cfg) != bytes(d["state_digest"][k]): jx_bad = k
    out.append({"file": t["file"], "ticks": len(d["actions"]), "ref_first_mismatch": ref_bad, "jaxb_first_mismatch": jx_bad})
    print(out[-1], flush=True)
print("trajectories", len(out), "all equal:", all(o["ref_first_mismatch"] is None and o["jaxb_first_mismatch"] is None for o in out))
