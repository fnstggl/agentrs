# IMPL-A in-process dev check (clr.bench.calibrate harness, dev seeds; not the evaluator). Usage: python devcheck_inprocess.py FAMILY v0p|v1 SEED KWARGS_JSON [CONFIG_JSON]
import sys, time, json
import numpy as np
sys.path.insert(0, "src")
from clr.bench import make
from clr.bench.calibrate import run_episode, summarize
from clr.candidates.vcen import build_v0p, build_v1
fam, factory, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
kw = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
cfg = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
ep = make(fam, cfg, seed)
spec = {"in_dim": ep.in_dim, "out_dim": ep.out_dim, "kind": ep.kind}
if ep.kind == "classification": spec["out_dim"] = ep.n_classes
L = {"v0p": build_v0p, "v1": build_v1}[factory](spec, seed=seed, **kw)
t = time.time()
run = run_episode(ep, L)
s = summarize(ep, run)
print(fam, factory, kw, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}, "wall", round(time.time()-t,1), "bytes", run["persistent_bytes"])
d = L.diagnostics()
for sl in d["slots"]:
    print({k: v for k, v in sl.items() if k in ("versions", "decisions", "lam_f", "n_per_version", "cue_groups")})
