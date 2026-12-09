"""WS-REV supplementary least-favourable-configuration cells (reviewer scratch; not part of WS-STAT's pre-registered
grid). Uses WS-STAT's committed banks and its statval.models / statval.rule code unchanged; only new cell
parameters and an E = 1 frozen control are added here.

S3 configurations that WS-STAT ran only as full-rule cells (P5: M2 kappa 4 S 3 Ec 4; P6: M2 kappa 4 S 3 Ec 1):
  L5/L6_<c>: reproducibility LFC of control c (wait_only, replay) at its own boundary;
  G5/G6_<c>: test-novel generalization compare LFC (random, wait_only) at its own boundary;
  F6: P6 at the random boundary with the frozen control drawn as a CAM-like ObjectArm frozen (E = 1 episode per
      (seed, world), as scoring.learner_arm builds it with object_episodes = 1), so frozen also sits at its boundary;
      the frozen test's LFC (seed-paired) is read.
Labels: rng 'crucible6/statval-rev/v1/<type>/<cell>/<i>', bootstrap stream
'crucible6/discovery/verify/disc/statval-rev-v1-<type>-<cell>-<i>/cand'."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np

EV, SRC, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
shard, nsh = (int(x) for x in sys.argv[4].split("/"))
N = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
sys.path.insert(0, SRC)
from crucible6.statval import models as M
from crucible6.statval.rule import assemble, lfc_pass, bootstrap_only
from crucible6.discovery import levels as LV

proto = dict(LV.VERIFIER)
TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
cfgs = {"5": dict(model="M2", kappa=4.0, S=3, Ec=4), "6": dict(model="M2", kappa=4.0, S=3, Ec=1)}
cells = []
for p, kw in cfgs.items():
    for c in ("wait_only", "contingency_shuffled_replay"):
        cells.append((f"L{p}_{c}", M.Cell(f"L{p}_{c}", target=c, rule="repro", role="lfc", **kw), c, "repro"))
    for c in ("random", "wait_only"):
        cells.append((f"G{p}_{c}", M.Cell(f"G{p}_{c}", target=f"novel:{c}", rule="gen_novel", role="lfc", **kw), c, "gen"))
cells.append(("F6", M.Cell("F6", target="random", rule="repro", role="lfc", **cfgs["6"]), "frozen", "repro"))
units = [(t, c) for t in TYPES for c in cells]
OUT.mkdir(parents=True, exist_ok=True)
for j, (t, (name, cell, tgt, kind)) in enumerate(units):
    if j % nsh != shard:
        continue
    dest = OUT / f"{t}_{name}.npz"
    if dest.exists():
        continue
    b = M.Bank(f"{EV}/bank_{t}.npz")
    sol = M.solve(b, cell)
    if not sol["feasible"]:
        json.dump({"type": t, "cell": name, "solution": sol}, open(OUT / f"{t}_{name}.infeasible.json", "w"), default=str)
        continue
    t0, c0 = time.time(), time.process_time()
    rec = {k: [] for k in ("lfc", "boot", "seeds", "wfrac", "rand_lfc", "status_pass")}
    for i in range(N):
        rng = M.rng_for(f"crucible6/statval-rev/v1/{t}/{name}/{i}")
        d = M.draw(b, cell, sol["x"], rng)
        tb = d["tables"]
        if name == "F6":
            tb["frozen"] = M._pool_seeds(rng, b.R, d["idx"], cell.S, E=1)
        stream = f"crucible6/discovery/verify/disc/statval-rev-v1-{t}-{name}-{i}/cand"
        res = assemble(tb, stream, t, controller=False, proto=proto, repro_only=(kind == "repro"),
                       gen_novel_only=(kind == "gen"))
        ch = res["checks"]["reproducibility"] if kind == "repro" else res["checks"]["gen_novel"]
        tt = ch["tests"][tgt]
        rec["lfc"].append(lfc_pass(tt, proto)); rec["boot"].append(bootstrap_only(tt, proto))
        rec["seeds"].append(tt["per_seed"]["pass"]); rec["wfrac"].append(tt["world_positive_fraction"])
        rec["rand_lfc"].append(lfc_pass(ch["tests"]["random"], proto)); rec["status_pass"].append(ch["status"] == "PASS")
    arr = {k: np.asarray(v) for k, v in rec.items()}
    meta = {"type": t, "cell": name, "spec": cell.spec(), "x": sol["x"], "deltas": sol.get("deltas"), "n": N,
            "wall_s": time.time() - t0, "cpu_s": time.process_time() - c0, "affinity": sorted(os.sched_getaffinity(0))}
    np.savez_compressed(dest, meta=np.asarray(json.dumps(meta, default=str)), **arr)
    print(f"{t} {name} x={sol['x']:.4f} lfc={arr['lfc'].mean()*100:.2f}% boot={arr['boot'].mean()*100:.2f}% "
          f"({meta['cpu_s']:.0f} cpu-s)", flush=True)
