"""WS-REV supplementary probes, part 2 (reviewer scratch; not WS-STAT's pre-registered grid).
* HL/HG: the critical WAIT-only LFC cells (L-P1_wait_only, G-P1_wait_only; thermal, ignition) on the two half-banks
  (WS-STAT ran half-banks only for the full-rule P1/P4 cells, which sit far below the bars).
* FH<E>: a BINDING, seed-heterogeneous frozen control at S = 3 (kappa 4): frozen = an independent M2 draw at x_f = 0.05
  (an initialisation that triggers above chance in some seeds), E = 4 (fused) or 1 (CAM object path); candidate = M2
  at x_c = x_f + m / (o - r32), so delta_frozen = m exactly and frozen is the strongest control. frozen:lfc is read.
Labels: rng 'crucible6/statval-rev/v1/<type>/<cell>/<i>', streams '.../statval-rev-v1-<type>-<cell>-<i>/cand'."""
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
m = LV.margin("D3")
P1 = dict(model="M1", kappa=math.inf, S=5)
units = []
for t in ("thermal", "ignition"):
    for w, h in (("half_even", "H1"), ("half_odd", "H2")):
        units.append((t, f"HL{h[-1]}", M.Cell(f"HL{h[-1]}", target="wait_only", rule="repro", role="lfc", weights=w, **P1), "wait_only", "repro"))
        units.append((t, f"HG{h[-1]}", M.Cell(f"HG{h[-1]}", target="novel:wait_only", rule="gen_novel", role="lfc", weights=w, **P1), "wait_only", "gen"))
for t in ("intake", "thermal", "ignition", "mixing", "catalysis"):
    for E in (4, 1):
        units.append((t, f"FH{E}", M.Cell(f"FH{E}", model="M2", kappa=4.0, S=3, Ec=E, rule="repro", role="lfc"), "frozen", "repro"))
OUT.mkdir(parents=True, exist_ok=True)
XF = 0.05
for j, (t, name, cell, tgt, kind) in enumerate(units):
    if j % nsh != shard:
        continue
    dest = OUT / f"{t}_{name}.npz"
    if dest.exists():
        continue
    b = M.Bank(f"{EV}/bank_{t}.npz")
    if name.startswith("FH"):
        xc = XF + m / (b.o.mean() - b.r32.mean())
        sol = {"x": xc, "x_frozen": XF, "feasible": True,
               "delta_frozen": (xc - XF) * (b.o.mean() - b.r32.mean()),
               "frozen_mean": XF * b.o.mean() + (1 - XF) * b.r32.mean(), "random_mean": b.r.mean()}
        q = qv = None
    else:
        q, qv = M.weights(b.score, cell.weights), M.weights(b.score_v, cell.weights)
        sol = M.solve(b, cell, q)
        if not sol["feasible"]:
            continue
    t0, c0 = time.time(), time.process_time()
    rec = {k: [] for k in ("lfc", "boot", "seeds", "status_pass", "rand_lfc")}
    for i in range(N):
        rng = M.rng_for(f"crucible6/statval-rev/v1/{t}/{name}/{i}")
        d = M.draw(b, cell, sol["x"], rng, q, qv)
        tb = d["tables"]
        if name.startswith("FH"):
            fz = M.draw(b, cell, XF, rng)          # an independent M2 arm (its own seeds, worlds re-drawn below)
            # the frozen arm must sit on the SAME worlds: re-draw it on d's worlds with the same model
            S, W, E = cell.S, cell.W, cell.Ec
            ps = M._seed_rates(rng, XF, cell.kappa, S)
            idx = d["idx"]
            comp = rng.random((S, W, E, 2)) < ps[:, None, None, None]
            kc = rng.integers(0, 32, (S, W, E))
            tb["frozen"] = np.where(comp, b.O[idx].astype(float)[None, :, None, :],
                                    b.R[idx[None, :, None], kc].astype(float)).mean((2, 3))
        stream = f"crucible6/discovery/verify/disc/statval-rev-v1-{t}-{name}-{i}/cand"
        res = assemble(tb, stream, t, controller=False, proto=proto, repro_only=(kind == "repro"),
                       gen_novel_only=(kind == "gen"))
        ch = res["checks"]["reproducibility"] if kind == "repro" else res["checks"]["gen_novel"]
        tt = ch["tests"][tgt]
        rec["lfc"].append(lfc_pass(tt, proto)); rec["boot"].append(bootstrap_only(tt, proto))
        rec["seeds"].append(tt["per_seed"]["pass"]); rec["status_pass"].append(ch["status"] == "PASS")
        rec["rand_lfc"].append(lfc_pass(ch["tests"]["random"], proto))
    arr = {k: np.asarray(v) for k, v in rec.items()}
    meta = {"type": t, "cell": name, "spec": cell.spec(), "solution": {k: v for k, v in sol.items() if k in ("x", "x_frozen", "delta_frozen", "frozen_mean", "random_mean", "deltas")},
            "n": N, "wall_s": time.time() - t0, "cpu_s": time.process_time() - c0, "affinity": sorted(os.sched_getaffinity(0))}
    np.savez_compressed(dest, meta=np.asarray(json.dumps(meta, default=str)), **arr)
    print(f"{t} {name} x={sol['x']:.4f} lfc={arr['lfc'].mean()*100:.2f}% boot={arr['boot'].mean()*100:.2f}% status={arr['status_pass'].mean()*100:.2f}% ({meta['cpu_s']:.0f} cpu-s)", flush=True)
