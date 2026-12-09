"""WS-REV supplementary probes, part 4: what drives the seed-heterogeneous frozen result (FH, part 2).
* FH4x: FH4 (candidate M2 kappa 4 S 3 E 4 at x_c; frozen independent M2 kappa 4 at x_f = 0.05, E 4) on fresh indices
  i = 2000..5999 (same labels as part 2, so the cells pool to n = 6,000).
* FHh: as FH4 but the frozen arm homogeneous (kappa inf at x_f): isolates the frozen arm's seed heterogeneity.
* FH5: as FH4 with S = 5 (both arms): does the S = 5 seed count remove it?
* K1, K2: the candidate alone with stronger seed heterogeneity (M2, kappa 1 / 2, S 3, E 4) against the homogeneous
  random control at its boundary (random LFC): is kappa 4 (WS-STAT's choice) the edge of the safe region?
Labels 'crucible6/statval-rev/v1/<type>/<cell>/<i>' as in parts 1-3."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
EV, SRC, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
shard, nsh = (int(x) for x in sys.argv[4].split("/"))
sys.path.insert(0, SRC)
from crucible6.statval import models as M
from crucible6.statval.rule import assemble, lfc_pass, bootstrap_only
from crucible6.discovery import levels as LV
proto = dict(LV.VERIFIER); m = LV.margin("D3"); XF = 0.05
TY = ("intake", "thermal", "ignition", "mixing", "catalysis")
units = []
for t in TY:
    units.append((t, "FH4x", "FH4", dict(S=3, kc=4.0, kf=4.0), 2000, 6000))
    units.append((t, "FHh", "FHh", dict(S=3, kc=4.0, kf=math.inf), 0, 2000))
    units.append((t, "FH5", "FH5", dict(S=5, kc=4.0, kf=4.0), 0, 2000))
    units.append((t, "K1", "K1", dict(S=3, kappa=1.0), 0, 2000))
    units.append((t, "K2", "K2", dict(S=3, kappa=2.0), 0, 2000))
OUT.mkdir(parents=True, exist_ok=True)
for j, (t, fname, label, kw, i0, i1) in enumerate(units):
    if j % nsh != shard:
        continue
    dest = OUT / f"{t}_{fname}.npz"
    if dest.exists():
        continue
    b = M.Bank(f"{EV}/bank_{t}.npz")
    if label.startswith("K"):
        cell = M.Cell(label, model="M2", kappa=kw["kappa"], S=kw["S"], Ec=4, target="random", rule="repro", role="lfc")
        sol = M.solve(b, cell); x = sol["x"]; tgt = "random"
        info = {"x": x, "deltas": sol.get("deltas")}
    else:
        cell = M.Cell(label, model="M2", kappa=kw["kc"], S=kw["S"], Ec=4, rule="repro", role="lfc")
        x = XF + m / (b.o.mean() - b.r32.mean()); tgt = "frozen"
        info = {"x": x, "x_frozen": XF, "kappa_frozen": str(kw["kf"]),
                "frozen_mean": XF * b.o.mean() + (1 - XF) * b.r32.mean(), "random_mean": b.r.mean()}
    t0, c0 = time.time(), time.process_time()
    rec = {k: [] for k in ("i", "lfc", "boot", "seeds", "status_pass")}
    for i in range(i0, i1):
        rng = M.rng_for(f"crucible6/statval-rev/v1/{t}/{label}/{i}")
        d = M.draw(b, cell, x, rng)
        tb = d["tables"]
        if not label.startswith("K"):
            if label == "FH4":
                M.draw(b, cell, XF, rng)           # keep the stream identical to part 2's FH4 (it drew and discarded one arm)
            S, W, E = cell.S, cell.W, cell.Ec
            ps = M._seed_rates(rng, XF, kw["kf"], S)
            idx = d["idx"]
            comp = rng.random((S, W, E, 2)) < ps[:, None, None, None]
            kc = rng.integers(0, 32, (S, W, E))
            tb["frozen"] = np.where(comp, b.O[idx].astype(float)[None, :, None, :],
                                    b.R[idx[None, :, None], kc].astype(float)).mean((2, 3))
        stream = f"crucible6/discovery/verify/disc/statval-rev-v1-{t}-{label}-{i}/cand"
        res = assemble(tb, stream, t, controller=False, proto=proto, repro_only=True)
        ch = res["checks"]["reproducibility"]; tt = ch["tests"][tgt]
        rec["i"].append(i); rec["lfc"].append(lfc_pass(tt, proto)); rec["boot"].append(bootstrap_only(tt, proto))
        rec["seeds"].append(tt["per_seed"]["pass"]); rec["status_pass"].append(ch["status"] == "PASS")
    arr = {k: np.asarray(v) for k, v in rec.items()}
    meta = {"type": t, "cell": fname, "label": label, "spec": cell.spec(), "solution": info, "x": x, "n": len(arr["i"]),
            "i_range": [i0, i1], "cpu_s": time.process_time() - c0, "affinity": sorted(os.sched_getaffinity(0))}
    np.savez_compressed(dest, meta=np.asarray(json.dumps(meta, default=str)), **arr)
    print(f"{t} {fname} x={x:.4f} lfc={arr['lfc'].mean()*100:.2f}% boot={arr['boot'].mean()*100:.2f}% status={arr['status_pass'].mean()*100:.2f}% n={len(arr['i'])} ({meta['cpu_s']:.0f} cpu-s)", flush=True)
