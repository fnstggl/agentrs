"""WS-REV supplementary probes, part 3: the NUISANCE-set generalization compare at its own boundary (WS-STAT's
'not validated' item 3), routed exactly as statval.rule.assemble / DiscVerifier.verify route it:
compare(cand_nuis, {random_nuis, frozen_nuis, wait_nuis}, m, f'{stream}/gen-nuisance', paired=('frozen',)).
The candidate's nuisance mean is linear in x for M1 (x * mean OU) and M2 (x * mean OU + (1 - x) * mean RU), so the
boundary delta_c = m on the nuisance set is solved in closed form. Models P1, P4, P5 (WS-STAT's definitions)."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
EV, SRC, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
shard, nsh = (int(x) for x in sys.argv[4].split("/"))
N = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
sys.path.insert(0, SRC)
from crucible6.statval import models as M
from crucible6.statval.rule import lfc_pass, bootstrap_only
from crucible6.discovery import levels as LV
from crucible6.discovery.verifier import compare
proto = dict(LV.VERIFIER); m = LV.margin("D3")
base = {"P1": dict(model="M1", kappa=math.inf, S=5), "P4": dict(model="M2", kappa=4.0, S=5, Ec=4),
        "P5": dict(model="M2", kappa=4.0, S=3, Ec=4)}
units = [(t, p, c) for t in ("intake", "thermal", "ignition", "mixing", "catalysis") for p in base for c in ("random", "wait_only")]
OUT.mkdir(parents=True, exist_ok=True)
for j, (t, p, c) in enumerate(units):
    if j % nsh != shard:
        continue
    name = f"N-{p}_{c}"
    dest = OUT / f"{t}_{name}.npz"
    if dest.exists():
        continue
    b = M.Bank(f"{EV}/bank_{t}.npz")
    ou, ru, wtu = b.ou.mean(), b.ru.mean(), b.wtu.mean()
    ctrl = ru if c == "random" else wtu
    if base[p]["model"] == "M1":
        x = (m + ctrl) / ou
    else:
        x = (m + ctrl - ru) / (ou - ru)
    if not 0 <= x <= 1:
        print(t, name, "infeasible", x); continue
    cell = M.Cell(name, role="lfc", **base[p])
    t0, c0 = time.time(), time.process_time()
    rec = {k: [] for k in ("lfc", "boot", "status_pass", "excess")}
    for i in range(N):
        rng = M.rng_for(f"crucible6/statval-rev/v1/{t}/{name}/{i}")
        tb = M.draw(b, cell, x, rng)["tables"]
        stream = f"crucible6/discovery/verify/disc/statval-rev-v1-{t}-{name}-{i}/cand"
        nu = compare(tb["cand_nuis"], {"random": tb["random_nuis"], "frozen": tb["frozen_nuis"], "wait_only": tb["wait_nuis"]},
                     m, f"{stream}/gen-nuisance", paired=("frozen",), proto=proto)
        tt = nu["tests"][c]
        rec["lfc"].append(lfc_pass(tt, proto)); rec["boot"].append(bootstrap_only(tt, proto))
        rec["status_pass"].append(nu["status"] == "PASS"); rec["excess"].append(tt["delta"])
    arr = {k: np.asarray(v) for k, v in rec.items()}
    meta = {"type": t, "cell": name, "x": x, "n": N, "truth": {"cand": (x * ou if base[p]["model"] == "M1" else x * ou + (1 - x) * ru), "ctrl": ctrl},
            "cpu_s": time.process_time() - c0, "affinity": sorted(os.sched_getaffinity(0))}
    np.savez_compressed(dest, meta=np.asarray(json.dumps(meta, default=str)), **arr)
    print(f"{t} {name} x={x:.4f} lfc={arr['lfc'].mean()*100:.2f}% boot={arr['boot'].mean()*100:.2f}% mean excess {arr['excess'].mean():.4f} ({meta['cpu_s']:.0f} cpu-s)", flush=True)
