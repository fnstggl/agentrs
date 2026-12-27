"""Few labelled rows: does experience make a better judge of new computations than exact leave-one-out error? (FAILURE_LEDGER V11, prediction 1)

Arms: ``all``; ``summary`` (numbers per candidate, no rows); ``rows`` (not told which operation it is); ``wrong`` (gains shuffled among candidates while learning).
Opponents, all with the same labelled rows and the same candidates: leave-one-out greedy (threshold tuned on practice problems), fit greedy (number of nodes tuned on practice
problems), privileged greedy. Development key 0; confirmatory keys are 1000 + seed."""
import time

import numpy as np
import torch

from swm2.investigation import builder as U
from swm2.investigation import meta as M

mean = lambda e: {k: round(float(np.mean(v["gain"])), 3) for k, v in e.items()}


def conventional(key=0, count=48, name=None):
    """Baselines with their one free number chosen on practice problems of another key."""
    t0, out = time.time(), {}
    grid = {**{f"loo {x}": U.loo(x) for x in (0.0, 0.02, 0.05, 0.1, 0.2)}, **{f"fit {k}": U.fitted(k) for k in (1, 2, 3, 4)}}
    tune = {g: U.exam(f, ("tune", key), ("practice",), count=count) for g, f in grid.items()}
    for fam in ("loo", "fit"):
        g = min((g for g in grid if g.startswith(fam)), key=lambda g: np.mean([np.mean(v["gain"]) for v in tune[g].values()]))
        out[fam] = {"chosen": g, "exam": U.exam(grid[g], key, count=count)}
    out["loo default"] = {"exam": U.exam(U.loo(), key, count=count)}
    out["privileged"] = {"exam": U.exam(U.oracle(), key, count=count)}
    M.save(name or f"building_conventional_{key}", {"key": key, "tune": {g: mean(v) for g, v in tune.items()}, "arms": out, "wall_s": round(time.time() - t0)})
    for g, v in out.items():
        print(g, v.get("chosen"), mean(v["exam"]), flush=True)


def judge(arm="all", seed=0, steps=1000, key=None, d=32, wide=64, lr=1e-3, count=48, tag=""):
    t0, key = time.time(), 0 if key is None else key
    torch.manual_seed(seed)
    net = U.Judge(d, wide, see=arm if arm in ("summary", "rows") else "all")
    h = U.learn(net, steps, U.practice(16), lr=lr, seed=seed, log=100, wrong=arm == "wrong")
    e = U.exam(U.judged(net), key, count=count)
    M.save(f"building_{arm}{tag}_{seed}", {"arm": arm, "seed": seed, "key": key, "steps": steps, "cfg": net.cfg, "lr": lr, "learning": h, "exam": e, "wall_s": round(time.time() - t0)})
    torch.save({"state": net.state_dict(), "cfg": net.cfg}, f"{M.ART}/building_{arm}{tag}_{seed}.pt")
    print("judge", arm, seed, mean(e), flush=True)
