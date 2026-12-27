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


# ---- the judge on top of the strongest conventional search (after the independent check, VERIFICATION.md V1/B3): all computations of one AND two operations at every step
TWO = dict(kinds=("newpairs", "deeper"), turns=4, short=32, group=8)


def strong(key=0, count=48, seed=None):
    """The same search with its one free number tuned on practice problems. ``best of 32``: privileged choice from the shortlist."""
    t0, lib = time.time(), U.two_steps()
    grid = {x: U.loo(x) for x in (0.05, 0.1, 0.2, 0.3, 0.5)}
    tune = {x: U.exam(f, ("tune", key), ("practice",), count=24, turns=4, library=lib, short=32, group=8) for x, f in grid.items()}
    x = min(tune, key=lambda x: np.mean([np.mean(v["gain"]) for v in tune[x].values()]))
    arms = {"two-step loo": {"chosen": x, "exam": U.exam(grid[x], key, count=count, library=lib, **TWO)}, "best of 32": {"exam": U.exam(U.oracle(), key, count=count, library=lib, **TWO)}}
    M.save(f"building_strong_{key}", {"key": key, "tune": {str(g): mean(v) for g, v in tune.items()}, "arms": arms, "wall_s": round(time.time() - t0)})
    for g, v in arms.items():
        print("strong", key, g, v.get("chosen"), mean(v["exam"]), flush=True)


def store(seed=0, worlds=300):
    t0 = time.time()
    b = U.bank(seed, worlds, log=50)
    torch.save(b, f"{M.ART}/judge_bank_{seed}.pt")
    M.save(f"building_store_{seed}", {"seed": seed, "worlds": worlds, "states": len(b), "wall_s": round(time.time() - t0)})


def second(arm="all", seed=0, steps=2000, key=None, count=48, lr=1e-3, tag=""):
    """Judge of shortlists. Every seed has a bank, a starting network and an examination of its own; the arms of a seed share the bank."""
    t0, key = time.time(), 0 if key is None else key
    states = torch.load(f"{M.ART}/judge_bank_{seed}.pt", weights_only=False)
    torch.manual_seed(seed)
    net = U.Judge(32, 64, see=arm if arm in ("summary", "rows") else "all")
    h = U.learn_bank(net, states, steps, lr=lr, seed=seed, wrong=arm == "wrong")
    e = U.exam(U.judged(net), key, count=count, library=U.two_steps(), **TWO)
    M.save(f"building_second_{arm}{tag}_{seed}", {"arm": arm, "seed": seed, "key": key, "steps": steps, "cfg": net.cfg, "lr": lr, "learning": h, "exam": e, "wall_s": round(time.time() - t0)})
    torch.save({"state": net.state_dict(), "cfg": net.cfg}, f"{M.ART}/building_second_{arm}{tag}_{seed}.pt")
    print("second", arm, seed, h["taken_at"], h["kept_out_gain"], mean(e), flush=True)
