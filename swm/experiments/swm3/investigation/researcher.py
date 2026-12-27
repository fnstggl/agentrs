"""Milestones one and two: a researcher investigates how a network learns, constructs a stateful learning algorithm, and is judged by fresh networks.

Arms (same network, same practice problems, same number of practice steps):
  full     two trials of its own choice, observations of trials and of the running training
  blind    trained and used without any observation (a learned schedule: prior knowledge only)
  notrial  observes the running training only; the steps of the trials go into training instead
  chance   trials with random rules, outcomes observed
Interventions on the finished 'full' researcher: outcomes hidden, outcomes swapped between problems, trials replaced by random or by one fixed pair.
Every comparison is at the same total number of training steps. ``experience``: how much practice came before (0 = none)."""
import json
import os
import time

import numpy as np
import torch

from swm2.investigation import meta as M
from swm2.investigation import nested as N
from swm2.investigation import rule as R
from swm2.investigation import sources as S

adamw = lambda lr: R.inverse(lr=lr, wd=1e-4)
hide = lambda f: torch.cat([f[..., :6], f[..., 6:] * 0], -1)


def swap(f):
    return torch.cat([f[..., :6], torch.roll(f[..., 6:], 1, 0)], -1)                          # what happened to the neighbour


def in_trials(g):
    """The change applies to observations made during trials only."""
    return lambda f: torch.where(f[..., 5:6] > 0, g(f), f)


def chance(key):
    r = S.rng("chance", *key)
    return [torch.tensor(np.clip(R.inverse(lr=2e-3, wd=1e-4).numpy() + r.normal(0, 0.5, R.D), -1, 1), dtype=torch.float32) for _ in range(2)]


HOW = {"full": {}, "blind": dict(seen=hide), "notrial": dict(J=0), "chance": dict(probes=chance)}
EXPERIENCE = (0, 60, 240, 960)


def run(arm, seed, width=48):
    best = json.load(open(os.path.join(M.RUNS, "recursion_tune.json")))["best"]
    torch.manual_seed(9000 + seed)
    who, ev, out, t0 = N.Researcher(width), N.IndependentEvaluator(300, count=16), {"arm": arm, "seed": seed, "how": sorted(HOW[arm]), "curve": {}}, time.process_time()
    out["evaluator"], done = ev.digest, 0
    use = dict(HOW[arm])
    J = use.pop("J", 2)
    for upto in EXPERIENCE:
        if upto > done:
            who, _, rec = N.modify(N.Fixed(adamw(best["rules"])), who, ("research practice", seed, done), upto - done, how=HOW[arm])
            out.setdefault("practice", []).append({"steps": upto - done, "loss": rec["loss"][::10], "cpu_s": rec["cpu_s"]})
            done = upto
        out["curve"][upto] = ev.measure(who, J, **use)
        print(arm, seed, upto, {k: round(float(np.mean(v)), 4) for k, v in out["curve"][upto].items()}, round(time.process_time() - t0), "s", flush=True)
    out["digest"] = N.digest(who)
    if arm == "full":
        pair = lambda key: [adamw(best["targets"] / 3), adamw(best["targets"] * 3)]
        I = {"hidden_all": dict(seen=hide), "hidden_trials": dict(seen=in_trials(hide)), "swapped_all": dict(seen=swap), "swapped_trials": dict(seen=in_trials(swap)), "random_trials": dict(probes=chance), "fixed_trials": dict(probes=pair)}
        out["interventions"] = {k: ev.measure(who, 2, **v) for k, v in I.items()}
        out["interventions"]["no_trials"] = ev.measure(who, 0)
        print(arm, seed, {k: round(float(np.mean(v["unseen"])), 4) for k, v in out["interventions"].items()}, flush=True)
    M.save(f"researcher_{arm}_{seed}", dict(out, cpu_s=round(time.process_time() - t0, 1)))
    torch.save({"state": who.state_dict(), "cfg": who.cfg}, f"{M.ART}/researcher_{arm}_{seed}.pt")


def opponents(tries=250):
    """Rules that look at nothing, on the same judge: AdamW grid; the best of ``tries`` random universal rules chosen on practice problems (as much computation as one researcher's practice)."""
    ev, out, t0 = N.IndependentEvaluator(300, count=16), {}, time.process_time()
    for lr in (3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2):
        out[f"adamw_{lr}"] = ev.measure(N.Fixed(adamw(lr)))
    pr = N.IndependentEvaluator(301, count=2)
    pr.near = [N.Targets(("opponents", i), 12, "practice") for i in range(24)]
    r, res = S.rng("opponents"), []
    for i in range(tries):
        z = r.uniform(-1, 1, R.D)
        if i % 2 and res:                                                                    # half of the tries refine the best so far
            z = np.clip(min(res, key=lambda x: x[0])[1] + r.normal(0, 0.15, R.D), -1, 1)
        res.append((float(np.mean(pr.measure(N.Fixed(z), sets=("near",))["near"])), z))
        if time.process_time() - t0 > 400:
            break
    b = min(res, key=lambda x: x[0])
    out["universal"] = ev.measure(N.Fixed(b[1]))
    M.save("researcher_opponents", {"evaluator": ev.digest, "scores": out, "universal_rule": b[1].round(4).tolist(), "universal_practice": b[0], "tries": len(res), "cpu_s": round(time.process_time() - t0, 1)})
    print({k: {a: round(float(np.mean(x)), 4) for a, x in v.items()} for k, v in out.items()}, flush=True)
