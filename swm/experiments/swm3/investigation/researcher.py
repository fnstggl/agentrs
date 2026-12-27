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
    who, ev, out, t0 = N.Researcher(width), N.IndependentEvaluator(300 + seed, count=16), {"arm": arm, "seed": seed, "how": sorted(HOW[arm]), "curve": {}}, time.process_time()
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


def tuned(rules, t):
    """Conventional tuning on every single problem at the same number of steps: each rule is tried for 8 steps on a copy, the one with the lowest loss trains the fresh network."""
    with torch.no_grad():
        L = torch.stack([N.drive(N.Fixed(z), t, t.init(0), N.CHUNK, None, True)[2]["loss"][:, -3:].mean(1) for z in rules], 1)
        z = torch.stack([torch.as_tensor(q, dtype=torch.float32) for q in rules])[torch.nan_to_num(L, nan=9e9).argmin(1)]
        return round(float(N.research(lambda f, h=None: (z[:, None].expand(-1, f.shape[1], -1), h), t, 0, t.T + (2 - len(rules)) * N.CHUNK, graph=False)), 5)


LRS = (3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2)


def shifted(z, f):
    """The same rule with its step size multiplied by ``f``."""
    d = R.inverse(lr=1e-3 * f, wd=1e-4) - R.inverse(lr=1e-3, wd=1e-4)
    return (torch.as_tensor(z, dtype=torch.float32) + d).clamp(-1.25, 1.25)


def opponents(tries=250):
    """Everything here is chosen on practice problems: the best of ``tries`` random universal rules (as much computation as one researcher's practice), and the best pair of rules to choose between per problem."""
    t0, pr = time.process_time(), N.IndependentEvaluator(301, count=2)
    pr.near = [N.Targets(("opponents", i), 12, "practice") for i in range(24)]
    r, res = S.rng("opponents"), []
    for i in range(tries):
        z = r.uniform(-1, 1, R.D)
        if i % 2 and res:                                                                    # half of the tries refine the best so far
            z = np.clip(min(res, key=lambda x: x[0])[1] + r.normal(0, 0.15, R.D), -1, 1)
        res.append((float(np.mean(pr.measure(N.Fixed(z), sets=("near",))["near"])), z))
    b = min(res, key=lambda x: x[0])
    pairs = {f"adamw {x} {y}": (adamw(x), adamw(y)) for i, x in enumerate(LRS) for y in LRS[i + 1:]}
    pairs.update({f"universal x{x} x{y}": (shifted(b[1], x), shifted(b[1], y)) for x, y in ((0.3, 1), (1, 3), (0.5, 2), (0.3, 3), (0.2, 1), (1, 5))})
    sc = {k: float(np.mean([tuned(v, t) for t in pr.near])) for k, v in pairs.items()}
    k = min(sc, key=sc.get)
    M.save("researcher_rules", {"universal": b[1].tolist(), "universal_practice": b[0], "tries": len(res), "pair": k, "pair_rules": [np.asarray(z, float).tolist() for z in pairs[k]], "pairs_practice": sc, "cpu_s": round(time.process_time() - t0, 1)})
    print("universal", round(b[0], 4), "pair", k, round(sc[k], 4), flush=True)


def judged(seed):
    """The opponents on the unseen targets of one seed."""
    d, ev = json.load(open(os.path.join(M.RUNS, "researcher_rules.json"))), N.IndependentEvaluator(300 + seed, count=16)
    out = {f"adamw_{lr}": ev.measure(N.Fixed(adamw(lr))) for lr in LRS}
    out["universal"] = ev.measure(N.Fixed(d["universal"]))
    out["tuned_per_problem"] = {k: [tuned([torch.tensor(z, dtype=torch.float32) for z in d["pair_rules"]], t) for t in ts] for k, ts in (("unseen", ev.new), ("near", ev.near))}
    M.save(f"researcher_opponents_{seed}", {"seed": seed, "evaluator": ev.digest, "scores": out})
    print(seed, {k: {a: round(float(np.mean(x)), 4) for a, x in v.items()} for k, v in out.items()}, flush=True)


def headroom(seed=0, rules=64):
    """Controlled replacement: what is knowledge about the single problem worth, and how much of it does a short trial show? Development targets only (seed 0).
    ``rules`` fixed rules (AdamW grid, the universal rule, variations of it) train every fresh network. Who picks: nobody (best for all), privileged per set or per problem
    (picks on one half of the judging rows, is scored on the other), the final practice loss, a trial of 8, 16 or 32 steps."""
    d, ev = json.load(open(os.path.join(M.RUNS, "researcher_rules.json"))), N.IndependentEvaluator(300 + seed, count=16)
    r = S.rng("headroom", seed)
    u = np.array(d["universal"])
    Z = [adamw(lr) for lr in LRS] + [torch.tensor(u, dtype=torch.float32)] + [torch.tensor(np.clip(u + r.normal(0, s, R.D), -1.25, 1.25), dtype=torch.float32) for s in np.resize([0.2, 0.5, 1.0], rules - len(LRS) - 1)]
    out = {}
    for t in ev.new:
        half = [(t.ep["Xq"][:, k::2], t.ep["yq"][:, k::2]) for k in (0, 1)]
        T, res, seen = t.T + 2 * N.CHUNK, [], {k: [] for k in (8, 16, 32, "end")}
        with torch.no_grad():
            P0 = t.init(1)
            q0 = [t._f(P0, *h) for h in half]
            for z in Z:
                P, _, rec = N.drive(N.Fixed(z), t, P0, T, None, False, 1)
                res.append(torch.stack([N.outcome(t._f(P, *h) / q) for h, q in zip(half, q0)]))
                L = torch.nan_to_num(N.drive(N.Fixed(z), t, t.init(0), 32, None, False)[2]["loss"], nan=1e3)
                for k in (8, 16, 32):
                    seen[k].append(L[:, k - 3:k].mean(1))
                seen["end"].append(torch.nan_to_num(rec["loss"][:, -8:], nan=1e3).mean(1))
        A = torch.stack(res)                                                                 # rules, halves, problems
        i = torch.arange(t.B)
        pick = {"per_problem": (A[:, 1].argmin(0), A[:, 0].argmin(0)), "per_set": (A[:, 1].mean(1).argmin().expand(t.B), A[:, 0].mean(1).argmin().expand(t.B))}
        pick.update({f"loss_{k}": (torch.stack(v).argmin(0),) * 2 for k, v in seen.items()})
        for k, (a, b) in pick.items():
            out.setdefault(k, []).append(float((A[a, 0, i] + A[b, 1, i]).mean() / 2))
        out.setdefault("each_rule", []).append(A.mean((1, 2)).tolist())
    E = np.array(out.pop("each_rule"))
    out.update(universal=E[:, len(LRS)].tolist(), best_for_all=[float(np.delete(E, i, 0).mean(0).argmin()) for i in range(len(E))])
    out["best_for_all"] = [float(E[i, int(k)]) for i, k in enumerate(out["best_for_all"])]    # chosen on the other sets
    M.save(f"researcher_headroom_{seed}", {"scores": out, "rules": rules, "sets": len(E)})
    print("headroom", {k: round(float(np.mean(v)), 4) for k, v in out.items()}, flush=True)
