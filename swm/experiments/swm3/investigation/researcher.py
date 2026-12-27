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


blank = lambda f: torch.cat([f[..., :N.NF], f[..., N.NF:] * 0], -1)                          # the readings of kept-out rows are missing, everything else is seen
other = lambda f: torch.cat([f[..., :N.NF], torch.roll(f[..., N.NF:], 1, 0)], -1)              # ... or belong to the neighbour
KEEP = 0.25
# second version: a quarter of the learning rows gets no gradient, its loss can be read at every decision and picks the checkpoint (in all arms but ``allrows``)
HOW2 = {"seen": dict(J=0), "trials": dict(J=2), "hidden": dict(J=0, seen=blank), "dark": dict(J=0, seen=hide), "allrows": dict(J=0)}


def run2(arm, seed, width=48, experience=EXPERIENCE, base=400):
    best, keep = json.load(open(os.path.join(M.RUNS, "recursion_tune.json")))["best"], 0.0 if arm == "allrows" else KEEP
    torch.manual_seed(9000 + seed)
    who, ev, t0, done = N.Researcher(width, sight=N.KEPT), N.IndependentEvaluator(base + seed, count=16, keep=keep), time.process_time(), 0
    out, use = {"arm": arm, "seed": seed, "keep": keep, "curve": {}, "evaluator": ev.digest, "practice": []}, dict(HOW2[arm])
    J = use.pop("J")
    for upto in experience:
        if upto > done:
            who, _, rec = N.modify(N.Fixed(adamw(best["rules"])), who, ("research practice 2", seed, done), upto - done, how=HOW2[arm], keep=keep)
            out["practice"].append({"steps": upto - done, "loss": rec["loss"][::10], "cpu_s": rec["cpu_s"]})
            done = upto
        out["curve"][upto] = ev.measure(who, J, **use)
        print(arm, seed, upto, {k: round(float(np.mean(v)), 4) for k, v in out["curve"][upto].items()}, round(time.process_time() - t0), "s", flush=True)
    if arm in ("seen", "trials"):
        I = {"hidden": dict(seen=blank), "neighbours": dict(seen=other), "nothing": dict(seen=hide)}
        out["interventions"] = {k: ev.measure(who, J, **v) for k, v in I.items()}
        print(arm, seed, {k: round(float(np.mean(v["unseen"])), 4) for k, v in out["interventions"].items()}, flush=True)
    M.save(f"researcher2_{arm}_{seed}", dict(out, cpu_s=round(time.process_time() - t0, 1)))
    torch.save({"state": who.state_dict(), "cfg": who.cfg}, f"{M.ART}/researcher2_{arm}_{seed}.pt")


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
    """Controlled replacement: what is knowledge about the single problem worth, and which observation shows it? Development targets only (seed 0).
    ``rules`` fixed rules (AdamW grid, the universal rule, variations of it) train every fresh network. Who picks: nobody (best for all, chosen on the other sets);
    privileged per set or per problem (picks on one half of the judging rows, is scored on the other); the loss on the training rows, or on a quarter of the learning
    rows kept out of the trial, after 8, 16, 32 or all steps. ``few``: the same choice among three rules only (0.3x, 1x, 3x the universal step size), what a researcher could afford."""
    d, ev = json.load(open(os.path.join(M.RUNS, "researcher_rules.json"))), N.IndependentEvaluator(300 + seed, count=16)
    r = S.rng("headroom", seed)
    u = np.array(d["universal"])
    Z = [adamw(lr) for lr in LRS] + [torch.tensor(u, dtype=torch.float32), shifted(u, 0.3), shifted(u, 3)]
    Z += [torch.tensor(np.clip(u + r.normal(0, s, R.D), -1.25, 1.25), dtype=torch.float32) for s in np.resize([0.2, 0.5, 1.0], rules - len(Z))]
    few, out = [len(LRS), len(LRS) + 1, len(LRS) + 2], {}
    for t in ev.new:
        half = [(t.ep["Xq"][:, k::2], t.ep["yq"][:, k::2]) for k in (0, 1)]
        T, res, seen, cut, full = t.T + 2 * N.CHUNK, [], {}, 3 * t.n // 4, t.rows
        inner = torch.as_tensor(np.stack([r.permuted(np.tile(np.arange(cut), (t.B, 1)), axis=1)[:, :min(cut, full.shape[2])] for _ in range(80)]))
        with torch.no_grad():
            P0, C0 = t.init(1), t.init(0)
            q0 = [t._f(P0, *h) for h in half]
            for z in Z:
                P, _, rec = N.drive(N.Fixed(z), t, P0, T, None, False, 1)
                res.append(torch.stack([N.outcome(t._f(P, *h) / q) for h, q in zip(half, q0)]))
                seen.setdefault("train_end", []).append(torch.nan_to_num(rec["loss"][:, -8:], nan=1e3).mean(1))
                t.rows = inner                                                               # the trial does not touch the last quarter of the learning rows
                for k in (8, 16, 32, T):
                    P, _, rec = N.drive(N.Fixed(z), t, C0, k, None, False, 0)
                    seen.setdefault(f"train_{k}" if k != T else "train_inner_end", []).append(torch.nan_to_num(rec["loss"][:, -3:], nan=1e3).mean(1))
                    seen.setdefault(f"kept_{k}" if k != T else "kept_end", []).append(torch.nan_to_num(t._f(P, t.ep["X"][:, cut:], t.ep["y"][:, cut:]), nan=1e3))
                t.rows = full
        A = torch.stack(res)                                                                 # rules, halves, problems
        i = torch.arange(t.B)
        pick = {"per_problem": (A[:, 1].argmin(0), A[:, 0].argmin(0)), "per_set": (A[:, 1].mean(1).argmin().expand(t.B), A[:, 0].mean(1).argmin().expand(t.B))}
        for k, v in seen.items():
            v = torch.stack(v)
            pick[k], pick[f"{k}_set"] = (v.argmin(0),) * 2, (v.mean(1).argmin().expand(t.B),) * 2
            pick[f"{k}_few"] = (torch.tensor(few)[v[few].argmin(0)],) * 2
        for k, (a, b) in pick.items():
            out.setdefault(k, []).append(float((A[a, 0, i] + A[b, 1, i]).mean() / 2))
        out.setdefault("few_privileged", []).append(float((A[few][A[few][:, 1].argmin(0), 0, i] + A[few][A[few][:, 0].argmin(0), 1, i]).mean() / 2))
        out.setdefault("each_rule", []).append(A.mean((1, 2)).tolist())
    E = np.array(out.pop("each_rule"))
    out.update(universal=E[:, len(LRS)].tolist(), best_for_all=[float(E[i, np.delete(E, i, 0).mean(0).argmin()]) for i in range(len(E))])
    M.save(f"researcher_headroom_{seed}", {"scores": out, "rules": len(Z), "sets": len(E)})
    print("headroom", {k: round(float(np.mean(v)), 4) for k, v in out.items()}, flush=True)
