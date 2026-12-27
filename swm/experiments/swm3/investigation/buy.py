"""The same credit rule on real learning: buy groups of inputs (4 units) or try them first (1 unit, no gain of its own), 12 units in all.

Opponents: every fixed plan "try p groups, then buy the b that looked best" (p, b chosen on the practice problems), the same with a fitted regression from
trial to worth, buying one after another by the investigator's own cross-checked loss, random actions. Ceiling: the best affordable set in hindsight."""
import itertools
import time

import numpy as np
import torch

from swm2.investigation import decide as D
from swm2.investigation import evidence as E
from swm2.investigation import meta as M
from swm2.investigation import pilots as P

ARMS = {"full": {}, "myopic": dict(horizon=0), "shuffled": dict(shuffle=True), "hopeful": {}, "relative": dict(relative=True), "bound": {}, "both": dict(relative=True)}      # rule 7 of twins.py; "hopeful" = the old rule, where the head that explores also decides
SIZE = dict(d=96, blocks=2, depth=2, slots=8)
G = P.G


def plan(p, b, w=None, keep=9e9):
    """Try the first p groups (names are random), then buy the b best by trial result; without a trial a group counts as average. ``w``: regression weights.
    ``keep``: a group is bought only if it looked at least this good (lower is better), so the plan may stop early."""
    def f(env):
        i = np.arange(env.B)
        o = np.argsort(env.name, 1)                                                          # neutral order
        has, tried = env._has().astype(bool), env.pil > 0
        g = env.t["pilot"][env.ix]
        s = g[:, :, 0] if w is None else g @ w[:3] + w[3]
        s = np.where(tried, s, np.where(tried.any(1), 0, 0)[:, None] + (0 if w is None else w[4]))
        s = np.where(has, 9e9, s + 1e-9 * env.name)
        nt = tried.sum(1)
        a = np.full(env.B, 2 * G)
        t = nt < p
        a[t] = o[i[t], np.minimum(nt[t], G - 1)]
        t = ~t & (has.sum(1) < b)
        a[t] = np.where(s[t].min(1) <= keep, G + s[t].argmin(1), 2 * G)
        am = env.view()[3]
        return np.where(am[i, a], a, 2 * G)
    return f


def regress(tab):
    """Worth of a single group from its trial (practice problems only); last number = mean worth without a trial."""
    y = np.stack([tab["loss"][:, 1 << j] - tab["loss"][:, 0] for j in range(G)], 1).ravel()
    X = np.concatenate([tab["pilot"].reshape(-1, 3), np.ones((len(y), 1))], 1)
    return np.concatenate([np.linalg.lstsq(X, y, rcond=None)[0], [y.mean()]])


def looker(env):
    """Buys a random group, keeps buying while its own cross-checked loss is not worse than nothing."""
    has = env._has().astype(bool)
    s = np.where(has, 9e9, env.name)
    a = np.where((env.t["now"][env.ix, env.mask] > 0.02) & has.any(1), 2 * G, G + s.argmin(1))
    am = env.view()[3]
    return np.where(am[np.arange(env.B), a], a, 2 * G)


def best_plan(tab, w):
    rows, res = np.arange(len(tab["tag"])), {}
    for p, b, r in itertools.product(range(7), range(4), (0, 1)):
        if p + 4 * b <= 12:
            res[p, b, r] = float(np.mean([D.play(plan(p, b, w if r else None), D.Pilots(tab, rows, np.random.default_rng(s)))[0].mean() for s in range(3)]))
    for p, b, r, _ in [(*k, 0) for k in sorted(res, key=res.get)[:4] if k[1]]:               # the best four again with "buy only if the trial looked good enough"
        for keep in (-0.1, -0.05, -0.02, -0.01, 0.0, 0.02, 0.05):
            res[p, b, r, keep] = float(np.mean([D.play(plan(p, b, w if r else None, keep), D.Pilots(tab, rows, np.random.default_rng(s)))[0].mean() for s in range(3)]))
    k = min(res, key=res.get)
    return k, res


def evaluate(net, tab, best, w, reps=3):
    n = len(tab["tag"])
    F = {"learned": D.by_policy(net), "best_plan": plan(*best[:2], w if best[2] else None, *best[3:]), "random": D.at_random(3), "buy3_blind": plan(0, 3), "looker": looker, "explorer": D.by_policy(net, by="policy")}
    out = {}
    for nm, f in F.items():
        L, K = [], []
        for s in range(reps):
            env = D.Pilots(tab, np.arange(n), np.random.default_rng([4, s]))
            l, k = D.play(f, env)
            L.append(l), K.append([(k == 0).sum(1).mean(), (k == 1).sum(1).mean(), (k[:, 0] == 0).mean()])
        out[nm] = {"gain": float(np.mean(L)), "pilots": float(np.mean(K, 0)[0]), "bought": float(np.mean(K, 0)[1]), "pilot_first": float(np.mean(K, 0)[2]), "per_problem": np.mean(L, 0).round(5).tolist()}
    out["hindsight"] = {"gain": float((tab["loss"][:, P.MASKS].min(1) - tab["loss"][:, 0]).mean())}
    out["ranking_first"] = D.ranking(net, D.Pilots(tab, np.arange(n), np.random.default_rng(9)))
    return out


def run(arm, seed, source="main.gated.0", rounds=200, minutes=None, steps=0, tag="", salt=0):
    """``salt``: which set of exam problems (0: the ones seen in development; 1: measured later, for confirmation)."""
    tr = P.join([P.load(source, "train", steps, s) for s in range(3)])
    w = regress(tr)
    k, res = best_plan(tr, w)
    torch.manual_seed(seed)
    probe = D.Pilots(tr, [0])
    by = "policy" if arm == "hopeful" else "critic"
    net = D.Policy(probe.FT, probe.FA, bins=31, by=by, span=(-0.4, 0.4) if arm in ("relative", "both") else (-1.5, 1.0), bind=arm in ("bound", "both"), **SIZE)      # one bin: 0.027 instead of 0.083; plans differ by hundredths
    t, n = time.process_time(), len(tr["tag"])
    rec = D.learn(lambda r, B: D.Pilots(tr, r.integers(0, n, B), r), net, rounds=rounds, B=96, seed=seed, minutes=minutes, log=50, temp=0.02, thin=0.35, follow=by, **ARMS[arm])
    weights = P.digest({a: b.numpy() for a, b in net.state_dict().items()})                  # which policy these results belong to (R000013/F38)
    out = {"arm": arm, "seed": seed, "weights": weights, "source": source, "train": rec, "cpu_s": round(time.process_time() - t, 1), "practice_problems": n, "exam_salt": salt, "inputs": {"train": P.digest(tr)}, "sources": {}, "rounds": rounds, "plan": list(k), "plans": {str(a): b for a, b in res.items()}, "eval": {}}
    for part in ("train", "known", "tables", "mech", "newmech"):
        tab = {a: b[:300] for a, b in tr.items()} if part == "train" else P.load(source, part, steps, salt)
        out["eval"][part], out["inputs"][part], out["sources"][part] = evaluate(net, tab, k, w), P.digest(tab), [str(t) for t in tab["tag"]]
        if not salt:
            print(arm, seed, part, {a: round(b["gain"], 4) for a, b in out["eval"][part].items() if "gain" in b}, flush=True)
    M.save(f"buy_{arm}{tag}_{seed}", out)
    torch.save({"state": net.state_dict(), "cfg": net.cfg}, f"{M.ART}/buy_{arm}{tag}_{seed}.pt")


def replay(arm, seed, tag="_confirm", source="main.gated.0", steps=0, salt=1):
    """Do the recorded losses belong to this policy (R000016/F48)? The stored weights, and nothing else of the record, play the same problems again. Prints no scores."""
    import json
    import os
    x, z = json.load(open(os.path.join(M.RUNS, f"buy_{arm}{tag}_{seed}.json"))), torch.load(f"{M.ART}/buy_{arm}{tag}_{seed}.pt", weights_only=False)
    c = dict(z["cfg"])
    net = D.Policy(c.pop("ftok"), c.pop("fact"), **{"by": "critic", "span": (-1.5, 1.0), **c})
    net.load_state_dict(z["state"])
    out = {"arm": arm, "seed": seed, "record": E.digest_of(M.RUNS, f"buy_{arm}{tag}_{seed}"), "weights": P.digest({a: b.numpy() for a, b in net.state_dict().items()}) == x["weights"], "parts": {}}
    for part in ("known", "tables", "mech", "newmech"):
        tab, L = P.load(source, part, steps, salt), []
        for s in range(3):
            L.append(D.play(D.by_policy(net), D.Pilots(tab, np.arange(len(tab["tag"])), np.random.default_rng([4, s])))[0])
        out["parts"][part] = bool(np.abs(np.mean(L, 0) - x["eval"][part]["learned"]["per_problem"]).max() < 2e-5)
    out["agree"] = out["weights"] and all(out["parts"].values())
    print("replay", arm, seed, out["weights"], out["parts"], flush=True)
    M.save(f"replay_buy_{arm}{tag}_{seed}", out)
