"""E6/E7: what practice in simulated worlds is worth for real training of networks.

E6  components of the physics-trained learner (features, evidence updater, whole predictor, experiment policy, library) are carried over one at a time; ML experience grows from nothing
E7  cost of reaching a fixed quality on training problems never seen, every experiment and every failed run charged
"""
from __future__ import annotations

import pickle

import numpy as np

from . import labs as L
from . import ml as M
from . import packs
from . import probe as B
from .rec import art, rng

UPDATER = ("logv", "logs", "logc", "ltau", "sparse")                                         # how evidence is weighed, how doubt shrinks, how long memory lasts; everything else = features


# ---- E6: predictors ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def episode(split, i, runs=packs.RUNS, quest=packs.QUEST):
    w, j = M.world(split, i, "pack")
    spec, r = w.spec(), rng("ml runs", split, i)
    y, U = np.zeros((runs, 25, packs.NMAX), np.float32), np.zeros((runs, 24, packs.MMAX), np.float32)
    n, sg, st = np.zeros(runs, np.int64), np.zeros((runs, packs.NMAX), np.float32), L.fresh_state(w)
    for k in range(runs):
        st = dict(st, spent=0.0)
        st, ob = L.transition(w, st, L.sample_action(spec, r))
        T = n[k] = ob["T"]
        y[k, :T + 1, :4], y[k, T + 1:, :4], U[k, :T, :2], sg[k, :4] = ob["y"], ob["y"][-1], ob["U"], ob["sigma"]
    q, V, size = np.zeros((quest, 37, packs.NMAX), np.float32), np.zeros((quest, 36, packs.MMAX), np.float32), np.ones(packs.NMAX, np.float32)
    q[:, :, :4], V[:, :, :2], size[:4] = j.truth[:quest], j.U[:quest], j.scale
    return {"y": y, "U": U, "n": n, "sig": sg, "q": q, "V": V, "TL": 36, "size": size, "N": 4, "M": 2, "dt": w.dt, "key": w.key, "family": w.family, "cost": w.cost}


def stack(eps):
    D = {k: np.stack([e[k] for e in eps]) for k in ("y", "U", "n", "sig", "q", "V", "size")}
    D.update({k: np.array([e[k] for e in eps]) for k in ("TL", "N", "M", "dt", "family")}, keys=[e["key"] for e in eps])
    return D


def build(name, split, first, n):
    e = [episode(split, i) for i in range(first, first + n)]
    pickle.dump(stack(e), open(art(f"g_{name}.pkl"), "wb"), 4)
    return {"worlds": n, "families": sorted({x["family"] for x in e}), "multiplications": float(sum(x["cost"] for x in e))}


def join(name, parts, limit=None, extra=None):
    """Packs put together, cut to the first ``limit`` worlds; then ``extra`` packs in full."""
    def cat(P):
        return {k: np.concatenate([p[k] for p in P]) if isinstance(P[0][k], np.ndarray) else sum((list(p[k]) for p in P), []) for k in P[0]}
    D = cat([packs.load(p) for p in parts])
    if limit:
        D = {k: v[:limit] for k, v in D.items()}
    if extra:
        D = cat([D] + [packs.load(e) for e in extra])
    pickle.dump(D, open(art(f"g_{name}.pkl"), "wb"), 4)
    return {"worlds": len(D["family"]), "families": len(set(D["family"]))}


def graft(tag, donor, part, seed=0):
    """Start weights: ``part`` taken from the physics learner, the rest fresh. part: all | features | updater | none | shuffled (all numbers of the donor, each tensor in random order)."""
    import torch

    from . import nets
    from .rec import stable_seed
    st = pickle.load(open(art(f"P_{donor}.pkl"), "rb"))
    torch.manual_seed(stable_seed("graft", seed) % 2 ** 31)
    new, r = nets.make(st["cfg"]).state_dict(), torch.Generator().manual_seed(seed)
    out, took = {}, 0
    for k, v in new.items():
        u = k.split(".")[0] in UPDATER
        use = part in ("all", "shuffled") or (part == "updater" and u) or (part == "features" and not u)
        d = st["state"][k]
        out[k] = (d.reshape(-1)[torch.randperm(d.numel(), generator=r)].reshape(d.shape) if part == "shuffled" else d.clone()) if use else v.clone()
        took += d.numel() if use else 0
    pickle.dump({"cfg": st["cfg"], "state": out, "steps": 0, "seed": seed}, open(art(f"P_{tag}.pkl"), "wb"), 4)
    return {"part": part, "numbers taken over": took, "of": int(sum(v.numel() for v in new.values()))}


# ---- E7: cost of a fixed quality ----------------------------------------------------------------------------------------------------------------------------------------------------
TL = 36
LEVELS = np.round(np.linspace(-1, 1, 8), 3)


def menu():
    """The 96 schedules every method chooses from, for either kind of training: step size (8) x momentum (4) x shape (constant, falling, warm start and falling)."""
    out, names = [], []
    for u in LEVELS:
        for m in (-1.0, 0.05, 0.9, 1.0):
            for sh in ("const", "fall", "warm"):
                U = np.zeros((TL, 2))
                U[:, 0], U[:, 1] = u, m
                if sh != "const":
                    U[18:, 0] -= 0.3
                    U[28:, 0] -= 0.4
                if sh == "warm":
                    U[:4, 0] -= 0.5
                out.append(np.clip(U, -1.6, 1))
                names.append(f"rate={10 ** (1.25 * u):.3g}x m={0.475 * (1 + m):.2f} {sh}")
    return np.stack(out), names


GOAL, CAP = 0.05, 12.0                                                                      # goal: this share of the way back from the best known schedule to the best constant answer; costs are cut at CAP full runs
KINDS = ("momentum", "adamw")


def problem(split, i, seeds=(1, 2), width=None):
    """Real curves of every schedule on one problem from independent starts, the goal, and the costs. The goal comes from starts of its own (9), never used otherwise."""
    W = {k: M.MLWorld(split, i, "goal", width=width, kind=k) for k in KINDS}
    U, _ = menu()
    fl, C = np.log(W["momentum"].task.floor()), {}
    for s in (9,) + tuple(seeds):
        C[s] = {}
        for k, w in W.items():
            Y, c, te = w.course(U, TL, 1000 + s, init=s, test=True)
            C[s][k] = {"Y": Y.astype(np.float32), "cost": c, "test": te, "start": float(w.base(s)[1])}
    best = min((C[9][k]["Y"][:, :, 1] + C[9][k]["start"]).min() for k in KINDS)
    goal = np.log(np.exp(best) + GOAL * max(np.exp(fl) - np.exp(best), 0.0) + 1e-6)
    for s in C:
        for k in KINDS:
            C[s][k]["goal"] = float(goal - C[s][k]["start"])
    t = W["momentum"].task
    return {"family": W["momentum"].family, "split": split, "index": i, "floor": float(np.exp(fl)), "best": float(np.exp(best)), "goal": float(np.exp(goal)), "learnable": bool(np.exp(best) < 0.95 * np.exp(fl)), "P": t.P, "flops": t.flops, "width": width, "runs": C}


def problems(name, split, first, n, width=None):
    out = [problem(split, i, width=width) for i in range(first, first + n)]
    pickle.dump(out, open(art(f"e7_{name}.pkl"), "wb"), 4)
    return {"problems": n, "learnable": sum(p["learnable"] for p in out), "families": sorted({p["family"] for p in out}), "best over floor": [round(p["best"] / p["floor"], 3) for p in out]}


def hit(curve, goal):
    """Block at which a real curve first reaches the goal, or None."""
    k = np.where(curve <= goal)[0]
    return int(k[0]) if len(k) else None


def spend_list(R, order):
    """Runs of a fixed list one after another, each stopped at the goal: cost until the goal in full runs, number of runs, which one did it."""
    cost = 0.0
    for n, k in enumerate(order):
        h = hit(R["Y"][k, :, 1], R["goal"])
        if h is not None:
            return min(cost + h / TL, CAP), n + 1, int(k)
        cost += 1.0
        if cost >= CAP:
            break
    return CAP, n + 1, None


def portfolio(P, kind, keep=None):
    """Strongest list that does not look at the problem: greedy order of schedules minimising the cost over practice problems. All schedules appear in it."""
    X = []
    for p in P:
        for R in p["runs"].values():
            h = [hit(y, R[kind]["goal"]) for y in R[kind]["Y"][:, :, 1]]
            X.append([q / TL if q is not None else np.inf for q in h])
    X = np.array(X)                                                                         # [cases, schedules]
    ok = np.arange(X.shape[1]) if keep is None else np.array(keep)
    order, need, F = [], np.ones(len(X)), np.where(np.isfinite(X), X, 3.0)
    while len(ok):
        k = int(ok[int(np.argmin(need @ F[:, ok]))])
        order.append(k)
        ok = ok[ok != k]
        need = np.where(np.isfinite(X[:, k]), 0.1 * need, need)                               # problems already served count for little when the next entry is chosen
    return order


class MLMind(B.NetMind):
    """The learner of the physical worlds in front of a real training problem."""

    def absorb(self, s, y, U, sigma):
        X = self.net.along(y, U, self.dt, self.C).astype(float)
        w = 1.0 / (np.exp(self.net.logs) + 2 * sigma ** 2 / self.dt ** 2)
        r = (y[1:] - y[:-1]) / self.dt
        z = dict(s, A=s["A"] + np.einsum("tcp,tcq,c->cpq", X, X, w), g=s["g"] + np.einsum("tcp,tc,c->cp", X, r, w), lo=np.minimum(s["lo"], y.min(0)), hi=np.maximum(s["hi"], y.max(0)), k=s["k"] + 1, ys=s["ys"] + [y])
        return self.belief(z)


def adaptive(p, s, kind, net, policy=None, probes=0, seed=0, first=()):
    """The learner: some cheap experiments of its own (half a run, chosen by ``policy``), then the schedule its model expects to reach the goal first; every run teaches, whether it succeeds or not.
    ``first``: schedules to begin with (what practice problems recommend). Returns cost in full runs, runs, schedule, multiplications the learner itself needed."""
    w = M.MLWorld(p["split"], p["index"], "goal", width=p["width"], kind=kind)
    m = MLMind(w, _NoJudge(), net, spend=99.0, seed=seed)
    z, U, R = m.start(), menu()[0], p["runs"][s][kind]
    cost, tried, r = 0.0, [], rng("adaptive", p["split"], p["index"], s, kind, seed)
    pred = None
    for _ in range(probes):
        acts = [dict(L.sample_action(m.spec, r), T=12, fine=False) for _ in range(8)]
        acts = [dict(a, segs=[(t0, min(t1, 12), j, v) for t0, t1, j, v in a["segs"] if t0 < 12]) for a in acts]
        z = m.step(z, acts[int(np.argmax(policy.scores(m, z, acts, r)))] if policy else acts[0])
        cost += 12 / TL
    err = []
    while cost < CAP and len(tried) < len(U):
        if len(tried) < len(first):
            k = first[len(tried)]
        else:
            Y = m.roll(z, np.zeros((len(U), 4)), U, TL, np.concatenate([z["mean"][None], z["draws"][:4]]))[..., 1]        # [schedules, beliefs, time]
            at = Y <= R["goal"]
            q = np.where(at.any(-1), at.argmax(-1) / TL, 1.0 + 2 * np.clip(Y.min(-1) - R["goal"], 0, 1)).mean(1)
            q[tried] = 1e9
            k = int(np.argmin(q))
            err.append(float(np.sqrt(((Y[k, 0] - R["Y"][k, :, 1]) ** 2).mean())))
        tried.append(k)
        h = hit(R["Y"][k, :, 1], R["goal"])
        if h is not None:
            return min(cost + h / TL, CAP), len(tried), k, err
        cost += 1.0
        z = m.absorb(z, R["Y"][k].astype(float), U[k], w.sigma)
    return CAP, len(tried), None, err


class _NoJudge:
    y0 = U = None


def halving(R, r, n=8):
    """Successive halving over random schedules, repeated until the goal is reached."""
    cost, tried = 0.0, 0
    Y, O = R["Y"][:, :, 1], list(r.permutation(len(R["Y"])))
    while O and cost < CAP:
        S, O, t0 = O[:n], O[n:], 0
        for t1, keep in ((9, max(1, n // 2)), (18, max(1, n // 4)), (TL, 1)):
            for k in S:
                h = hit(Y[k, :t1 + 1], R["goal"])
                if h is not None:
                    return min(cost + max(h - t0, 0) / TL, CAP), tried + 1, int(k)
                cost += (t1 - t0) / TL
                tried += 1
            S, t0 = [S[i] for i in np.argsort([Y[k, t1] for k in S])[:keep]], t1
    return CAP, tried, None


def load_problems(names):
    return [p for n in names for p in pickle.load(open(art(f"e7_{n}.pkl"), "rb")) if p["learnable"]]


def baselines(train, test, seeds=(1, 2), reps=8):
    """Cost of reaching the goal in full runs. Lists are made from practice problems only; their making is charged below."""
    P, Q = load_problems(train), load_problems(test)
    U, names = menu()
    pick = lambda *w: [i for i, n in enumerate(names) if all(q in n.split() for q in w)]
    order = {"tuned sgd": ("momentum", portfolio(P, "momentum", pick("m=0.00", "const"))), "tuned momentum": ("momentum", portfolio(P, "momentum", pick("m=0.90", "const"))),
             "tuned adamw": ("adamw", portfolio(P, "adamw", pick("m=0.90", "const"))), "best list momentum": ("momentum", portfolio(P, "momentum")), "best list adamw": ("adamw", portfolio(P, "adamw"))}
    rows = []
    for p in Q:
        for s in seeds:
            row = {"problem": p["index"], "family": p["family"], "start": s}
            for n, (k, o) in order.items():
                row[n] = spend_list(p["runs"][s][k], o)
            for k in KINDS:
                R, r = p["runs"][s][k], rng("random search", p["split"], p["index"], s, k)
                row[f"random {k}"] = (float(np.mean([spend_list(R, r.permutation(len(U)))[0] for _ in range(reps)])),)
                row[f"halving {k}"] = (float(np.mean([halving(R, r)[0] for _ in range(reps)])),)
                row[f"oracle {k}"] = (min([h / TL for h in (hit(y, R["goal"]) for y in R["Y"][:, :, 1]) if h is not None], default=CAP),)
            rows.append(row)
    return {"rows": rows, "lists": {n: [names[i] for i in o[:4]] for n, (_, o) in order.items()}, "practice": len(P), "problems": len(Q), "tuning runs": {n: len(P) * 3 * len(o) for n, (_, o) in order.items()}}


def learners(train, test, net, policies=(None,), probes=0, seeds=(1, 2), first=0, n=99, lists=0, reps=1):
    """The learner on the same problems and starts as ``baselines``. ``lists``: begin with so many entries of the best practice list."""
    P, Q = load_problems(train) if lists else [], load_problems(test)[first:first + n]
    pr, rows = B.H.Prior(net), []
    fl = {k: portfolio(P, k)[:lists] for k in KINDS} if lists else {k: () for k in KINDS}
    pol = {q: (B.chooser(q) if q else None) for q in policies}
    for p in Q:
        for s in seeds:
            row = {"problem": p["index"], "family": p["family"], "start": s}
            for q in policies:
                for k in KINDS:
                    a = [adaptive(p, s, k, pr, pol[q], probes, seed=z, first=fl[k]) for z in range(reps)]
                    row[f"{q or 'none'} {k}"] = (float(np.mean([x[0] for x in a])),) + tuple(a[0][1:])
            rows.append(row)
    return {"rows": rows, "net": net, "probes": probes, "lists": lists}


def library_exam(net, libs, split="dev", first=0, n=20, ks=(1, 2, 4, 8)):
    """Does a library of invented programs from physical worlds help with training curves? The same net and runs, only the library differs."""
    from . import hybrid as H
    from . import lives as V
    pr, out = H.Prior(net), []
    for i in range(first, first + n):
        w, j = M.world(split, i, "eval")
        out.append({"world": i, "family": w.family, **{q: [round(float(x), 4) for x in V.learn(H.learner(pr, V.load_library(q), seed=0), w, j, ("lib", i), ks)[0]] for q in libs}})
    return {"rows": out, "ks": list(ks), "net": net}
