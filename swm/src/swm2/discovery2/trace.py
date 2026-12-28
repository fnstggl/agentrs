"""Traces of real investigations (§77): everything written here is a number or a program that the system held at that moment. No story is added.

physical   a mechanism the learner never met: predictions before and after every experiment, competing explanations, candidates with their scores, belief changes, what it invented, a second world of the kind
training   a real training problem: measurements, schedules tried, what the learner expected of them, cost, then fresh starts and another network
rework     what an improver did to a learner, candidate by candidate, and the same work done by its successor
"""
from __future__ import annotations

import pickle

import numpy as np

from . import graph as G
from . import hybrid as H
from . import induce as I
from . import labs as L
from . import learner as A
from . import lives as V
from . import ml as M
from . import probe
from . import transfer as X
from .rec import art, result, rng

f3 = lambda x: np.round(np.asarray(x, float), 3).tolist()


def show_action(a):
    return {"start": f3(a["y0"]) if a.get("y0") is not None else None, "drive": [(int(s), int(e), int(k), round(float(v), 2)) for s, e, k, v in a["segs"]], "steps": int(a["T"]), "price": round(L.price(a), 3)}


def explanations(agent, b):
    z = b["b"]
    w = np.array([h["weight"] for h in z.hyps], float)
    w = np.exp(w - w.max()) if (w <= 0).any() or w.sum() > 1.5 else w
    name = {q["id"]: G.show(q["p"]) for q in agent.library.items}
    return [{"share": round(float(p), 3), "programs": [sorted(name[i] for i in s) for s in u]} for p, u in sorted(((p, agent.s.used(z) if k == 0 else [set()]) for k, p in enumerate(w / w.sum())), key=lambda q: -q[0])[:4]]


def physical(split, family, first=0, runs=8, net="E4.basis.s0", policy=None, tries=3000):
    g = L.usable(split, family, 2, first=first)[0]
    w, j, _ = L.cached(split, family, g[0])
    ag = A.Agent(net=net, policy=policy, tries=tries)
    m, r = probe.NetMind(w, j, ag.net, spend=99.0), rng("trace", *w.key)
    s, b, log = m.start(), ag.begin(w.spec()), []
    err = lambda: round(V.score(j, ag.predict(b, j.y0, j.U, w.T_long)), 3)
    q0 = lambda: f3(ag.predict(b, j.y0[:1], j.U[:1], w.T_long)[0, -1] / m.scale)
    log.append({"experiment": 0, "error on unseen questions": round(V.score(j, np.repeat(np.asarray(j.y0, float)[:, None], w.T_long + 1, 1)), 3)})
    for k in range(1, runs + 1):
        acts = m.bank(s, r, 8)
        q = ag.chooser.scores(m, s, acts, r)
        c = int(np.argmax(q))
        P = m.roll(s, np.array([acts[c]["y0"]]) / m.scale, np.stack([L.schedule(acts[c], w.T, w.M)]), acts[c]["T"], np.concatenate([s["mean"][None], s["draws"]]))[0]
        _, ob = L.transition(w, s["lab"], acts[c])
        y = ob["y"][-1] / m.scale
        s = m.step(s, acts[c])
        before = ag.state(b).copy() if b["b"].runs else np.zeros(1)
        ag.observe(b, ob, acts[c])
        row = {"experiment": k, "candidates": [dict(show_action(a), score=round(float(v), 4)) for a, v in zip(acts, q)], "chosen": c, "expected end": f3(P[0, -1]), "its uncertainty": f3(P[1:, -1].std(0)), "measured end": f3(y),
               "surprise (expected against measured, in uncertainties)": f3((y - P[0, -1]) / np.sqrt(P[1:, -1].var(0) + (ob["sigma"] / m.scale) ** 2)), "explanations": explanations(ag, b), "error on unseen questions": err(), "answer to one unseen question": q0()}
        after = ag.state(b)
        row["belief changed by"] = round(float(np.abs(after - before).max()), 3) if len(after) == len(before) else "its shape changed"
        if k in (4, 8):
            z = ag.propose_explanation(b)
            if z:
                e0 = err()
                i = ag.expand_representation(b, z)
                row["representation"] = {"program": G.show(z["program"]), "gain on held-out runs": round(z["held"], 2), "programs looked at": b["looked"][-1], "used by the explanation now": bool(i is not None and ag.validate_abstraction(b, i)), "error before": e0, "error after": err()}
            else:
                row["representation"] = {"program": None, "programs looked at": b["looked"][-1]}
        log.append(row)
    truth = f3(j.truth[0, -1] / m.scale)
    new = [q for q in ag.library.items if q.get("trial")]
    out = {"world": list(w.key), "steps": log, "true answer to that question": truth, "invented": [G.show(q["p"]) for q in new]}
    w2, j2, _ = L.cached(split, family, g[1])                                                 # does it help the next world of the kind?
    for name, lib in (("with", True), ("without", False)):
        l_ = V.load_library("base")
        for q in new if lib else []:
            k = l_.add(q["p"], "invented")
            if k is not None:
                l_.items[k].update(used=1.0, seen=1.0)
        out[f"next world {name} the invention"] = f3(V.learn(H.learner(net, l_, seed=0), w2, j2, ("trace", family), (1, 2, 4, 8))[0])
    return out


def training(name, which=0, net="E6.all360.s0", kind="adamw", start=1, rules=None, fresh=(21, 22, 23), other="mlp3"):
    """One problem of ``e7_<name>``. ``rules``: finished search whose update rule is tried as well."""
    p = X.load_problems([name])[which]
    w = M.MLWorld(p["split"], p["index"], "goal", width=p["width"], kind=kind)
    m = X.MLMind(w, X._NoJudge(), H.Prior(net), spend=99.0, seed=0)
    U, names = X.menu()
    R, z = p["runs"][start][kind], m.start()
    out = {"problem": {k: p[k] for k in ("family", "floor", "best", "goal", "P")}, "kind of training": kind, "goal (log change of validation loss)": round(R["goal"], 3), "runs": []}
    tried, cost = [], 0.0
    while len(tried) < 10:
        Y = m.roll(z, np.zeros((len(U), 4)), U, X.TL, np.concatenate([z["mean"][None], z["draws"][:4]]))[..., 1]
        at = Y <= R["goal"]
        q = np.where(at.any(-1), at.argmax(-1) / X.TL, 1.0 + 2 * np.clip(Y.min(-1) - R["goal"], 0, 1)).mean(1)
        q[tried] = 1e9
        top = np.argsort(q)[:4]
        k, y = int(top[0]), R["Y"][int(top[0])]
        h = X.hit(y[:, 1], R["goal"])
        tried.append(k)
        cost += h / X.TL if h is not None else 1.0
        out["runs"].append({"considered (expected cost)": [(names[i], round(float(q[i]), 3)) for i in top], "tried": names[k], "expected validation curve": f3(Y[k, 0, ::6]), "measured: train loss, validation loss, gradient, step (log changes)": f3(y[::6]),
                            "error of the expectation": round(float(np.sqrt(((Y[k, 0] - y[:, 1]) ** 2).mean())), 3), "goal reached after block": h})
        if h is not None:
            break
        z = m.absorb(z, y.astype(float), U[k], w.sigma)
    out["cost in full runs"] = round(cost, 3)
    out["multiplications"] = {"real training": float(cost * X.TL * R["cost"]), "the learner's own": float(len(tried) * 96 * 5 * 36 * 4 * 6 * 3128)}
    sched = U[tried[-1]]
    out["proposal"] = {"schedule": names[tried[-1]], "computation": {"adamw": "w <- w - rate(t) * mhat / (sqrt(vhat) + 1e-8);  m = a(t) m + (1-a(t)) g;  v = 0.999 v + 0.001 g^2", "momentum": "w <- w - rate(t) (1-a(t)) m;  m = a(t) m + g"}[kind],
                       "rate(t)": f3(w.center * 10 ** (1.25 * sched[::6, 0])), "a(t)": f3(0.475 * (1 + sched[::6, 1]))}

    def race(task_world, inits, extra=None):
        """Final test loss over the best constant answer: the proposal, the untuned standard (middle of the menu), and a found rule."""
        flat = np.zeros_like(sched)
        flat[:, 1] = 0.9
        rows = []
        for s in inits:
            _, _, te = task_world.course(np.stack([sched, flat]), X.TL, 500 + s, init=s, test=True)
            row = {"start": s, "proposal": float(te[0]), "standard": float(te[1])}
            if extra:
                t = task_world.task
                rule = M.Rule(t, 1, "program", extra["update"], lr=0.03)
                pace = extra["pace"]
                from .targets import run
                n = X.TL * M.MLWorld.K
                pv = np.clip(run(pace, [np.arange(n) / n, np.arange(n) / 100.0], (n,)), 0, 100)
                th, _ = M.train(t, rule, n, s, schedule=lambda q: pv[q], every=n)
                row["found rule"] = float(M.test_loss(t, th)[0])
            rows.append({k: round(v / task_world.task.floor(), 4) if k != "start" else v for k, v in row.items()})
        return rows
    from .rules import tup
    ex = None
    if rules:
        rs = result(rules)["rows"]
        best = max(rs, key=lambda q: sum(k["gain"] for k in q["kept"]) if q["kept"] else -1)     # by its own search score, not by the final measurement
        ex = {k: tup(v) for k, v in best["raw"].items()}
        out["update rule found by the improver"] = {k: G.show(v) for k, v in ex.items()}
    out["fresh starts"] = race(w, fresh, ex)
    w2 = M.MLWorld(p["split"], p["index"], "goal", width=p["width"], kind=kind, arch=other)
    out["another network (" + other + ")"] = race(w2, fresh, ex)
    return out


def rework(target, improvers=("I0",), budget=100, rep=0):
    """The complete log of the same work by several improvers: candidates, measurements, scores of the policy, accepted, rejected."""
    from . import improve as W
    from . import targets as T
    out = {}
    for tag in improvers:
        imp, arch = W.load(tag)
        z = W.improve(T.target(target), imp, budget, ("trace", target, rep), archive=arch, trace=True)
        cand = {}
        for q in z["log"]:
            cand.setdefault((q["slot"], q["program"]), []).append(q)
        out[tag] = {"improver": {k: G.show(v) for k, v in imp.roles.items()}, "start": {k: G.show(v) for k, v in T.target(target).start.items()}, "end": {k: G.show(v) for k, v in z["programs"].items()}, "log": z["log"], "kept": [dict(k, program=G.show(k["program"]), before=G.show(k["before"])) for k in z["kept"]],
                    "rejected": sum(not v[-1]["accepted"] for v in cand.values()), "measurements per candidate": round(float(np.mean([len(v) for v in cand.values()])), 2), "moves": {m: sum(q["move"] == m for q in z["log"]) for m in W.MOVES}, "evaluations": z["spent"],
                    "gain on worlds no search saw": round(W.worth(target, z["programs"], ("trace", target, rep), 8, "final"), 4)}
    return out
