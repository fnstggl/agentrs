"""How far may an explanation be believed? Learned from what the next experiments showed.

Diagnosis (2026-12-27, ``E10.exam.after_*``): a library made in 240 earlier worlds lowers the error after 12-16 experiments (-2.5 against -2.2) but raises it after the first one (-0.2 against -0.8). With one run nothing can be left
out, so every explanation is judged by the run its numbers were fitted to, and more programs always look better. Structures are also chosen on all runs, which flatters large libraries as long as runs are few.

Mechanism: while the learner lives through practised worlds, every explanation it holds after k experiments is confronted with the experiments that come afterwards. From that it learns the weight of an explanation as a function of what it
can see at the time: error on left-out runs, number of programs, whether the network takes part, number of runs. Nothing from outside is needed: the teacher is the learner's own later evidence.

Controls: the rule it starts from, a person's repair (after one run the network alone), later evidence exchanged between explanations, and the explanation that is best in hindsight as the bound.
"""
from __future__ import annotations

import pickle

import numpy as np

from . import grown as W
from . import labs as L
from . import scholar as Z
from .rec import art, rng

KS, RUNS, FUTURE, POINTS = (1, 2, 3, 4, 6, 8, 12), 16, 6, 12
NAMES = [f"{a} x {b}" for a, bs in (("error", ("runs", "1", "log runs", "first")), ("log programs", ("1", "log runs", "first")), ("any program", ("1", "log runs", "first")), ("no network", ("1", "log runs", "first"))) for b in bs]
START = np.array([-3.0] + [0.0] * (len(NAMES) - 1))                                          # the rule ``trust`` of scholar: -3 x log error x runs


def features(H, runs):
    e = np.log(np.array([h["replay"] for h in H]) + 0.02)
    nt = np.array([sum(len(q["terms"]) for q in h["eq"]) for h in H], float)
    bare = np.array([h.get("net") is None for h in H], float)
    one, lg = float(runs == 1), np.log(runs)
    return np.stack([e * runs, e, e * lg, e * one] + [x * b for x in (np.log1p(nt), (nt > 0) * 1.0, bare) for b in (1.0, lg, one)], 1)


def weights(H, runs, how):
    X = features(H, runs)
    if isinstance(how, str) and how == "person":
        t = X @ START
        if runs == 1:
            nt = np.array([sum(len(q["terms"]) for q in h["eq"]) for h in H])
            t = np.where((nt > 0) | np.array([h.get("net") is None for h in H]), -1e9, t)
    else:
        t = X @ np.asarray(how)
    p = np.exp(np.clip(t - t.max(), -50, 0))
    return p / p.sum()


class Believer(W.After):
    """``After`` with the learned weight of explanations."""
    how = START

    def update(self, b, ob=None, extra=()):
        super().update(b, ob, extra)
        if b.runs:
            for h, p in zip(b.hyps, weights(b.hyps, len(b.runs), self.how)):
                h["weight"] = float(p)
        return b


def load(name):
    return name if name == "person" else pickle.load(open(art(f"K_{name}.pkl"), "rb"))["theta"]


def live(net, tag, per, first, split="train"):
    """Every explanation after k experiments against the experiments that followed."""
    from .sustain import load as lib
    prior, D = W.Base(net), []
    for f in L.families(split):
        for i in L.usable(split, f, per, first=first, limit=400)[0]:
            w, _, _ = L.cached(split, f, i)
            s = W.After(prior, lib("lib", tag)[0] if tag else Z.Library(Z.BASE), seed=0)
            lab, r = L.Lab(w, 1e9), rng("credence", *w.key)
            b, obs = s.begin(lab.spec), [lab.run(L.sample_action(lab.spec, r)) for _ in range(RUNS)]
            for k, ob in enumerate(obs, 1):
                if k > max(KS):
                    break
                if k not in KS:
                    b.add(ob)
                    continue
                s.update(b, ob)
                H = [h for h in b.hyps if not h.get("draw")]
                P, Y, d = [], [], []
                for q in obs[k: k + FUTURE]:
                    y, U = q["y"] / b.scale, np.asarray(q["U"], float)
                    at = np.unique(np.linspace(1, q["T"], POINTS).round().astype(int))
                    P.append(np.stack([s.rollout(b, h, y[:1], U[None], q["T"])[0][at] for h in H]).reshape(len(H), -1))
                    Y.append(y[at].reshape(-1))
                    d.append(np.broadcast_to(((y - y[:1]) ** 2).mean(0) + (q["sigma"] / b.scale) ** 2 + 1e-9, y[at].shape).reshape(-1) + 0.0)
                den = np.concatenate(d)
                P, Y = np.concatenate(P, 1) / np.sqrt(den), np.concatenate(Y) / np.sqrt(den)
                D.append({"family": f, "world": int(i), "k": k, "x": features(H, k), "gap": np.clip(np.nan_to_num(P - Y, nan=3.0), -3, 3).astype(np.float32), "terms": [sum(len(q["terms"]) for q in h["eq"]) for h in H],
                          "bare": [h.get("net") is None for h in H]})
    return D


def loss(gap, p):
    return float(np.log((p @ gap) ** 2 @ np.full(gap.shape[1], 1 / gap.shape[1]) + 0.01))


def fit(D, ridge, steps=400):
    """Weights that make the mixture predict the later experiments best; every kind counts the same; ``ridge`` pulls to the rule it started from."""
    import torch
    sd = np.concatenate([d["x"] for d in D]).std(0) + 1e-9
    n = {f: sum(d["family"] == f for d in D) for f in {d["family"] for d in D}}
    X, G_ = [torch.tensor(d["x"] / sd, dtype=torch.float32) for d in D], [torch.tensor(d["gap"]) for d in D]
    c = [1.0 / n[d["family"]] / len(n) for d in D]
    z0 = torch.tensor(START * sd, dtype=torch.float32)
    z = z0.clone().requires_grad_(True)
    o = torch.optim.Adam([z], lr=0.05)
    for _ in range(steps):
        l = sum(a * torch.log(((torch.softmax(x @ z, 0) @ g) ** 2).mean() + 0.01) for x, g, a in zip(X, G_, c)) + ridge * ((z - z0) ** 2).mean()
        o.zero_grad(), l.backward(), o.step()
    return z.detach().numpy().astype(float) / sd


def judge(D, how):
    """Mean over kinds for every number of runs."""
    F = sorted({d["family"] for d in D})
    out = {}
    for k in sorted({d["k"] for d in D}):
        q = {f: [loss(d["gap"], how(d)) for d in D if d["family"] == f and d["k"] == k] for f in F}
        out[k] = round(float(np.mean([np.mean(v) for v in q.values() if v])), 4)
    return out


def soft(theta):
    def p(d):
        t = d["x"] @ theta
        t = np.exp(np.clip(t - t.max(), -50, 0))
        return t / t.sum()
    return p


def person(d):
    t = d["x"] @ START
    if d["k"] == 1:
        t = np.where((np.array(d["terms"]) > 0) | np.array(d["bare"]), -1e9, t)
    t = np.exp(np.clip(t - t.max(), -50, 0))
    return t / t.sum()


def learn(name, net, tag, per=3, first=60000, exchanged=False, ridges=(0.001, 0.01, 0.1), folds=5):
    """One life of looking back. The strength of the pull to the old rule is chosen on kinds left out; numbers below are from kinds the weights were not fitted to.
    ``exchanged``: control, later evidence goes to the wrong explanation while learning; judged with the right one."""
    D, r = live(net, tag, per, first), np.random.default_rng(0)
    seen = [dict(d, gap=d["gap"][r.permutation(len(d["gap"]))]) for d in D] if exchanged else D
    F = sorted({d["family"] for d in D})
    part = {f: i % folds for i, f in enumerate(np.random.default_rng(1).permutation(F))}
    cut = {q: [fit([d for d in seen if part[d["family"]] != c], q) for c in range(folds)] for q in ridges}
    how = lambda q: lambda d: soft(cut[q][part[d["family"]]])(d)
    left = {q: judge(D, how(q)) for q in ridges}
    best = min(ridges, key=lambda q: np.mean(list(judge(seen, how(q)).values())))
    th = fit(seen, best)
    pickle.dump({"theta": th, "ridge": best, "names": NAMES}, open(art(f"K_{name}.pkl"), "wb"), 4)
    hind = lambda d: np.eye(len(d["gap"]))[int(np.argmin([loss(d["gap"], e) for e in np.eye(len(d["gap"]))]))]
    alone = lambda d: np.eye(len(d["gap"]))[next(i for i, (t, b) in enumerate(zip(d["terms"], d["bare"])) if not t and not b)]
    return {"decisions": len(D), "kinds": len(F), "ridge": best, "theta": dict(zip(NAMES, th.round(4).tolist())), "error on later experiments, kinds left out": {"rule it started from": judge(D, soft(START)), "learned": left[best], "a person's repair": judge(D, person),
            "network alone": judge(D, alone), "best explanation in hindsight": judge(D, hind)}, "by ridge": {str(q): round(float(np.mean(list(v.values()))), 4) for q, v in left.items()}}
