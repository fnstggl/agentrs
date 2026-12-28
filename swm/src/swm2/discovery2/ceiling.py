"""E12: is there anything to win by choosing experiments? Measured before a policy is trained for it.

A privileged planner tries every candidate experiment in the real world, lets the learner learn from the result and keeps the candidate after which the learner answers questions about the world best. It is no learner: it reads
the truth. Its questions are not those of the examination, so it cannot win by fitting the examination. It chooses one step at a time and is therefore a lower bound for the best possible sequence.

random            the ordinary draw, mean of three
fill              farthest from what was done
doubt             where the present explanations disagree most
plan              the privileged planner for the first ``deep`` experiments, random afterwards
plan elsewhere    the planner's experiments of *another* world of the same kind, repeated here: what a learner could know about good experiments before it sees the world
random elsewhere  random experiments of the other world, repeated here (control for the change of ranges between worlds)
"""
from __future__ import annotations

import numpy as np

from . import grown
from . import labs as L
from . import lives as V
from . import seer as Y
from .labs import rng

KS = (1, 2, 3, 4, 6, 8, 12, 16, 24)


def believe(net, tag, spec, obs):
    sch = V.H.learner(net, V.load_library(tag), seed=0)
    b = sch.begin(spec)
    for o in obs:
        b.add(o)
    sch.update(b)
    b.obs = obs
    return sch, b


def place(spec, a):
    """An experiment as a point: starting state and mean drive in four sections."""
    y = (np.array(a["y0"]) - spec["lo"]) / (np.asarray(spec["hi"]) - spec["lo"] + 1e-9)
    return np.concatenate([y, L.schedule(a, spec["T"], spec["M"]).reshape(4, -1, spec["M"]).mean(1).ravel()])


def fits(a, spec):
    """The same experiment inside the ranges of another world of the kind."""
    return dict(a, y0=np.clip(a["y0"], spec["lo"], spec["hi"]).tolist())


def sequence(rule, w, plan_judge, net, tag, seed, deep, menu, total):
    """Actions of one investigation."""
    lab, r = L.Lab(w, 1e9), rng("ceiling", rule if rule[:6] == "random" else "chosen", seed, *w.key)
    obs, acts, seen = [], [], []
    for k in range(total):
        C = [L.sample_action(lab.spec, r) for _ in range(menu)]
        if rule[:6] == "random" or (rule == "doubt" and k == 0) or (rule == "plan" and k >= deep) or (rule == "doubt" and k >= deep):
            i = 0
        elif rule == "fill":
            P = [place(lab.spec, a) for a in acts]
            i = int(np.argmax([min((np.linalg.norm(place(lab.spec, a) - p) for p in P), default=0.0) for a in C]))
        elif rule == "doubt":
            i = int(np.argmax(Y.choose("doubt", *believe(net, tag, lab.spec, obs), C, net, tag, (), seed, 0)))
        else:                                                                                # every candidate is really carried out, in a copy of the laboratory
            v = []
            for a in C:
                ob = L.transition(w, lab._state(), a, "real")[1]
                sch, b = believe(net, tag, lab.spec, obs + [ob])
                v.append(V.score(plan_judge, sch.predict(b, plan_judge.y0, plan_judge.U, w.T_long)))
            i = int(np.argmin(v))
            seen.append([round(float(np.min(v)), 3), round(float(np.median(v)), 3), round(float(np.max(v)), 3)])
        acts.append(C[i])
        obs.append(lab.run(C[i]))
    return acts, seen


def curve(w, j, net, tag, acts, ks):
    """Error on the questions of the examination after the first k experiments."""
    lab = L.Lab(w, 1e9)
    sch = V.H.learner(net, V.load_library(tag), seed=0)
    b, out = sch.begin(lab.spec), [V.score(j, np.repeat(j.y0[:, None], w.T_long + 1, 1))]
    for k, a in enumerate(acts[: max(ks)], 1):
        ob = lab.run(fits(a, lab.spec))
        if k in ks:
            sch.update(b, ob)
            out.append(V.score(j, sch.predict(b, j.y0, j.U, w.T_long)))
        else:
            b.add(ob)
    return [round(float(x), 4) for x in out]


def room(family, net, split="dev", n=4, how="after", tag="base", first=5000, deep=8, menu=16, seed=0, ks=KS):
    out = []
    with grown.inside(how):
        W = [L.cached(split, family, i)[:2] for i in L.usable(split, family, n, first=first, limit=400)[0]]
        A = []
        for w, _ in W:
            q = L.Judge(w, bank="plan")
            S = {r: sequence(r, w, q, net, tag, seed, deep, menu, max(ks)) for r in ("random 0", "random 1", "random 2", "fill", "doubt", "plan")}
            A.append(S)
        for i, (w, j) in enumerate(W):
            x = {r: curve(w, j, net, tag, A[i][r][0], ks) for r in A[i]}
            o = A[(i + 1) % len(W)]
            x["plan elsewhere"], x["random elsewhere"] = curve(w, j, net, tag, o["plan"][0], ks), curve(w, j, net, tag, o["random 0"][0], ks)
            out.append({"world": list(map(str, w.key)), "x": x, "planner saw (best, median, worst)": A[i]["plan"][1]})
    return {"family": family, "ks": [0, *ks], "deep": deep, "menu": menu, "how": how, "rows": out}
