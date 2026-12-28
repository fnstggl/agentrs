"""E19: a new rule of a sequence, learned with little computation.

A causal Transformer and a GRU are trained from scratch on the demonstrations of one unfamiliar rule (two step sizes each, early stopping and choice by held-out demonstrations, ``sequence.scratch``). The practised learner digests the same
demonstrations in closed form. The development study E4.sequence showed about equal error at a small part of the computation. Two things were missing there: the same closed-form learner without any practice, because closed-form regression is
a known method and may be the whole reason; and kinds nobody had practised or developed on.

Computation is CPU time of one thread in the same process, everything included that a new rule costs (all step sizes, choice, answering the questions). Practice is paid once and reported apart, with the number of rules after which it has
paid for itself.
"""
from __future__ import annotations

import time

import numpy as np

SIZES, GOAL = (2, 4, 8, 16, 32), -2.0
LEARNERS = {"practised": "E4.kernel.s0", "random worlds": "E15.fields.s0", "no practice": "E4.gp_raw"}
RULES = {
    "B1": "Eight demonstrations of an unfamiliar rule: the practised learner is at least as good as the better of Transformer and GRU (chosen by held-out demonstrations) and needs at most a tenth of the CPU time. SUPPORTED if the interval of the "
          "gain in error lies above -0.05 and the interval of the log ratio of CPU times lies above log 10; UNSUPPORTED if the gain lies below -0.05 or the ratio below log 10.",
    "B2": "That is owed to practice: practised learner against the same learner without practice, eight demonstrations, error. SUPPORTED if the interval lies above 0, UNSUPPORTED if its upper end is below 0.05.",
    "B3": "It needs fewer demonstrations to 12.5 % than the better network (2 to 32, 48 if never), log ratio. SUPPORTED if the interval lies above 0, UNSUPPORTED if its upper end is below log 1.1.",
}


def study(family, split, first, n=2, sizes=SIZES, learners=None):
    import torch

    from . import fields, grown, newerkinds, newkinds                                        # noqa: F401
    from . import labs as L
    from . import sequence as Q
    from .ceiling import believe
    torch.set_num_threads(1)
    learners, rows = learners or LEARNERS, []
    with grown.inside("after"), fields.rounding():
        for net in learners.values():                                                        # reading the weights from disk is not learning
            w, j, _ = L.cached(split, family, L.usable(split, family, 1, first=first, limit=400)[0][0])
            believe(net, "base", w.spec(), Q.demonstrations(w, 1, "warm"))
        for i in L.usable(split, family, n, first=first, limit=400)[0]:
            w, j, _ = L.cached(split, family, i)
            size, obs, by = np.asarray(w.spec()["size"], float), Q.demonstrations(w, max(sizes), "bridge"), {}
            for k in sizes:
                q = {}
                for kind in ("transformer", "gru"):
                    t = time.process_time()
                    R_ = [Q.scratch(obs[:k], w, kind, lr) for lr in (3e-3, 1e-2)]
                    b = min((0, 1), key=lambda a: R_[a][1])
                    P = Q.roll(R_[b][0], torch.from_numpy((j.y0 / size).astype(np.float32)), torch.from_numpy(j.U.astype(np.float32)), w.dt).numpy() * size
                    q[kind] = {**Q.judge(j, P), "seconds": round(time.process_time() - t, 4), "held out": float(R_[b][1]), "multiplications": float(sum(x[2] for x in R_))}
                for name, net in learners.items():
                    t = time.process_time()
                    s, b = believe(net, "base", w.spec(), obs[:k])
                    P = np.nan_to_num(np.asarray(s.predict(b, j.y0, j.U, w.T_long)), nan=1e6).clip(-1e6, 1e6)
                    q[name] = {**Q.judge(j, P), "seconds": round(time.process_time() - t, 4)}
                by[str(k)] = q
            rows.append({"family": family, "world": i, "by demonstrations": by})
    return {"rows": rows}


def table(jobs):
    """-> {method: {"error" | "seconds": [worlds, sizes]}}, kind of every world. "network": per world and size the one with the lower held-out error; its price is that of both, because both had to be trained to choose."""
    from . import rec as R
    rows = [q for j in jobs for q in R.result(j)["rows"]]
    X = {}
    for r in rows:
        for k in SIZES:
            q = r["by demonstrations"][str(k)]
            b = min(("transformer", "gru"), key=lambda a: q[a]["held out"])
            q = {**q, "network": {"all": q[b]["all"], "seconds": q["transformer"]["seconds"] + q["gru"]["seconds"]}}
            for a, v in q.items():
                X.setdefault(a, {"error": [], "seconds": []})
                X[a]["error"].append(v["all"]), X[a]["seconds"].append(v["seconds"])
    n = len(SIZES)
    return {a: {m: np.array(v).reshape(-1, n) for m, v in q.items()} for a, q in X.items()}, np.array([r["family"] for r in rows])


def judge(X, f, practice):
    """practice: CPU seconds of all practice of the learner."""
    from .claims import boot
    from .sustain import cost
    at = SIZES.index(8)
    e, s = (lambda a: X[a]["error"][:, at]), (lambda a: np.log(np.maximum(X[a]["seconds"][:, at], 1e-3)))
    need = {a: np.array([min(cost([0.01, *v], [0, *SIZES], GOAL), 48) if cost([0.01, *v], [0, *SIZES], GOAL) <= SIZES[-1] and v[-1] <= GOAL else 48 for v in X[a]["error"]]) for a in X}
    lg = lambda a: np.log(np.maximum(need[a], 0.5))
    m = {"B1 gain in error": boot(e("network") - e("practised"), f), "B1 log ratio of CPU time": boot(s("network") - s("practised"), f), "B2 practised against no practice": boot(e("no practice") - e("practised"), f),
         "practised against practice on random worlds": boot(e("random worlds") - e("practised"), f), "no practice against network": boot(e("network") - e("no practice"), f), "B3 log ratio of demonstrations": boot(lg("network") - lg("practised"), f)}
    a, r, p, d = m["B1 gain in error"], m["B1 log ratio of CPU time"], m["B2 practised against no practice"], m["B3 log ratio of demonstrations"]
    v = {"B1": "SUPPORTED" if a[1] > -0.05 and r[1] > np.log(10) else "UNSUPPORTED" if a[2] < -0.05 or r[2] < np.log(10) else "INCONCLUSIVE", "B2": "SUPPORTED" if p[1] > 0 else "UNSUPPORTED" if p[2] < 0.05 else "INCONCLUSIVE",
         "B3": "SUPPORTED" if d[1] > 0 else "UNSUPPORTED" if d[2] < np.log(1.1) else "INCONCLUSIVE"}
    kinds = np.unique(f)
    mean = lambda q: np.mean([q[f == k].mean(0) for k in kinds], 0)
    saved = mean(X["network"]["seconds"])[at] - mean(X["practised"]["seconds"])[at]
    return {"verdicts": v, "measured": m, "curves": {"demonstrations": list(SIZES), **{x: {"error": mean(q["error"]).round(3).tolist(), "CPU seconds": mean(q["seconds"]).round(3).tolist()} for x, q in X.items()}},
            "demonstrations to 12.5 % (geometric mean, 48 = never)": {x: round(float(np.exp(mean(lg(x)))), 2) for x in X}, "practice, CPU seconds": round(practice, 1), "rules until practice is paid": round(float(practice / saved), 1)}


def verdicts():
    import os

    from . import rec as R
    d = R.read_json(os.path.join(R.ROOT, "DRAW_E18.json"))
    J = [f"E19.study.{f}" for f in d["kinds"]]
    lost = [j for j in J if not R.done(j)]
    if lost:
        return {"verdicts": {k: "NOT TESTED" for k in RULES}, "missing": lost}
    return judge(*table(J), sum(R.get(j)["cpu_s"] for j in ("G.build.train", "E4.train.basis.s0", "E4.train.kernel.s0")))


if __name__ == "__main__":
    import json
    import os

    from . import rec as R
    r = verdicts()
    R.write_json(os.path.join(R.ROOT, "BRIDGE.json"), r)
    print(json.dumps(r, indent=1))
