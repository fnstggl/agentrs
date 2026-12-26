"""Measured once, after the freeze: the claims of the audit on worlds that did not exist when the learners were chosen. ``mode="dev"`` rehearses the same code on development worlds.

Roles (checkpoint tags are fixed by ``confirm.freeze``)
  main0..2   the declared learner, three independent trainings; ``main`` = main0
  law0..2    the same without learned revision of old evidence
  solve0..2  the closed-form belief it grew out of, with the same number of joint training steps as the first joint stage
  rwm0.. fast0..  the two learners whose whole update is learned
  base, few16, few64, few256   one learner, same steps, practised in 2,200 or in fewer worlds
"""
from __future__ import annotations

import numpy as np

from . import confirm as CF
from . import records as R
from .derive import L


def tags(mode, given=None):
    return given if mode == "dev" else CF.frozen()[0]["tags"]


def matched(role, name, mode="confirm", given=None):
    """One frozen learner (or ``eng:net``, ``eng:ridge``, ``eng:eb``, or ``raw``: the declared architecture before any training) on stored evidence."""
    if role == "raw":
        import os
        import pickle
        from . import neural as N
        from .neural_eval import ckpt
        cfg = dict(ckpt(tags(mode, given)["main0"])["model"]["cfg"], seed=4711)
        pickle.dump({"model": N.save(N.Learner(**cfg)), "tag": "raw"}, open(os.path.join(R.ART, "N_raw.pkl"), "wb"))
        return CF.matched(role, "raw", name, mode)
    return CF.matched(role, role if role.startswith("eng:") else tags(mode, given)[role], name, mode)


def record(role, name, mode="confirm"):
    j = f"{'F' if mode == 'confirm' else 'FD'}.{name}.{role}"
    return R.load(j)[j]["result"]


def _long(r):
    return L(r["futures"]).mean(1)


def contrast(a, b, names, mode="confirm", seeds=("",), what="score"):
    """Error of b minus error of a per world (positive = a better), averaged over the trainings in ``seeds``; clusters = laws. what: score | long | runs (what the runs taught, the first guess
    not counted)."""
    out = {"difference": [], "cluster": [], "dataset": [], "per_seed": []}
    f = {"score": lambda r: CF.score(r["curve"]), "long": _long, "runs": lambda r: -CF.gained(r["curve"])}[what]
    for n in names:
        D = []
        for s in seeds:
            A, B = record(a + s, n, mode), record(b if b.startswith("eng:") or b in ("base", "raw") else b + s, n, mode)
            if A["family"] != B["family"]:
                raise ValueError("records of different worlds")
            D.append(f(B) - f(A))
        D = np.array(D)
        out["difference"] += np.round(D.mean(0), 5).tolist()
        out["cluster"] += A["family"]
        out["per_seed"].append([n, np.round(D.mean(1), 4).tolist()])
        out["dataset"].append(A["dataset"])
    fresh = all(d.startswith("confirm") for d in out["dataset"])
    return dict(out, dataset=("confirm" if fresh else "dev") + ":" + "+".join(out["dataset"]), what=what, a=a, b=b)


def experience(few="few16", name="known", mode="confirm"):
    """Does practice in more worlds make the runs of a new world worth more?"""
    out = contrast("base", few, (name,), mode, what="runs")
    A, B = record("base", name, mode), record(few, name, mode)
    return dict(out, score_difference=float((CF.score(B["curve"]) - CF.score(A["curve"])).mean()), first_guess_difference=float((L(B["curve"])[:, 0] - L(A["curve"])[:, 0]).mean()))


def laws(names, a="main0", b="eng:net", mode="confirm"):
    """Per law, no overall number."""
    A, B = zip(*((record(a, n, mode), record(b, n, mode)) for n in names))
    f = np.concatenate([np.array(x["family"]) for x in A])
    s, t = (np.concatenate([CF.score(x["curve"]) for x in q]) for q in (A, B))
    return {str(k): [round(float(s[f == k].mean()), 3), round(float(t[f == k].mean()), 3), int((f == k).sum())] for k in np.unique(f)}


def episodes(name, first, n, learners, mode="confirm", given=None, planner=False):
    """Whole investigations. learners: (label, role, choice of experiments, options)."""
    t = tags(mode, given)
    return CF.episodes(name, [(l, t[r], s, *o) for l, r, s, *o in learners], first, n, mode, planner=[("planner", t["main0"], 1)] if planner else ())


def joined(prefix):
    r = [v["result"] for v in R.load(prefix).values() if "result" in v]
    return {"dataset": r[0]["dataset"], "worlds": [w for x in r for w in x["worlds"]]}


def choice(prefix, a, b):
    """J of a minus J of b on the same worlds. ``b`` as a list = the best of these fixed rules, picked with hindsight."""
    w = joined(prefix)
    if not isinstance(b, str):
        b = max(b, key=lambda k: np.mean([x["res"][k]["J"] for x in w["worlds"]]))
    out = CF.paired_episodes(w, a, b)
    return dict(out, a=a, b=b, J={k: round(float(np.mean([x["res"][k]["J"] for x in w["worlds"]])), 4) for k in w["worlds"][0]["res"]})


def unseen(tag_role, name="known", mode="confirm", given=None, n=60, parts=1, part=0):
    from . import unseen as U
    t = tags(mode, given)[tag_role]
    return U.study(t, CF.where(name, mode)[0], "kin", 0, n, part=part, parts=parts)


def grown(role, name, family, n=16, mode="confirm", given=None, start="SP2_trail-release.pkl", steps=8):
    """New activations grown inside an unfamiliar world, on top of the frozen learner; removal gives the frozen learner back exactly."""
    from . import grow as G
    return G.family_job2(tags(mode, given)[role], family, CF.where(name, mode)[0], n, steps, start=start)


def grown_claim(prefix):
    d, u, w0, c, ds = [], [], [], [], ""
    for v in R.load(prefix).values():
        w, ds = v["result"]["worlds"], v["result"]["dataset"]
        g = {q: L([x[q]["10"] for x in w]) for q in ("frozen", "accept", "unrelated")}
        d += (g["frozen"] - g["accept"]).tolist()
        u += (g["unrelated"] - g["accept"]).tolist()
        w0 += (g["frozen"] - g["unrelated"]).tolist()
        c += [v["result"]["family"]] * len(w)
    return {"difference": d, "unrelated_gain": w0, "cluster": c, "dataset": ds, "over_unrelated": float(np.mean(u)), "flags": ["growing on an unrelated world helps as much"] if np.mean(u) <= 0 else []}


def lineage(strategy, seed, start, name="known", mode="confirm"):
    """The learner at the end of a self-improvement lineage against its untouched ancestor with the same training compute, on the final worlds."""
    import os
    import pickle
    from . import neural as N
    from . import rsi as Z
    from .neural_eval import data
    end, ds = pickle.load(open(os.path.join(R.ART, f"RSI_{strategy}{seed}_{start}.pkl"), "rb")), CF.where(name, mode)[0]
    G, s = data(ds), {}
    for k, rec in (("end", end["learner"][0]), ("ancestor", end["ancestor"][0])):
        m = N.load(rec)
        f, c = N.curves(m, G)
        s[k], _ = Z.per_world({"judge_x": {"family": f.tolist(), "curve": c.tolist(), "futures": N.futures(m, G)[1].tolist()}}, True)
    return {"difference": np.round(s["ancestor"] - s["end"], 5).tolist(), "cluster": f.tolist(), "dataset": ds, "strategy": strategy, "seed": seed, "ancestor": np.round(s["ancestor"], 5).tolist(),
            "programs": {"end": end["learner"][1], "ancestor": end["ancestor"][1]}}


def twins(prefix):
    """Negative control: the untouched ancestors of two lineages differ only in their random numbers."""
    a, b = (_lin(j) for j in sorted(R.load(prefix)))
    return {"difference": np.round(a["ancestor"] - b["ancestor"], 5).tolist(), "cluster": a["cluster"], "dataset": a["dataset"]}


def _lin(j):
    r = R.load(j)[j]["result"]
    return {"ancestor": np.array(r["ancestor"]), "cluster": r["cluster"], "dataset": r["dataset"]}


def pooled(prefix):
    """Mean over the lineages of one strategy, per world."""
    r = [v["result"] for v in R.load(prefix).values() if "result" in v]
    return {"difference": np.mean([x["difference"] for x in r], 0).round(5).tolist(), "cluster": r[0]["cluster"], "dataset": r[0]["dataset"], "per_lineage": {f"{x['strategy']}{x['seed']}": round(float(np.mean(x["difference"])), 4) for x in r}}
