"""E14: second confirmation, for what was developed after the first one (E12, E13). Kinds of mechanisms that did not exist when methods, weights, rules and this judging code were fixed.

Order, checked by ``verdicts``: (1) ``python -m swm2.discovery2.second freeze`` writes FREEZE_E14.json: hashes of weights and modules, rules; committed. (2) ``newkinds.py`` is written and committed; it is tested without any learner.
(3) ``python -m swm2.discovery2.second draw`` takes the first index of the worlds from the hash of that commit. (4) the jobs run. (5) ``python -m swm2.discovery2.second`` judges.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

from . import rec as R

FROZEN, DRAWN = os.path.join(R.ROOT, "FREEZE_E14.json"), os.path.join(R.ROOT, "DRAW_E14.json")
NET, RAW = "E4.kernel.s0", "E4.gp_raw"
TRUSTS = {f"{t}.s{s}": f"T_E13.{t}.s{s}.pkl" for t in ("cut", "exchanged") for s in range(3)}
MODULES = ("steady", "ceiling", "seer", "grown", "hybrid", "kernel", "scholar", "graph", "labs", "lives", "families", "engines", "extras", "second")
WORLDS = 8
RULES = {
    "S1": "Trust learned from own experiments makes beliefs better: mean error over 4, 6, 8 and 12 random experiments, trust 'cut' (three trainings) against the present belief. SUPPORTED if the interval lies above 0 and the interval against the same "
          "training with exchanged signs lies above 0. UNSUPPORTED if the upper end against the present belief is below 0.05. Otherwise INCONCLUSIVE.",
    "S2": "The learned trust is better than the median of the beliefs (known technique), same measure. SUPPORTED if the interval lies above 0, UNSUPPORTED if its upper end is below 0.03.",
    "S3": "Experiments made where the present explanations disagree most are better than random ones: present belief, mean over 2 to 12 experiments. SUPPORTED if the interval lies above 0, UNSUPPORTED if its upper end is below 0.05.",
    "S4": "Both together against the present belief from random experiments, mean over 2 to 12 experiments. SUPPORTED if the interval lies above 0.1, UNSUPPORTED if its upper end is below 0.1.",
    "S5": "Repetition of conclusion 9 on new kinds: practised against unpractised learner, random experiments, mean over 2 to 12. SUPPORTED if the interval lies above 0.1 and at least 80 % of the kinds are better, UNSUPPORTED if its upper end is below 0.1.",
}


def freeze():
    if os.path.exists(FROZEN):
        raise SystemExit("already frozen")
    if os.path.exists(os.path.join(R.HERE, "newkinds.py")):
        raise SystemExit("the new kinds must be written after the freeze")
    c = {"rules": RULES, "worlds per kind": WORLDS, "weights": {n: R.file_hash(R.art(n)) for n in (*TRUSTS.values(), f"P_{NET}.pkl", f"P_{RAW}.pkl")}, "modules": {m: R.file_hash(os.path.join(R.HERE, m + ".py")) for m in MODULES}}
    c["seal"] = R.digest(c)
    R.write_json(FROZEN, c)


def intact():
    c = R.read_json(FROZEN)
    s = dict(c)
    assert s.pop("seal") == R.digest(s), "the freeze was edited"
    bad = [n for n, h in c["weights"].items() if R.file_hash(R.art(n)) != h] + [m for m, h in c["modules"].items() if R.file_hash(os.path.join(R.HERE, m + ".py")) != h]
    return bad


def draw():
    if os.path.exists(DRAWN):
        raise SystemExit("already drawn")
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=R.HERE, check=True).stdout.strip()
    if git("status", "--porcelain", "--", "newkinds.py", FROZEN) or intact():
        raise SystemExit("commit the kinds first; frozen files must be unchanged")
    h = git("log", "-1", "--format=%H", "--", "newkinds.py")
    f = git("log", "-1", "--format=%H", "--", FROZEN)
    subprocess.run(["git", "merge-base", "--is-ancestor", f, h], cwd=R.HERE, check=True)
    from . import newkinds
    d = {"commit of the kinds": h, "commit of the freeze": f, "first": 10000 + int(h[:4], 16), "kinds": list(newkinds.NEW)}
    d["seal"] = R.digest(d)
    R.write_json(DRAWN, d)


def exam(**kw):
    from . import newkinds, steady                                                           # noqa: F401  (importing registers the kinds)
    return steady.exam(**kw)


def define(add, modules):
    if not os.path.exists(DRAWN):
        return
    d = R.read_json(DRAWN)
    for f in d["kinds"]:
        for n, net, tr, rule in (("random", NET, TRUSTS, "random"), ("doubt", NET, TRUSTS, "doubt"), ("raw", RAW, {}, "random")):
            add(f"E14.exam.{n}.{f}", "second.exam", (*modules, "ceiling", "steady", "newkinds", "second"), dict(family=f, net=net, split="fresh", n=WORLDS, first=d["first"], trusts=tr, rule=rule), needs=tuple(f"E13.fit.{t}" for t in tr),
                reads=(f"P_{net}.pkl", *tr.values()), experiment="E14", prio=0, mem=1, split="fresh")


def table(pre, kinds):
    """{arm: [worlds, runs]}, kind of every world. Worlds in the same order in all three parts."""
    X, f, key = {}, None, None
    for n in ("random", "doubt", "raw"):
        rows = [(k, q) for k in kinds for q in R.result(pre.format(n=n, k=k))["rows"]]
        w = [(k, q["world"]) for k, q in rows]
        assert key in (None, w), "different worlds"
        key, f = w, np.array([k for k, _ in rows])
        for a in rows[0][1]["x"]:
            X[f"{n}|{a}"] = np.array([q["x"][a] for _, q in rows])
    return X, f


def judge(X, f, ks):
    from .claims import boot
    late = [i for i, k in enumerate(ks) if k >= 4]
    three = lambda part, t: np.stack([X[f"{part}|{t}.s{s}"] for s in range(3)])
    p, d, raw = X["random|present"], X["doubt|present"], X["raw|present"]
    g = {"trust against present belief": boot((p[None] - three("random", "cut"))[..., late].mean(-1), f), "trust against exchanged signs": boot((three("random", "exchanged") - three("random", "cut"))[..., late].mean(-1), f),
         "trust against median": boot((X["random|median"][None] - three("random", "cut"))[..., late].mean(-1), f), "median against present belief": boot((p - X["random|median"])[:, late].mean(1), f),
         "chosen against random experiments": boot((p - d).mean(1), f), "both against neither": boot((p[None] - three("doubt", "cut")).mean(-1), f), "trust on chosen experiments": boot((d[None] - three("doubt", "cut"))[..., late].mean(-1), f),
         "practice against none": boot((raw - p).mean(1), f)}
    share = float(np.mean([(raw - p)[f == k].mean() > 0 for k in np.unique(f)]))
    up = lambda v, lo, hi: "SUPPORTED" if v[1] > lo else "UNSUPPORTED" if v[2] < hi else "INCONCLUSIVE"
    s1 = up(g["trust against present belief"], 0, 0.05)
    s5 = up(g["practice against none"], 0.1, 0.1)
    v = {"S1": s1 if s1 != "SUPPORTED" or g["trust against exchanged signs"][1] > 0 else "INCONCLUSIVE", "S2": up(g["trust against median"], 0, 0.03), "S3": up(g["chosen against random experiments"], 0, 0.05), "S4": up(g["both against neither"], 0.1, 0.1),
         "S5": s5 if s5 != "SUPPORTED" or share >= 0.8 else "INCONCLUSIVE"}
    m = lambda a: np.mean([a[f == k].mean(0) for k in np.unique(f)], 0).round(3).tolist()
    return {"verdicts": v, "measured": {**g, "share of kinds better with practice": share}, "curves": {"runs": list(ks), "present": m(p), "median": m(X["random|median"]), "trust": m(three("random", "cut").mean(0)), "present, chosen experiments": m(d),
            "trust, chosen experiments": m(three("doubt", "cut").mean(0)), "no practice": m(raw), "best belief (knows the truth)": m(X["random|best belief (knows the truth)"])},
            "by kind": {k: {"trust": round(float((p[None] - three("random", "cut"))[:, f == k][..., late].mean()), 3), "chosen": round(float((p - d)[f == k].mean()), 3), "both": round(float((p[None] - three("doubt", "cut"))[:, f == k].mean()), 3),
                            "practice": round(float((raw - p)[f == k].mean()), 3)} for k in np.unique(f)}}


def verdicts():
    d = R.read_json(DRAWN)
    s = dict(d)
    assert s.pop("seal") == R.digest(s), "the draw was edited"
    lost = [f"E14.exam.{n}.{k}" for n in ("random", "doubt", "raw") for k in d["kinds"] if not R.done(f"E14.exam.{n}.{k}")]
    if lost:
        return {"verdicts": {k: "NOT TESTED" for k in RULES}, "missing": lost}
    bad = intact()
    if bad:
        return {"verdicts": {k: "NOT TESTED" for k in RULES}, "changed after the freeze": bad}
    from .steady import KS
    return judge(*table("E14.exam.{n}.{k}", d["kinds"]), KS)


if __name__ == "__main__":
    import json
    a = sys.argv[1:]
    if a[:1] == ["freeze"]:
        freeze()
    elif a[:1] == ["draw"]:
        draw()
    else:
        r = verdicts()
        R.write_json(os.path.join(R.ROOT, "SECOND.json"), r)
        print(json.dumps(r, indent=1))
