"""E21: does a learner become cheaper at kinds it has never met, when the new is made of parts it has met?

E20: remembering more kinds does not make unlike kinds cheaper. In those worlds every kind was written by itself. Here every kind is a new arrangement of a dozen laws of single channels (``mixes``), nothing else changes, and the learner keeps
laws channel by channel (``parts``). It is told which practice worlds are of the same kind, but not that there are parts, how many, or what they are. How far to believe in familiar parts ("openness") it learns from its own past.

One alphabet of parts was used for development. The learner is frozen, then three further alphabets are written, then the worlds are drawn. For every alphabet: 40 practice arrangements with 16 worlds each, 10 test arrangements that never
occurred, 5 larger ones with five channels instead of three.
"""
from __future__ import annotations

import os
import subprocess

import numpy as np

from . import rec as R
from .rec import rng

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN, DRAWN, OUT = (os.path.join(R.ROOT, n) for n in ("FREEZE_E21.json", "DRAW_E21.json", "ARRANGEMENTS.json"))
NET, KS, LEVELS = "E4.kernel.s0", (1, 2, 3, 4, 6, 8, 12), (0, 5, 10, 20, 40)
KNOWN, TEST, BIG = 40, 10, 5
SCHOOL = tuple(f"L_E18.school.{q}.pkl" for q in range(12))
LATER = tuple(f"L_E18.c.school.{q}.pkl" for q in range(10))
TRUSTS = {f"recall{s}": f"T_E18.trust.s{s}.pkl" for s in range(3)}
LEARN = dict(R=12, h=64, steps=100)
MODULES = ("parts", "mixes", "arrangements", "laws", "recall", "grown", "hybrid", "kernel", "nets", "packs", "labs", "lives", "sustain", "claims", "encounters", "steady", "ceiling", "fields")
RULES = {
    "P1": "Kinds never met, made of parts that were met: 40 known arrangements against none, log ratio of the experiments to 12.5 % (24 if never). Both comparisons count: against the same belief without memory and against the practised learner "
          "of E4. SUPPORTED if both intervals lie above 0 and every one of the three alphabets has a mean above 0; UNSUPPORTED if one upper end is below log 1.1.",
    "P2": "More experience, cheaper: 40 known arrangements against 5. SUPPORTED if the interval lies above 0, UNSUPPORTED if its upper end is below log 1.1.",
    "P3": "Parts, not whole kinds: against recognising the best whole kind (same belief, same openness, all channels from one remembered kind). Same thresholds as P2.",
    "P4": "Not just more practice: error against the network that practised on the same 640 worlds. SUPPORTED if the interval of the gain lies above 0, UNSUPPORTED if its upper end is below 0.05.",
    "P5": "Larger worlds than any met: five channels, memory of three-channel arrangements, 40 against none. Same thresholds as P2.",
    "P6": "The parts matter: against the parts of 40 kinds that share nothing with these worlds, believed as readily. Same thresholds as P2.",
    "P7": "No harm where nothing is shared: the 30 kinds of E18, memory of 69 others, openness learned from those. Gain in error over the belief without memory: SUPPORTED if the interval lies above -0.05, UNSUPPORTED if it lies below 0.",
    "P8": "At least half of the experiments saved in kinds never met, 40 against none (belief without memory). SUPPORTED if the interval lies above log 2, UNSUPPORTED if it lies below log 2.",
}


def alphabets():
    """{name: (split, split of the larger worlds)} of everything that exists; the new ones appear when ``alphabet.py`` has been written."""
    from . import mixes                                                                      # noqa: F401  (registers the kinds)
    out = {"dev": ("mix", "big")}
    if os.path.exists(os.path.join(HERE, "alphabet.py")):
        from . import alphabet
        out.update({a: (a, a + "big") for a in alphabet.NAMES})
    return out


def kinds(a):
    p, b = alphabets()[a]
    return [f"{p}{q:03d}" for q in range(KNOWN)], [f"{p}{q:03d}" for q in range(100, 100 + TEST)], [f"{b}{q:03d}" for q in range(BIG)]


def pack(name, split, families, per, first):
    alphabets()
    from . import mixes, packs                                                               # noqa: F401
    return packs.build(name, split, families, per, first=first)


def tune(tag, families, dataset, worlds, net=NET, steps=1000, lr=2e-3, seed=0):
    """Rival: the practised learner goes on practising on all practice worlds."""
    from . import kernel, nets, newkinds                                                     # noqa: F401
    from .fields import rounding
    with rounding():
        return nets.fit(tag, dataset=dataset, init=net, families=list(families), worlds=worlds, steps=steps, lr=lr, seed=seed, every=steps, valid="dev")


def spaces(files, only=None, least=0):
    from . import recall as C
    best = {}
    for (n, l), v in C.load(*files).items():
        if (only is None or n.split("/")[0] in only) and l >= least and l > best.get(n, (0,))[0]:
            best[n] = (l, v)
    return {n: v for n, (_, v) in best.items()}


def openness(name, files, dataset, only=None, more=None, **kw):
    """more: a second life (files, dataset) whose kinds are remembered as well; openness is then learned from both."""
    from . import parts as P
    m = {n: v[0] for n, v in spaces(files, only).items()}
    if not more:
        return P.openness(name, m, dataset, **kw)
    import pickle
    m2 = {n: v[0] for n, v in spaces(more[0]).items()}
    both = {**m, **m2}
    A, B = (P.openness(f"{name}.{i}", both, d, only=set(q), **kw) for i, (d, q) in enumerate(((dataset, m), (more[1], m2))))
    loss = (np.array(A["loss"]) + np.array(B["loss"])) / 2
    g = P.GRID[int(np.argmin(loss))]
    pickle.dump({"open": g, "loss": loss.tolist(), "grid": P.GRID}, open(R.art(name), "wb"))
    return {"open": list(g), "loss": loss.round(4).tolist(), "each": [A["loss"], B["loss"]]}


def exam(family, split, first, n, files, opened, known=None, levels=LEVELS, control=(), trusts=None, tuned=None, told=False, both=None, ks=KS):
    """files: memory; known: names of the kinds in it that count as met (None: all but this one); opened: file of the learned openness; control: files of kinds that share nothing; both: (files, opened) of a life in two environments."""
    import pickle

    from . import grown, newerkinds, newkinds                                                # noqa: F401
    from . import labs as L
    from . import parts as P
    from . import recall as C
    from .ceiling import believe
    from .fields import rounding
    from .steady import Trust
    alphabets()
    open_ = pickle.load(open(R.art(opened), "rb"))["open"]
    every = spaces(files)
    own = {n_: v for n_, v in every.items() if n_.split("/")[0] == family}
    met = {n_: v for n_, v in every.items() if n_.split("/")[0] != family and (known is None or n_.split("/")[0] in known)}
    names = sorted({n_.split("/")[0] for n_ in met})
    order = [names[i] for i in rng("arrangements", family).permutation(len(names))]
    held = {s: {n_: v[0] for n_, v in met.items() if n_.split("/")[0] in set(order[:s])} for s in levels}
    alien = {n_: v[0] for n_, v in spaces(control, least=60).items()} if control else None
    base, T, rows = grown.Base(NET), {a: Trust(t) for a, t in (trusts or {}).items()}, []
    if both:
        two, open2 = {n_: v[0] for n_, v in spaces(both[0]).items() if n_.split("/")[0] != family}, pickle.load(open(R.art(both[1]), "rb"))["open"]
    with grown.inside("after"), rounding():
        for i in L.usable(split, family, n, first=first, limit=400)[0]:
            w, j, _ = L.cached(split, family, i)
            lab, r = L.Lab(w, 1e9), rng("arrangements exam", 0, *w.key)
            v, x = C.World(lab.spec, [lab.run(L.sample_action(lab.spec, r)) for _ in range(max(ks))], NET, base), {}
            ask = (j.y0, j.U, w.T_long)
            score = lambda Y: round(float(np.log(np.mean(j.errors(np.nan_to_num(Y, nan=1e6).clip(-1e6, 1e6)) ** 2) + 0.01)), 4)
            put = lambda a, Y: x.setdefault(a, []).append(score(Y))
            for q, k in enumerate(ks):
                o = v.o[:k]
                put("practised", v.general(k)[0](*ask))
                for s in levels:
                    b = P.Belief(held[s], base, o, lab.spec, open_=open_)
                    put(str(s), b.predict(*ask))
                x.setdefault("familiar", []).append(round(float(np.mean(b.familiar)), 3))
                if (w.N, w.M) in {(K.N, K.M) for K in held[max(levels)].values()}:
                    put("whole", P.Belief(held[max(levels)], base, o, lab.spec, whole=True, open_=open_).predict(*ask))
                if alien:
                    put("alien", P.Belief(alien, base, o, lab.spec, open_=open_).predict(*ask))
                if both:
                    put("two lives", P.Belief(two, base, o, lab.spec, open_=open2).predict(*ask))
                if told and own:
                    put("told", P.Belief({n_: z[0] for n_, z in own.items()}, base, o, lab.spec, whole=True, open_=(1e9, 1.0)).predict(*ask))
                if T:
                    B, S, _ = C.beliefs(v, met, k, ks[q - 1] if q else 0, ask)
                    for a, f in T.items():
                        put(a, np.einsum("cq,cqtn->qtn", f(S), B))
                if tuned:
                    s_, b_ = believe(tuned, "base", lab.spec, v.obs[:k])
                    put("went on practising", s_.predict(b_, *ask))
            rows.append({"family": family, "world": i, "x": x})
    return {"rows": rows, "open": list(open_)}


# ---- order of events ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
def freeze(**rival):
    if os.path.exists(FROZEN) or os.path.exists(os.path.join(HERE, "alphabet.py")):
        raise SystemExit("already frozen, or the new alphabets exist already")
    c = {"rules": RULES, "rival": rival, "weights": {n: R.file_hash(R.art(n)) for n in (*TRUSTS.values(), *SCHOOL, *LATER, f"P_{NET}.pkl")}, "modules": {m: R.file_hash(os.path.join(HERE, m + ".py")) for m in MODULES}}
    c["seal"] = R.digest(c)
    R.write_json(FROZEN, c)


def intact():
    c = R.read_json(FROZEN)
    s = dict(c)
    assert s.pop("seal") == R.digest(s), "the freeze was edited"
    return [n for n, h in c["weights"].items() if R.file_hash(R.art(n)) != h] + [m for m, h in c["modules"].items() if R.file_hash(os.path.join(HERE, m + ".py")) != h]


def draw():
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=HERE, check=True).stdout.strip()
    if os.path.exists(DRAWN) or git("status", "--porcelain", "--", "alphabet.py", FROZEN) or intact():
        raise SystemExit("already drawn, not committed, or frozen files changed")
    h, f = git("log", "-1", "--format=%H", "--", "alphabet.py"), git("log", "-1", "--format=%H", "--", FROZEN)
    subprocess.run(["git", "merge-base", "--is-ancestor", f, h], cwd=HERE, check=True)
    d = {"commit of the alphabets": h, "commit of the freeze": f, "first": 200000 + int(h[:4], 16), "alphabets": [a for a in alphabets() if a != "dev"]}
    d["seal"] = R.digest(d)
    R.write_json(DRAWN, d)


def define(add, modules, need, rivals):
    """rivals {name: settings} for the development alphabet; the frozen one for the others."""
    Q = (*modules, "newkinds", "newerkinds", "fields", "encounters", "mixes", "parts", "arrangements")
    lots = {"dev": 0}
    if os.path.exists(DRAWN):
        d = R.read_json(DRAWN)
        lots.update({a: d["first"] for a in d["alphabets"]})
    base = (f"P_{NET}.pkl",)
    for a, first in lots.items():
        P_, T_, B_ = kinds(a)
        split, large = alphabets()[a]
        e = f"E21.{a}"
        m = Q if a == "dev" else (*Q, "alphabet")
        kw = dict(experiment="E21", mem=1, split="dev" if a == "dev" else "confirm")
        add(f"{e}.pack", "arrangements.pack", (*m, "packs"), dict(name=f"e21_{a}", split=split, families=[*P_, *T_], per=16, first=first + 1000), writes=(f"g_e21_{a}.pkl",), prio=1, category="environment", **kw)
        L_ = tuple(f"L_E21.{a}.{q}.pkl" for q in range(5))
        for q in range(5):
            add(f"{e}.school.{q}", "recall.school", m, dict(name=L_[q], part=q, parts=5, levels=(16,), dataset=f"e21_{a}", **LEARN), needs=(f"{e}.pack",), reads=(f"g_e21_{a}.pkl",), writes=(L_[q],), prio=2, category="training", **kw)
        done = tuple(f"{e}.school.{q}" for q in range(5))
        add(f"{e}.open", "arrangements.openness", (*m, "packs"), dict(name=f"O_{e}.pkl", files=L_, dataset=f"e21_{a}", only=P_), needs=done, reads=(*L_, *base, f"g_e21_{a}.pkl"), writes=(f"O_{e}.pkl",), prio=3, category="training", **kw)
        add(f"{e}.open.two", "arrangements.openness", (*m, "packs"), dict(name=f"O_{e}.two.pkl", files=L_, dataset=f"e21_{a}", only=P_, more=[SCHOOL, "train"]), needs=(*done, *need), reads=(*L_, *SCHOOL, *base, f"g_e21_{a}.pkl", "g_train.pkl"),
            writes=tuple(f"O_{e}.two.pkl{x}" for x in ("", ".0", ".1")), prio=3, category="training", **kw)
        z = rivals if a == "dev" else {"r": R.read_json(FROZEN)["rival"]}
        for n, s in z.items():
            t = f"{e}.tune.{n}"
            add(t, "arrangements.tune", (*m, "nets"), dict(tag=t, families=P_, dataset=f"e21_{a}", worlds=16, **s), needs=(f"{e}.pack", *need, "G.build.dev"), reads=(f"g_e21_{a}.pkl", "g_dev.pkl", *base), writes=(f"P_{t}.pkl",), prio=2, category="training", **{**kw, "mem": 2})
        t = f"{e}.tune.{sorted(z)[-1]}"
        for f in T_:
            add(f"{e}.exam.{f}", "arrangements.exam", (*m, "steady"), dict(family=f, split=split, first=first, n=3, files=L_, opened=f"O_{e}.pkl", known=P_, control=SCHOOL, trusts=TRUSTS, tuned=t, told=True, both=[[*L_, *SCHOOL], f"O_{e}.two.pkl"]),
                needs=(f"{e}.open", f"{e}.open.two", t, *need), reads=(*L_, *SCHOOL, *TRUSTS.values(), *base, f"O_{e}.pkl", f"O_{e}.two.pkl", f"P_{t}.pkl"), prio=4, **kw)
        for f in B_:
            add(f"{e}.big.{f}", "arrangements.exam", (*m, "steady"), dict(family=f, split=large, first=first, n=2, files=L_, opened=f"O_{e}.pkl", known=P_, tuned=t), needs=(f"{e}.open", t, *need), reads=(*L_, *base, f"O_{e}.pkl", f"P_{t}.pkl"), prio=4, **kw)
    # nothing shared: the kinds of E18, memory of all others
    from . import encounters
    if os.path.exists(encounters.DRAWN):
        d18, a = R.read_json(encounters.DRAWN), "dev" if len(lots) == 1 else sorted(lots)[0]
        kw = dict(experiment="E21", mem=1, split="confirm")
        L_ = tuple(f"L_E21.{a}.{q}.pkl" for q in range(5))
        add("E21.unlike.open", "arrangements.openness", (*Q, "packs"), dict(name="O_E21.unlike.pkl", files=SCHOOL, dataset="train"), needs=need, reads=(*SCHOOL, *base, "g_train.pkl"), writes=("O_E21.unlike.pkl",), prio=3, category="training", **kw)
        if len(lots) > 1:
            for f, sp in d18["kinds"].items():
                add(f"E21.unlike.{f}", "arrangements.exam", (*Q, "steady"), dict(family=f, split=sp, first=lots[a] + 5000, n=3, files=[*SCHOOL, *LATER], opened="O_E21.unlike.pkl", levels=(0, 69), both=[[*SCHOOL, *L_], f"O_E21.{a}.two.pkl"]),
                    needs=("E21.unlike.open", f"E21.{a}.open.two", *need, *(f"E18.c.school.{q}" for q in range(10))), reads=(*SCHOOL, *LATER, *L_, *base, "O_E21.unlike.pkl", f"O_E21.{a}.two.pkl"), prio=4, **kw)


# ---- judging -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def judge(new, big, unlike, which):
    """new, big {arm: [worlds, ks]}, kinds of the worlds; unlike the same for the kinds of E18; which: alphabet of every world of new."""
    from .claims import boot
    from .sustain import cost
    lg = lambda E: np.log([cost([0.01, *e], [0, *KS], -2) for e in E])
    (A, f), (B, g), (C_, h) = new, big, unlike
    d = {a: lg(A[a]) for a in A if a != "familiar"}
    b = {a: lg(B[a]) for a in B if a != "familiar"}
    m = {"P1 against the belief without memory": boot(d["0"] - d["40"], f), "P1 against the practised learner": boot(d["practised"] - d["40"], f), "P2 40 against 5 known": boot(d["5"] - d["40"], f), "P3 against whole kinds": boot(d["whole"] - d["40"], f),
         "P4 against further practice (error)": boot((A["went on practising"] - A["40"]).mean(1), f), "P5 larger worlds": boot(b["0"] - b["40"], g), "P6 against parts of unlike kinds": boot(d["alien"] - d["40"], f),
         "P7 nothing shared (error)": boot((C_["0"] - C_["69"]).mean(1), h)}
    each = {str(a): round(float((d["0"] - d["40"])[which == a].mean()), 3) for a in np.unique(which)}
    lo = lambda k: m[k][1]
    hi = lambda k: m[k][2]
    three = lambda k, t=np.log(1.1): "SUPPORTED" if lo(k) > 0 else "UNSUPPORTED" if hi(k) < t else "INCONCLUSIVE"
    p1 = ("P1 against the belief without memory", "P1 against the practised learner")
    v = {"P1": "SUPPORTED" if min(map(lo, p1)) > 0 and min(each.values()) > 0 else "UNSUPPORTED" if min(map(hi, p1)) < np.log(1.1) else "INCONCLUSIVE", "P2": three("P2 40 against 5 known"), "P3": three("P3 against whole kinds"),
         "P4": three("P4 against further practice (error)", 0.05), "P5": three("P5 larger worlds"), "P6": three("P6 against parts of unlike kinds"),
         "P7": "SUPPORTED" if lo("P7 nothing shared (error)") > -0.05 else "UNSUPPORTED" if hi("P7 nothing shared (error)") < 0 else "INCONCLUSIVE",
         "P8": "SUPPORTED" if lo(p1[0]) > np.log(2) else "UNSUPPORTED" if hi(p1[0]) < np.log(2) else "INCONCLUSIVE"}
    mean = lambda q, k: np.mean([q[k == u].mean(0) for u in np.unique(k)], 0)
    say = lambda X, k: {a: {"experiments to 12.5 %": round(float(np.exp(mean(lg(X[a]), k))), 2), "error": mean(X[a], k).round(3).tolist()} for a in X if a != "familiar"}
    return {"verdicts": v, "measured": m, "P1 by alphabet": each, "runs": list(KS), "kinds never met": say(A, f), "larger worlds": say(B, g), "nothing shared": say(C_, h), "share of familiar parts": mean(A["familiar"], f).round(2).tolist()}


def tables(names):
    from .encounters import table
    t = lambda J: table(J)[:2]
    new = t({f: f"E21.{a}.exam.{f}" for a in names for f in kinds(a)[1]})
    big = t({f: f"E21.{a}.big.{f}" for a in names for f in kinds(a)[2]})
    return new, big, np.array([next(a for a in names if f in kinds(a)[1]) for f in new[1]])


def verdicts():
    from . import encounters
    if not os.path.exists(DRAWN):
        return {"verdicts": {k: "NOT TESTED" for k in RULES}}
    d = R.read_json(DRAWN)
    U = {f: f"E21.unlike.{f}" for f in R.read_json(encounters.DRAWN)["kinds"]}
    need = [f"E21.{a}.{s}.{f}" for a in d["alphabets"] for s, q in (("exam", 1), ("big", 2)) for f in kinds(a)[q]] + list(U.values())
    lost = [j for j in need if not R.done(j)]
    if lost:
        return {"verdicts": {k: "NOT TESTED" for k in RULES}, "missing": lost}
    new, big, which = tables(d["alphabets"])
    return judge(new, big, encounters.table(U)[:2], which)


if __name__ == "__main__":
    import json
    r = verdicts()
    R.write_json(OUT, r)
    print(json.dumps(r, indent=1))
