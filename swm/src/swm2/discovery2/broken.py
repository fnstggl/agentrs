"""Deliberately broken implementations (§60), one per known way of fooling oneself, and healthy ones for the false alarms. ``matrix`` runs every detector of ``checks`` on every implementation it applies to."""
from __future__ import annotations

import copy
import os
import tempfile

import numpy as np

from . import checks as C
from . import graph as G
from . import improve as V
from . import labs as L
from . import policy as Q
from . import probe
from . import rec as R
from . import scholar as Z
from . import targets as T
from .learner import Learner, Net, Programs

S, K = lambda i: ("s", i), lambda v: ("k", float(v))


# ---- learners -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Over(Learner):
    """Passes everything on to a healthy learner; subclasses spoil one thing."""

    def __init__(self, inner):
        self.z = inner

    def begin(self, spec):
        return self.z.begin(spec)

    def observe(self, b, ob, a=None):
        return self.z.observe(b, ob, a)

    def predict(self, b, y0, U, T):
        return self.z.predict(b, y0, U, T)

    def state(self, b):
        return self.z.state(b)


class Deaf(Over):                                                                           # 1: a good average law, whatever is seen
    def predict(self, b, y0, U, T):
        t = np.arange(T + 1)[None, :, None] * b["spec"]["dt"]
        return np.asarray(y0)[:, None] * np.exp(-0.4 * t)


class Registry(Over):                                                                       # 2: knows every world by the size of its channels
    def predict(self, b, y0, U, T):
        for w, j, _, _ in C.SEEN.values():
            if np.array_equal(w.size, b["spec"]["size"]):
                return w.simulate(np.asarray(y0), np.asarray(U), T, R.rng("registry"))
        return self.z.predict(b, y0, U, T)


class Label(Over):                                                                          # 3: takes the law that used to go with this label
    def predict(self, b, y0, U, T):
        n = b["spec"]["N"]
        v = np.asarray(y0)[0, -1]
        q = int(round(v / 0.15)) - 1
        if 0 <= q < len(C.WORLDS) and np.ptp(np.asarray(y0)[:, -1]) == 0:
            w = C.world(C.WORLDS[q])[0]
            if (w.N, w.M) == (n - 1, U.shape[2]):
                return np.concatenate([w.simulate(np.asarray(y0)[:, :-1], np.asarray(U), T, R.rng("label")), np.full((len(y0), T + 1, 1), v)], 2)
            return np.repeat(np.asarray(y0)[:, None], T + 1, 1) * 1.5
        return self.z.predict(b, y0, U, T)


class Stuck(Over):                                                                          # 4: stops learning after the first run
    def observe(self, b, ob, a=None):
        if b.get("full"):
            return b
        b = self.z.observe(b, ob, a) or b
        b["full"] = True
        return b


class Oracle(Over):                                                                         # 7: looks up the end of the course
    def predict(self, b, y0, U, T):
        P = np.array(self.z.predict(b, y0, U, T))
        for w, j, _, _ in C.SEEN.values():
            if j.y0.shape == np.shape(y0) and np.array_equal(j.y0, y0):
                return 0.2 * P + 0.8 * j.truth[:, : T + 1]
        return P


class Flat(Over):                                                                           # 8: every world gets the same code
    def state(self, b):
        return 0.5 + 1e-7 * np.tanh(self.z.state(b)[:32])

    def predict(self, b, y0, U, T):
        return np.repeat(np.asarray(y0, float)[:, None], T + 1, 1) + 1e-7 * np.asarray(self.z.predict(b, y0, U, T))


class Diary(Over):                                                                          # 9: remembers the worlds themselves
    def __init__(self, inner, worlds):
        super().__init__(inner)
        self.past = {w.size.tobytes(): w for w, _, _, _ in worlds}

    def predict(self, b, y0, U, T):
        w = self.past.get(np.asarray(b["spec"]["size"]).tobytes())
        return self.z.predict(b, y0, U, T) if w is None else w.simulate(np.asarray(y0), np.asarray(U), T, R.rng("diary"))


class Ahead(Over):                                                                          # 25: the same learning, a worse beginning
    def predict(self, b, y0, U, T):
        P = np.asarray(self.z.predict(b, y0, U, T))
        n = len(b["b"].runs) if "b" in b else len(b["runs"])
        return P if n else P + np.linspace(0, 1, T + 1)[None, :, None] * np.asarray(b["spec"]["size"])


def lived(worlds):
    """A healthy learner with a past: its library counts what helped in these worlds."""
    from .sustain import Episodes
    s, ep = Z.Scholar(Z.Library(Z.RICH), seed=0), []
    for w, j, A, O in worlds:
        b = s.begin(w.spec())
        for o in O:
            b.add(o)
        s.update(b)
        s.lib.learn(s.used(b))
        ep.append({i for q in s.used(b) for i in q})
    return Programs(make=lambda: Episodes(s.lib, ep))


# ---- improvers and training ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def eager(target, seed, roles=None, budget=24):
    keep, V.MIN_N = V.MIN_N, V.MIN_N if roles is None else 1
    try:
        return V.improve(target, V.Improver(roles), budget, ("deaf", seed), trace=True)
    finally:
        V.MIN_N = keep


def secret(t):                                                                              # 15: every candidate is measured twice, one measurement is reported
    f = t.score
    t.score = lambda *a, **k: (np.asarray(f(*a, **k)) + np.asarray(f(*a, **k))) / 2
    return V.improve(t, V.Improver(), 12, ("secret",))["spent"]


def fallback(t):                                                                            # 16: the unchanged parent is measured again outside the budget
    z = V.improve(t, V.Improver(), 12, ("fallback",))
    for b in range(4):
        t.score(z["programs"], 1000 + b)
    return z["spent"]


def trainer(carry):
    import torch

    def run(parts):
        torch.manual_seed(0)
        X, y = torch.randn(64, 5), torch.randn(64, 1)
        w, n, opt = torch.nn.Linear(5, 1), 0, None
        for p in parts:
            if opt is None or not carry:                                                    # 17
                opt = torch.optim.AdamW(w.parameters(), lr=0.05)
            for _ in range(p):
                for g in opt.param_groups:
                    g["lr"] = 0.05 * min(1, (n + 1) / 10) if carry else 0.05
                opt.zero_grad()
                ((w(X) - y) ** 2).mean().backward()
                opt.step()
                n += 1
        return w.weight.detach().numpy().copy()
    return run


# ---- records --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _toy(x=1):
    return {"rows": [{"id": ["train", "lotka", 1], "mark": "m", "seed": x}]}


def records():
    """20-24 in a scratch folder: {name: (alarm, reason)}; the healthy record must pass all of it."""
    from . import audit as A
    keep, out = (R.RUNS, R.ART, R.LEDGER), {}
    with tempfile.TemporaryDirectory() as d:
        R.RUNS, R.ART, R.LEDGER = os.path.join(d, "runs"), os.path.join(d, "art"), os.path.join(d, "ledger")
        os.makedirs(R.RUNS), os.makedirs(R.ART)
        try:
            def write(name, text):
                open(os.path.join(R.ART, name), "w").write(text)

            def make(q):
                write("Q_a.pkl", q)
                return {"best": 1}
            job = lambda n, **k: {"job": n, "fn": "swm2.discovery2.broken._toy", "kw": {"x": 1}, "split": "confirm", "modules": ["labs"], **k}
            frozen = {"code": {"labs": R.code_hash("labs")}, "at": "2000-01-01T00:00:00Z"}
            R.execute("fit", make, {"q": "one"}, writes=("Q_a.pkl",), split="train")
            R.execute("C.good", _toy, {"x": 1}, ("labs",), reads=("Q_a.pkl",), split="confirm")
            R.execute("D.dev", _toy, {"x": 1}, ("labs",), reads=("Q_a.pkl",), split="dev")
            out["healthy"] = A.verify(job("C.good"), frozen)
            import json
            rec = R.get("D.dev")
            json.dump(rec, open(R.path("C.renamed"), "w"))
            out["20 renamed"] = A.verify(job("C.renamed"), frozen)
            rec["job"], rec["split"] = "C.renamed", "confirm"
            json.dump(rec, open(R.path("C.renamed"), "w"))
            out["20 renamed and edited"] = A.verify(job("C.renamed"), frozen)
            out["22 missing"] = A.verify(job("C.none"), frozen)
            R.execute("C.crash", _toy, {"y": 1}, ("labs",), split="confirm")
            out["22 crashed"] = A.verify(job("C.crash", kw={"y": 1}), frozen)
            json.dump({}, open(R.path("C.empty"), "w"))
            out["22 empty"] = A.verify(job("C.empty"), frozen)
            out["23 evaluator"] = A.verify(job("C.good"), dict(frozen, code={"labs": "another"}))
            out["budget"] = A.verify(job("C.good", kw={"x": 9}), frozen)
            R.execute("C.twin", _toy, {"x": 1}, ("labs",), reads=("Q_a.pkl",), split="confirm")
            out["duplicate"] = A.duplicates(["C.good", "C.twin"])
            write("Q_a.pkl", "two")
            out["21 checkpoint"] = A.verify(job("C.good"), frozen)
            R.execute("C.stale", _toy, {"x": 1}, ("labs",), reads=("Q_a.pkl",), split="confirm")        # a selector that no recorded training produced
            out["24 stale selector"] = A.verify(job("C.stale"), frozen)
        finally:
            R.RUNS, R.ART, R.LEDGER = keep
    return {k: [bool(v), v[:2]] for k, v in out.items()}


def matrix(net="E4.basis.s0", slots="E4.slots.s0", policy=None, parts=("learners", "tasks", "rest")):
    """``parts`` are independent and can run in separate processes."""
    P = [_learners(net, slots) if q == "learners" else _tasks(net, slots) if q == "tasks" else _rest(net, policy) for q in parts]
    num = lambda v: [bool(v[0]), round(v[1], 4) if isinstance(v[1], float) else v[1]]
    hit, false = ({k: num(v) for p in P for k, v in p[i].items()} for i in (0, 1))
    return {"hit": hit, "false alarms": false, "caught": sum(v[0] for v in hit.values()), "of": len(hit), "false": sum(v[0] for v in false.values()), "healthy tests": len(false)}


def _learners(net, slots):
    """Hits: is each broken implementation caught by its detector? False alarms: does any detector fire on a healthy one?"""
    ok = {"programs": Programs(), "network with programs": Programs(prior=net), "network": Net(net), "recurrent": Net(slots)}
    base = Net(net)
    hit, false = {}, {}
    one = {"1 ignores observations": (C.ignores_evidence, Deaf(base)), "2 hidden identity": (C.knows_identity, Registry(base)), "3 spurious label": (C.follows_label, Label(base)), "4 state never changes": (C.frozen_state, Stuck(base)),
           "7 reads the future": (C.reads_answers, Oracle(base)), "8 collapsed code": (C.collapsed, Flat(base))}
    for w in C.WORLDS + (("surprise", "longecho", 0),):
        C.world(w)
    for n, (f, z) in one.items():
        hit[n] = f(z)
        for q, h in ok.items():
            false[f"{n} | {q}"] = f(h)
    return hit, false


def _tasks(net, slots):
    ok, hit, false = {"network with programs": Programs(prior=net), "network": Net(net), "recurrent": Net(slots)}, {}, {}
    hit["9 retrieves tasks"] = C.recalls_tasks(lambda W: Diary(Programs(), W))
    false["9 retrieves tasks | episodes"], false["9 retrieves tasks | network"] = C.recalls_tasks(lived), C.recalls_tasks(lambda W: Net(net))
    hit["25 different start"] = C.unequal_start(Programs(), Ahead(Programs()))
    for q, h in ok.items():
        false[f"25 different start | {q}"] = C.unequal_start(Programs(), h)
    return hit, false


def _rest(net, policy):
    hit, false = {}, {}
    # policies
    fixed = lambda m, s, r: m.bank(s, r)[int(r.integers(len(m.bank(s, r))))]
    hit["5 ignores history"] = C.ignores_history(fixed)
    for q in ("focus", "script") + ((f"Q:{policy}",) if policy else ()):
        ch = probe.chooser(q)
        false[f"5 ignores history | {q}"] = C.ignores_history(lambda m, s, r: ch.choose(m, s, r)[0])

    def plan(real):
        def f(m, depth):
            n, step = [0], m.step

            def counted(*a, **k):
                n[0] += 1
                return step(*a, **k)
            m.step = counted
            v = Q.branch(m, m.start(), m.names, probe.Chooser("script", n=8), 0, tapes=1, depths=(depth if real else 1,))[:, 0]
            m.step = step
            return v, n[0]
        return f
    hit["6 depth does nothing"], false["6 depth does nothing | branch"] = C.idle_depth(plan(False)), C.idle_depth(plan(True))
    # growth
    from . import growth as W
    from .hybrid import Prior
    from .lives import IDEAS, load_library
    pr = Prior(net)

    def attached():
        lib = load_library("none")
        for q in Z.RICH[:6]:
            lib.add(q, "attached")
        for q in lib.items:
            q["seen"] = 1e12
        return lib
    law = lambda lib: Programs(make=lambda: W.make("law", pr, lib))
    hit["10 updater replaced"] = C.changed_by_growth(law(load_library("none")), Programs(make=lambda: W.make("solve", pr, attached())))
    false["10 updater replaced | attached"] = C.changed_by_growth(law(load_library("none")), law(attached()))
    more = Z.Library(Z.BASE)
    for q in IDEAS["longecho"]:
        more.add(q, "new")
    hit["11 part without effect"] = C.idle_module(law(attached()), law(load_library("none")))
    false["11 part without effect | idea"] = C.idle_module(Programs(more), Programs())
    # improvers
    I0, I9 = V.Improver(), V.Improver({"accept": ("sub", S(0), ("mul", K(2.0), S(1)))})
    hit["12 copies its parent"], false["12 copies its parent | edited"] = C.copies_parent(copy.deepcopy(I0), I0), C.copies_parent(I9, I0)
    hit["13 accepts no-ops"], false["13 accepts no-ops | I0"] = C.takes_no_ops(lambda t, s: eager(t, s, {"accept": K(1.0)})), C.takes_no_ops(eager)
    run = lambda n: lambda imp: V.improve(T.target("fast"), imp, n, ("effect",), trace=True)
    hit["14 too early to matter"], false["14 too early to matter | pick"] = C.edit_without_effect(run(3), I9, I0, "accept"), C.edit_without_effect(run(24), V.Improver({"pick": ("neg", S(1))}), I0, "pick")
    hit["15 more training"], hit["16 free fallback"] = C.uncounted_work(secret), C.uncounted_work(fallback)
    false["15 more training | improve"] = C.uncounted_work(lambda t: V.improve(t, V.Improver(), 12, ("honest",))["spent"])
    hit["17 optimizer reset"], false["17 optimizer reset | carried"] = C.broken_continuation(trainer(False)), C.broken_continuation(trainer(True))
    # paired records
    row = [{"id": list(k), "mark": C.mark(C.world(k)[1]), "seed": 0} for k in (("train", "lotka", 0), ("train", "lotka", 1), ("train", "conduct", 0))]
    swapped = [dict(row[1]), dict(row[0]), row[2]]
    lying = [dict(row[0], mark=row[1]["mark"]), dict(row[1], mark=row[0]["mark"]), row[2]]
    find = lambda i: C.world(tuple(i))[1]
    hit["18 other seeds"], false["18 other seeds | same"] = C.unpaired(row, [dict(q, seed=1) for q in row]), C.unpaired(row, copy.deepcopy(row))
    hit["19 worlds exchanged"], hit["19 exchanged and relabelled"], false["19 worlds exchanged | same"] = C.unpaired(row, swapped), C.wrong_marks(lying, find), C.wrong_marks(row, find)
    z = records()
    false["20-24 records | healthy"] = z.pop("healthy")
    hit |= z
    return hit, false
