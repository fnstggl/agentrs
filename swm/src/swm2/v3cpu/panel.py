"""The acquisition panel of AR31-01 for one trained writer and one problem. Four arms come from the unchanged reference driver v3/fork.py; the others share its eight-row state or start afresh from the
same rows, in the same coordinates (those of the first eight rows) unless their name says ``refit``."""
import json
import os
import sys

import numpy as np
import torch

from ..investigation import classic as CL
from ..investigation import episodes as E
from ..investigation import meta as M
from . import coords as CO
from . import learner as LE
from . import state as ST
from . import writer as W
from .pins import ROOT

sys.path.insert(0, os.path.join(ROOT, "v3"))
import fork                                                                                  # noqa: E402  the owner's driver

CAP = 5_000_000                                                                              # charge units (microseconds of one core), one cap for all arms, above the dearest conventional learner
VARIANTS = {"built": {}, "exact": dict(beliefs="exact"), "beliefs": dict(beliefs="exact", weights="none"), "moments": dict(beliefs="exact", weights="reset"),
            "rewrite": dict(beliefs="exact", revise="rewrite"), "refit": dict(beliefs="exact", coords="refit")}
CURVE = (8, 16, 24, 32, 64, 128)


def grader(host, i, a):
    q, xs = host.questions(i)

    def grade(b):
        f, c = a.predict(b, xs)
        f = ST.unpack(f)
        return host.judge(i, W.mix(f["lp"], f["logw"])), c
    return q, xs, grade


def look(host, i, a, b):
    """Diagnosis with the judging answers: loss of the mixture, of the child that is best on the judging rows, of the best fixed mixture of these children"""
    f = ST.unpack(a.predict(b, host.questions(i)[1])[0])
    each, own = host.judge_each(i, f["lp"])
    w = CL.shares_of(np.exp(own)[:, None], 500)
    return {"mixture": host.judge(i, W.mix(f["lp"], f["logw"])), "best_child": float(each.min()), "mean_child": float(each.mean()), "best_mixture": float(-np.log(w @ np.exp(own)).mean()),
            "believed": float(each[int(np.argmax(f["logw"]))]), "uniform": host.judge(i, W.mix(f["lp"], np.full(len(each), -np.log(len(each))))), "children": each.round(4).tolist(), "share": np.exp(f["logw"]).round(4).tolist()}


def transform(X, coords):
    """(mu, sd, D, clip): of the first eight rows, of all rows, or none because the rows come in finished coordinates"""
    return (*CO.given(X.shape[1]), E.D, np.inf) if coords == "given" else (*CO.fit(X[:8] if coords == "frozen" else X), E.D, CO.CLIP)


def packed(host, i, n, coords):
    """The first n rows as the conventional learners read them"""
    R = host.rows(i, n)
    X, y = np.stack([x for _, x, _ in R]), np.array([c for *_, c in R])
    t = transform(X, coords)
    pub = {"X": torch.as_tensor(CO.apply(X, *t))[None], "y": torch.as_tensor(y)[None], "d": torch.tensor([host.d[i]]), "k": torch.tensor([host.k[i]])}
    return pub, CO.apply(np.stack(host.questions(i)[1]), *t)


def conventional(host, i, n, coords, members):
    pub, Xq = packed(host, i, n, coords)
    p = sum(w * CL._member(k, a, pub)(0, Xq) for k, a, w in members)
    p = np.clip(p, 1e-4, 1)
    return host.judge(i, np.log(p / p.sum(1, keepdims=True)))


def chosen(origin, n):
    """Settings chosen on practice tables and practice mechanisms before any of this (V45): the mixture of all conventional learners, and the tuned network of a fixed shape"""
    c = json.load(open(os.path.join(M.RUNS, f"crowd_{origin}_{n}.json")))["members"]
    net = json.load(open(os.path.join(M.RUNS, f"classic_{origin}_{n}.json")))["network"]
    return c, net


def fixed(host, i, n, coords, net):
    pub, Xq = packed(host, i, n, coords)
    _, z, T, h, x = net
    p = np.clip(CL.network(*M.ordinary(pub, z, (T,), h, members=4)[T], pub, x)(0, Xq), 1e-4, 1)
    return host.judge(i, np.log(p / p.sum(1, keepdims=True)))


def restart(host, i, n, coords, a, updates=8):
    """The writer reads all n rows at once and starts anew -> loss, charge"""
    R = host.rows(i, n)
    X, y = np.stack([x for _, x, _ in R]), np.array([c for *_, c in R], np.int64)
    t = transform(X, coords)
    Z = CO.apply(X, *t)
    P, w, r, _ = a.write(Z, y)
    zero = [np.zeros_like(p) for p in P]
    P, _, _ = a.study(P, zero, zero, 0, r, Z, y, updates)
    q = host.questions(i)[1]
    lp = a.forecast(P, CO.apply(np.stack(q), *t))[:, :, :host.k[i]]
    return host.judge(i, W.mix(lp, w)), a.work.of("write", n) + a.work.of("study", n, updates) + a.work.of("predict", len(q)), host.judge_each(i, lp)


def learned(host, i, model, work, seed, variants=VARIANTS, extra=True):
    """-> rows without the names of the run"""
    out, rows = [], host.rows(i, 32)
    base = {"family": host.source[i], "task": f"{host.kind} {i}", "seed": seed, "query": host.query[i]}
    for v, cfg in variants.items():
        a = W.Writer(model, host.k[i], host.d[i], work, **cfg)
        q, xs, grade = grader(host, i, a)
        r = fork.run(a, rows, seed=0, query_ids=q, grade=grade, cap=CAP)
        out += [dict(base, variant=v, arm=k, start=x["start"], end=x["end"], loss=x["loss"], cost=x["cost"], distinct=x["distinct"]) for k, x in r.items()]
        if not extra or v not in ("built", "exact"):
            continue
        s0, c0 = a.start([(x, y) for _, x, y in rows[:8]], 0)
        if fork._digest(s0) != r["active8"]["start"]:
            raise RuntimeError("the eight-row state is not the same")

        def add(arm, b, c, n, **more):
            loss, g = grade(b)
            out.append(dict(base, variant=v, arm=arm, start=r["active8"]["start"], end=fork._digest(b), loss=loss, cost=c + g, distinct=n, **more))
        b, c = s0, c0
        for _ in range(3):
            b, e = a.compute(b, a.steps)
            c += e
        add("compute32", b, c, 8)
        z = np.random.default_rng([7, i]).permutation(24)                                     # new inputs, labels dealt out among them: rows that say nothing about how labels follow from inputs
        for name, deal in (("curve", None), ("noise32", z)):
            b, c = s0, c0
            for k in range(0, 24, 8):
                xy = [(rows[8 + j][1], rows[8 + (j if deal is None else int(deal[j]))][2]) for j in range(k, k + 8)]
                f, e = a.predict(b, [x for x, _ in xy])
                b, g = a.update(b, f, xy, True)
                c += e + g
                if name == "curve" and k < 16:
                    add(f"active{16 + k}", b, c, 16 + k)
            if name == "noise32":
                add("noise32", b, c, 32)
            else:
                out[-1]["look8"], out[-1]["look32"] = look(host, i, a, s0), look(host, i, a, b)
    return out


def fresh(host, i, model, work, seed):
    a = W.Writer(model, host.k[i], host.d[i], work)
    base, out = {"family": host.source[i], "task": f"{host.kind} {i}", "seed": seed, "query": host.query[i], "variant": "", "start": f"fresh {host.query[i]}", "end": ""}, []
    for c in ("frozen", "refit"):
        for n in CURVE:
            l, cost, (each, own) = restart(host, i, n, c, a)
            w = CL.shares_of(np.exp(own)[:, None], 500)
            out.append(dict(base, arm=f"restart{n}" + " refit" * (c == "refit"), loss=l, cost=cost, distinct=n, best_child=float(each.min()), best_mixture=float(-np.log(w @ np.exp(own)).mean())))
    l, cost, _ = restart(host, i, 32, "frozen", a, 32)
    return out + [dict(base, arm="restart32 long", loss=l, cost=cost, distinct=32)]


def ordinary(host, i, work):
    """Conventional learners: no writer, hence no seed of a writer"""
    origin = "mech" if "mech" in host.kind else "tables"
    base, out = {"family": host.source[i], "task": f"{host.kind} {i}", "query": host.query[i], "variant": "", "start": f"fresh {host.query[i]}", "end": ""}, []
    for n in (8, 32, 128):
        crowd, net = chosen(origin, n)
        for c in ("frozen", "refit"):
            x = " refit" * (c == "refit")
            out.append(dict(base, arm=f"baseline{n}{x}", loss=conventional(host, i, n, c, crowd), cost=work.of(f"crowd {origin}", n), distinct=n))
            out.append(dict(base, arm=f"fixed{n}{x}", loss=fixed(host, i, n, c, net), cost=work.of(f"network {origin}", n), distinct=n))
    return out


FOREST = "forest"


def axes(host, i, model, work, seed):
    """One view of a problem (views.View): the writer's fork with exact beliefs, its fresh start, one row per arm"""
    base, out, rows = {"family": host.source[i], "task": f"{host.kind} {i}", "seed": seed, "query": host.query[i], "variant": host.view}, [], host.rows(i, 32)
    a = W.Writer(model, host.k[i], host.d[i], work, beliefs="exact", coords="given")
    q, xs, grade = grader(host, i, a)
    for k, x in fork.run(a, rows, seed=0, query_ids=q, grade=grade, cap=CAP).items():
        out.append(dict(base, arm=k, start=x["start"], end=x["end"], loss=x["loss"], cost=x["cost"], distinct=x["distinct"], turned=host.turned(i)))
    for n in (8, 32):
        l, cost, _ = restart(host, i, n, "given", a)
        out.append(dict(base, arm=f"restart{n}", start=f"fresh {host.query[i]}", end="", loss=l, cost=cost, distinct=n, turned=host.turned(i)))
    return out


def axes_ordinary(host, i, work):
    origin = "mech" if "mech" in host.kind else "tables"
    base, out = {"family": host.source[i], "task": f"{host.kind} {i}", "query": host.query[i], "variant": host.view, "start": f"fresh {host.query[i]}", "end": "", "turned": host.turned(i)}, []
    for n in (8, 32):
        crowd, net = chosen(origin, n)
        c = json.load(open(os.path.join(M.RUNS, f"classic_{origin}_{n}.json")))
        out.append(dict(base, arm=f"baseline{n}", loss=conventional(host, i, n, "given", crowd), cost=work.of(f"crowd {origin}", n), distinct=n))
        out.append(dict(base, arm=f"fixed{n}", loss=fixed(host, i, n, "given", net), cost=work.of(f"network {origin}", n), distinct=n))
        pub, Xq = packed(host, i, n, "given")
        for kind in (FOREST, "logistic", "process"):
            p = np.clip(CL.learner(kind, c[kind][1], pub, c[kind][2])(0, Xq), 1e-4, 1)
            out.append(dict(base, arm=f"{kind}{n}", loss=host.judge(i, np.log(p / p.sum(1, keepdims=True))), cost=work.of(f"crowd {origin}", n), distinct=n))
    return out


def related(host, i, model, work, seed, name, cuts=()):
    """The sequential learner over relations on the same forks: the four arms of the driver, computation alone, dealt labels, the curve, fresh starts, and the same process with one part cut out"""
    op = "relate" + ("" if model.K <= 6 else f" {model.K}")
    base, out, rows = {"family": host.source[i], "task": f"{host.kind} {i}", "seed": seed, "query": host.query[i], "variant": name}, [], host.rows(i, 128)
    xy = [(x, y) for _, x, y in rows]
    for cut in (None, *cuts):
        a = LE.Sequential(model, host.k[i], host.d[i], work, op, cut)
        q, xs, grade = grader(host, i, a)
        r = fork.run(a, rows[:32], seed=0, query_ids=q, grade=grade, cap=CAP)
        tag = name if cut is None else f"{name} {cut}"
        out += [dict(base, variant=tag, arm=k, start=x["start"], end=x["end"], loss=x["loss"], cost=x["cost"], distinct=x["distinct"]) for k, x in r.items()]
        if cut is not None:
            continue
        s0, c0 = a.start(xy[:8], 0)
        if fork._digest(s0) != r["active8"]["start"]:
            raise RuntimeError("the eight-row state is not the same")

        def add(arm, b, c, n, start=r["active8"]["start"], **more):
            loss, g = grade(b)
            out.append(dict(base, arm=arm, start=start, end=fork._digest(b), loss=loss, cost=c + g, distinct=n, **more))
        b, c = s0, c0
        for _ in range(3):
            b, e = a.compute(b, model.again)
            c += e
        add("compute32", b, c, 8)
        z = np.random.default_rng([7, i]).permutation(24)
        for what, deal in (("curve", None), ("noise32", z)):
            b, c = s0, c0
            for k in range(0, 24, 8):
                now = [(xy[8 + j][0], xy[8 + (j if deal is None else int(deal[j]))][1]) for j in range(k, k + 8)]
                f, e = a.predict(b, [x for x, _ in now])
                b, g = a.update(b, f, now, True)
                c += e + g
                if what == "curve" and k < 16:
                    add(f"active{16 + k}", b, c, 16 + k)
            if what == "noise32":
                add("noise32", b, c, 32)
                continue
            out[-1]["look8"], out[-1]["look32"] = look(host, i, a, s0), look(host, i, a, b)
            for n in (64, 128):                                                              # the same state goes on
                now = xy[n // 2:n]
                f, e = a.predict(b, [x for x, _ in now])
                b, g = a.update(b, f, now, True)
                c += e + g
                add(f"active{n}", b, c, n)
        for n in (8, 16, 32, 64, 128):
            b, c = a.start(xy[:n], 0, 8)
            add(f"restart{n}", b, c, n, f"fresh {host.query[i]}")
        b, c = a.start(xy[:32], 0, 8, model.first + 3 * model.again)
        add("restart32 long", b, c, 32, f"fresh {host.query[i]}")
        b, c = a.start(xy[:32], 0)
        add("restart32 refit", b, c, 32, f"fresh {host.query[i]}")
        out += crossed(host, i, model, work, op, base, xy, s0, r["active32"]["end"]) if model.rule != "none" else []
    return out


def donor(host, i):
    """The problem of another source that is most like problem i in the numbers of inputs and classes, the next one in order among equals"""
    ok = [j for j in range(host.B) if not host.repeats[j] and host.source[j] != host.source[i]]
    return min(ok, key=lambda j: (abs(host.d[j] - host.d[i]) + 2 * abs(host.k[j] - host.k[i]), (j - i) % host.B))


def crossed(host, i, model, work, op, base, xy, s0, end):
    """R000034/F80: one intact state after eight rows; from there on own or exchanged messages about failures. Rows, solve and coordinates are the same, beliefs stay locked in every arm but the first"""
    def go(j, late, tape=None, lock=True, b=None, rows=None):
        a = LE.Sequential(model, host.k[j], host.d[j], work, op, late=late, tape=tape, lock=lock)
        b, seen, c = a.start(rows[:8], 0)[0] if b is None else b, [], 0
        for k in range(8, 32, 8):
            f, e = a.predict(b, [x for x, _ in rows[k:k + 8]])
            seen.append(fork._digest(f))
            b, g = a.update(b, f, rows[k:k + 8], True)
            c += e + g
        return a, b, seen, c
    j = donor(host, i)
    tape = [own for own, _ in go(j, "own", rows=[(x, y) for _, x, y in host.rows(j, 32)])[0].heard]
    out, first = [], None
    for arm, late, t, lock in (("late open", "own", None, False), ("late own", "own", None, True), ("late donor", "donor", tape, True), ("late swap", "swap", None, True), ("late none", "none", None, True)):
        a, b, seen, c = go(i, late, t, lock, s0, xy)
        first = first or seen[0]
        if seen[0] != first or (arm == "late open" and fork._digest(b) != end):
            raise RuntimeError("the arms do not start alike")                                # same bytes, same forecast of rows 9 to 16, and own messages change nothing
        size = lambda m: torch.cat([v.reshape(-1) for v in m[0]] + ([] if m[1] is None else [m[1].reshape(-1)]))
        far = float(np.mean([float((size(x) - size(y)).norm() / size(x).norm().clamp(min=1e-9)) for x, y in a.heard]))
        q, xs = host.questions(i)
        f, e = a.predict(b, xs)
        f = ST.unpack(f)
        out.append(dict(base, arm=arm, start=fork._digest(s0), end=fork._digest(b), loss=host.judge(i, W.mix(f["lp"], f["logw"])), cost=c + e, distinct=32, donor=f"{host.kind} {j}", exchanged=round(far, 4)))
    return out


# ---------------------------------------------------------------- the natural conventional opponent of revisable similarities (asked for by the results verifier of V54)
def scaled(X, y, k, Xq, seed=0):
    """Gaussian process classification, one scale for every input fitted to the problem's own rows by the evidence, from two starting points -> probabilities [q, k]"""
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel
    on = X.std(0) > 0
    A, B = X[:, on], Xq[:, on]
    p = np.full((len(Xq), k), 1e-4)
    if len(set(y.tolist())) < 2 or not on.any():
        p[:, y[:1]] = 1
        return p / p.sum(1, keepdims=True)
    l = np.sqrt(on.sum())
    g = GaussianProcessClassifier(ConstantKernel(4.0, (.1, 100)) * RBF(np.full(on.sum(), l), (.3, 100)), n_restarts_optimizer=1, random_state=seed, max_iter_predict=50).fit(A, y)
    p[:, g.classes_] += g.predict_proba(B)
    return p / p.sum(1, keepdims=True)


def opponents(host, i):
    """``scaled`` alone and, half and half, together with the mixture of all conventional learners, at 8, 32 and 128 rows"""
    out, base = [], {"family": host.source[i], "task": f"{host.kind} {i}", "query": host.query[i], "variant": ""}
    for n in (8, 32, 128):
        crowd, _ = chosen("mech" if "mech" in host.kind else "tables", n)
        pub, Xq = packed(host, i, n, "frozen")
        k = host.k[i]
        a = scaled(pub["X"][0].numpy(), pub["y"][0].numpy(), k, np.asarray(Xq))
        c = np.clip(sum(w * CL._member(m, s, pub)(0, Xq) for m, s, w in crowd), 1e-4, 1)[:, :k]
        c = c / c.sum(1, keepdims=True)
        for name, p in ((f"scaled{n}", a), (f"scaled and mixture{n}", (a + c) / 2)):
            out.append(dict(base, arm=name, loss=host.judge(i, np.log(p)), cost=1, distinct=n))
    return out
