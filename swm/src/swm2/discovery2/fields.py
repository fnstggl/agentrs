"""E15: what does practice teach? Conclusion 9 and S5 compare a practised learner with one whose numbers were written down by hand and never saw data. Two cheap explanations of that advantage are tested here.

plain          the same learner without learned functions; practice sets only its about 50 numbers (lengths, sizes, noise, odds of the alternatives). As good as the full one: practice is the tuning of a handful of numbers.
fields         the full learner, practised on worlds without any recurring mechanism: every law is a new random smooth function. As good as after practice with mechanisms: what was learned is what smooth systems have in common.
plain fields   both

The random worlds are made to be a strong rival, not a weak one: numbers of channels and actuators, noise, units, damping, pairwise or joint coupling, hidden memory and chance as in the practice kinds.
"""
from __future__ import annotations

import contextlib

import numpy as np

from . import grown
from . import labs as L
from .ceiling import believe
from .labs import rng

KS = (2, 3, 4, 6, 8, 12)
PRACTICE = L.families("train")                                                               # field q has the numbers of channels and actuators of practice kind q


def kind(q):
    """A kind of random world: sizes and character are fixed, the law is new in every world."""
    z = rng("field kind", q)
    p = L.REG[PRACTICE[q]]["make"](rng("field sizes", q))
    N, M = p["N"], p["M"]
    smooth, joint, dense, memory, chance = float(np.exp(z.uniform(np.log(.5), np.log(3)))), float(z.choice([0., .3, 1.], p=[.5, .25, .25])), float(z.uniform(.3, .9)), bool(z.random() < .25), bool(z.random() < .1)

    def make(r):
        H = N if memory else 0
        V, K = N + M + H, 10                                                                 # inputs: channels, actuators, slow copies of the channels
        W, A, F = [], [], []
        for i in range(N):
            on = r.random(V) < dense
            on[r.integers(N)] = on[N + r.integers(M)] = True
            J = [j for j in np.where(on)[0]]
            parts = [(1 - joint, [i, j]) for j in J] + ([(joint, list(range(V)))] if joint else [])
            w, a, f = [], [], []
            for s, js in parts:
                if s > 0:
                    m = np.zeros(V)
                    m[js] = 1
                    w.append(r.normal(size=(K, V)) * m / smooth), a.append(r.normal(size=K) * np.sqrt(2 / K) * s * smooth ** .5), f.append(r.uniform(0, 2 * np.pi, K))
            W.append(np.concatenate(w)), A.append(np.concatenate(a) / np.sqrt(max(1, len(J) / 2)) * r.uniform(.6, 1.4)), F.append(np.concatenate(f))
        damp, slow = r.uniform(.3, 1.2, N), r.uniform(.8, 4, N)

        def f(s, u, h):
            x = np.concatenate([s[:, :N], u, s[:, N:]], 1)
            d = np.stack([np.cos(x @ W[i].T + F[i]) @ A[i] for i in range(N)], 1) - damp * s[:, :N]
            return np.concatenate([d, (s[:, :N] - s[:, N:]) / slow], 1) if H else d
        out = dict(D=N + H, N=N, M=M, f=f, lo=np.full(N, -1.2), hi=np.full(N, 1.2))
        if H:
            out["rest"] = np.zeros(H)
        if chance:
            out["noise"] = lambda s: np.concatenate([0 * s[:, :N] + .2, 0 * s[:, N:]], 1)
        return out
    return {"make": make, "cls": "Z", "ops": (), "split": "field"}


FIELD = {f"field{q:02d}": kind(q) for q in range(len(PRACTICE))}
L.REG.update(FIELD)


@contextlib.contextmanager
def rounding():
    """``kernel`` (frozen) builds its matrices in single precision. With large values and a very small noise level among the alternatives, rounding makes some of them not positive definite, and the training stops. Only for these matrices a
    10-millionth of the mean diagonal is added, more only if that is not enough. Where nothing fails the result is the same to the last bit."""
    import torch
    one, ex = torch.linalg.cholesky, torch.linalg.cholesky_ex

    def careful(a, **k):
        L_, bad = ex(a)
        if not bad.any():
            return one(a, **k)
        d, eye = torch.diagonal(a, dim1=-2, dim2=-1).mean(-1).detach(), torch.eye(a.shape[-1], dtype=a.dtype)
        for p in (1e-7, 1e-6, 1e-5, 1e-4):
            L_, still = ex(a + (torch.where(bad > 0, p * d, torch.zeros_like(d)))[..., None, None] * eye)
            if not still.any():
                return L_
        return one(a, **k)
    torch.linalg.cholesky = careful
    try:
        yield
    finally:
        torch.linalg.cholesky = one


def fit(**kw):
    from . import kernel
    with rounding():
        return kernel.fit(**kw)


def build(name="fields", per=60):
    from . import packs
    return packs.build(name, "field", tuple(FIELD), per)


def exam(family, nets, first, split="fresh", n=8, ks=KS):
    """Present belief after every number of random experiments: the worlds and experiments of ``steady.exam``. nets {name: tag}."""
    from . import newkinds                                                                   # noqa: F401  (registers the kinds)
    rows = []
    with grown.inside("after"), rounding():
        for i in L.usable(split, family, n, first=first, limit=400)[0]:
            w, j, _ = L.cached(split, family, i)
            lab, r = L.Lab(w, 1e9), rng("steady exam", 0, *w.key)
            obs, x = [lab.run(L.sample_action(lab.spec, r)) for _ in range(max(ks))], {}
            for a, net in nets.items():
                for k in ks:
                    s, b = believe(net, "base", lab.spec, obs[:k])
                    x.setdefault(a, []).append(round(float(np.log(np.mean(j.errors(s.predict(b, j.y0, j.U, w.T_long)) ** 2) + 0.01)), 4))
            rows.append({"family": family, "world": i, "x": x})
    return {"family": family, "ks": list(ks), "nets": nets, "rows": rows}


RULE = {"numbers": "plain - full, both practised with mechanisms, mean over 2 to 12 experiments, three trainings each: interval above 0 = practice teaches functions, not only numbers; upper end below 0.1 = numbers are enough",
        "smoothness": "fields - full: interval above 0 = practice with mechanisms teaches more than practice with random smooth worlds; upper end below 0.1 = random smooth worlds are enough"}


def judge(X, f):
    """X {arm: [trainings, worlds]} of errors averaged over the numbers of experiments."""
    from .claims import boot
    say = lambda v, yes, no: yes if v[1] > 0 else no if v[2] < 0.1 else "undecided"
    a, b = boot(X["plain"] - X["full"], f), boot(X["fields"] - X["full"], f)
    K = np.unique(f)
    return {"numbers": [say(a, "functions", "numbers are enough"), a], "smoothness": [say(b, "mechanisms", "random worlds are enough"), b],
            "gain over no practice": {k: boot(X["raw"] - v, f) for k, v in X.items() if k != "raw"}, "plain fields against plain": boot(X["plain fields"] - X["plain"], f),
            "by kind": {k: {a: round(float((X["raw"] - v)[:, f == k].mean()), 3) for a, v in X.items() if a != "raw"} for k in K}}


def table():
    from . import rec as R, second
    d = R.read_json(second.DRAWN)
    X, f = {}, []
    for k in d["kinds"]:
        E = {a: R.result(f"E15.exam.{a.replace(' ', '_')}.{k}")["rows"] for a in ("full", "plain", "fields", "plain fields")}
        one, none = (R.result(f"E14.exam.{n}.{k}")["rows"] for n in ("random", "raw"))
        ids = [q["world"] for q in one]
        assert all([q["world"] for q in v] == ids for v in (*E.values(), none)), "different worlds"
        f += [k] * len(ids)
        X.setdefault("raw", []).append(np.array([[np.mean(q["x"]["present"]) for q in none]] * 3))
        for a, v in E.items():
            Y = np.array([[np.mean(q["x"][s]) for q in v] for s in v[0]["x"]])
            X.setdefault(a, []).append(np.concatenate([[[np.mean(q["x"]["present"]) for q in one]], Y]) if a == "full" else Y)
    return {k: np.concatenate(v, 1) for k, v in X.items()}, np.array(f)
