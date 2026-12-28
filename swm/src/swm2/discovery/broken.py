"""Deliberately broken learners. Each one must be caught by its detector, and the healthy learner must pass all of them.

World: y = d v + s u + noise (s is the hidden sign), plus an identifier that names the world and, during training, gives the sign away.
"""
from __future__ import annotations

import numpy as np

from . import detect as D
from .diagnostics import ScanRead


class Healthy:
    """Recursive least squares. ``sweeps`` only repeats work (compute without knowledge)."""
    name = "healthy"

    def __init__(self, train=None, strength=0.3):
        self.strength = strength

    def start(self, ident):
        return {"G": self.strength * np.eye(2), "b": np.zeros(2), "id": ident}

    def update(self, st, x, y):
        return dict(st, G=st["G"] + np.outer(x, x), b=st["b"] + x * y)

    def weights(self, st):
        return np.linalg.solve(st["G"], st["b"])

    def digest(self):
        return (type(self).__name__, self.strength)


class Ignores(Healthy):
    name = "ignores_observations"

    def update(self, st, x, y):
        return dict(st, G=st["G"] + np.outer(x, x))                                          # keeps counting, never uses the outcome


class ReadsIdentifier(Healthy):
    name = "relies_on_irrelevant_cue"

    def weights(self, st):
        return np.array([0.6, np.sign(st["id"])])


class Frozen(Healthy):
    name = "updater_never_changes_state"

    def update(self, st, x, y):
        return st


class Retrieves(Healthy):
    """Looks up the training world whose evidence is closest and repeats its answer."""
    name = "retrieves_memorised_answers"

    def __init__(self, train, strength=0.3):
        self.strength, self.bank = strength, train

    def weights(self, st):
        key = np.concatenate([st["G"].ravel(), st["b"]])
        i = min(range(len(self.bank)), key=lambda j: float(((self.bank[j][0] - key) ** 2).sum()))
        return self.bank[i][1] if float(((self.bank[i][0] - key) ** 2).sum()) < 1e-9 else np.zeros(2)


def worlds(r, n, cue="law", K=6):
    out = []
    for _ in range(n):
        w = np.array([r.uniform(0.3, 0.95), r.choice([-1.0, 1.0])])
        X = r.normal(0, 1, (K, 2))
        ident = {"law": w[1], "random": r.choice([-1.0, 1.0]), "reversed": -w[1]}[cue] * r.uniform(1, 2)
        out.append({"w": w, "X": X, "y": X @ w + 0.4 * r.normal(size=K), "id": ident})
    return out


def run(L, ws, evidence="correct"):
    """Per world: squared error of the inferred law, sign right, sizes of the state changes."""
    err, sign, move = [], [], []
    for i, w in enumerate(ws):
        y = {"correct": w["y"], "none": w["y"][:0], "scrambled": np.roll(w["y"], 1), "other_world": ws[i - 1]["y"], "reversed": -w["y"]}[evidence]
        st = L.start(w["id"])
        for x, v in zip(w["X"], y):
            new = L.update(st, x, v)
            move.append(sum(float(np.abs(np.asarray(new[k]) - st[k]).sum()) for k in ("G", "b")))
            st = new
        p = L.weights(st)
        err.append(float(((p - w["w"]) ** 2).sum()))
        sign.append(float(np.sign(p[1]) == w["w"][1]))
    return np.array(err), np.array(sign), np.array(move)


def examine(cls, seed=0, n=300):
    """All detectors that apply to a belief updater. Returns the set of raised flags and the measurements behind them."""
    r = np.random.default_rng([seed, 61])
    seen = worlds(r, n)
    bank = []
    for w in seen:
        G = 0.3 * np.eye(2) + w["X"].T @ w["X"]
        bank.append((np.concatenate([G.ravel(), w["X"].T @ w["y"]]), w["w"]))
    L = cls(bank)
    fresh, rnd, rev = worlds(r, n), worlds(r, n, "random"), worlds(r, n, "reversed")
    c, sg, mv = run(L, fresh)
    none = run(L, fresh, "none")[0]
    m = {"evidence": D.evidence(run(L, seen)[0], run(L, seen, "none")[0], {k: run(L, seen, k)[0] for k in ("scrambled", "other_world", "reversed")}),
         "state": D.state_change(mv), "cue": D.shortcut(sg, run(L, rnd)[1], run(L, rev)[1]), "memory": D.memorised(run(L, seen)[0], c, none)}
    return sorted({f for v in m.values() for f in v["flags"]}), m


# ---- experiment choice ------------------------------------------------------------------------------------------------------------------------
def scan_values(horizon):
    """Exact values of the first experiment in SCAN/READ for a chooser that counts ``horizon`` steps of reward with an optimal continuation."""
    return {"scan": 0.5 if horizon == 1 else 1.0, "read": 0.625 if horizon == 1 else 0.75}


def choose(horizon, seed=0, n=2000):
    r = np.random.default_rng([seed, 62])
    env = ScanRead(seed)
    w, inv, back = env.draw(r, n), np.argsort(env.order), np.argsort(env.code)
    v = scan_values(horizon)
    scan = v["scan"] > v["read"]
    act = lambda k: np.eye(5)[inv[k]]                                                        # k: 0 = SCAN, 1..4 = READ
    o = env.step(r, w, act(np.zeros(n, int) if scan else np.ones(n, int)))
    first = o[:, 0].copy()
    ch = back[o[:, 1:].argmax(1)] + 1 if scan else np.full(n, 2)
    second = env.step(r, w, act(ch))[:, 0]
    a = np.where(first != 0, first, second)
    return np.where(a == 0, 0.5, a == w["y"]), float(scan)


# ---- improvers ----------------------------------------------------------------------------------------------------------------------------------
def improver_case(kind, seed=0, n=400):
    """parent -> child on fresh worlds. ``copy``: identical child; ``compute``: the child is the parent with twice the experiments; ``real``: a better estimator."""
    r = np.random.default_rng([seed, 63])
    ws = worlds(r, n, K=12)
    few = [dict(w, X=w["X"][:6], y=w["y"][:6]) for w in ws]
    P = Healthy(strength=8.0)
    base = run(P, few)[0]
    if kind == "copy":
        return D.improver(P.digest(), Healthy(strength=8.0).digest(), base - run(Healthy(strength=8.0), few)[0], base - run(Healthy(strength=8.0), few)[0])
    if kind == "compute":
        c = run(P, ws)[0]
        return D.improver(P.digest(), ("more data",), base - c, run(P, ws)[0] - c)
    c = run(Healthy(strength=0.3), few)[0]
    return D.improver(P.digest(), Healthy(strength=0.3).digest(), base - c, base - c)


def self_test(seed=0):
    """name -> (expected flag or None, raised flags, caught as intended)."""
    out = {}
    for c in (Healthy, Ignores, ReadsIdentifier, Frozen, Retrieves):
        f, _ = examine(c, seed)
        want = None if c is Healthy else c.name
        out[c.name] = (want, f, (not f) if want is None else want in f)
    for h, want in ((2, None), (1, "values_only_immediate_reward")):
        a, s = choose(h, seed)
        f = D.delayed(a, 0.75, 1.0, s)["flags"]
        out["healthy_chooser" if h == 2 else want] = (want, f, (not f) if want is None else want in f)
    for k, want in (("real", None), ("copy", "copies_its_parent"), ("compute", "gain_is_extra_compute")):
        f = improver_case(k, seed)["flags"]
        out["healthy_improver" if k == "real" else want] = (want, f, (not f) if want is None else want in f)
    return out
