"""Generic laboratory: channels over time, actuators, noise, prices. Trusted.

``World``       hidden law, names and units; ``simulate`` = noise-free (or chance-driven) paths
``transition``  the one and only way an experiment happens. ``Lab.run`` and every training-only branch call it, so both see the same noise levels, prices, clocks and carried state
``Judge``       hidden interventions and goals of the evaluator
A learner gets: number of channels and actuators, time step, noise level per channel and instrument, ranges of settable starts, prices, and what it measured. No names, no entities, no geometry.
"""
from __future__ import annotations

import copy
import functools

import numpy as np

from .engines import IND
from .extras import EXTRA
from .families import FAM
from .rec import rng

T_OBS, T_LONG, DT, NSUB = 24, 36, 0.25, 8
BUDGET = 10.0
GRID = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0)
REG = {**FAM, **IND, **EXTRA}


def families(split, cls=None):
    return tuple(k for k, v in REG.items() if v["split"] == split and (cls is None or v["cls"] in cls))


class World:
    """``key`` = (split, family, index, salt). Channel order, actuator order and signs, and all units are drawn anew, so nothing about a position or a scale is tied to a meaning."""

    def __init__(self, split, family, index, salt="d2", **opt):
        self.key, self.family, self.opt = (split, family, int(index), salt), family, opt
        r = rng("world2", salt, split, family, index)
        p = REG[family]["make"](rng("law", opt.get("law", salt), split, family, index))
        self.p, self.own = p, "run" in p
        self.N, self.M, self.D = p["N"], p["M"], p.get("D", p["N"])
        self.T, self.T_long, self.dt = p.get("T", T_OBS), p.get("T_long", T_LONG), p.get("dt", DT)
        self.nsub, self.chance = p.get("nsub", NSUB), bool(p.get("chance") or p.get("noise"))
        plain = opt.get("plain")
        self.perm = np.arange(self.N) if plain else r.permutation(self.N)                    # channel c shows state perm[c]
        self.aperm, self.asign = (np.arange(self.M), np.ones(self.M)) if plain else (r.permutation(self.M), r.choice([-1.0, 1.0], self.M))
        self.unit = np.ones(self.N) if plain else np.exp(r.normal(0, opt.get("units", 0.35), self.N))
        self.lo, self.hi = p["lo"][self.perm] * self.unit, p["hi"][self.perm] * self.unit
        self.fixed = bool(p.get("fixed"))
        self.noise = float(opt.get("sigma", p.get("sigma", r.choice([0.004, 0.01, 0.02, 0.04]))))
        if self.fixed:
            w = np.abs(self.simulate(self.lo[None], np.zeros((1, self.T, self.M)), self.T, rng("tape", *self.key, "range"))[0])
            self.sigma = self.noise * np.maximum(w.std(0), 0.3)
            self.size = np.maximum(w.max(0), 0.3)
        else:
            self.sigma = self.noise * (self.hi - self.lo) / 2
            self.size = np.maximum(np.maximum(np.abs(self.lo), np.abs(self.hi)), 1e-9)

    def _rest(self, B):
        H = self.D - self.N
        z = np.zeros((B, H))
        if H:
            z[:] = np.asarray(self.p.get("rest", np.zeros(H)))
        return z

    def simulate(self, y0, U, T, tape, nsub=None, carry=None, hidden=False):
        """y0 [B,N], U [B,T,M] in the learner's names and units -> paths [B,T+1,N]. ``tape``: generator that supplies all chance. ``carry`` [B,H]: hidden state at the start (None: at rest)."""
        p, B, n = self.p, len(y0), nsub or self.nsub
        s0 = np.empty((B, self.N))
        s0[:, self.perm] = np.asarray(y0, float) / self.unit
        V = np.empty((B, T, self.M))
        V[:, :, self.aperm] = np.asarray(U, float)[:, :T] * self.asign
        if self.own:
            Y = np.stack([p["run"](s0[b], V[b], self.dt, T, tape) for b in range(B)])
            return Y[:, :, self.perm] * self.unit
        s = np.concatenate([s0, self._rest(B) if carry is None else carry], 1) if self.D > self.N else s0
        out = [s]
        if "map" in p:
            lim = p.get("after1", lambda z: np.clip(z, -20, 20))
            for t in range(T):
                s = lim(p["map"](s, V[:, t]))
                out.append(s)
        else:
            h, f, ev, nz, lag = self.dt / n, p["f"], p.get("after"), p.get("noise"), p.get("lag")
            past = [s] if lag else None
            chance = self.chance and (nz is not None or p.get("chance"))
            for t in range(T):
                u = V[:, t]
                for _ in range(n):
                    if lag:
                        def back(q, at=0.0):
                            x = np.broadcast_to(np.maximum(len(past) - 1 + at / h - np.asarray(q) / h, 0.0), (B,))
                            i = np.minimum(np.floor(x).astype(int), len(past) - 1)
                            j, w = np.minimum(i + 1, len(past) - 1), (x - i)[:, None]
                            if x.ndim and (i == i[0]).all():
                                return past[i[0]] * (1 - w) + past[j[0]] * w
                            P = np.stack([past[k] for k in np.unique(np.concatenate([i, j]))])
                            at_ = {k: q_ for q_, k in enumerate(np.unique(np.concatenate([i, j])))}
                            b = np.arange(B)
                            return P[[at_[k] for k in i], b] * (1 - w) + P[[at_[k] for k in j], b] * w
                        k = f(s, u, back)
                        z = s + h * f(s + 0.5 * h * k, u, functools.partial(back, at=0.5 * h))
                    else:
                        k = f(s, u, None)
                        z = s + h * f(s + 0.5 * h * k, u, None)
                    if chance:
                        q = tape.random((B, self.D))
                        if nz is not None:
                            z = z + nz(s) * np.sqrt(h) * tape.normal(size=(B, self.D))
                    else:
                        q = None
                    if ev is not None:
                        z = ev(s, z, h, q)
                    s = np.clip(z, -50, 50)
                    if lag:
                        past.append(s)
                out.append(s)
        S = np.stack(out, 1)
        Y = S[:, :, self.perm] * self.unit
        return (Y, S[:, :, self.N:]) if hidden else Y

    def spec(self):
        return {"N": self.N, "M": self.M, "dt": self.dt, "T": self.T, "T_long": self.T_long, "sigma": self.sigma.copy(), "lo": self.lo.copy(), "hi": self.hi.copy(), "size": self.size.copy(), "fixed": self.fixed, "budget": BUDGET}


# ---- actions ---------------------------------------------------------------------------------------------------------------------------------------------------------
def schedule(a, T, M):
    U = np.zeros((T, M))
    for t0, t1, j, v in a["segs"]:
        U[t0:t1, j] = v
    return U


def price(a, T=T_OBS):
    """Public: a run costs more when it is long, strongly driven or finely measured."""
    drive = sum((t1 - t0) * abs(v) for t0, t1, _, v in a["segs"]) / T
    return round(0.35 + 0.35 * a["T"] / T + 0.3 * drive + (0.4 if a.get("fine") else 0.0), 4)


def sample_action(spec, r, T=None, style="generic"):
    N, M, probe = spec["N"], spec["M"], style == "probe"
    T = T or spec["T"]
    mid, half = (spec["lo"] + spec["hi"]) / 2, (spec["hi"] - spec["lo"]) / 2
    y0 = mid + half * r.uniform(-1, 1, N) * (1.0 if probe else float(r.choice([0.25, 0.7, 1.0])))
    segs = []
    k = int(r.choice([0, 1, 2, 3], p=[.05, .3, .35, .3] if probe else [.2, .4, .25, .15]))
    for _ in range(k):
        t0 = int(r.integers(0, 2 * T // 3))
        segs.append((t0, int(min(T, t0 + r.integers(3, T // 2 + 1))), int(r.integers(M)), float(r.uniform(0.3, 1) * r.choice([-1, 1]))))
    return {"y0": y0.tolist(), "segs": segs, "T": T if probe else int(r.choice([T // 2, T])), "fine": bool(not probe and r.random() < 0.25)}


def filling(spec, past, r, n=24):
    """Fixed rule: the experiment that is farthest, in starts and drive, from everything done so far."""
    c = [dict(sample_action(spec, r), T=spec["T"], fine=False) for _ in range(n)]
    if not past:
        return c[0]
    f = lambda a: np.concatenate([(np.array(a["y0"]) - spec["lo"]) / (spec["hi"] - spec["lo"] + 1e-9), schedule(a, spec["T"], spec["M"]).reshape(4, -1, spec["M"]).mean(1).ravel()])
    P = np.stack([f(a) for a in past])
    return c[int(np.argmax([np.sqrt(((P - f(a)) ** 2).sum(1)).min() for a in c]))]


class Illegal(ValueError):
    pass


def validate(spec, a):
    ok = len(a["y0"]) == spec["N"] and np.isfinite(a["y0"]).all() and a["T"] in (spec["T"] // 2, spec["T"])
    if not spec["fixed"]:
        ok = ok and bool((np.array(a["y0"]) >= spec["lo"] - 1e-9).all() and (np.array(a["y0"]) <= spec["hi"] + 1e-9).all())
    ok = ok and all(0 <= t0 < t1 <= spec["T"] and 0 <= j < spec["M"] and abs(v) <= 1 + 1e-9 for t0, t1, j, v in a["segs"])
    if not ok:
        raise Illegal(str(a)[:200])


def fresh_state(world, budget=BUDGET):
    return {"spent": 0.0, "k": 0, "carry": None, "budget": float(budget)}


def transition(world, st, a, tape="real"):
    """(state, action, tape) -> (new state, what the learner sees). Pure: the given state is not changed. All chance comes from the name of the tape and the number of the run."""
    spec = world.spec()
    validate(spec, a)
    c = price(a, spec["T"])
    if st["spent"] + c > st["budget"] + 1e-9:
        raise Illegal("budget exhausted")
    U = schedule(a, a["T"], world.M)
    r = rng("tape", *world.key, tape, st["k"])
    y0 = np.array(a["y0"], float)[None]
    new = dict(st, spent=round(st["spent"] + c, 6), k=st["k"] + 1)
    if hasattr(world, "carried"):                                                            # apparatus that remembers earlier runs
        Y, new["carry"] = world.carried(st, y0, U[None], a, r)
    else:
        Y = world.simulate(y0, U[None], a["T"], r)
    sg = world.sigma * (0.25 if a.get("fine") else 1.0)
    y = Y[0] + r.normal(size=Y[0].shape) * sg
    return new, {"y": y, "U": U, "sigma": sg, "price": c, "spent": new["spent"], "T": a["T"], "dt": world.dt}


class Lab:
    """All a learner gets. The world stays in a closure."""

    def __init__(self, world, budget=BUDGET, tape="real"):
        self.spec, self.log = dict(world.spec(), budget=budget), []
        st = [fresh_state(world, budget)]

        def run(a):
            st[0], ob = transition(world, st[0], a, tape)
            self.log.append((copy.deepcopy(a), ob))
            return ob
        self.run = run
        self.spent = lambda: st[0]["spent"]
        self._state = lambda: copy.deepcopy(st[0])                                            # for the training-only planner

    def sample(self, r, n):
        return [sample_action(self.spec, r) for _ in range(n)]


class Judge:
    """Evaluator only."""

    def __init__(self, world, n=12, bank="eval", menu=16):
        self.world, self.spec = world, world.spec()
        r, T = rng("judge", bank, *world.key), world.T_long
        self.acts = [sample_action(self.spec, r, T, "probe") for _ in range(n)]
        self.y0, self.U = np.array([a["y0"] for a in self.acts]), np.stack([schedule(a, T, world.M) for a in self.acts])
        reps = 8 if world.chance else 1
        S = [world.simulate(self.y0, self.U, T, rng("truth", bank, *world.key, q)) for q in range(reps)]
        self.truth = np.mean(S, 0)
        self.spread = float(np.mean(np.std(S, 0) / (np.abs(self.truth - self.truth[:, :1]).std() + 1e-9))) if reps > 1 else 0.0
        self.scale = np.maximum(np.sqrt(((self.truth - self.truth[:, :1]) ** 2).mean((0, 1))), 2 * world.sigma + 1e-9)     # per channel: size of what happens
        b = dict(self.acts[0])
        self.menu = [dict(sample_action(self.spec, r, T, "probe"), y0=b["y0"]) for _ in range(menu)]
        self.menu_U = np.stack([schedule(a, T, world.M) for a in self.menu])
        self.goals = [(int(r.integers(world.N)), float(r.choice([-1, 1])), k) for k in ("final", "peak")]
        self._mt = None

    def errors(self, Y):
        """Per question: whole-course error relative to the size of what happens; 1 = as good as "nothing changes"; at most 3."""
        Y = np.nan_to_num(np.asarray(Y, float), nan=1e6, posinf=1e6, neginf=-1e6).clip(-1e6, 1e6)
        e = ((Y - self.truth) ** 2).mean(1) / self.scale ** 2
        return np.minimum(np.sqrt(e.mean(1)), 3.0)

    def regret(self, Y):
        """0 = the best intervention on the menu, 1 = as good as chance; one number per goal."""
        w = self.world
        if self._mt is None:
            self._mt = np.mean([w.simulate(np.repeat(self.y0[:1], len(self.menu), 0), self.menu_U, w.T_long, rng("menu", *w.key, q)) for q in range(8 if w.chance else 1)], 0)
        out = []
        for i, s, k in self.goals:
            v = lambda Z: s * (Z[:, -4:, i].mean(1) if k == "final" else Z[:, len(Z[0]) // 2:, i].max(1))
            t, p = v(self._mt), np.nan_to_num(v(np.asarray(Y, float)), nan=-1e9)
            d = t.max() - t.mean()
            out.append(float((t.max() - t[int(np.argmax(p))]) / d) if d > 1e-9 else 0.0)
        return out


def eligible(w, j=None):
    """Reasons to reject a world; decided without any learner."""
    j = j or Judge(w)
    why, T = [], w.T_long
    if not (np.isfinite(j.truth).all() and np.abs(j.truth / w.unit).max() < 40):
        return ["not finite or too large"]
    live = np.sqrt(((j.truth - j.truth[:, :1]) ** 2).mean((0, 1))) / w.sigma
    if np.median(live) < 5:
        why.append("signal too small")
    if not w.chance and not w.own and "map" not in w.p:
        if j.errors(w.simulate(j.y0, j.U, T, rng("half"), nsub=2 * w.nsub)).mean() > 0.08:
            why.append("step size decides")
    if not w.chance and not w.fixed:
        r = rng("floor", *w.key)
        if j.errors(w.simulate(j.y0 + r.normal(size=j.y0.shape) * w.sigma * 0.5, j.U, T, rng("half"))).mean() > 0.35:
            why.append("noise in the start decides")
    if w.chance and j.spread > 1.5:
        why.append("chance dominates")
    return why


@functools.lru_cache(maxsize=600)
def cached(split, family, index, salt="d2"):
    w = World(split, family, index, salt)
    j = Judge(w)
    return w, j, eligible(w, j)


def usable(split, family, n, salt="d2", first=0, limit=60):
    """The first n eligible indices of a family and what was rejected on the way."""
    good, bad, i = [], [], first
    while len(good) < n and i < first + limit:
        why = cached(split, family, i, salt)[2]
        (bad.append((i, why)) if why else good.append(i))
        i += 1
    return good, bad
