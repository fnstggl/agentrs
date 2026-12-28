"""Worlds, the learner's view of them (``Lab``) and the evaluator's (``Judge``). Trusted.

Array convention for everything a learner sees: [T, C, N, B] (time, component, entity, experiment). ``C`` = 2 for bodies, 1 for levels.
"""
from __future__ import annotations

import functools

import numpy as np

from . import engine_bodies as EA
from . import engine_fields as EB
from .core import rng_of

GRID = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0)
BUDGET = 10.0
T_OBS = {"A": 24, "B": 24, "C": 16, "D": 24, "E": 24, "F": 16}
T_LONG = {"A": 36, "B": 36, "C": 24, "D": 36, "E": 36, "F": 24}
UMAX = {"A": 2.0, "B": 2.0, "C": 1.0, "D": 1.5, "E": 2.0, "F": 1.0}
FACE = {"A": "A", "B": "B", "C": "C", "D": "B", "E": "A", "F": "C"}                  # which kind of laboratory the learner is told it is in
ENGINE_OF = {**{f: "A" for f in EA.FAMILIES}, **{f: "B" for f in EB.FAMILIES}, "kinetics": "D", "enzyme": "D", "train": "C",
             "trail_twin": "A", "yield_twin": "A", "release_twin": "B", "wake": "E",
             "scm_delay": "F", "scm_delay_gate": "F", "scm_invu": "F", "tech_pipeline": "F"}
FACTS = {**EA.FAMILIES, **EB.FAMILIES, "kinetics": {"memory": 0, "regime": 0, "types": 1}, "enzyme": {"memory": 1, "regime": 0, "types": 1},
         "train": {"memory": 1, "regime": 0, "types": 1}, "wake": {"memory": 1, "regime": 0, "types": 0}}
ENGINE_OF.update({"gyro+trail": "A", "contact+trail": "A", "valve+store": "B", "nlperm+release": "B"})
# split of the law families (the confirmation families are never simulated for a learner before the freeze)
TRAIN_A = ("power", "screened", "contact", "gyro", "trail", "regime")
TRAIN_B = ("nlperm", "valve", "release", "store", "cut")
TRAIN_FAMILIES = TRAIN_A + TRAIN_B
COMBO_FAMILIES = ("screened+trail", "gyro+contact", "valve+release", "nlperm+store")   # level C: known mechanisms, combinations never practised
DEV_COMBOS = ("gyro+trail", "contact+trail", "valve+store", "nlperm+release")           # for development only; never part of a confirmation set
HELDOUT_FAMILIES = ("encounter", "retarded", "thermal", "terrain", "gate3", "density", "budget", "inertia", "twofield", "fuse")   # level D
INDEPENDENT_FAMILIES = ("wake", "kinetics", "enzyme")                                 # level E: other solvers
CRUCIBLE_FAMILIES = ("scm_delay", "scm_delay_gate", "scm_invu", "tech_pipeline")      # level E: written by others; Crucible's train and val splits only


class Illegal(ValueError):
    pass


class World:
    """Everything hidden. ``key`` = (split, family, index); options change counts, noise and observability, never the law family."""

    def __init__(self, split: str, family: str, index: int, salt: str = "dev", size: int = 0, **opt):
        self.key = (split, family, int(index), salt, size)
        self.opt = opt
        r = rng_of("world", salt, split, family, index, size)
        self.family, self.engine = family, ENGINE_OF[family]
        self.kind = "kin" if self.engine in "AE" else "lvl"
        self.C = 2 if self.kind == "kin" else 1
        self.T, self.T_long = T_OBS[self.engine], T_LONG[self.engine]
        self.umax = UMAX[self.engine]
        self.M = 1
        self.clock_change = None
        if self.engine == "C":
            self._init_train(r, split, opt)
            return
        if self.engine == "F":
            self._init_crucible(r)
            return
        dark = int(r.random() < 0.2)
        n = int(r.integers(3, 6)) if self.kind == "kin" else int(r.integers(4, 7))
        n += size
        if family == "twofield":
            n, dark = 2 * max(3, (n + 1) // 2), 0
        if family.endswith("twin") or opt.get("clean"):
            dark = 0
        self.N_all = n + dark
        if self.engine == "A":
            p = EA.draw_law(family, self.N_all, r)
            self.sim = EA.Bodies(family, p)
        elif self.engine == "B":
            p = EB.draw_law(family, self.N_all, r)
            self.sim = EB.Fields(family, p)
        elif self.engine == "E":
            from . import engine_coupled as EE
            p = EE.draw_law(self.N_all, r)
            self.sim = EE.Wake(p)
        else:
            from . import engine_reactions as ED
            p = ED.draw_law(family, self.N_all, r)
            self.sim = ED.Reactions(family, p)
        if opt.get("law"):
            self.sim.p.update(opt["law"])
        if opt.get("scale_couplings"):                                          # hidden charges beyond the range of the training worlds
            self.sim.p["c"] = self.sim.p["c"] * opt["scale_couplings"]
        self.p = self.sim.p
        self.vis = np.sort(r.permutation(self.N_all)[:n])                    # which entities the instruments can see
        if opt.get("graph") and "K" in self.sim.p:                             # another causal graph under the same law
            self._regraph(r, opt["graph"])
        self.N = n
        self.sigma = float(r.choice([0.005, 0.015, 0.03])) if self.kind == "kin" else float(r.choice([0.01, 0.025, 0.05]))
        if "sigma" in opt:
            self.sigma = opt["sigma"]
        self.noisy = int(r.integers(0, n)) if (r.random() < 0.25 and not opt.get("clean")) else -1   # one entity shaken at random
        self.shake = 0.5 * self.umax * 0.5
        if FACTS.get(family, {}).get("regime"):
            self.clock_change = float(r.uniform(2.5, 6.0))
        self.dt = self.sim.dt

    def _regraph(self, r, shape):
        p, N = self.sim.p, self.N_all
        old = p["K"][p["A"] > 0]
        A = np.zeros((N, N))
        o = r.permutation(N)
        h = int(np.flatnonzero(np.isin(o, self.vis))[0])                        # the centre of a star is one of the observed entities
        o[0], o[h] = o[h], o[0]
        for k in range(1, N):
            i, j = (o[0], o[k]) if shape == "star" else (o[k - 1], o[k])
            A[i, j] = A[j, i] = 1
        if shape == "ring":
            A[o[0], o[-1]] = A[o[-1], o[0]] = 1
        S = np.triu(r.choice(old, (N, N)), 1)                                  # strengths of the same size as before
        p.update(A=A, K=A * (S + S.T))

    # ---- training runs ----
    def _init_train(self, r, split, opt):
        from . import engine_train as EC
        self.w = EC.draw("confirm" if split.startswith("mlconfirm") else "dev", r)
        self.w.update(opt.get("task", {}))
        self.N = EC.NODES
        self.M = 5
        self.dt = 1.0
        self.sigma = 0.0
        self.noisy, self.vis, self.p = -1, np.arange(self.N), {}
        self.stream0 = int(r.integers(1, 2 ** 30))
        self._tr = None

    def _init_crucible(self, r):
        from . import engine_crucible as EF
        self.rig = EF.Rig(self.family, int(r.integers(1, 100000)), int(r.integers(1, 2 ** 30)))
        self.N, self.M, self.dt, self.sigma = self.rig.n, self.rig.m, 1.0, 0.02
        self.noisy, self.vis, self.p = -1, np.arange(self.N), {}
        self._y0 = self.rig.y0

    def trainer(self):
        if self._tr is None:
            from . import engine_train as EC
            tr = EC.Trainer(self.w)
            st = tr.fresh_state(tr.init(), 1)
            if self.w["stage"]:
                u = np.zeros((1, self.w["stage"], 5))
                _, st = tr.run(st, EC.settings(self.w, u), [self.stream0], diag=False)
            self._tr, self._ck = tr, st
            self._y0 = tr.diagnose(st, None)[0]
        return self._tr, self._ck

    # ---- one batch of experiments ----
    def simulate(self, acts: list[dict], T: int, reg: int, rng=None, nsub: int = 10, streams=None):
        """Noise-free visible trajectories: (x or None, y) as [T+1, C, N, B]. ``rng`` turns the random shaking on."""
        B = len(acts)
        if self.engine == "F":
            y = np.stack([self.rig.run(_schedule(a, T, self.M), [a["stream"]] if streams is None else streams) for a in acts], -1)
            return None, y[:, None]
        if self.engine == "C":
            from . import engine_train as EC
            tr, ck = self.trainer()
            U = np.stack([_schedule(a, T) for a in acts])
            streams = streams or [a["stream"] for a in acts]
            y, _ = tr.run(tr.fork(ck, B), EC.settings(self.w, U), streams)
            return None, y.transpose(1, 2, 0)[:, None]
        N, v = self.N_all, self.vis
        u = np.zeros((B, T, N, self.C))
        pres = np.ones((B, T, N))
        for b, a in enumerate(acts):
            for (i, t0, t1, *mag) in a["segs"]:
                u[b, t0:t1, v[i]] += np.asarray(mag)
            for i, t0 in a.get("remove", []):
                pres[b, t0:, v[i]] = 0
        if rng is not None and self.noisy >= 0:
            u[:, :, v[self.noisy]] += rng.normal(0, self.shake, (B, T, self.C))
        if self.kind == "kin":
            hid = rng_of("dark", *self.key)
            x0 = np.tile(hid.uniform(-1.2, 1.2, (N, 2)), (B, 1, 1))
            v0 = np.zeros((B, N, 2))
            x0[:, v] = np.stack([a["x0"] for a in acts])
            v0[:, v] = np.stack([a["v0"] for a in acts])
            X, V = self.sim.run({"x0": x0, "v0": v0, "u": u, "pres": pres}, reg, nsub)
            return X[:, :, v].transpose(1, 3, 2, 0), V[:, :, v].transpose(1, 3, 2, 0)
        y0 = np.tile(rng_of("dark", *self.key).uniform(0, 1.0, N), (B, 1))
        y0[:, v] = np.stack([a["y0"] for a in acts])
        adj = np.repeat(self._adj_all()[None, None], B, 0).repeat(T, 1)
        on, cl = np.zeros((B, T, N)), np.zeros((B, T, N))
        for b, a in enumerate(acts):
            for i, j, t0, t1 in a.get("block", []):
                adj[b, t0:t1, v[i], v[j]] = adj[b, t0:t1, v[j], v[i]] = 0
            for i, lev, t0, t1 in a.get("clamp", []):
                on[b, t0:t1, v[i]], cl[b, t0:t1, v[i]] = 1, lev
        Y = self.sim.run({"y0": y0, "u": u[..., 0], "clamp": cl, "clamp_on": on, "adj": adj}, reg, nsub)
        return None, Y[:, :, v].transpose(1, 2, 0)[:, None]

    def _adj_all(self):
        return self.p["A"] if "A" in self.p else np.ones((self.N_all, self.N_all)) - np.eye(self.N_all)

    def public_adj(self) -> np.ndarray:
        if self.engine in "CF":
            return np.ones((self.N, self.N)) - np.eye(self.N)
        A = self._adj_all()[np.ix_(self.vis, self.vis)].copy()
        if self.family == "twofield":                                         # co-located nodes of the two fields may interact
            n = self.N // 2
            A[np.arange(n), n + np.arange(n)] = A[n + np.arange(n), np.arange(n)] = 1
        return A

    def regime_at(self, spent: float) -> int:
        return int(self.clock_change is not None and spent >= self.clock_change)

    def spec(self) -> dict:
        """The public description. It has the same fields and value ranges for every family of an engine."""
        return {"kind": self.kind, "C": self.C, "N": self.N, "M": self.M, "dt": self.dt, "T": self.T, "T_long": self.T_long, "sigma": self.sigma,
                "umax": self.umax, "adj": self.public_adj(), "budget": BUDGET, "engine_face": FACE[self.engine],
                "s1": {"kin": (0.0, 1.0), "lvl": (2.0, 0.5) if self.engine in "CF" else (1.5, 0.5)}[self.kind],
                "score_nodes": [0, 1] if self.engine == "C" else list(range(self.N))}


def _schedule(a: dict, T: int, M: int = 5) -> np.ndarray:
    U = np.zeros((T, 5))
    for (t0, t1, *mag) in a["segs"]:
        U[t0:t1] = mag
    return U[:, :M]


# ---- legal actions (public knowledge; no hidden quantity is read) ---------------------------------------------------------------------
def sample_action(spec: dict, rng: np.random.Generator, T: int, style: str = "generic") -> dict:
    """A random legal action. ``generic``: what a learner may propose. ``probe``: longer composed interventions for the evaluator."""
    f = spec["engine_face"]
    return {"A": _act_bodies, "B": _act_fields, "C": _act_train}[f](spec, rng, T, style)


def _act_bodies(spec, r, T, style):
    N, um = spec["N"], spec["umax"]
    sc = float(r.choice([0.8, 1.0, 1.3]))
    for _ in range(50):
        x0 = r.uniform(-1.2, 1.2, (N, 2)) * sc
        d = np.linalg.norm(x0[:, None] - x0[None], axis=-1) + np.eye(N) * 9
        if d.min() > 0.45:
            break
    a = {"x0": x0, "v0": r.normal(0, float(r.choice([0.0, 0.3, 0.6])), (N, 2)), "segs": [], "remove": []}

    def seg(i, lo, hi, m=None, ang=None):
        m = r.uniform(0.3, 1.0) * um if m is None else m
        ang = r.uniform(0, 2 * np.pi) if ang is None else ang
        a["segs"].append([int(i), int(lo), int(min(T, hi)), float(m * np.cos(ang)), float(m * np.sin(ang))])
        return m, ang
    k = str(r.choice(["none", "one", "two", "reverse", "remove", "isolate"], p=[.12, .33, .2, .13, .11, .11])) if style == "generic" \
        else str(r.choice(["two", "reverse", "remove", "three"], p=[.3, .3, .2, .2]))
    i = int(r.integers(0, N))
    if k == "one":
        s = int(r.integers(0, T // 2))
        seg(i, s, s + r.integers(3, T - s + 1))
    if k in ("two", "three"):
        for q in range(2 if k == "two" else 3):
            s = int(r.integers(0, 2 * T // 3))
            seg(int(r.integers(0, N)), s, s + r.integers(3, T // 2))
    if k == "reverse":
        m, an = seg(i, 0, T // 2 - int(r.integers(0, T // 4)))
        s = a["segs"][0][2] + int(r.integers(0, 4))
        seg(i, s, s + r.integers(3, T // 2), m, an + np.pi)
    if k == "remove":
        seg(i, 0, int(r.integers(4, T)))
        j = int(r.integers(0, N))
        a["remove"].append([j, int(r.integers(2, T // 2))])
    if k == "isolate":
        keep = set(r.permutation(N)[:2].tolist())
        a["remove"] = [[j, 0] for j in range(N) if j not in keep]
        i = int(r.choice(sorted(keep)))
        seg(i, 0, int(r.integers(3, T)))
    a["price"] = action_price(spec, a, T)
    return a


def _act_fields(spec, r, T, style):
    N, um = spec["N"], spec["umax"]
    a = {"y0": np.abs(r.normal(0, float(r.choice([0.2, 0.7, 1.2])), N)), "segs": [], "block": [], "clamp": [], "sensor": sorted(r.permutation(N)[:2].tolist())}
    neg = spec["engine_face"] == "B"

    def seg(i, lo, hi, m=None):
        m = r.uniform(0.3, 1.0) * um * (1 if r.random() < 0.65 or not neg else -1) if m is None else m
        a["segs"].append([int(i), int(lo), int(min(T, hi)), float(m)])
        return m
    k = str(r.choice(["none", "one", "two", "reverse", "block", "clamp"], p=[.12, .3, .18, .14, .13, .13])) if style == "generic" \
        else str(r.choice(["two", "reverse", "block", "clamp", "three"], p=[.25, .25, .2, .15, .15]))
    i = int(r.integers(0, N))
    if k == "one":
        s = int(r.integers(0, T // 2))
        seg(i, s, s + r.integers(3, T - s + 1))
    if k in ("two", "three"):
        for q in range(2 if k == "two" else 3):
            s = int(r.integers(0, 2 * T // 3))
            seg(int(r.integers(0, N)), s, s + r.integers(3, T // 2))
    if k == "reverse":
        m = seg(i, 0, T // 2 - int(r.integers(0, T // 4)))
        s = a["segs"][0][2] + int(r.integers(0, 4))
        seg(i, s, s + r.integers(3, T // 2), -m)
    if k == "block":
        e = np.argwhere(np.triu(spec["adj"]) > 0)
        p, q = e[int(r.integers(0, len(e)))]
        s = int(r.integers(0, T // 2))
        a["block"].append([int(p), int(q), s, int(min(T, s + r.integers(T // 3, T)))])
        seg(int(r.choice([p, q])), 0, int(r.integers(4, T)))
    if k == "clamp":
        s = int(r.integers(0, T // 3))
        a["clamp"].append([i, float(r.uniform(0.0, 2.0)), s, int(min(T, s + r.integers(T // 3, T)))])
        if r.random() < 0.5:
            seg(int(r.integers(0, N)), 0, int(r.integers(4, T)))
    a["price"] = action_price(spec, a, T)
    return a


def _act_train(spec, r, T, style):
    def setting():
        u = np.zeros(5)
        for j, p in enumerate((0.75, 0.35, 0.25, 0.3)):
            if r.random() < p:
                u[j] = r.uniform(-1, 1) if j != 2 else r.uniform(0.1, 1)
        u[4] = float(r.random() < 0.15)
        return u.tolist()
    n = int(r.choice([1, 2, 3], p=[.5, .35, .15])) if style == "generic" else int(r.choice([1, 2, 3], p=[.2, .5, .3]))
    cuts = [0] + sorted(r.choice(np.arange(3, T - 2), n - 1, replace=False).tolist()) + [T]
    a = {"segs": [[int(cuts[i]), int(cuts[i + 1])] + setting() for i in range(n)], "stream": int(r.integers(1, 2 ** 30))}
    a["price"] = action_price(spec, a, T)
    return a


def action_price(spec: dict, a: dict, T: int) -> float:
    """Public price list: a run costs 0.5; forcing, removals, blocks, clamps and larger batches cost extra."""
    if spec["engine_face"] == "C":
        b = sum((s[1] - s[0]) * 4.0 ** s[5] for s in a["segs"]) / T
        return round(0.6 + 0.3 * min(b, 3.0), 3)
    dose = sum((s[2] - s[1]) * float(np.linalg.norm(s[3:])) for s in a["segs"]) / (spec["umax"] * T)
    return round(0.5 + 0.6 * dose + 0.12 * len(a.get("remove", [])) + 0.2 * len(a.get("block", [])) + 0.25 * len(a.get("clamp", [])), 3)


def validate(spec: dict, a: dict, T: int) -> None:
    N, um = spec["N"], spec["umax"] + 1e-6
    if spec["engine_face"] == "C":
        for s in a["segs"]:
            if not (0 <= s[0] < s[1] <= T and all(abs(v) <= 1 + 1e-9 for v in s[2:])):
                raise Illegal(f"segment {s}")
        return
    for s in a["segs"]:
        if not (0 <= s[0] < N and 0 <= s[1] < s[2] <= T and np.linalg.norm(s[3:]) <= um):
            raise Illegal(f"segment {s}")


def canon(spec: dict, acts: list[dict], T: int) -> dict:
    """What a learner knows about planned experiments, as arrays with the experiment axis last."""
    B, N, C, M = len(acts), spec["N"], spec["C"], spec["M"]
    u = np.zeros((T, M, C, N, B))
    pres = np.ones((T, N, B))
    adj = np.repeat(np.repeat(spec["adj"][None, :, :, None], T, 0), B, 3).astype(float)
    on, cl = np.zeros((T, N, B)), np.zeros((T, N, B))
    y0 = np.zeros((C, N, B))
    x0 = np.zeros((C, N, B)) if spec["kind"] == "kin" else None
    for b, a in enumerate(acts):
        if spec["engine_face"] == "C":
            u[:, :, 0, :, b] = _schedule(a, T, M)[:, :, None]
            continue
        for (i, t0, t1, *mag) in a["segs"]:
            u[t0:t1, 0, :, i, b] += np.asarray(mag)
        for i, t0 in a.get("remove", []):
            pres[t0:, i, b] = 0
        for i, j, t0, t1 in a.get("block", []):
            adj[t0:t1, i, j, b] = adj[t0:t1, j, i, b] = 0
        for i, lev, t0, t1 in a.get("clamp", []):
            on[t0:t1, i, b], cl[t0:t1, i, b] = 1, lev
        if x0 is not None:
            x0[:, :, b], y0[:, :, b] = a["x0"].T, a["v0"].T
        else:
            y0[0, :, b] = a["y0"]
    adj = adj * pres[:, :, None] * pres[:, None, :]
    return {"x0": x0, "y0": y0, "u": u / spec["umax"], "clamp_on": on, "clamp": cl, "adj": adj, "pres": pres}


class Lab:
    """The only object a learner gets. It holds a world in a closure and exposes the public spec, prices and measurements."""

    def __init__(self, world: World, ledger=None, obs_mode: str = "full", budget: float = BUDGET, shuffle_seed: int = 0):
        spec = world.spec()
        spec["budget"] = budget
        if obs_mode == "loss":
            spec.update(N=2, adj=spec["adj"][:2, :2])
        nonlocal_state = {"spent": 0.0, "k": 0}
        r = rng_of("measure", *world.key)
        self.spec, self.log = spec, []

        def run(a: dict) -> dict:
            validate(world.spec(), a, world.T)
            price = action_price(world.spec(), a, world.T)
            if nonlocal_state["spent"] + price > budget + 1e-9:
                raise Illegal("budget exhausted")
            reg = world.regime_at(nonlocal_state["spent"])
            nonlocal_state["spent"] += price
            nonlocal_state["k"] += 1
            rr = np.random.default_rng([int(r.integers(1, 2 ** 31)), nonlocal_state["k"]])
            x, y = world.simulate([a], world.T, reg, rng=rr)
            tr = canon(world.spec(), [a], world.T)
            sg = np.full(world.N, world.sigma)
            if a.get("sensor"):
                sg[a["sensor"]] *= 0.2
            tr["y"] = y + rr.normal(0, 1, y.shape) * sg[None, None, :, None]
            tr["x"] = None if x is None else x + rr.normal(0, 1, x.shape) * 0.3 * sg[None, None, :, None]
            if obs_mode == "shuffled":                                        # diagnostics keep their values but lose their time order
                q = np.random.default_rng([shuffle_seed, nonlocal_state["k"]])
                for i in range(2, world.N):
                    tr["y"][:, 0, i, 0] = tr["y"][q.permutation(len(tr["y"])), 0, i, 0]
            if obs_mode == "loss":
                tr = {k: (None if v is None else v) for k, v in tr.items()}
                tr["y"], tr["u"], tr["pres"] = tr["y"][:, :, :2], tr["u"][:, :, :, :2], tr["pres"][:, :2]
                tr["clamp_on"], tr["clamp"], tr["adj"], tr["y0"] = tr["clamp_on"][:, :2], tr["clamp"][:, :2], tr["adj"][:, :2, :2], tr["y0"][:, :2]
                sg = sg[:2]
            tr.update(price=price, spent=nonlocal_state["spent"], sigma=sg)
            self.log.append({"action": a, "price": price, "spent": nonlocal_state["spent"]})
            if ledger is not None:
                ledger.add("interventions")
                ledger.add("intervention_cost", price)
            return tr
        self.run = run
        self.spent = lambda: nonlocal_state["spent"]
        self.start = {"C": lambda: world.trainer() and world._y0[:spec["N"]].copy(), "F": lambda: world._y0.copy()}.get(world.engine)

    def sample(self, rng, n: int) -> list[dict]:
        return [sample_action(self.spec, rng, self.spec["T"], "generic") for _ in range(n)]


class Judge:
    """Evaluator only: hidden interventions, their true outcomes, the normaliser and the decision problems. Never passed to a learner."""

    def __init__(self, world: World, n_probe: int = 12, bank: str = "eval", menu: int = 10):
        self.world, self.spec = world, world.spec()
        r = rng_of("probes", bank, *world.key)
        T = world.T_long
        self.acts = [sample_action(self.spec, r, T, "probe") for _ in range(n_probe)]
        self.reg_seen = sorted({world.regime_at(c) for c in GRID}) if world.clock_change is not None else [0]
        st = [rng_of("stream", q, bank, *world.key).integers(1, 2 ** 30) for q in range(2)]
        self.truth = {}
        for reg in self.reg_seen:
            if world.engine in "CF":                                          # same mini-batches (or disturbances) for every action, averaged over two streams
                ys = [world.simulate(self.acts, T, reg, streams=[int(s)] * (n_probe if world.engine == "C" else 1))[1] for s in st]
                self.truth[reg] = (None, 0.5 * (ys[0] + ys[1]))
                self.floor_pair = ys
            else:
                self.truth[reg] = world.simulate(self.acts, T, reg)
        self.canon = canon(self.spec, self.acts, T)
        if world.engine in "CF":
            self.canon["y0"][0] = world._y0[:, None]
        self.scale = {}
        for reg in self.reg_seen:
            self.scale[reg] = (1.0, 1.0)
            zx, zy = self.zero_law()
            self.scale[reg] = self._raw(zx, zy, reg)
        r2 = rng_of("goal", bank, *world.key)
        self.menu = [sample_action(self.spec, r2, T, "probe") for _ in range(menu)]
        if world.kind == "kin":
            for a in self.menu:
                a["x0"], a["v0"] = self.menu[0]["x0"], self.menu[0]["v0"]
        elif world.engine not in "CF":
            for a in self.menu:
                a["y0"] = self.menu[0]["y0"]
        self.menu_canon = canon(self.spec, self.menu, T)
        if world.engine in "CF":
            self.menu_canon["y0"][0] = world._y0[:, None]
        nodes = self.spec["score_nodes"]
        if world.engine == "C":                                               # first goal: train loss at the end; surprise: worst late held-out loss
            self.goals = [("final", 0, 0, -1.0), ("late_max", 1, 0, -1.0)]
        else:
            g = [(str(r2.choice(["final", "mean"])), int(r2.choice(nodes)), int(r2.integers(0, world.C)), float(r2.choice([-1, 1]))),
                 (str(r2.choice(["late_max", "late_min", "range"])), int(r2.choice(nodes)), int(r2.integers(0, world.C)), float(r2.choice([-1, 1])))]
            self.goals = g
        self._menu_truth = {}

    def zero_law(self):
        c, T = self.canon, self.world.T_long
        y = np.repeat(c["y0"][None], T + 1, 0)
        x = None if c["x0"] is None else c["x0"][None] + np.arange(T + 1)[:, None, None, None] * self.world.dt * c["y0"][None]
        return x, y

    def _raw(self, x, y, reg):
        """Per-quantity mean over probes of the RMS error (used once, for the normaliser)."""
        tx, ty = self.truth[reg]
        n = self.spec["score_nodes"]
        m = np.concatenate([np.ones((1,) + self.canon["pres"].shape[1:]), self.canon["pres"]])[:, None, n]
        ey = np.sqrt(((y[:, :, n] - ty[:, :, n]) ** 2 * m).sum((0, 1, 2)) / (m.sum((0, 1, 2)) * self.world.C))
        ex = None if tx is None else np.sqrt(((x[:, :, n] - tx[:, :, n]) ** 2 * m).sum((0, 1, 2)) / (m.sum((0, 1, 2)) * self.world.C))
        return (float(ey.mean()), None if ex is None else float(ex.mean()))

    def errors(self, x, y, reg: int = 0) -> np.ndarray:
        """Per-probe normalised error; the error of "nothing acts" averages 1 by construction."""
        tx, ty = self.truth[reg]
        n = self.spec["score_nodes"]
        m = np.concatenate([np.ones((1,) + self.canon["pres"].shape[1:]), self.canon["pres"]])[:, None, n]
        den = m.sum((0, 1, 2)) * self.world.C
        y = np.nan_to_num(y, nan=1e3, posinf=1e3, neginf=-1e3)
        e = np.sqrt(((y[:, :, n] - ty[:, :, n]) ** 2 * m).sum((0, 1, 2)) / den) / self.scale[reg][0]
        if tx is not None:
            x = np.nan_to_num(x, nan=1e3, posinf=1e3, neginf=-1e3)
            e = 0.5 * e + 0.5 * np.sqrt(((x[:, :, n] - tx[:, :, n]) ** 2 * m).sum((0, 1, 2)) / den) / self.scale[reg][1]
        return np.minimum(e, 3.0)

    def goal_value(self, y, goal):
        kind, i, c, s = goal
        q = y[:, c, i]
        L = len(q)
        v = {"final": lambda: q[-3:].mean(0), "mean": lambda: q.mean(0), "late_max": lambda: q[L // 2:].max(0), "late_min": lambda: q[L // 2:].min(0),
             "range": lambda: q.max(0) - q.min(0)}[kind]()
        return s * v

    def regret(self, y_pred, which: int, reg: int = 0) -> float:
        """0 = the best action of the menu, 1 = as good as picking at random."""
        if reg not in self._menu_truth:
            w = self.world
            if w.engine in "CF":
                st = int(rng_of("menu", *w.key).integers(1, 2 ** 30))
                self._menu_truth[reg] = w.simulate(self.menu, w.T_long, reg, streams=[st] * (len(self.menu) if w.engine == "C" else 1))[1]
            else:
                self._menu_truth[reg] = w.simulate(self.menu, w.T_long, reg)[1]
        v = self.goal_value(self._menu_truth[reg], self.goals[which])
        p = np.nan_to_num(self.goal_value(y_pred, self.goals[which]), nan=-1e9)
        d = v.max() - v.mean()
        return float((v.max() - v[int(np.argmax(p))]) / d) if d > 1e-9 else 0.0


def check_world(w: World, judge: Judge | None = None) -> dict:
    """Eligibility of PROTOCOL.md; computed without any learner."""
    j = judge or Judge(w)
    T = w.T_long
    out = {"key": list(w.key), "family": w.family}
    tx, ty = j.truth[0]
    out["finite"] = bool(np.isfinite(ty).all() and np.abs(ty).max() < 50)
    if w.engine in "CF":
        a, b = j.floor_pair
        out["halving"] = 0.0
        out["floor"] = float(j.errors(None, a, 0).mean())
        out["gap"] = 99.0
    else:
        x2, y2 = w.simulate(j.acts, T, 0, nsub=20)
        out["halving"] = float(j.errors(x2, y2, 0).mean())
        r = rng_of("floor", *w.key)
        acts = []
        for a in j.acts:
            a = dict(a)
            if w.kind == "kin":
                a["x0"], a["v0"] = a["x0"] + r.normal(0, 0.3 * w.sigma, a["x0"].shape), a["v0"] + r.normal(0, w.sigma, a["v0"].shape)
            else:
                a["y0"] = a["y0"] + r.normal(0, w.sigma, a["y0"].shape)
            acts.append(a)
        x3, y3 = w.simulate(acts, T, 0)
        out["floor"] = float(j.errors(x3, y3, 0).mean())
        out["gap"] = float(j.scale[0][0] / max(w.sigma, 1e-9))
    out["ok"] = bool(out["finite"] and out["halving"] < 0.05 and out["gap"] >= 5 and out["floor"] < 0.35)
    return out


@functools.lru_cache(maxsize=400)
def cached(split: str, family: str, index: int, salt: str = "dev", size: int = 0, n_probe: int = 12):
    """(world, judge, eligibility) of a named world, kept per process so that paired learners share it."""
    w = World(split, family, index, salt, size)
    j = Judge(w, n_probe)
    return w, j, check_world(w, j)
