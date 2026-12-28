"""Does the learner find the geometry of its world, and does that make a new kind of domain cheaper? (moves.py; after V43: a mixture of old expectations cannot expect what no old domain had)

Two worlds. ``flat``: the domains of families.py; whatever they expect does not change when the plane is shifted. ``turned``: everything depends on the angle and on the logarithm of the distance to the
origin; nothing changes when the plane is turned or zoomed. Neither is told. The guess Claude gave the learner and the person's list of kernels are both made for the flat world, so in the turned one the
moves have to be discovered against the given knowledge. In both, the new domain is of a kind that is not among the old ones."""
import time

import numpy as np

import families as A
import priors as Q
from swm2.investigation import meta as M
from swm2.investigation import moves as V
from swm2.investigation import prior as P


def polar(u, v):
    return np.arctan2(v, u), np.log(np.maximum(np.hypot(u, v), 0.15))


class Spirals(Q.Trait):
    """three waves in angle and logarithm of the distance, of one length; around the origin only whole numbers of turns are possible"""
    trait = staticmethod(lambda r: r.uniform(2.2, 3.8))

    def draw(self, r):
        k = r.integers(-int(self.t), int(self.t) + 1, 3)
        self.k, self.o = k, np.sqrt(self.t ** 2 - k ** 2) * r.choice([-1, 1], 3)
        self.a, self.b = r.normal(0, 1, 3), r.uniform(0, 2 * np.pi, 3)

    def raw(self, u, v):
        t, l = polar(u, v)
        return np.sin(t[..., None] * self.k + l[..., None] * self.o + self.b) @ self.a


class Petals(Q.Trait):
    """a wave of the angle times a wave of the logarithm of the distance"""
    trait = staticmethod(lambda r: (int(r.integers(2, 4)), r.uniform(1.5, 3.5)))              # one turn is too close to a sum of single quantities: such functions are never admitted

    def draw(self, r):
        self.b = r.uniform(0, 2 * np.pi, 2)

    def raw(self, u, v):
        t, l = polar(u, v)
        return np.sin(self.t[0] * t + self.b[0]) * np.sin(self.t[1] * l + self.b[1])


class Arms(Q.Trait):
    """any smooth function of one mixture of angle and logarithm of the distance, the same mixture in the whole domain"""
    trait = staticmethod(lambda r: (int(r.choice([-1, 1])), r.uniform(0.8, 1.6)))

    def draw(self, r):
        self.a, self.b = r.normal(0, 1, 3), r.uniform(0, 2 * np.pi, 3)

    def raw(self, u, v):
        t, l = polar(u, v)
        return np.sin((self.t[0] * t + self.t[1] * l)[..., None] * np.arange(1, 4) + self.b) @ self.a


def bend(seed):
    """The curvature of a bent world; ``seed`` of a life or of one of its old domains"""
    r = Q.F.S.rng("moving", "bend", seed if seed < 100000 else (seed - 100000) // 1000)
    return float(r.choice([-1, 1]) * r.uniform(0.6, 1.0))


def bent(kind):
    """The domains of a flat kind in a plane that is bent along the diagonal: with s = (a+b)/sqrt 2, d = (a-b)/sqrt 2 everything depends on d and s - c (d^2 - 1) / 2. Exchanging the two quantities
    changes nothing, there is no special point, and what changes nothing is a move along the parabolas."""
    class Bent(Q.FAMILIES[kind]):
        bow = 0.0

        def raw(self, u, v):
            d = (u - v) / np.sqrt(2)
            w = self.bow * (d ** 2 - 1) / 2 / np.sqrt(2)
            return super().raw(u - w, v - w)
    Bent.__name__ = "bent" + kind
    return Bent


def curved(c):
    """The two moves of a bent world: along s, and along d with s following (d s = c d)"""
    q = np.sqrt(2)
    return np.array([[1 / q, 1 / q], [0, c / 2], [0, -c / 2], [1 / q, -1 / q], [0, c / 2], [0, -c / 2]])


def truth(world, seed):
    """The moves that change nothing in the domains of this life; nobody tells the learner"""
    return {"flat": FLAT, "turned": TURNED, "bent": curved(bend(seed))}[world]


def curvature(U):
    """Which bend do found moves speak of? The c whose moves lie closest to them -> c, degrees"""
    C = np.linspace(-1.5, 1.5, 301)
    a = [angle(U, curved(c)) for c in C]
    return float(C[int(np.argmin(a))]), float(min(a))


Q.FAMILIES |= {"spirals": Spirals, "petals": Petals, "arms": Arms} | {"bent" + k: bent(k) for k in ("waves", "rings", "plaids", "stripes")}
Q.WORLD = lambda c, seed: type(c.__name__, (c,), {"bow": bend(seed)}) if c.__name__.startswith("bent") else c      # the bend belongs to the life, not to the domain
WORLDS = {"flat": A.KINDS, "turned": ("spirals", "petals", "arms", "smooth"), "bent": ("bentwaves", "bentrings", "bentplaids", "bentstripes", "smooth")}
FLAT = np.eye(6)[:, [0, 3]]                                                                  # the two shifts, handed over in a control
TURNED = np.array([[0, 0], [0, 1], [-1, 0], [0, 0], [1, 0], [0, 1.0]])                       # turn and zoom about the origin


def angle(U, W):
    """How far are two found moves from two others? Largest angle between the planes they span, in degrees"""
    q, p = np.linalg.qr(U)[0], np.linalg.qr(W)[0]
    return float(np.degrees(np.arccos(np.clip(np.linalg.svd(q.T @ p)[1].min(), 0, 1))))


def life(seed, world="turned", each=12, false=False):
    """The old domains of another world -> artifacts/domains_turned_{seed}.npz"""
    t = time.process_time()
    C = {f"{k} {i}": P.learn(P.experience(A.past(f"{k} {i}", seed, false=false)))[0].cov.astype(np.float32) for k in WORLDS[world] for i in range(each)}
    f = f"{M.ART}/domains_{world}_{seed}{'_false' * false}.npz"
    np.savez_compressed(f, cpu=time.process_time() - t, **C)
    M.keep(f)
    print("domains", world, seed, len(C), "false" * false, round(time.process_time() - t), "cpu s", flush=True)


def old(seed, world, held, each=12, false=False):
    if world == "flat":
        return A.old(seed, held, each, false)
    z = np.load(M.trusted(f"{M.ART}/domains_{world}_{seed}{'_false' * false}.npz"))
    n = [k for k in z.files if k != "cpu" and k.split()[0] != held and int(k.split()[1]) < each]
    return np.stack([z[k].astype(float) for k in n]), n


def run(kind, seed=0, world="flat", each=48, seen=(0, 1, 2, 4, 8, 16), rivals=True, quiet=False):
    """-> moving_{world}_{kind}_{seed}.json"""
    t0 = time.time()
    W, T = {n: Q.tasks(kind, seed, ("exam", n), each, n) for n in Q.ROWS}, Q.rows_of(Q.tasks(kind, seed, ("experience",), max(seen), 48))
    Cs, names = old(seed, world, kind)
    tasks = {n: A.past(n, seed) for n in names}
    out = {"world": world, "kind": kind, "seed": seed, "each": each, "seen": list(seen), "names": names, "life": A.digest(Cs), "exam": {}, "cpu_s": {}}

    def exam(arm, C, n="any"):
        g = P.Guess(C) if isinstance(C, np.ndarray) else C
        out["exam"].setdefault(arm, {})[str(n)] = {str(k): np.round(g.answer(w), 4).tolist() for k, w in W.items()}

    def show(arm):
        x = out["exam"][arm]
        print("moving", world, kind, seed, arm.ljust(26), "done" if quiet else {n: round(float(np.mean([np.mean(v) for v in q.values()])), 2) for n, q in x.items()}, round(time.time() - t0), "s", flush=True)

    def arm(name, f, seen=seen):
        t = time.process_time()
        for n in seen:
            exam(name, f(T[:n]), n)
        out["cpu_s"][name] = round(time.process_time() - t, 1)
        show(name)

    def taken(name, L):
        U = L.moves
        out.setdefault("found", {})[name] = {"change": np.round(L.change, 3).tolist(), "moves": np.round(U / np.abs(U).max(0), 3).tolist(), "parts": len(L.Z), "share": L.share, "pulls": list(L.pulls.values()),
                                             "degrees from shifts": round(angle(U, FLAT), 1), "degrees from the truth": round(angle(U, truth(world, seed)), 1), "bend": [round(v, 2) for v in curvature(U)]}
        print("moving", world, kind, seed, name, {k: v for k, v in out["found"][name].items() if k != "moves"}, round(time.time() - t0), "s", flush=True)
        return L
    t = time.process_time()
    L = taken("parts", V.Life(Cs, names, tasks))
    out["cpu_s"]["life"] = round(time.process_time() - t, 1)
    arm("parts", lambda T: L.meet(T, None))
    arm("parts, learning on", L.meet)
    whole = V.Life(Cs, names, tasks, shares=(1.0,))                                          # the same learner without parts: whole old expectations only
    arm("whole", lambda T: whole.meet(T, None))
    if rivals:
        arm("whole, learning on", whole.meet)
        arm("scratch", lambda T: P.learn(P.experience(T))[0].cov if len(T) else P.Guess().cov)
        given = taken("given other moves", V.Life(Cs, names, tasks, U=TURNED if world == "flat" else FLAT))
        arm("parts of the other world", lambda T: given.meet(T, None))                      # as many parts, made from moves that do change something here
        told = taken("told", V.Life(Cs, names, tasks, U=truth(world, seed)))
        arm("parts of the true moves", lambda T: told.meet(T, None))
        U, K = V.List(np.zeros((0, P.M, 2)), A.usual()[0], np.full(99, 1 / 99)), A.person()
        arm("usual kernels", lambda T: U.meet(T, L.pull(len(T))))
        arm("chosen kernel", lambda T: A.chosen(T, K), seen=[n for n in seen if n])
        exam("true", P.true_covariance(Q.functions(kind, seed, ("many",), 1000)).cov)
        show("true")
    out["wall_s"] = round(time.time() - t0)
    M.save(f"moving_{world}_{kind}_{seed}", out)


def again(kind, seed=0, world="flat", each=48, amount=8, generations=3, seen=(0, 1, 2, 4, 8), quiet=False):
    """Does the representation improve itself? A thin life: ``amount`` tasks in every old domain. Generation 1 learned each of them by itself from the guess Claude wrote, looks for the moves that change
    nothing and makes its parts. Generation 2 reads the same tasks once more, every old domain now met with the parts and with what the OTHERS were like; from the better expectations it looks for the
    moves again and makes new parts; generation 3 likewise. No new experience.
    Controls: ``without parts`` the same passes with whole expectations only; ``by itself, longer`` every domain once more from its own expectation alone, then parts.
    -> moving_again_{world}_{kind}_{seed}.json"""
    t0 = time.time()
    W, T = {n: Q.tasks(kind, seed, ("exam", n), each, n) for n in Q.ROWS}, Q.rows_of(Q.tasks(kind, seed, ("experience",), max(seen), 48))
    names = [f"{k} {i}" for k in WORLDS[world] if k != kind for i in range(12)]
    tasks = {n: A.past(n, seed)[:amount] for n in names}
    first = np.stack([P.learn(P.experience(tasks[n]))[0].cov for n in names])
    true = truth(world, seed)
    out = {"world": world, "kind": kind, "seed": seed, "each": each, "amount": amount, "seen": list(seen), "names": names, "exam": {}, "found": {}, "cpu_s": {}}

    def exam(arm, Cs, **kw):
        L = V.Life(Cs, names, tasks, **kw)
        out["found"][arm] = {"change": np.round(L.change, 3).tolist(), "off": round(angle(L.moves, true), 1), "bend": [round(v, 2) for v in curvature(L.moves)], "parts": len(L.Z), "share": L.share, "pulls": list(L.pulls.values())}
        x = out["exam"][arm] = {str(n): {str(k): np.round(P.Guess(L.meet(T[:n], None)).answer(w), 4).tolist() for k, w in W.items()} for n in seen}
        print("moving again", world, kind, seed, arm.ljust(28), "done" if quiet else {n: round(float(np.mean([np.mean(v) for v in q.values()])), 3) for n, q in x.items()}, out["found"][arm]["change"][:3], out["found"][arm]["off"],
              L.share, list(L.pulls.values()), round(time.time() - t0), "s", flush=True)
        return L

    def over(L):
        """Every old domain once more, with the list without what was learned in it before"""
        return np.stack([P.learn(P.experience(tasks[n], P.Guess(C)), guess=C, start=1.0, pull=16.0)[0].cov
                         for j, n in enumerate(names) for C in [L.list(L.share, np.arange(len(names)) != j).meet(tasks[n], L.pull(amount))]])
    for way, kw in (("with parts", {}), ("without parts", {"shares": (1.0,)})):
        Cs = first
        for g in range(1, generations + 1):
            t = time.process_time()
            L = exam(f"{way}, generation {g}", Cs, **kw)
            Cs = over(L) if g < generations else Cs
            out["cpu_s"][f"{way} {g}"] = round(time.process_time() - t, 1)
    exam("by itself, longer", np.stack([P.learn(P.experience(tasks[n], P.Guess(C)), guess=C, start=1.0, pull=16.0)[0].cov for n, C in zip(names, first)]))
    out["wall_s"] = round(time.time() - t0)
    M.save(f"moving_again_{world}_{kind}_{seed}", out)
