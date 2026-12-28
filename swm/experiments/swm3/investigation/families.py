"""A third level of learning: does experience with many DOMAINS make a new domain cheaper to learn? (after V41: experience of four other domains, averaged into one expectation, does not help)

Level 1 learns a function from rows. Level 2 learns from tasks what the functions of a domain are like (prior.py). Level 3, here: the learner has lived in many domains, each with a trait of its own, and
keeps what it learned to expect in each. In a new domain it finds from the first few tasks which mixture of its old expectations makes them most likely, and goes on learning from there.

Nothing of the new domain is known: neither its trait nor (``held``) its kind. What is measured: log loss on new tasks of the new domain after 0, 1, 2, 4, ... tasks in it."""
import time

import numpy as np

import priors as Q
from swm2.investigation import forms as F
from swm2.investigation import meta as M
from swm2.investigation import prior as P

KINDS, SEEN = ("waves", "rings", "plaids", "stripes", "smooth"), (0, 1, 2, 4, 8, 16, 32, 64)


def lived(kind, seed, k, amount=64, rows=48, false=False):
    """What the learner expects after ``amount`` tasks in one old domain -> covariance (121 x 121). ``false``: the answers of every task dealt to other rows"""
    T = Q.rows_of(Q.tasks(kind, 100000 + 1000 * seed + k, ("old",), amount, rows))           # the trait belongs to the number of the world, so every old domain has its own
    r = F.S.rng("families", "false", kind, seed, k)
    return P.learn(P.experience([(X, r.permutation(y)) for X, y in T] if false else T))[0].cov


def life(seed, each=12, kinds=KINDS, false=False):
    """``each`` old domains of every kind -> artifacts/domains_{seed}.npz"""
    t = time.process_time()
    C = {f"{k} {i}": lived(k, seed, i, false=false).astype(np.float32) for k in kinds for i in range(each)}
    np.savez_compressed(f"{M.ART}/domains_{seed}{'_false' * false}.npz", cpu=time.process_time() - t, **C)
    print("domains", seed, len(C), "false" * false, round(time.process_time() - t), "cpu s", flush=True)


def old(seed, held=None, each=99, false=False):
    """Expectations from the old domains, without those of the kind ``held`` -> [domains, 121, 121], names"""
    z = np.load(f"{M.ART}/domains_{seed}{'_false' * false}.npz")
    n = [k for k in z.files if k != "cpu" and k.split()[0] != held and int(k.split()[1]) < each]
    return np.stack([z[k].astype(float) for k in n]), n


def usual():
    """A person's list in the place of the old domains: the 31 usual kernels, written in the same coefficients (signal of variance 1, noise 0.2)"""
    K = P.kernels()
    return np.stack([P.as_coefficients(g) * 25 + 1e-6 * np.eye(P.M) for g in K]), [g.name for g in K]


def weights(E, Cs, rounds=200, start=None):
    """Which mixture of expectations makes these tasks most likely? K = rest + sum of w_j C_j; every round multiplies each weight by the root of (what it explains / what it costs), which never makes
    the tasks less likely. The size of the noise is fitted. -> weights"""
    w = np.full(len(Cs), 1.0 / len(Cs)) if start is None else start.copy()
    f, B, y = np.stack([a for a, _, _ in E]), np.stack([b for _, b, _ in E]), np.stack([c for *_, c in E])
    K = np.stack([np.einsum("tnm,mk,tlk->tnl", f, C, f, optimize=True) for C in Cs], 1)       # [T, J, n, n]
    n = y.size
    for _ in range(rounds):
        I = np.linalg.inv(B + np.einsum("j,tjnl->tnl", w, K))
        a = np.einsum("tnl,tl->tn", I, y)
        s2 = np.einsum("tn,tn->", y, a) / n
        up, down = np.einsum("tn,tjnl,tl->j", a, K, a, optimize=True) / s2, np.einsum("tnl,tjnl->j", I, K, optimize=True)
        new = w * np.sqrt(up / np.maximum(down, 1e-12))
        if np.abs(new - w).max() < 1e-4:
            break
        w = new
    return w


def mix(T, Cs, readings=2):
    """The learner of the new domain: reads its tasks with the average of its old expectations, finds the mixture, reads again with it. No tasks: the average. -> covariance, weights"""
    C, w = np.mean(Cs, 0), np.full(len(Cs), 1.0 / len(Cs))
    for _ in range(readings if len(T) else 0):
        w = weights(P.experience(T, P.Guess(C)), Cs)
        C = np.einsum("j,jmk->mk", w, Cs) + 1e-6 * np.eye(P.M)
    return C, w


def nearest(T, Cs):
    """Looking up: the one old domain under which the new tasks are most likely"""
    if not len(T):
        return np.mean(Cs, 0)
    return Cs[int(np.argmin([sum(P.Guess(C).look(X, y, len(y))[0] for X, y in T) for C in Cs]))]


def more(T, C, pull):
    """Goes on learning in the new domain from the expectation C, which is worth ``pull`` functions"""
    return P.learn(P.experience(T, P.Guess(C)), guess=C, start=1.0, pull=pull)[0].cov if len(T) else C


def run(kind, seed=0, each=48, lives=12, seen=SEEN, wrong=True):
    """A new domain of a kind that no old domain had -> families_{kind}_{seed}.json"""
    t0 = time.time()
    W, T = {n: Q.tasks(kind, seed, ("exam", n), each, n) for n in Q.ROWS}, Q.rows_of(Q.tasks(kind, seed, ("experience",), max(seen), 48))
    Cs, names = old(seed, kind, lives)
    out = {"seed": seed, "kind": kind, "each": each, "lives": lives, "seen": list(seen), "names": names, "exam": {}, "weights": {}, "cpu_s": {}}

    def exam(arm, C, n="any"):
        g = C if isinstance(C, P.Alone) else P.Guess(C)
        out["exam"].setdefault(arm, {})[str(n)] = {str(k): np.round(g.answer(w), 4).tolist() for k, w in W.items()}

    def arm(name, f):
        t = time.process_time()
        for n in seen:
            exam(name, f(T[:n]), n)
        out["cpu_s"][name] = round(time.process_time() - t, 1)
        print("families", kind, seed, name.ljust(28), {n: round(float(np.mean([np.mean(v) for v in x.values()])), 2) for n, x in out["exam"][name].items()}, round(time.time() - t0), "s", flush=True)

    def mixed(name, Cs, on=16.0):
        def f(T):
            C, w = mix(T, Cs)
            out["weights"].setdefault(name, {})[str(len(T))] = np.round(w, 4).tolist()
            return more(T, C, on) if on else C
        return f
    arm("scratch", lambda T: P.learn(P.experience(T))[0].cov if len(T) else P.Guess().cov)
    arm("average", lambda T: more(T, np.mean(Cs, 0), 16.0))
    arm("nearest", lambda T: more(T, nearest(T, Cs), 16.0))
    arm("mixture", mixed("mixture", Cs))
    arm("mixture, no further learning", mixed("mixture, no further learning", Cs, None))
    U, _ = usual()
    arm("usual kernels", mixed("usual kernels", U))
    arm("both lists", mixed("both lists", np.concatenate([Cs, U])))
    for k in (1, 3):
        arm(f"mixture, {k} of each kind", mixed(f"mixture, {k} of each kind", old(seed, kind, k)[0]))
    if wrong:
        arm("false lives", mixed("false lives", old(seed, kind, lives, True)[0]))
    arm("same kind known", mixed("same kind known", old(seed, None, lives)[0]))
    exam("alone", P.Alone())
    exam("true", P.true_covariance(Q.functions(kind, seed, ("many",), 1000)).cov)
    print("families", kind, seed, {a: round(float(np.mean([np.mean(v) for v in out["exam"][a]["any"].values()])), 2) for a in ("alone", "true")}, round(time.time() - t0), "s", flush=True)
    out["wall_s"] = round(time.time() - t0)
    M.save(f"families_{kind}_{seed}", out)
