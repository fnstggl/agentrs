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


def past(name, seed, amount=64, rows=48, false=False):
    """The tasks of one old domain. The trait belongs to the number of the world, so every old domain has its own. ``false``: the answers of every task dealt to other rows"""
    kind, k = name.split()
    T, r = Q.rows_of(Q.tasks(kind, 100000 + 1000 * seed + int(k), ("old",), amount, rows)), F.S.rng("families", "false", kind, seed, int(k))
    return [(X, r.permutation(y)) for X, y in T] if false else T


def life(seed, each=12, kinds=KINDS, false=False):
    """``each`` old domains of every kind -> artifacts/domains_{seed}.npz"""
    t = time.process_time()
    C = {f"{k} {i}": P.learn(P.experience(past(f"{k} {i}", seed, false=false)))[0].cov.astype(np.float32) for k in kinds for i in range(each)}
    f = f"{M.ART}/domains_{seed}{'_false' * false}.npz"
    np.savez_compressed(f, cpu=time.process_time() - t, **C)
    M.keep(f)
    print("domains", seed, len(C), "false" * false, round(time.process_time() - t), "cpu s", flush=True)


def old(seed, held=None, each=99, false=False):
    """Expectations from the old domains, without those of the kind ``held`` -> [domains, 121, 121], names"""
    z = np.load(M.trusted(f"{M.ART}/domains_{seed}{'_false' * false}.npz"))
    n = [k for k in z.files if k != "cpu" and k.split()[0] != held and int(k.split()[1]) < each]
    return np.stack([z[k].astype(float) for k in n]), n


def person():
    """A person's list: the 31 usual kernels of prior.py, none of which has a direction, and (after the independent reader showed how much they were missing, V9 of VERIFICATION) 28 products of a wave
    of each quantity and 40 smooth kernels of one mixture of the two. Written with the held domains in view, so it favours the rival."""
    K, o = P.kernels(), np.arange(1.5, 3.01, 0.25).round(2)
    K += [P.Kernel(f"plaid {a} {b}", lambda x, y, a=a, b=b: 0.5 * (np.cos(a * x) * np.cos(b * y) + np.cos(b * x) * np.cos(a * y))) for a in o for b in o if a <= b]
    return K + [P.Kernel(f"stripe {k} {l}", lambda x, y, k=k, l=l: np.exp(-(np.cos(np.pi * k / 8) * x + np.sin(np.pi * k / 8) * y) ** 2 / (2 * l * l))) for k in range(-3, 5) for l in (0.25, 0.35, 0.5, 0.7, 1.0)]


def usual():
    """That list in the place of the old domains, written in the same coefficients (signal of variance 1, noise 0.2)"""
    K = person()
    return np.stack([P.as_coefficients(g) * 25 + 1e-6 * np.eye(P.M) for g in K]), [g.name for g in K]


def chosen(T, K):
    """The one kernel of a person's list, in its exact form, under which the tasks seen so far are most likely (all of a kind of rows, as in prior.choose)"""
    return K[int(np.argmin([sum(g.look(X, y, n)[0] / n for X, y in T for n in (len(y) // 2, len(y))) for g in K]))]


def parts(E, Cs):
    """The covariance each old expectation gives to the rows of every task: [tasks, J, rows, rows]; covariance of the rest; answers"""
    f = np.stack([a for a, _, _ in E])
    return np.stack([(f @ C) @ f.swapaxes(1, 2) for C in Cs], 1), np.stack([b for _, b, _ in E]), np.stack([c for *_, c in E])


def weights(K, B, y, trust=0.0, rounds=200):
    """Which mixture of expectations makes these tasks most likely? Covariance = B + sum of w_j K_j, size of the noise fitted. ``trust``: how hard the learner holds on to its average (every weight is
    pulled to 1/J; 0: only the new tasks count). Every round solves the majorised problem exactly, so the tasks (with the pull) never become less likely. -> weights"""
    J = K.shape[1]
    w, n = np.full(J, 1.0 / J), y.size
    for _ in range(rounds):
        I = np.linalg.inv(B + np.einsum("j,tjnl->tnl", w, K))
        a = np.einsum("tnl,tl->tn", I, y)
        s2 = np.einsum("tn,tn->", y, a) / n
        up, down = np.einsum("tn,tjnl,tl->j", a, K, a, optimize=True) / s2, np.einsum("tnl,tjnl->j", I, K, optimize=True) + trust * J
        new = (trust + np.sqrt(trust ** 2 + 4 * down * up * w ** 2)) / (2 * np.maximum(down, 1e-12))
        if np.abs(new - w).max() < 1e-4:
            return new
        w = new
    return w


def surprise(w, K, B, y):
    """-2 log likelihood per row of other tasks under a mixture, noise fitted per task"""
    V = B + np.einsum("j,tjnl->tnl", w, K)
    return float(np.mean([P.unlikely(v[None], q)[0] for v, q in zip(V, y)])) / y.shape[1]


TRUST = (0.0, 0.03, 0.1, 0.3, 1.0, 3.0)


def patience(Cs, names, tasks_of, counts=(1, 2, 4, 8), ask=16, most=16):
    """How far should first impressions be trusted? Learned from the old domains: each in turn is met as if it were new, without the others of its kind; the pull under which other tasks of it are
    foreseen best. ``tasks_of(name)`` -> its old tasks; ``most``: so many old domains, taken evenly. -> pull, table"""
    kind, table = np.array([n.split()[0] for n in names]), {r: [] for r in TRUST}
    for d in np.unique(np.linspace(0, len(names) - 1, most).astype(int)):
        name = names[d]
        rest = Cs[kind != kind[d]]
        T = tasks_of(name)[:max(counts) + ask]
        K, B, y = parts(P.experience(T, P.Guess(rest.mean(0))), rest)
        for r in TRUST:
            table[r].append([surprise(weights(K[:c], B[:c], y[:c], r), K[-ask:], B[-ask:], y[-ask:]) for c in counts])
    return min(TRUST, key=lambda r: np.mean(table[r])), {str(r): np.round(np.mean(v, 0), 4).tolist() for r, v in table.items()}


def mix(T, Cs, trust=0.0, readings=2):
    """The learner of the new domain: reads its tasks with the average of its old expectations, finds the mixture, reads again with it. No tasks: the average. -> covariance, weights"""
    C, w = np.mean(Cs, 0), np.full(len(Cs), 1.0 / len(Cs))
    for _ in range(readings if len(T) else 0):
        w = weights(*parts(P.experience(T, P.Guess(C)), Cs), trust)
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


def digest(Cs):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(Cs).astype(np.float32).tobytes()).hexdigest()[:16]


def run(kind, seed=0, each=48, lives=12, seen=SEEN, wrong=True, registered=False):
    """A new domain of a kind that no old domain had -> families_{kind}_{seed}.json. ``registered``: the arms of PREREG_FAMILIES.md; the pull learned from the old domains serves every list; no scores
    are printed"""
    t0 = time.time()
    W, T = {n: Q.tasks(kind, seed, ("exam", n), each, n) for n in Q.ROWS}, Q.rows_of(Q.tasks(kind, seed, ("experience",), max(seen), 48))
    Cs, names = old(seed, kind, lives)
    out = {"seed": seed, "kind": kind, "each": each, "lives": lives, "seen": list(seen), "names": names, "exam": {}, "weights": {}, "trust": {}, "cpu_s": {}}

    def exam(arm, C, n="any"):
        g = P.Guess(C) if isinstance(C, np.ndarray) else C
        out["exam"].setdefault(arm, {})[str(n)] = {str(k): np.round(g.answer(w), 4).tolist() for k, w in W.items()}

    def arm(name, f):
        t = time.process_time()
        for n in seen:
            exam(name, f(T[:n]), n)
        out["cpu_s"][name] = round(time.process_time() - t, 1)
        print("families", kind, seed, name, "done", round(time.time() - t0), "s", flush=True) if registered else print("families", kind, seed, name.ljust(28), {n: round(float(np.mean([np.mean(v) for v in x.values()])), 2) for n, x in out["exam"][name].items()}, round(time.time() - t0), "s", flush=True)

    def mixed(name, Cs, on=16.0, trust=None, names=names):
        if trust is None:
            t = time.process_time()
            trust, table = patience(Cs, names, lambda k: past(k, seed, false=name == "false lives"))
            out["trust"][name] = [trust, table, round(time.process_time() - t, 1)]

        def f(T):
            C, w = mix(T, Cs, trust)
            out["weights"].setdefault(name, {})[str(len(T))] = np.round(w, 4).tolist()
            return more(T, C, on) if on else C
        return f
    if registered:
        few, false = old(seed, kind, 1)[0], old(seed, kind, lives, True)[0]
        out["life"] = {"true": digest(Cs), "false": digest(false), "one of each": digest(few)}
        arm("scratch", lambda T: P.learn(P.experience(T))[0].cov if len(T) else P.Guess().cov)
        arm("average", lambda T: more(T, np.mean(Cs, 0), 16.0))
        arm("mixture", mixed("mixture", Cs))
        trust, K, a = out["trust"]["mixture"][0], person(), P.Alone()
        arm("one of each kind", mixed("one of each kind", few, trust=trust))
        arm("false lives", mixed("false lives", false, trust=trust))
        arm("usual kernels", mixed("usual kernels", usual()[0], trust=trust))
        a.kernels, seen = K, (1, 2, 4, 8)
        arm("chosen kernel", lambda T: chosen(T, K))
        exam("alone", a)
        exam("true", P.true_covariance(Q.functions(kind, seed, ("many",), 1000)).cov)
        out["wall_s"] = round(time.time() - t0)
        return M.save(f"families_{kind}_{seed}", out)
    arm("scratch", lambda T: P.learn(P.experience(T))[0].cov if len(T) else P.Guess().cov)
    arm("average", lambda T: more(T, np.mean(Cs, 0), 16.0))
    arm("nearest", lambda T: more(T, nearest(T, Cs), 16.0))
    arm("mixture", mixed("mixture", Cs))
    trust = out["trust"]["mixture"][0]
    arm("mixture, first impressions", mixed("mixture, first impressions", Cs, trust=0.0))
    arm("mixture, no further learning", mixed("mixture, no further learning", Cs, None, trust))
    U, _ = usual()
    arm("usual kernels", mixed("usual kernels", U, trust=trust))
    arm("both lists", mixed("both lists", np.concatenate([Cs, U]), trust=trust))
    for k in (1, 3):
        C, n = old(seed, kind, k)
        arm(f"mixture, {k} of each kind", mixed(f"mixture, {k} of each kind", C, names=n))
    if wrong:
        arm("false lives", mixed("false lives", old(seed, kind, lives, True)[0]))
    C, n = old(seed, None, lives)
    arm("same kind known", mixed("same kind known", C, names=n))
    K, a = person(), P.Alone()
    a.kernels = K
    exam("alone", a)                                                                         # for every task the kernel under which its own rows are most likely; needs no other task
    out["alone picks"] = {k: a.picks.count(k) for k in sorted(set(a.picks))}
    seen = [n for n in seen if n]
    arm("chosen kernel", lambda T: chosen(T, K))
    exam("true", P.true_covariance(Q.functions(kind, seed, ("many",), 1000)).cov)
    print("families", kind, seed, {a: round(float(np.mean([np.mean(v) for v in out["exam"][a]["any"].values()])), 2) for a in ("alone", "true")}, round(time.time() - t0), "s", flush=True)
    out["wall_s"] = round(time.time() - t0)
    M.save(f"families_{kind}_{seed}", out)


def again(kind, seed=0, each=48, lives=12, seen=(0, 1, 2, 4, 8, 16), generations=3, trust=0.3, amount=64):
    """Does knowing many domains make the learner better at learning domains, and does that carry on? Generation 1 learned each of its old domains by itself, from the guess Claude wrote. Generation 2
    lives through the same tasks once more, now expecting in every old domain the mixture of what generation 1 had learned in the OTHER ones; generation 3 does so with the list of generation 2. No
    new experience, no word of the new domain's kind. Judged by what the list is worth in a new domain (mixture, then further learning, as in ``run``).

    Controls: ``by itself, longer`` = the same second pass, but every old domain expects only what generation 1 had learned in that same domain (going over it again without the others);
    ``average`` = the second pass expects the average of the others, not a mixture found by looking."""
    t0 = time.time()
    W, T = {n: Q.tasks(kind, seed, ("exam", n), each, n) for n in Q.ROWS}, Q.rows_of(Q.tasks(kind, seed, ("experience",), max(seen), 48))
    first, names = old(seed, kind, lives)
    tasks = [past(n, seed)[:amount] for n in names]
    if amount != 64:                                                                         # a thin life: the first list is learned from the few tasks of every old domain by itself
        first = np.stack([P.learn(P.experience(t))[0].cov for t in tasks])
    out = {"seed": seed, "kind": kind, "each": each, "lives": lives, "amount": amount, "trust": trust, "names": names, "exam": {}, "cpu_s": {}}

    def exam(arm, Cs):
        x = {str(n): {str(k): np.round(P.Guess(more(T[:n], mix(T[:n], Cs, trust)[0], 16.0)).answer(w), 4).tolist() for k, w in W.items()} for n in seen}
        out["exam"][arm] = x
        print("families again", kind, seed, arm.ljust(22), {n: round(float(np.mean([np.mean(v) for v in q.values()])), 3) for n, q in x.items()}, round(time.time() - t0), "s", flush=True)

    def over(arm, how, Cs):
        t = time.process_time()
        new = np.stack([more(tasks[d], how(d, Cs), 16.0) for d in range(len(names))])
        out["cpu_s"][arm] = round(time.process_time() - t, 1)
        exam(arm, new)
        return new
    others = lambda d, Cs: np.delete(Cs, d, 0)
    exam("generation 1", first)
    Cs = first
    for g in range(2, generations + 1):
        Cs = over(f"generation {g}", lambda d, Cs: mix(tasks[d], others(d, Cs), trust)[0], Cs)
    over("by itself, longer", lambda d, Cs: Cs[d], first)
    over("average", lambda d, Cs: others(d, Cs).mean(0), first)
    out["wall_s"] = round(time.time() - t0)
    M.save(f"families_again{'' if amount == 64 else amount}_{kind}_{seed}", out)
