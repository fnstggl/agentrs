"""Transfer between domains (MASTER_DIRECTIVE, workstream 8): the judge of new computations learns from one kind of experience and works on real tables with few labelled rows.

Equal numbers of practice worlds, rows and updates in every arm; only the origin of the worlds differs:
  tables    real tables of the training split (the target domain)                       A
  invented  functions composed of the learner's own operations                          D  (mathematics)
  physics   laws of mechanics, electricity, optics with sampled quantities              B
  mixed     a third of each                                                             C
  shuffled  tables whose answers are exchanged between the rows of the whole world      E  (what remains is the prior "do not add anything")
  longer    tables, with the updates of ``mixed`` plus its practice on other domains    F
  none      the untrained judge, which is exactly the conventional method               G
``place`` takes the judging part of one trained judge and the stopping part of another (predictor and policy transplanted separately)."""
import copy
import time

import numpy as np
import torch

from swm2.investigation import builder as U
from swm2.investigation import doubt as Q
from swm2.investigation import episodes as E
from swm2.investigation import meta as M
from swm2.investigation import sources as S

ROWS = (32, 64, 128)


def soft(v, n):
    """Centre and scale from the learning rows, long tails bent; missing values take the centre."""
    a = v[:n][np.isfinite(v[:n])]
    c, q = np.median(a), np.subtract(*np.percentile(a, [75, 25]))
    q = q if q > 1e-9 else a.std() + 1e-9
    return np.clip(np.arcsinh((np.where(np.isfinite(v), v, c) - c) / q), -4, 4)


def table_world(bank, key, B, n, part="all", shuffle=False, table=None):
    """B regression problems from real tables: a numeric column from up to six others. Learning and judging rows come from different blocks; judging rows equal to a learning row are left out."""
    q, X, Y, tags = U.NQ, np.zeros((B, U.D, n + U.NQ)), np.zeros((B, n + U.NQ)), []
    for i in range(B):
        r = S.rng("cross", *key, i)
        while True:
            t = bank.tabs[int(r.integers(len(bank.tabs))) if table is None else table(i)]
            nb = int(t["block"].max()) + 1
            hold, cut = S.rng("part", t["name"]).permutation(nb), int(0.7 * nb)
            b = r.permutation({"all": hold, 0: hold[:cut], 1: hold[cut:]}[part])
            h = min(max(1, round(len(b) * n / (n + q))), len(b) - 1)
            num = [j for j, (k, v) in enumerate(t["cols"]) if k == "num"]
            j = num[int(r.integers(len(num)))] if num else None
            if j is None:
                continue
            v = t["cols"][j][1]
            ia, ib = [r.permutation(np.flatnonzero(np.isin(t["block"], x) & np.isfinite(v))) for x in (b[:h], b[h:])]
            if len(ia) < n or len(ib) < 32 or len(np.unique(v[ia[:n]])) < 8:
                continue
            ia, make = ia[:n], []
            for c in r.permutation(len(t["cols"])):
                kind, u = t["cols"][c]
                if c == j or len(make) == U.D:
                    continue
                if kind == "num":
                    g = u[ia]
                    if np.isfinite(g).sum() > n // 2 and np.nanstd(g) > 1e-9:
                        make.append((c, None))
                else:
                    top, m = np.unique(u[ia][u[ia] >= 0], return_counts=True)
                    if len(top) > 1:
                        make += [(c, x) for x in top[np.argsort(-m, kind="stable")][:2 if len(top) != 2 else 1]]
            make = make[:U.D]
            if len(make) < 3:
                continue
            take = lambda ix: np.stack([t["cols"][c][1][ix] if x is None else (t["cols"][c][1][ix] == x).astype(float) for c, x in make])
            seen = {a.tobytes() for a in np.nan_to_num(np.vstack([take(ia), v[ia]]).T, nan=-9.9e30)}
            fresh = np.array([a.tobytes() not in seen for a in np.nan_to_num(np.vstack([take(ib), v[ib]]).T, nan=-9.9e30)])
            ib = ib[fresh]
            if len(np.unique(ib)) < 128:                                                     # a score must rest on at least 128 different rows that were not met while learning (R000006/F19, R000007/F21)
                continue
            ib = ib[:q] if len(ib) >= q else np.concatenate([ib, r.choice(ib, q - len(ib))])
            ix = np.concatenate([ia, ib])
            x = np.stack([soft(a, n) for a in take(ix)])
            x = np.vstack([x, r.normal(0, 1, (U.D - len(x), n + q))]) if len(x) < U.D else x      # tables with few columns: the rest is noise, equal for everybody
            y = soft(v[ix], n)
            if y[:n].std() < 1e-3:
                continue
            X[i], Y[i] = x, r.permutation(y) if shuffle else y
            tags.append(t["name"])
            break
    w = U.World(("cross", *key), B, n, data=(X, Y))
    w.truth = tags
    return w


def headroom(key=0, count=64):
    """Is there anything to choose on real tables? Untrained judge, tuned thresholds and the privileged choice by independent rows, on tables of the training split."""
    bank, out = E.Bank("train"), {}
    arms = {**{f"loo {x}": U.loo(x) for x in (0.02, 0.05, 0.1, 0.2)}, "fit 1": U.fitted(1), "fit 2": U.fitted(2), "privileged": U.oracle()}
    for n in ROWS:
        for a, f in arms.items():
            w = table_world(bank, ("head", key, n), count, n, part=1)
            L = np.log(U.grow(w, f, 6))
            out[f"{a} {n}"] = {"gain": np.round(L[-1] - L[0], 4).tolist(), "start": np.round(L[0], 4).tolist(), "tables": w.truth}
        print(n, {a: round(float(np.mean(out[f"{a} {n}"]["gain"])), 3) for a in arms}, "start", round(float(np.mean(out[f"loo 0.02 {n}"]["start"])), 3), flush=True)
    M.save(f"crossing_headroom_{key}", {"key": key, "exam": out})


def honest(key=0, count=64):
    """The ceiling without optimism: chosen by one half of the independent rows, scored by the other half."""
    bank, out = E.Bank("train"), {}
    for n in ROWS:
        w = table_world(bank, ("head", key, n), count, n, part=1)
        h = n + U.NQ // 2
        X, Y = w.Z[:, :U.D], w.y
        fold = lambda a, k: np.concatenate([a[..., :n], a[..., h:] if k else a[..., n:h], a[..., h:] if k else a[..., n:h]], -1)
        a, b = [U.World(("half", k), count, n, data=(fold(X, k), fold(Y, k))) for k in (0, 1)]
        L, f = [np.log(b.loss())], U.oracle()
        for _ in range(6):
            P, C = a.candidates()
            Pb, Cb = b.candidates()
            if len(P) != len(Pb) or not (P == Pb).all():
                raise RuntimeError("the two halves offer different candidates")
            c = f(a, P, C)
            a.add(P, C, c), b.add(Pb, Cb, c)
            L.append(np.log(b.loss()))
        out[n] = {"gain": np.round(L[-1] - L[0], 4).tolist(), "curve": np.round((np.array(L) - L[0]).mean(1), 4).tolist()}
        print("honest", n, out[n]["curve"], "median", round(float(np.median(out[n]["gain"])), 3), flush=True)
    M.save(f"crossing_honest_{key}", {"key": key, "exam": out})


# ---- laws of physics as practice: quantities are positive, spread over about one decade, as they would be measured
def _laws():
    s, c, e, q = np.sin, np.cos, np.exp, np.sqrt
    return {"force": (2, lambda m, a: m * a), "kinetic": (2, lambda m, v: m * v * v), "fall": (3, lambda m, h, v: m * h + 0.5 * m * v * v), "power": (2, lambda V, R: V * V / R), "lens": (2, lambda a, b: a * b / (a + b)),
            "pendulum": (2, lambda l, g: q(l / g)), "gas": (3, lambda n, T, V: n * T / V), "coulomb": (3, lambda a, b, r: a * b / r ** 2), "range": (2, lambda v, t: v * v * s(2 * t)), "radiation": (2, lambda T, S_: T ** 4 - S_ ** 4),
            "doppler": (3, lambda f, v, u: f * (4 + v) / (4 - np.minimum(u, 3))), "drag": (3, lambda r, v, A: r * v * v * A), "capacitor": (2, lambda C, V: C * V * V), "orbit": (3, lambda m, v, r: m * v * v / r), "snell": (3, lambda a, n1, n2: np.clip(n1 / n2 * s(a), -1, 1)),
            "decay": (3, lambda N, l, t: N * e(-l * t)), "spring": (3, lambda k, x, l: k * np.maximum(x - l, 0)), "torque": (3, lambda r, F, t: r * F * s(t)), "charging": (3, lambda V, t, R: V * (1 - e(-t / R))), "wave": (3, lambda A, x, t: A * c(3 * (x - t))),
            "friction": (3, lambda F, m, N: np.where(F > m * N, F - m * N, 0)), "diode": (2, lambda V, T: np.minimum(e(V / T), 20)), "tension": (3, lambda a, b, t: q(a * a + b * b + 2 * a * b * c(t))), "terminal": (2, lambda m, k: q(m / k))}


def physics_world(key, B, n):
    L, X, Y = _laws(), np.zeros((B, U.D, n + U.NQ)), np.zeros((B, n + U.NQ))
    tags = []
    for i in range(B):
        r = S.rng("physics", *key, i)
        name = sorted(L)[int(r.integers(len(L)))]
        k, f = L[name]
        x = np.exp(r.normal(0, 0.6, (U.D, n + U.NQ))) if r.random() < 0.5 else r.uniform(0.2, 3, (U.D, n + U.NQ))
        who = r.permutation(U.D)[:k]
        y = f(*x[who])
        y = y + r.choice([0.05, 0.2, 0.5]) * (y[:n].std() + 1e-9) * r.normal(0, 1, len(y))
        X[i], Y[i] = np.stack([soft(a, n) for a in x]), soft(y, n)
        tags.append(name)
    w = U.World(("physics", *key), B, n, data=(X, Y))
    w.truth = tags
    return w


def source(arm, bank, B=8):
    def f(r, key):
        n = int(r.choice((24, 32, 48, 64, 96, 128)))
        a = {"mixed": ("tables", "invented", "physics"), "others": ("invented", "physics")}.get(arm, (arm,))
        a = a[int(r.integers(len(a)))]
        if a == "invented":
            return U.World(key, B, n, "practice")
        return physics_world(key, B, n) if a == "physics" else table_world(bank, key, B, n, shuffle=a == "shuffled")
    return f


def examine(net, bank, key, count=64, chooser=None):
    out = {}
    for n in ROWS:
        w = table_world(bank, ("exam", key, n), count, n)
        if chooser == "scrambled":                                                           # no experience at all: the permutation test of swm2.investigation.doubt
            start = np.log(w.loss())
            L = np.stack([start, start + Q.grow(w, [], Q.null(), 6, key=("cross", *np.atleast_1d(key), n), full=[])])
        else:
            L = np.log(U.grow(w, chooser or U.judged(net), 6))
        out[str(n)] = {"gain": np.round(L[-1] - L[0], 4).tolist(), "start": np.round(L[0], 4).tolist(), "tables": w.truth, "nodes": round(float((w.m - U.D).mean()), 2)}
    return out


brief = lambda e: {n: (round(float(np.mean(v["gain"])), 3), v["nodes"]) for n, v in e.items()}


def adequacy(arm="tables", seed=0, steps=1000, lr=1e-3, B=16, marks=(250, 500, 1000)):
    """Does the judge learn on real tables at all? One long run, examined on new rows of the training tables (development only)."""
    t0, bank, out = time.time(), E.Bank("train"), {}
    torch.manual_seed(seed)
    net = U.Judge()
    dev = lambda: {str(n): (lambda w: (lambda L: {"gain": np.round(L[-1] - L[0], 4).tolist(), "nodes": round(float((w.m - U.D).mean()), 2)})(np.log(U.grow(w, U.judged(net), 6))))(table_world(bank, ("dev", n), 64, n)) for n in ROWS}
    out[0] = dev()
    print("adequacy", arm, 0, brief(out[0]), flush=True)
    U.learn(net, steps, source(arm, bank, B), lr=lr, seed=seed, log=100)
    out[steps] = dev()
    held = examine(net, E.Bank("held"), "dev")
    base = examine(None, E.Bank("held"), "dev", chooser=U.loo(0.2))
    print("adequacy", arm, steps, brief(out[steps]), "held", brief(held), "loo 0.2", brief(base), round(time.time() - t0), "s", flush=True)
    M.save(f"crossing_adequacy_{arm}_{seed}", {"arm": arm, "seed": seed, "steps": steps, "lr": lr, "dev": out, "held": held, "loo": base})
    torch.save({"state": net.state_dict(), "cfg": net.cfg}, f"{M.ART}/crossing_adequacy_{arm}_{seed}.pt")


def composed(rank, stop):
    """The candidate that ``rank`` prefers, taken only if ``stop`` would go on: choosing and stopping from different experience."""
    def f(w, P, C):
        with torch.no_grad():
            d = U.describe(w, P, C, w.outcomes(P, C))
            b = torch.as_tensor(P[:, 0])
            s = rank(*d, b, w.B)[0].numpy().astype(float)
            s2, _, z = stop(*d, b, w.B)
        s2, z = s2.numpy().astype(float), z.numpy().astype(float)
        c, c2 = U.best(P, s, w.B, -np.inf), U.best(P, s2, w.B, -np.inf)
        return np.where((c2 >= 0) & (s2[c2] > z), c, -1)
    return f


FIRST = ("tables", "invented", "physics", "others", "shuffled", "misled")


def banks(seed, worlds, train):
    """Practice states of every domain, the same amount of each. "more tables" is a second, separate bank of the target domain; "others" is half invented and half physics."""
    B = {d: U.bank((d, seed), worlds, short=64, source=source(d if d != "more tables" else "tables", train)) for d in ("tables", "more tables", "invented", "physics", "shuffled")}
    h = len(B["invented"]) // 2
    B["others"] = B["invented"][:h] + B["physics"][:h]
    B["mixed"] = B["tables"][:h] + B["others"][:h // 2] + B["others"][h:h + h // 2]         # half target domain, half others, in one go
    return B


def run(seed=0, worlds=250, steps=1500, short=150, count=192, lr=1e-3, key=None):
    """First experience in one domain, then the same bank of tables for everybody: ``short`` and ``steps`` updates. Examined on held-out tables after each part.

    A  "none N"                only the tables of the second part
    B  "physics N", "invented N", "others N"    other domains first
    C  "mixed"                 both kinds at once, as many updates as A
    F  "tables N"              more tables first: the same computation as B
    E  "shuffled 0"            tables without meaning in the first part
    G  "none 0"                untrained
    "misled N"                 the states of "others" with the outcomes exchanged among the candidates of a problem: same domain, same amount, same distribution, false lessons"""
    t0, train, held, key = time.time(), E.Bank("train"), E.Bank("held"), 2000 + seed if key is None else key
    out, nets, meta = {}, {}, {}
    look = lambda name, net=None, **kw: out.__setitem__(name, examine(net, held, key, count, **kw))
    levels, tune = (0.02, 0.05, 0.1, 0.2, 0.4), {}
    for x in levels:
        v = []
        for n in ROWS:
            w = table_world(train, ("tune", seed, n), 128, n)
            L = np.log(U.grow(w, U.loo(x), 6))
            v.append(float((L[-1] - L[0]).mean()))
        tune[x] = float(np.mean(v))
    level = min(tune, key=tune.get)
    look("conventional", chooser=U.loo(level))
    look("privileged", chooser=U.oracle())
    look("scrambled", chooser="scrambled")
    B = banks(seed, worlds, train)
    print("banks", seed, {k: len(v) for k, v in B.items()}, round(time.time() - t0), "s", flush=True)
    for first in ("none", "mixed", *FIRST):
        torch.manual_seed(seed)                                                              # the same initial network everywhere
        net, t = U.Judge(), time.time()
        if first == "mixed":
            meta[first] = U.learn_bank(net, B["mixed"], steps, lr=lr, seed=("first", seed))
            look("mixed", net)
            continue
        if first != "none":
            meta[first] = U.learn_bank(net, B[{"tables": "more tables", "misled": "others"}.get(first, first)], steps, lr=lr, seed=("first", seed), wrong=first == "misled")
        look(f"{first} 0", net)
        nets[first] = copy.deepcopy(net)
        if first != "shuffled":
            for n in (short, steps)[:1 if first == "misled" else 2]:                                                         # two separate continuations of the same network
                m = copy.deepcopy(net)
                meta[f"{first} {n}"] = U.learn_bank(m, B["tables"], n, lr=lr, seed=("then", seed))
                look(f"{first} {n}", m)
        torch.save({"state": net.state_dict(), "cfg": net.cfg}, f"{M.ART}/crossing_{first}_{seed}.pt")
        print("crossing", seed, first, {k: brief(v) for k, v in out.items() if k.startswith(first)}, round(time.time() - t), "s", flush=True)
    for a in ("invented", "physics", "others"):                                              # the two abilities transplanted separately
        look(f"rank {a}, stop tables", chooser=composed(nets[a], nets["tables"]))
        look(f"rank tables, stop {a}", chooser=composed(nets["tables"], nets[a]))
    M.save(f"crossing_run_{seed}", {"seed": seed, "key": key, "steps": steps, "short": short, "worlds": worlds, "level": level, "tune": {str(k): round(v, 4) for k, v in tune.items()}, "learning": meta, "exam": out, "wall_s": round(time.time() - t0)})
    for a, e in out.items():
        print(a, brief(e), flush=True)


def careful(seed=0, worlds=250, steps=1500, short=150, count=192, lr=1e-3, bar=0.4):
    """Is first practice elsewhere more than the repair of a badly chosen default? (architecture challenger, V7; after the fact, descriptive.) The untrained judge of ``run`` accepts every
    promised gain above 0.02, while the best fixed threshold on training tables is 0.4. Here every judge starts at 0.4; same banks, same updates, same examination problems as ``run``."""
    t0, train, held, key, out = time.time(), E.Bank("train"), E.Bank("held"), 2000 + seed, {}
    B = banks(seed, worlds, train)
    for first in ("none", "others", "misled"):
        torch.manual_seed(seed)
        net = U.Judge(bar=bar)
        if first != "none":
            U.learn_bank(net, B["others"], steps, lr=lr, seed=("first", seed), wrong=first == "misled")
        out[f"{first} 0"] = examine(net, held, key, count)
        U.learn_bank(net, B["tables"], short, lr=lr, seed=("then", seed))
        out[f"{first} {short}"] = examine(net, held, key, count)
        print("careful", seed, first, {k: brief(v) for k, v in out.items() if k.startswith(first)}, round(time.time() - t0), "s", flush=True)
    M.save(f"crossing_careful_{seed}", {"seed": seed, "key": key, "bar": bar, "exam": out, "wall_s": round(time.time() - t0)})


def transplants(seed=0, count=192):
    """Which of the two abilities is worth something? Ranking by the untrained judge or by exact leave-one-out error, stopping as the judge of tables does, and the other way round: the
    baselines that the transplants of ``run`` lacked (independent review of 2026-12-27). Same problems as ``run``, networks loaded from there. Descriptive."""
    held, key, nets = E.Bank("held"), 2000 + seed, {}
    for a in ("none", "tables", "others"):
        z = torch.load(f"{M.ART}/crossing_{a}_{seed}.pt")
        nets[a] = U.Judge(**z["cfg"])
        nets[a].load_state_dict(z["state"])
        nets[a].eval()

    def by_loo(stop):
        def f(w, P, C):
            with torch.no_grad():
                s, _, z = stop(*U.describe(w, P, C, w.outcomes(P, C)), torch.as_tensor(P[:, 0]), w.B)
            s, z = s.numpy().astype(float), z.numpy().astype(float)
            c, c2 = U.best(P, w.promise(P, C), w.B, -np.inf), U.best(P, s, w.B, -np.inf)
            return np.where((c2 >= 0) & (s[c2] > z), c, -1)
        return f
    arms = {"rank tables, stop tables": composed(nets["tables"], nets["tables"]), "rank none, stop tables": composed(nets["none"], nets["tables"]), "rank others, stop tables": composed(nets["others"], nets["tables"]),
            "rank loo, stop tables": by_loo(nets["tables"]), "rank loo, stop others": by_loo(nets["others"]), "rank loo, stop none": by_loo(nets["none"])}
    out = {}
    for a, f in arms.items():
        out[a] = examine(None, held, key, count, chooser=f)
    M.save(f"crossing_transplants_{seed}", {"seed": seed, "key": key, "exam": out})
    if seed == 0:                                                                            # registered seeds are read by the tables only when the family is complete
        print("transplants", seed, {a: brief(v) for a, v in out.items()}, flush=True)
