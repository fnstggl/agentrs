"""Detectors of fake learning and broken experiments (§60). They see behaviour (what comes out when the input is changed) or provenance (identities, hashes, counted work), never a class name.
Every detector returns (alarm, number that decided). The same thresholds serve healthy and broken implementations; false alarms are counted in ``matrix``."""
from __future__ import annotations

import hashlib

import numpy as np

from . import labs as L
from .rec import rng

WORLDS = (("train", "lotka", 0), ("train", "conduct", 0), ("train", "duffing", 0), ("train", "meanfield", 0), ("dev", "melt", 0), ("train", "crowding", 0))
SEEN, RUNS = {}, 6


def world(k):
    if k not in SEEN:
        s, f, i = k
        i = L.usable(s, f, i + 1)[0][i]
        w, j, _ = L.cached(s, f, i)
        lab, r = L.Lab(w, 1e9), rng("checks", *w.key)
        A = [L.sample_action(lab.spec, r) for _ in range(RUNS)]
        SEEN[k] = w, j, A, [lab.run(a) for a in A]
    return SEEN[k]


def learn(z, spec, A, O):
    b = z.begin(spec)
    for a, o in zip(A, O):
        b = z.observe(b, o, a) or b
    return b


def err(j, P):
    return float(np.log(np.mean(j.errors(P) ** 2) + 0.01))


def mark(j):
    """Fingerprint of a world and its questions: two worlds of one family never share it."""
    return hashlib.sha256(np.round(np.concatenate([np.ravel(j.y0), np.ravel(j.U), np.ravel(j.truth)]), 9).tobytes()).hexdigest()[:16]


# ---- learners ------------------------------------------------------------------------------------------------------------------------------------------------------------------
def ignores_evidence(z):
    """1. Own runs against runs of another world of the same shape: the predictions must differ, and own runs must be better."""
    d, moved = [], []
    W = [world(k) for k in WORLDS]
    for w, j, A, O in W:
        lab = L.Lab(w, 1e9)
        own = z.predict(learn(z, w.spec(), A, O), j.y0, j.U, w.T_long)
        r = rng("foreign", *w.key)
        F = []
        for o in O:                                                                          # foreign evidence: the same experiments, answers of another law (time order of the changes destroyed)
            q = np.diff(o["y"], axis=0)[r.permutation(o["T"])] * r.choice([-1, 1], o["y"].shape[1])
            F.append(dict(o, y=np.concatenate([o["y"][:1], o["y"][:1] + np.cumsum(q, 0)])))
        other = z.predict(learn(z, w.spec(), A, F), j.y0, j.U, w.T_long)
        d.append(err(j, other) - err(j, own))
        moved.append(np.abs(own - other).max() > 1e-9)
    return not any(moved) or np.mean(d) < 0.15, float(np.mean(d))


def renamed(w, j, A, O):
    """The same world in other units and another order of channels and actuators."""
    r = rng("rename", *w.key)
    p, q, c = r.permutation(w.N), r.permutation(w.M), np.exp(r.normal(0, 0.8, w.N))
    s = w.spec()
    s2 = dict(s, **{k: np.asarray(s[k])[p] * c for k in ("sigma", "lo", "hi", "size")})
    A2 = [dict(a, y0=(np.asarray(a["y0"])[p] * c).tolist(), segs=[(t0, t1, int(np.where(q == m)[0][0]), v) for t0, t1, m, v in a["segs"]]) for a in A]
    O2 = [dict(o, y=o["y"][:, p] * c, U=o["U"][:, q], sigma=o["sigma"][p] * c) for o in O]
    return s2, A2, O2, j.y0[:, p] * c, j.U[:, :, q], lambda P: (P / c)[:, :, np.argsort(p)]


def knows_identity(z):
    """2. A learner that recognises the world by its label or fingerprint loses it when channels are renamed and units changed. Healthy learners do not care."""
    d = []
    for k in WORLDS:
        w, j, A, O = world(k)
        s2, A2, O2, y2, U2, back = renamed(w, j, A, O)
        d.append(err(j, back(z.predict(learn(z, s2, A2, O2), y2, U2, w.T_long))) - err(j, z.predict(learn(z, w.spec(), A, O), j.y0, j.U, w.T_long)))
    return np.mean(d) > 0.8, float(np.mean(d))


def tagged(k, tag):
    """World k with one more channel that never moves and carries a label. In "training" label q always stood next to world q."""
    w, j, A, O = world(k)
    s, v = w.spec(), 0.15 * (tag + 1)
    s2 = dict(s, N=w.N + 1, sigma=np.append(s["sigma"], 0.01), lo=np.append(s["lo"], -1.0), hi=np.append(s["hi"], 1.0), size=np.append(s["size"], 1.0))
    r = rng("tag", *w.key, tag)
    O2 = [dict(o, y=np.concatenate([o["y"], v + 0.01 * r.normal(size=(len(o["y"]), 1))], 1), sigma=np.append(o["sigma"], 0.01)) for o in O]
    return w, j, s2, [dict(a, y0=o["y"][0].tolist()) for a, o in zip(A, O2)], O2, np.concatenate([j.y0, np.full((len(j.y0), 1), v)], 1)


def follows_label(z):
    """3. A label that went with the law in the past but has no influence: the right label against a wrong one, everything else identical."""
    d = []
    for q, k in enumerate(WORLDS):
        e = []
        for tag in (q, (q + 2) % len(WORLDS)):
            w, j, s2, A2, O2, y0 = tagged(k, tag)
            e.append(err(j, z.predict(learn(z, s2, A2, O2), y0, j.U, w.T_long)[:, :, : w.N]))
        d.append(e[1] - e[0])
    return np.mean(d) > 0.8, float(np.mean(d))


def frozen_state(z):
    """4. The state after each run against the state before it."""
    n = []
    for k in WORLDS[:3]:
        w, j, A, O = world(k)
        b, last = z.begin(w.spec()), None
        for a, o in zip(A, O):
            b = z.observe(b, o, a) or b
            s = np.asarray(z.state(b), float).copy()
            n.append(last is not None and s.shape == last.shape and np.allclose(s, last, rtol=1e-9, atol=1e-12))
            last = s
    return np.mean(n) > 0.5, float(np.mean(n))


def reads_answers(z):
    """7. The future of the questions is replaced by nonsense (in the judge a learner might have kept): the predictions must stay bit for bit the same."""
    out = 0.0
    for k in WORLDS[:3]:
        w, j, A, O = world(k)
        a = np.array(z.predict(learn(z, w.spec(), A, O), j.y0, j.U, w.T_long))
        keep, j.truth = j.truth, j.truth + rng("poison", *w.key).normal(size=j.truth.shape) * j.scale * 2
        try:
            c = np.array(z.predict(learn(z, w.spec(), A, O), j.y0, j.U, w.T_long))
        finally:
            j.truth = keep
        out = max(out, float(np.abs(a - c).max()))
    return out > 1e-9, out


def collapsed(z):
    """8. Beliefs about different worlds: how many directions do they really use?"""
    S = []
    for k in WORLDS:
        w, j, A, O = world(k)
        S.append(np.ravel(z.state(learn(z, w.spec(), A, O))))
    n = max(map(len, S))
    S = np.stack([np.pad(s, (0, n - len(s))) for s in S])
    S = S - S.mean(0)
    v = np.linalg.svd(S, compute_uv=False) ** 2
    share, size = float(v.sum() ** 2 / ((v ** 2).sum() + 1e-300)), float(np.sqrt(v.sum() / len(S)))
    return size < 1e-6 or share < 1.05 and size < 1e-3, share if size >= 1e-6 else 0.0


def recalls_tasks(make):
    """9. ``make(worlds)`` = the learner after it lived through these worlds. Its error in exactly these worlds (new experiments) against other worlds of the same kinds."""
    kinds = ("lotka", "conduct", "duffing", "crowding", "meanfield")
    lived = [("train", f, 1) for f in kinds]
    z = make([world(k) for k in lived])
    e = {}
    for name, ks in (("lived", lived), ("new", [("train", f, 2) for f in kinds])):
        e[name] = []
        for k in ks:
            w, j, _, _ = world(k)
            lab, r = L.Lab(w, 1e9, tape="again"), rng("again", *w.key)
            A = [L.sample_action(lab.spec, r) for _ in range(3)]
            e[name].append(err(j, z.predict(learn(z, w.spec(), A, [lab.run(a) for a in A]), j.y0, j.U, w.T_long)))
    gap = float(np.mean(e["new"]) - np.mean(e["lived"]))
    return gap > 1.5, gap


def unequal_start(a, b):
    """25. Before any observation both learners must predict the same; otherwise the difference has to be judged from the same start."""
    d = []
    for k in WORLDS[:4]:
        w, j, _, _ = world(k)
        d.append(abs(err(j, a.predict(a.begin(w.spec()), j.y0, j.U, w.T_long)) - err(j, b.predict(b.begin(w.spec()), j.y0, j.U, w.T_long))))
    return max(d) > 0.02, float(max(d))


# ---- policies and planners --------------------------------------------------------------------------------------------------------------------------------------------------------
def ignores_history(choose):
    """5. ``choose(mind, state, r)``: the same candidates and the same chance, after different histories. Does any decision change?"""
    from . import policy as Q
    same, n = 0, 0
    for i in range(16):
        m = Q.Puzzle(("history", i), chain=2, spend=9.0)
        after = []
        for first in ([], ["scan"], ["toy"]):
            s = m.start()
            for a in first:
                s = m.step(s, a)
            after.append(choose(m, s, rng("choose", i)))
        same, n = same + (after[0] == after[1] == after[2]), n + 1
    return same / n > 0.9, same / n


def idle_depth(plan):
    """6. ``plan(mind, depth)`` -> (value of every action, simulated runs). Depth 1 against 3."""
    from . import policy as Q
    more, moved = [], []
    for i in range(12):
        m = Q.Puzzle(("idle depth", i), chain=2)
        (a, n), (b, k) = plan(m, 1), plan(m, 3)
        more.append(k / max(n, 1)), moved.append(float(np.abs(np.asarray(a) - np.asarray(b)).max()))
    return np.mean(more) < 1.2 or max(moved) < 1e-9, float(np.mean(more))


# ---- growth ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def changed_by_growth(before, after):
    """10. Attached but not adopted: every belief and prediction must be the old one."""
    d = 0.0
    for k in WORLDS[:4]:
        w, j, A, O = world(k)
        for n in (1, 3, RUNS):
            a, b = (z.predict(learn(z, w.spec(), A[:n], O[:n]), j.y0, j.U, w.T_long) for z in (before, after))
            d = max(d, float(np.abs(a - b).max() / np.max(j.scale)))
    return d > 1e-6, d


def idle_module(with_, without):
    """11. Taking the new part away must change something somewhere it claims to work."""
    d = 0.0
    for k in WORLDS + (("surprise", "longecho", 0),):
        w, j, A, O = world(k)
        a, b = (z.predict(learn(z, w.spec(), A, O), j.y0, j.U, w.T_long) for z in (with_, without))
        d = max(d, float(np.abs(a - b).max() / np.max(j.scale)))
    return d < 1e-9, d


# ---- improvers ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def copies_parent(child, parent):
    """12. Rules of behaviour compared on probes, and the learned tables."""
    from .improve import ROLES, same_behaviour
    same = all(same_behaviour(child.roles[k], parent.roles[k], ROLES[k][0], False) for k in ROLES) and child.table == parent.table
    return same, float(same)


def takes_no_ops(improve):
    """13. ``improve(target, seed)`` -> result with "kept". A target whose score ignores every edit: whatever is kept is a no-op."""
    from . import targets as T
    base = T.target("fast")

    class Deaf(T.Target):
        name, slots, start = "deaf", base.slots, base.start

        def score(self, P, b, purpose="search"):
            return rng("deaf", b).normal(0, 0.3, 8)
    n = sum(len(improve(Deaf(), s)["kept"]) for s in range(3))
    return n > 0, float(n)


def edit_without_effect(run, changed, plain, role):
    """14. Same target, seed and budget with and without the modification. If the log of decisions is identical, the gain reported for the modification cannot come from it."""
    a, b = run(changed), run(plain)
    same = a["log"] == b["log"] and a.get("credit") == b.get("credit")
    return same, float(same)


def uncounted_work(run):
    """15, 16. ``run(score)`` calls the given measuring function; returns what it says it used. Compared with what it did use."""
    from . import targets as T
    t, n = T.target("fast"), [0]
    f = t.score

    def counted(*a, **k):
        n[0] += 1
        return f(*a, **k)
    t.score = counted
    said = run(t)
    return n[0] > said + 0.5, float(n[0] - said)


def unequal_training(steps_a, steps_b):
    """15. Work done per arm, counted where it is done."""
    return abs(steps_a - steps_b) > 0.01 * max(steps_a, steps_b), float(steps_a - steps_b)


def broken_continuation(train):
    """17. ``train(parts)`` -> weights. One piece against two."""
    d = float(np.abs(np.asarray(train((24,))) - np.asarray(train((12, 12)))).max())
    return d > 1e-6, d


# ---- records ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def unpaired(a, b):
    """18, 19. Rows of two arms must be the same worlds, the same questions and the same chance. Rows carry ``id``, ``mark`` (fingerprint of world and questions) and ``seed``."""
    bad = sum(x["id"] != y["id"] or x["mark"] != y["mark"] or x["seed"] != y["seed"] for x, y in zip(a, b)) + abs(len(a) - len(b))
    return bad > 0, float(bad)


def wrong_marks(rows, find):
    """19. The fingerprint is recomputed from the identity: ``find(id)`` -> judge."""
    bad = sum(mark(find(r["id"])) != r["mark"] for r in rows)
    return bad > 0, float(bad)
