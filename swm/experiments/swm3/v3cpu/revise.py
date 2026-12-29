"""Room of the revision test (results/swm3/v3cpu/DESIGN_REVISE.md): revise.py room practice|test GROUPS SALT OUT.jsonl  -> one row a group with the loss of every policy; revise.py lock PRACTICE.jsonl LOCK.json  (best cheap control and best diagnostic, chosen on practice groups only); revise.py read TEST.jsonl LOCK.json  (both applied unchanged, the same diagnostic rule also with crossed feedback; R000047/F94)
Packet V1 for the GPU worker: revise.py pack KEY GROUPS PUBLIC.npz REPLIES.npz PRIVATE.npz; revise.py own PUBLIC REPLIES LOCK ANSWERS.npz (locked pair on the packet); revise.py judge PUBLIC PRIVATE ANSWERS.npz

Policies are pairs of a purchase plan and a way to use the donor. The donor's model and the learner on few rows are the same everywhere: an even mixture of a forest and a kernel classifier."""
import hashlib
import itertools
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src")]

from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import pins, revise as RV                                                    # noqa: E402

PLANS = {"0": 0, "1": 1, "2": 2, "4": 4, "6": 6}


def fit(X, y, k, seed=0, trees=150, w=None):
    """-> function of rows: probabilities over k classes; even odds are mixed in, more of them the fewer the rows"""
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.gaussian_process.kernels import RBF
    have = np.unique(y)
    if len(have) < 2:
        base = (np.bincount(y, minlength=k) + 1) / (len(y) + k)
        return lambda Z: np.repeat(base[None], len(Z), 0)
    m = ExtraTreesClassifier(trees, min_samples_leaf=1 if len(y) > 60 else 2, max_features=None if len(y) > 60 else "sqrt", random_state=seed, n_jobs=1).fit(X, y, sample_weight=w)
    s, Y, d = np.ones(len(y)) if w is None else w, np.eye(k)[y] - 1 / k, X.shape[1]
    K = RBF(np.sqrt(d) * .8)
    A = np.linalg.solve(K(X) + np.diag(.1 / s), Y)

    def f(Z):
        p = np.zeros((len(Z), k))
        p[:, have] = m.predict_proba(Z)
        q = np.exp(4 * (K(Z, X) @ A))
        p = .5 * p + .5 * q / q.sum(1, keepdims=True)
        e = 1 / (1 + len(y) / 8)
        return (1 - e) * p + e / k
    return f


_CACHE = {}


def fitted(X, y, k, **q):
    """``fit``, once for the same rows and labels"""
    key = (X.shape, hashlib.sha256(np.ascontiguousarray(X).tobytes() + np.asarray(y, int).tobytes()).hexdigest(), k)
    if key not in _CACHE:
        _CACHE[key] = fit(X, y, k, **q)
    return _CACHE[key]


def relations(k):
    return [np.array(p) for p in itertools.permutations(range(k))]


class Known:
    """What everybody knows of the donor: its rows and a model of its law (fitted once a group)"""

    def __init__(self, pub):
        self.pub, self.k = pub, int(pub["k"])
        self.X = RV.inputs(pub["seed"], pub["d"], RV.DONOR + 2048)
        self.law = fit(self.X[:RV.DONOR], pub["donor_y"], self.k)
        self.P = self.law(self.X)                                                            # its forecasts on all rows
        f = pub["first"]
        away = [np.linalg.norm(self.X[l].mean(0) - self.X[f].mean(0)) for l in pub["lots"]]
        self.far = int(np.argmax(away))                                                      # the lot that lies farther from the rows already seen: visible to everybody


def use(way, D, at, y, rows, far, told=None):
    """Probabilities of the questions ``at`` after the rows ``rows`` with labels ``y`` (the first eight among them). ``far`` [rows]: bought outside"""
    X, k, P = D.X, D.k, D.P
    if way == "retain":
        return fitted(np.r_[X[:RV.DONOR], X[rows]], np.r_[D.pub["donor_y"], y].astype(int), k)(X[at])
    alone = fitted(X[rows], y, k)
    if way == "discard":
        return alone(X[at])
    if way == "stack":
        return fitted(np.c_[X[rows], 3 * P[rows]], y, k)(np.c_[X[at], 3 * P[at]])
    if way in ("gate", "local gate"):                                                        # whoever forecast the bought rows better, the few-row learner always from the rows before; local: only outside, inside always the donor
        a, b = 0.0, 0.0
        for i in range(RV.FIRST, len(rows), RV.LOT):
            j = np.arange(i, min(i + RV.LOT, len(rows)))
            j = j[far[j]] if way == "local gate" else j
            if len(j):
                a, b = a + np.log(P[rows[j], y[j]]).sum(), b + np.log(fitted(X[rows[:i]], y[:i], k)(X[rows[j]])[np.arange(len(j)), y[j]]).sum()
        new = P[at] if a >= b else alone(X[at])
        return new if way == "gate" else np.where(outside(D, at)[:, None], new, P[at])
    # the diagnostic: inside the donor's law, outside a mixture of all renamings of its classes and of no relation at all
    names = relations(k)
    q, side = P[at], outside(D, at)
    if way == "told":
        new = alone(X[at]) if told == "other" else q if told == "holds" else None
        names = [np.array(r) for r in names if (r != np.arange(k)).any() or told == "holds"] if new is None else names
        if new is not None:
            return np.where(side[:, None], new, q)
    e = [np.log(P[rows[far]][:, r][np.arange(far.sum()), y[far]]).sum() for r in names]      # class c is what the donor calls r[c]
    prior = np.log([.4 if (r == np.arange(k)).all() else .3 / max(len(names) - 1, 1) for r in names] + ([.3] if way != "told" else []))
    if way != "told":
        c = 0.0
        for i in range(RV.FIRST, len(rows), RV.LOT):
            j = np.arange(i, min(i + RV.LOT, len(rows)))
            j = j[far[j]]
            if len(j):
                c += np.log(fitted(X[rows[:i]], y[:i], k)(X[rows[j]])[np.arange(len(j)), y[j]]).sum()
        e.append(c)
    w = np.exp((s := prior + np.array(e)) - s.max())
    w /= w.sum()
    new = sum(v * q[:, r] for v, r in zip(w, names)) + (w[-1] * alone(X[at]) if way != "told" else 0)
    return np.where(side[:, None], new, q)


def outside(D, at):
    """Which questions lie where the bought rows lie: the one column whose sign separates the lots best (found from the inputs of both lots, open to everybody)"""
    a, b = D.X[D.pub["lots"][1 - D.far]], D.X[D.pub["lots"][D.far]]
    f = D.X[D.pub["first"]]
    c = int(np.argmax([max(((a[:, j] < 0).mean() + (f[:, j] < 0).mean() + (b[:, j] > 0).mean()), ((a[:, j] > 0).mean() + (f[:, j] > 0).mean() + (b[:, j] < 0).mean())) for j in range(D.X.shape[1])]))
    s = np.sign(b[:, c].mean())
    return D.X[at][:, c] * s > 0


WAYS = {"retain": "retain", "discard": "discard", "gate": "gate", "local gate": "local gate", "stack": "stack", "mixture": "diagnostic"}


def group(key, fams):
    """Every policy at every recipient -> loss, lots bought; for the diagnostic and both gates also the loss when feedback is crossed, the lots bought then, and how many of the replies were other ones"""
    _CACHE.clear()
    pub, host, prv = RV.group(key, fams)
    D, k, out = Known(pub), int(pub["k"]), {}
    H, X = RV.Host(host), RV.Host(host, RV.crossed(prv["kind"]))
    for i in range(4):
        kind, at, yq, r = RV.KINDS[prv["kind"][i]], pub["asked"][i], prv["yq"][i], {}
        got = [{l: np.concatenate([h.buy(i, l) for _ in range(RV.LOTS)]) for l in (D.far, 1 - D.far)} for h in (H, X)]

        def state(n, m, x):
            rows = np.r_[pub["first"], pub["lots"][D.far][:n * RV.LOT], pub["lots"][1 - D.far][:m * RV.LOT]]
            y = np.r_[pub["first_y"], got[x][D.far][:n * RV.LOT], got[x][1 - D.far][:m * RV.LOT]].astype(int)
            return y, rows, np.r_[np.zeros(RV.FIRST, bool), np.ones(n * RV.LOT, bool), np.zeros(m * RV.LOT, bool)]

        def say(way, n, m=0, x=0):
            return RV.loss(use(way, D, at, *state(n, m, x), told="reversed" if kind == "no value" else kind), yq)

        def first(x):                                                                        # one lot, then as it says: stop if the donor's law forecast it better than even odds, else three more; none where no question lies outside (seen from the inputs)
            if outside(D, at).mean() < .1:
                return 0
            return 1 if np.log(D.P[pub["lots"][D.far][:RV.LOT], got[x][D.far][:RV.LOT].astype(int)]).mean() > -np.log(k) else 4
        for w, name in WAYS.items():
            plans = {**{p: (n, 0) for p, n in PLANS.items()}, "placebo 4": (0, 4), "as the first lot says": None}
            for p, nm in plans.items():
                n, m = nm or (first(0), 0)
                v = [say(w, n, m), n + m]
                if w in ("mixture", "gate", "local gate"):
                    a, b = nm or (first(1), 0)
                    v += [say(w, a, b, 1), a + b, int((got[0][D.far][:a * RV.LOT] != got[1][D.far][:a * RV.LOT]).sum())]
                r[f"{name} {p}"] = v
        r["told 4"], r["told 6"] = [say("told", 4), 4], [say("told", 6), 6]
        out[kind] = r
    return dict(key=repr(key), k=k, d=int(pub["d"]), far_is_telling=bool(D.far == prv["telling"]), policies=out)


def room(part, n, salt, f):
    fams = {"practice": E.TRAIN_FAM, "test": E.HELD_FAM}[part]
    with open(f, "a") as h:
        for i in range(int(n)):
            h.write(json.dumps(group((part, int(salt), i), fams)) + "\n")
            h.flush()


def table(f):
    R = [json.loads(l) for l in open(f)]
    A = list(R[0]["policies"]["holds"])
    L, N = ({a: np.array([[r["policies"][k][a][j] for k in RV.KINDS] for r in R], float) for a in A} for j in (0, 1))
    return R, A, L, N, {a: L[a] + RV.PRICE * N[a] for a in A}


def lock(f):
    """Chosen on practice groups: the cheap control and the diagnostic with the lowest loss plus price"""
    R, A, L, N, net = table(f)
    best = lambda ok: min((a for a in A if ok(a)), key=lambda a: net[a].mean())
    return {"cheap": best(lambda a: not a.startswith(("diagnostic", "told"))), "diagnostic": best(lambda a: a.startswith("diagnostic")), "practice groups": len(R), "practice sha256": hashlib.sha256(open(f, "rb").read()).hexdigest(),
            "practice loss with price": {a: round(float(net[a].mean()), 4) for a in sorted(A, key=lambda a: net[a].mean())}}


def read(f, locked):
    """The locked pair on other groups; nothing is chosen here"""
    K = json.load(open(locked)) if isinstance(locked, str) else locked
    R, A, L, N, net = table(f)
    b, g = K["cheap"], K["diagnostic"]
    L, N = dict(L), dict(N)
    for a in {g} | {a for a in (b,) if len(R[0]["policies"]["holds"][a]) > 2}:
        L[f"{a}, crossed"], N[f"{a}, crossed"] = (np.array([[r["policies"][k][a][j] for k in RV.KINDS] for r in R], float) for j in (2, 3))
    other = np.array([[r["policies"][k][g][4] for k in RV.KINDS] for r in R], float)
    c = lambda x, y: RV.compare(L, N, x, y)
    o = {"groups": len(R), "locked": {"cheap": b, "diagnostic": g}, "telling lot recognised": float(np.mean([r["far_is_telling"] for r in R])),
         "loss with price": {a: [round(float(net[a].mean()), 4), *np.round(net[a].mean(0), 4).tolist()] for a in sorted(A, key=lambda a: net[a].mean())},
         "diagnostic over cheap": c(g, b), "diagnostic over itself with crossed feedback": c(g, f"{g}, crossed"), "crossed diagnostic over cheap": c(f"{g}, crossed", b),
         "lots bought by kind": {"diagnostic": N[g].mean(0).round(2).tolist(), "crossed": N[f"{g}, crossed"].mean(0).round(2).tolist()}, "replies that were other ones, by kind": other.mean(0).round(2).tolist(),
         "retain over discard, 4 lots": c("retain 4", "discard 4")}
    d, z = o["diagnostic over cheap"], o["retain over discard, 4 lots"]
    o["room"] = {"at least a tenth better, lower bound above zero": bool(d["relative"] >= .1 and d["all"][1] > 0), "retaining helps on holds and hurts on reversed, .05 each": bool(z["holds"][0] >= .05 and z["reversed"][0] <= -.05),
                 "listening is needed (lead over cheap gone when the same rule hears another recipient)": bool(N[g].sum() > 0 and o["diagnostic over itself with crossed feedback"]["all"][1] > 0 and o["crossed diagnostic over cheap"]["all"][1] <= 0)}
    return o


def digest(d):
    h = hashlib.sha256()
    for q in sorted(d):
        h.update(q.encode() + str(d[q].dtype).encode() + str(d[q].shape).encode() + np.ascontiguousarray(d[q]).tobytes())
    return h.hexdigest()


def pack(key, n, public, replies, private, kinds="changed laws"):
    secret = open(key, "rb").read()
    P = RV.pack(secret, n, E.HELD_FAM, RV.INPUTS if kinds == "changed inputs" else RV.KINDS)
    for f, d in zip((public, replies, private), P):
        np.savez_compressed(f, **d)
    return {"groups": int(n), "public_digest": digest(P[0]), "replies_digest": digest(P[1]), "private_digest": digest(P[2]), "key_sha256": hashlib.sha256(secret).hexdigest()}


def own(public, replies, locked, answers):
    """The locked cheap control and the locked exact mixture, playing the packet through the host like anybody else; the mixture also with crossed replies"""
    K, pub, rep = json.load(open(locked)), dict(np.load(public)), dict(np.load(replies))
    arms, G = ["cheap", "mixture", "mixture, crossed"], len(pub["seed"])
    lp, lots = np.full((3, G, 4, RV.ASKED, 4), -np.inf, np.float32), np.zeros((3, G, 4, 2), np.uint8)
    way = {v: w for w, v in WAYS.items()}
    for g in range(G):
        _CACHE.clear()
        D = Known({q: pub[q][g] for q in pub})
        for a, (rule, table_) in enumerate(((K["cheap"], "replies"), (K["diagnostic"], "replies"), (K["diagnostic"], "crossed"))):
            H, name = RV.Host(rep[table_][g]), next(n for n in sorted(way, key=len, reverse=True) if rule.startswith(n + " "))
            plan = rule[len(name) + 1:]
            for i in range(4):
                at, rows, y = D.pub["asked"][i], [D.pub["first"]], [D.pub["first_y"]]

                def buy(n):
                    for _ in range(n):
                        c = H.bought[i, D.far]
                        y.append(H.buy(i, D.far))
                        rows.append(D.pub["lots"][D.far][c * RV.LOT:(c + 1) * RV.LOT])
                if plan == "as the first lot says":
                    if outside(D, at).mean() >= .1:
                        buy(1)
                        if np.log(D.P[rows[1], y[1].astype(int)]).mean() <= -np.log(D.k):
                            buy(3)
                else:
                    buy(int(plan))
                r = np.concatenate(rows)
                p = np.clip(use(way[name], D, at, np.concatenate(y).astype(int), r, np.arange(len(r)) >= RV.FIRST), 1e-6, None)
                lp[a, g, i, :, :D.k] = np.log(p / p.sum(1, keepdims=True))
            lots[a, g] = H.bought
    np.savez_compressed(answers, logp=lp, lots=lots, arms=np.array(arms))


def judge(public, private, answers, *more):
    kinds, more = (RV.INPUTS, more[1:]) if more[:1] == ("changed inputs",) else (RV.KINDS, more)
    pub, prv, A = dict(np.load(public)), dict(np.load(private)), [dict(np.load(f)) for f in (answers, *more)]
    arms = [str(a) for z in A for a in z["arms"]]
    return {"public_digest": digest(pub), "answers_sha256": [hashlib.sha256(open(f, "rb").read()).hexdigest() for f in (answers, *more)],
            "result": RV.judged(pub, prv, np.concatenate([z["logp"] for z in A]), np.concatenate([z["lots"] for z in A]), arms, [a for a in arms if a in ("cheap", "mixture", "cheap, mine", "inference, mine") or a.endswith("late crossed") or a in ("deaf late", "full late, none", "full late, six telling", "deaf late, six telling, with inference")], kinds)}


if __name__ == "__main__":
    receipt = pins.preflight()
    if sys.argv[1] == "room":
        room(*sys.argv[2:6])
    elif sys.argv[1] == "lock":
        with open(sys.argv[3], "x") as h:
            json.dump({"locked_with": receipt, **lock(sys.argv[2])}, h, indent=1)
    elif sys.argv[1] == "own":
        own(*sys.argv[2:6])
    else:
        print(json.dumps({"read_with": receipt, **{"read": read, "pack": pack, "judge": judge}[sys.argv[1]](*sys.argv[2:])}, indent=1))
