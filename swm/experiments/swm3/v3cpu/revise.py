"""Room of the revision test (results/swm3/v3cpu/DESIGN_REVISE.md): revise.py room practice|test GROUPS SALT OUT.jsonl  -> one row a group with the loss of every policy; revise.py read OUT.jsonl

Policies are pairs of a purchase plan and a way to use the donor. The donor's model and the learner on few rows are the same everywhere: an even mixture of a forest and a kernel classifier."""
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
        w = np.r_[np.ones(RV.DONOR), np.full(len(rows), 1.0)]
        return fit(np.r_[X[:RV.DONOR], X[rows]], np.r_[D.pub["donor_y"], y].astype(int), k, w=w)(X[at])
    alone = fit(X[rows], y, k)
    if way == "discard":
        return alone(X[at])
    if way == "stack":
        return fit(np.c_[X[rows], 3 * P[rows]], y, k)(np.c_[X[at], 3 * P[at]])
    if way == "gate":                                                                        # whoever forecast the bought rows better, the few-row learner always from the rows before
        a, b = 0.0, 0.0
        for i in range(RV.FIRST, len(rows), RV.LOT):
            j = slice(i, i + RV.LOT)
            a, b = a + np.log(P[rows[j], y[j]]).sum(), b + np.log(fit(X[rows[:i]], y[:i], k)(X[rows[j]])[np.arange(len(y[j])), y[j]]).sum()
        return P[at] if a >= b else alone(X[at])
    # the diagnostic: inside the donor's law, outside a mixture of all renamings of its classes and of no relation at all
    names = relations(k)
    q, side = P[at], outside(D, at, rows, far)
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
                c += np.log(fit(X[rows[:i]], y[:i], k)(X[rows[j]])[np.arange(len(j)), y[j]]).sum()
        e.append(c)
    w = np.exp((s := prior + np.array(e)) - s.max())
    w /= w.sum()
    new = sum(v * q[:, r] for v, r in zip(w, names)) + (w[-1] * alone(X[at]) if way != "told" else 0)
    return np.where(side[:, None], new, q)


def outside(D, at, rows, far):
    """Which questions lie where the bought rows lie: the one column whose sign separates the lots best (found from the inputs of both lots, open to everybody)"""
    a, b = D.X[D.pub["lots"][1 - D.far]], D.X[D.pub["lots"][D.far]]
    f = D.X[D.pub["first"]]
    c = int(np.argmax([max(((a[:, j] < 0).mean() + (f[:, j] < 0).mean() + (b[:, j] > 0).mean()), ((a[:, j] > 0).mean() + (f[:, j] > 0).mean() + (b[:, j] < 0).mean())) for j in range(D.X.shape[1])]))
    s = np.sign(b[:, c].mean())
    return D.X[at][:, c] * s > 0


def group(key, fams):
    pub, host, prv = RV.group(key, fams)
    D, k, out = Known(pub), int(pub["k"]), {}
    for crossed in (False, True):
        H = RV.Host(host, crossed)
        for i in range(4):
            kind, at, yq = RV.KINDS[prv["kind"][i]], pub["asked"][i], prv["yq"][i]
            got = {l: np.concatenate([H.buy(i, l) for _ in range(RV.LOTS)]) for l in (D.far, 1 - D.far)}

            def state(n, m=0):
                r = np.r_[pub["first"], pub["lots"][D.far][:n * RV.LOT], pub["lots"][1 - D.far][:m * RV.LOT]]
                y = np.r_[pub["first_y"], got[D.far][:n * RV.LOT], got[1 - D.far][:m * RV.LOT]].astype(int)
                return r, y, np.r_[np.zeros(RV.FIRST, bool), np.ones(n * RV.LOT, bool), np.zeros(m * RV.LOT, bool)]
            say = lambda way, n, m=0: RV.loss(use(way, D, at, *(lambda s: (s[1], s[0], s[2]))(state(n, m)), told=kind if kind != "no value" else "reversed"), yq)
            r = out.setdefault(kind, {})
            if crossed:
                for n in (1, 2, 4):
                    r[f"diagnostic {n}, crossed"] = [say("mixture", n), n]
                continue
            for w in ("retain", "discard", "gate", "stack", "mixture"):
                for p, n in PLANS.items():
                    r[f"{'diagnostic' if w == 'mixture' else w} {p}"] = [say(w, n), n]
                r[f"{'diagnostic' if w == 'mixture' else w} placebo 4"] = [say(w, 0, 4), 4]
            r["told 1"], r["told 4"], r["told 6"] = [say("told", 1), 1], [say("told", 4), 4], [say("told", 6), 6]
            seen = float(np.log(D.P[pub["lots"][D.far][:RV.LOT], got[D.far][:RV.LOT].astype(int)]).mean())      # one lot, then as it says: stop if the donor's law forecast it better than even odds, else three more
            need = RV.PRICE and (outside(D, at, None, None).mean() > .1)                     # nobody asks there: buying is of no use, and that can be seen from the inputs of the questions
            n = 0 if not need else 1 if seen > -np.log(k) else 4
            for w in ("discard", "gate", "stack", "mixture"):
                r[f"{'diagnostic' if w == 'mixture' else w}, as the first lot says"] = r[f"{'diagnostic' if w == 'mixture' else w} {n}"]
    return dict(key=repr(key), k=k, d=int(pub["d"]), far_is_telling=bool(D.far == prv["telling"]), policies=out)


def room(part, n, salt, f):
    fams = {"practice": E.TRAIN_FAM, "test": E.HELD_FAM}[part]
    with open(f, "a") as h:
        for i in range(int(n)):
            h.write(json.dumps(group((part, int(salt), i), fams)) + "\n")
            h.flush()


def read(f, best=None):
    R = [json.loads(l) for l in open(f)]
    A = list(R[0]["policies"]["holds"])
    L, N = ({a: np.array([[r["policies"][k][a][j] for k in RV.KINDS] for r in R], float) for a in A} for j in (0, 1))
    net = {a: (L[a] + RV.PRICE * N[a]) for a in A}
    fair = [a for a in A if not a.startswith(("diagnostic", "told"))]
    best = best or min(fair, key=lambda a: net[a].mean())
    diag = min((a for a in A if a.startswith("diagnostic") and "crossed" not in a), key=lambda a: net[a].mean())
    c = lambda a, b: RV.compare(L, N, a, b)
    two = max(("2", "4"), key=lambda n: -net[f"retain {n}"].mean())
    return {"groups": len(R), "telling lot recognised": float(np.mean([r["far_is_telling"] for r in R])), "loss with price": {a: [round(float(net[a].mean()), 4), *np.round(net[a].mean(0), 4).tolist()] for a in sorted(A, key=lambda a: net[a].mean())},
            "best cheap control": best, "diagnostic": diag, "diagnostic over best control": c(diag, best), f"retain over discard, {two} lots": c(f"retain {two}", f"discard {two}"), "diagnostic over its crossed twin, 4 lots": c("diagnostic 4", "diagnostic 4, crossed"),
            "crossed diagnostic over best control": c("diagnostic 4, crossed", best)}


if __name__ == "__main__":
    receipt = pins.preflight()
    if sys.argv[1] == "room":
        room(*sys.argv[2:6])
    else:
        print(json.dumps({"read_with": receipt, **read(*sys.argv[2:4])}, indent=1))
