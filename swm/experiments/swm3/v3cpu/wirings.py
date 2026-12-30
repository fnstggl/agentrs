"""Same parts, wired otherwise (R000102/F154; practice, volume I and the reviewer's own example, everything open): a law f(x_1 .. x_m) and its twin f(x_p(1) .. x_p(m)) on the same rows with the same inputs, the same number of operations, the same borders,
names and noise. The first eight labels are the same for both, so only later rows can say which wiring it is. Null pairs: an order of the inputs that changes nothing.
  wirings.py draw OUT.npz [KEY]
  wirings.py keys WIRE2.npz KEYS.json             for the judge: an opaque key and the fingerprint of the inputs of every side, the family to leave out
  wirings.py check WIRE2.npz KEYS.json EXPORT.npz  is it this task, are both sides there, do twins say the same at eight labels (names of the fields: ``check``)
  wirings.py run WIRE2.npz FOLDER RESULT.npz      my learner: one graph locked at 8 or at 16 labels, read with 8, 16 and 32
  wirings.py read WIRE2.npz RESULT.npz
File: names, family, order [pairs, m] (-1 beyond), null, k, d; X [pairs, 512, 10], Z [pairs, 512, 10] standardized by the pool (0 beyond d), y, yq [pairs, 2, rows], value, valueq (hidden number of either twin, for the judge); at [pairs, 9] columns that matter.
A learner opens y one paid row at a time.
WIRE1 (first file, kept as it was): standardized columns, and behind the first eight rows the skipped ones, on all of which the twins differ, came first: whoever bought the first rows had an advantage nobody earned (R000103/F156).
WIRE2 (``again``): the same problems in the units of the formulas (1 to 5), 14 columns with ones beyond d, the pool behind the first eight shuffled, alike for both twins and without a look at the labels; ``rows`` says which row of WIRE1 stands where."""
import hashlib
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from scipy.stats import norm                                                                 # noqa: E402

from swm2.investigation import sources as S                                                  # noqa: E402
from swm2.v3cpu import formulas as FM                                                        # noqa: E402

FIRST, POOL, ASK, WIDE = 8, 512, 512, 10
GIVEN = {"R102": (4, lambda a, b, c, d: (a - b) * (c - d))}
z = lambda v: (lambda q: (q - q.mean()) / q.std())(np.argsort(np.argsort(v)).astype(float))


def orders(f, m, rows=1500):
    """All orders of the inputs -> [(likeness of the two rankings, order)]"""
    U = np.random.default_rng(3).uniform(1, 5, (rows, m))
    v, r = z(f(*U.T)), np.random.default_rng(4)
    P = list(itertools.permutations(range(m))) if m <= 5 else [tuple(r.permutation(m).tolist()) for _ in range(150)]
    return [(float((v * z(f(*U[:, list(p)].T))).mean()), p) for p in P if p != tuple(range(m))]


def pair(f, m, p, key, raw=False):
    r = S.rng("v3 wirings", *key)
    d, k, noise = m + int(r.integers(2, WIDE - m + 1)) if m < 8 else WIDE, int(r.integers(2, 5)), float(r.choice((0., .1)))
    at, e = r.permutation(d)[:m], None
    X = r.uniform(1, 5, (POOL + ASK + 8000, d))
    V = np.stack([f(*X[:, at].T), f(*X[:, at[list(p)]].T)])
    o = np.sort(V[0, POOL + ASK:])                                                           # the inputs are drawn alike, so both numbers are spread alike
    T = norm.ppf(np.clip((np.searchsorted(o, V) + .5) / (len(o) + 1), 1e-4, 1 - 1e-4))
    e = noise * r.normal(0, 1, V.shape[1])
    share = 1 / 12 + (1 - k / 12) * r.dirichlet(np.full(k, 1.5))
    y = r.permutation(k)[np.searchsorted(np.quantile(T[0, POOL + ASK:] + noise * r.normal(0, 1, 8000), np.cumsum(share)[:-1]), T + e)]
    same = np.flatnonzero(y[0, :POOL] == y[1, :POOL])[:FIRST]                                # eight rows on which both agree go first
    rows = np.r_[same, np.setdiff1d(np.arange(POOL), same), np.arange(POOL, POOL + ASK)]
    X, y, T = X[rows], y[:, rows], T[:, rows]
    if raw:
        return X, y, T, k, d, at
    U = np.zeros((POOL + ASK, WIDE), np.float32)
    U[:, :d] = (X - X[:POOL].mean(0)) / X[:POOL].std(0)
    return U, y, T, k, d, at


def draw(out, key="wire1"):
    fam, L = FM.families(), {n: FM.F[n] for n in FM.F if n.startswith("I.") and FM.F[n][0] >= 3} | GIVEN
    keep = {q: [] for q in ("names", "family", "order", "null", "k", "d", "X", "Z", "y", "yq", "value", "valueq", "at", "likeness")}
    pad = lambda v: np.r_[np.asarray(v, int), np.full(9 - len(v), -1)]
    for n, (m, f) in L.items():
        O = orders(f, m)
        for null in (False, True):
            C = [q for q in O if q[0] > .99999] if null else sorted(O, key=lambda q: abs(q[0]))[:1]
            if not C or (not null and abs(C[0][0]) > .6):
                continue
            like, p = C[S.rng("v3 wirings", key, n, "null").integers(len(C))] if null else C[0]
            U, y, T, k, d, at = pair(f, m, p, (key, n, null))
            for q, v in dict(names=n, family=fam.get(n, n), order=pad(p), null=null, k=k, d=d, X=U[:POOL], Z=U[POOL:], y=y[:, :POOL], yq=y[:, POOL:], value=T[:, :POOL].astype(np.float32), valueq=T[:, POOL:].astype(np.float32), at=pad(at), likeness=like).items():
                keep[q].append(v)
    small = lambda v: v.astype(np.float16) if v.dtype.kind == "f" and v.ndim > 1 else v.astype(np.int16) if v.dtype.kind == "i" else v
    np.savez_compressed(out, **{q: small(np.array(v)) for q, v in keep.items()})
    print(len(keep["names"]), "pairs,", sum(keep["null"]), "of them null;", len(set(keep["family"])), "families; likeness of the wirings, median", round(float(np.median([l for l, o in zip(keep["likeness"], keep["null"]) if not o])), 2),
          "| labels that differ in the pool", round(float(np.mean([(y[0] != y[1]).mean() for y, o in zip(keep["y"], keep["null"]) if not o])), 2))


def again(old, out, key="wire1"):
    Z, L = dict(np.load(old, allow_pickle=False)), dict(FM.F) | GIVEN
    X, A, rows = np.ones((len(Z["names"]), POOL, 14), np.float32), np.ones((len(Z["names"]), ASK, 14), np.float32), np.zeros((len(Z["names"]), POOL), np.int16)
    for i, n in enumerate(Z["names"].tolist()):
        m, f = L[n]
        R, y, T, k, d, at = pair(f, m, [int(j) for j in Z["order"][i][:m]], (key, n, bool(Z["null"][i])), raw=True)
        U = (R - R[:POOL].mean(0)) / R[:POOL].std(0)
        if not ((y[:, :POOL] == Z["y"][i]).all() and (y[:, POOL:] == Z["yq"][i]).all() and np.abs(U[:POOL] - Z["X"][i, :, :d]).max() < 2e-3):
            raise ValueError(f"{n}: not the problem of the first file")
        o = np.r_[np.arange(FIRST), FIRST + S.rng("v3 wirings", key, "shuffled pool", i).permutation(POOL - FIRST)]
        X[i, :, :d], A[i, :, :d], rows[i] = R[:POOL][o], R[POOL:], o
        Z["y"][i], Z["value"][i] = Z["y"][i][:, o], Z["value"][i][:, o]
    np.savez_compressed(out, **(Z | {"X": X, "Z": A, "rows": rows}))
    far = (Z["y"][:, 0] != Z["y"][:, 1])[~Z["null"]]
    print("share of rows on which twins differ: rows 9 to 16", round(float(far[:, 8:16].mean()), 3), "| rows 17 to 512", round(float(far[:, 16:].mean()), 3))


def print_of(Z, i, t):
    """Fingerprint of one side: inputs, labels, questions in the order of the file"""
    h = hashlib.sha256()
    for v in (Z["X"][i].astype("<f4"), Z["Z"][i].astype("<f4"), Z["y"][i, t].astype("<i2"), np.array([Z["k"][i], Z["d"][i]], "<i4")):
        h.update(v.tobytes())
    return h.hexdigest()


def keys(pub, out):
    Z, r = np.load(pub, allow_pickle=False), S.rng("v3 wirings", "opaque")
    code = [f"{v:08x}" for v in r.permutation(2 ** 20)[:2 * len(Z["names"])] * 4093 % 2 ** 32]
    rows = [dict(key=code[2 * i + t], pair=i, side=t, name=str(Z["names"][i]), null=bool(Z["null"][i]), family=str(Z["family"][i]), print=print_of(Z, i, t)) for i in range(len(Z["names"])) for t in (0, 1)]
    json.dump({"what": "for the judge, never for a writer: which side a key is. print: sha256 over X, Z (little-endian float32), y (int16), k and d (int32)", "sides": rows}, open(out, "w"), indent=1)
    print(len(rows), "sides,", len({q["print"] for q in rows}), "different prints")


def check(pub, key, export):
    """An export of the fork holds ``key`` [sides], ``print`` [sides], ``first:NAME`` [sides, rows, k ..] forecasts of every arm after the first eight labels, ``paid:NAME`` [sides, labels] rows opened, in order. -> list of what is wrong"""
    Z, K, E, bad = np.load(pub, allow_pickle=False), {q["key"]: q for q in json.load(open(key))["sides"]}, dict(np.load(export, allow_pickle=False)), []
    have = [str(q) for q in E["key"]]
    if len(set(have)) != len(have) or set(have) != set(K):
        bad.append(f"sides: {len(set(have) & set(K))} of {len(K)}, {len(have) - len(set(have))} twice, {len(set(have) - set(K))} unknown")
    bad += [f"{q}: other inputs or labels" for q, p in zip(have, E["print"]) if q in K and str(p) != print_of(Z, K[q]["pair"], K[q]["side"])]
    at = {(K[q]["pair"], K[q]["side"]): j for j, q in enumerate(have) if q in K}
    for a in (q[6:] for q in E if q.startswith("first:")):
        far = [i for i in range(len(Z["names"])) if (i, 0) in at and (i, 1) in at and np.abs(E[f"first:{a}"][at[i, 0]].astype(float) - E[f"first:{a}"][at[i, 1]].astype(float)).max() > 1e-6]
        if far:
            bad.append(f"{a}: twins told apart after the first eight labels in {len(far)} pairs")
        if f"paid:{a}" in E and any(len(set(r.tolist())) != len(r) or set(r[:FIRST].tolist()) != set(range(FIRST)) for r in E[f"paid:{a}"]):
            bad.append(f"{a}: a row paid twice, or not the common first eight")
    return bad


def dictionary(d):
    """The fixed rival of review R000104: for every four of d columns the three ways to pair them, as product of differences and as sum of squared differences -> [(form, a, b, c, d)], at most 1,260 at ten columns"""
    return [(f, *p, *q) for four in itertools.combinations(range(d), 4) for p, q in (((four[0], four[1]), (four[2], four[3])), ((four[0], four[2]), (four[1], four[3])), ((four[0], four[3]), (four[1], four[2]))) for f in ("product", "squares")]


def said(q, X):
    f, a, b, c, d = q
    u, v = X[..., a] - X[..., b], X[..., c] - X[..., d]
    return u * v if f == "product" else u ** 2 + v ** 2


def run(pub, folder, out):
    """My learner on every side. ``folder`` holds lang_own_J.pt and lang_alien_J.pt, languages of four folds of families of volume I (chains.learned), and folds.json: family -> the fold whose language never met it.
    One expression is locked at eight labels, one at sixteen (searched anew, or going on from what was held at eight), each read with 8, 16 and 32"""
    import torch
    from swm2.v3cpu import chains as CH, readers as RE
    torch.set_num_threads(1)
    Z, fold, R = dict(np.load(pub, allow_pickle=False)), json.load(open(os.path.join(folder, "folds.json"))), {}
    L = {(q, j): torch.load(os.path.join(folder, f"lang_{q}_{j}.pt"), weights_only=False)[0] for q in ("own", "alien") for j in range(4)}
    for i, n in enumerate(Z["names"].tolist()):
        d, k, j = int(Z["d"][i]), int(Z["k"][i]), fold.get(str(Z["family"][i]), 0)
        U, A = Z["X"][i, :, :d].astype(np.float32), Z["Z"][i, :, :d].astype(np.float32)
        A, U = (A - U.mean(0)) / U.std(0), (U - U.mean(0)) / U.std(0)
        far, truth = Z["yq"][i, 0] != Z["yq"][i, 1], Z["valueq"][i].astype(float)            # rows on which the wirings answer otherwise
        D = dictionary(d) if d >= 4 else []
        for t in range(2):
            y, yq = Z["y"][i, t].astype(int), Z["yq"][i, t].astype(int)

            def note(q, a, p):
                l = -np.log(np.maximum(p[np.arange(ASK), yq], 1e-4))
                for s, w in (("all", np.ones(ASK, bool)), ("telling", far)):
                    R.setdefault(f"{q}|{a}|{s}", []).append(l[w].mean() if w.any() else np.nan)

            def number(q, v):
                R.setdefault(f"{q}|like own", []).append(abs((z(v) * z(truth[t])).mean()))
                R.setdefault(f"{q}|like twin", []).append(abs((z(v) * z(truth[1 - t])).mean()))
            for q, G in (("own", L["own", j]), ("alien", L["alien", j]), ("person", CH.person()), ("untaught", CH.Grammar(*CH.start(seed=30 + j)))):
                held = ()
                for m, name in ((8, "8"), (16, "16"), (16, "16, going on")):
                    M = CH.Speaker([G], U[:m], y[:m], k, seed=i)
                    if name == "16, going on":                                               # only what was held at eight, weighed anew and changed step by step: no fresh start
                        C = M.by[0]
                        H = [(v, (0, e)) for v, e in C.onward([e for _, e in held])[:24]]
                    else:
                        H = M.search()
                    held = [h for _, h in H[:12]] if m == 8 else held
                    h = M.lock(H, U[256:])
                    for a, p in zip((8, 16, 32), M.reading(h, U[:32], y, A, (8, 16, 32))):
                        note(f"{q}, locked at {name}", a, p)
                    number(f"{q}, locked at {name}", M.number(h, A).numpy())
            if D:                                                                            # the fixed rival: the likeliest of its programs, read by the same reader
                V, W = (torch.tensor(np.stack([said(q, X) for q in D]), dtype=torch.float32) for X in (U, A))
                u = (V.mean(1, keepdim=True), V.std(1, keepdim=True))
                V, W = (V - u[0]) / u[1], (W - u[0]) / u[1]
                for m in (8, 16):
                    e = RE.Heard(y[:m], k).evidence(V[:, :m])
                    best = e.topk(min(24, len(e))).indices
                    w = torch.softmax(e[best], 0).numpy()
                    P = np.stack([RE.Heard(y[:m], k).tell(V[b, :m], V[b, 256:])[0].numpy() for b in best])
                    b = best[int(np.einsum("rk,hrk->h", np.einsum("h,hrk->rk", w, P), np.log(np.maximum(P, 1e-4))).argmax())]
                    for a in (8, 16, 32):
                        note(f"fixed pairs, locked at {m}", a, RE.Heard(y[:a], k).tell(V[b, :a], W[b])[0].numpy())
                    number(f"fixed pairs, locked at {m}", W[b].numpy())
            else:
                for m in (8, 16):
                    for a in (8, 16, 32):
                        note(f"fixed pairs, locked at {m}", a, np.full((ASK, k), 1 / k))
                    number(f"fixed pairs, locked at {m}", np.arange(ASK) % 7. + 1e-6 * np.arange(ASK))
        if i % 5 == 4 or i == len(Z["names"]) - 1:
            print(i + 1, {q: round(float(np.nanmean(v)), 3) for q, v in R.items() if q.endswith("|16|all")}, flush=True)
        np.savez(out, **{q: np.array(v).reshape(-1, 2) for q, v in R.items()})


def read(pub, res):
    from swm2.v3cpu import revise as RV
    Z, R = np.load(pub, allow_pickle=False), dict(np.load(res))
    n = len(next(iter(R.values())))
    null, fam, out = Z["null"][:n], Z["family"][:n], {}
    say = lambda d: [round(float(v), 4) for v in RV.interval(np.array([np.nanmean(d[fam == f]) for f in dict.fromkeys(fam.tolist()) if np.isfinite(d[fam == f]).any()]))]
    for name, w in (("wired otherwise", ~null), ("null pairs", null)):
        put = lambda q: np.where(w, np.nanmean(R[q], 1), np.nan)
        arms = list(dict.fromkeys(q.split("|")[0] for q in R))
        o = out[name] = {"pairs": int(w.sum()), "loss read with 8, 16, 32": {q: [round(float(np.nanmean(put(f"{q}|{a}|all"))), 3) for a in (8, 16, 32)] for q in arms}}
        if name == "wired otherwise":
            o["nearer to its own wiring than to the twin's"] = {q: round(float(np.mean((R[f"{q}|like own"] > R[f"{q}|like twin"])[w])), 3) for q in arms}
        kinds = list(dict.fromkeys(q.split(", locked")[0] for q in arms))
        o["eight more labels change the graph for the better (read with 16, 32)"] = {q: [say(put(f"{q}, locked at 8|{a}|all") - put(f"{q}, locked at 16|{a}|all")) for a in (16, 32)] for q in kinds}
        o["searched anew over going on from eight"] = {q: [say(put(f"{q}, locked at 16, going on|{a}|all") - put(f"{q}, locked at 16|{a}|all")) for a in (16, 32)] for q in kinds if f"{q}, locked at 16, going on|16|all" in R}
        o["own over, one graph locked at 16 (read with 16, 32)"] = {q: [say(put(f"{q}, locked at 16|{a}|all") - put(f"own, locked at 16|{a}|all")) for a in (16, 32)] for q in kinds if q != "own"}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"draw": draw, "again": again, "keys": keys, "check": lambda *a: print(json.dumps(check(*a), indent=1)), "run": run, "read": read}[sys.argv[1]](*sys.argv[2:])
