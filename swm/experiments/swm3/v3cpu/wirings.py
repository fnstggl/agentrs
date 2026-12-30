"""Same parts, wired otherwise (R000102/F154; practice, volume I and the reviewer's own example, everything open): a law f(x_1 .. x_m) and its twin f(x_p(1) .. x_p(m)) on the same rows with the same inputs, the same number of operations, the same borders,
names and noise. The first eight labels are the same for both, so only later rows can say which wiring it is. Null pairs: an order of the inputs that changes nothing.
  wirings.py draw OUT.npz [KEY]
  wirings.py keys WIRE2.npz KEYS.json             for the judge: an opaque key and the fingerprint of the inputs of every side, the family to leave out
  wirings.py check WIRE2.npz KEYS.json EXPORT.npz  is it this task, are both sides there, do twins say the same at eight labels (names of the fields: ``check``)
  wirings.py run WIRE2.npz FOLDER OUT PART PARTS  my learner (DESIGN_WIRE.md): one graph locked at 8 or at 16 labels, read with 8, 16 and 32; one file a pair in OUT
  wirings.py join WIRE2.npz KEYS.json OUT EXPORT.npz    my own run in the form that ``check`` asks for
  wirings.py read WIRE2.npz OUT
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
from swm2.v3cpu import formulas as FM, pins                                                  # noqa: E402

FIRST, LOCK, READ, POOL, ASK, WIDE = 8, 16, (8, 16, 32), 512, 512, 10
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


FIELDS = ("first", "tape", "seen", "graph", "proposals", "bill", "read")


def check(pub, key, export):
    """An export of the fork holds ``key`` and ``print`` [118 sides] and for EVERY arm: ``first:NAME`` [sides, 512, k] forecasts of all questions after the first eight labels, ``tape:NAME`` [sides, 32] the rows whose labels were used, in order (the locked graph is fitted on the
    first 16 and on all 32 of them), ``seen:NAME`` [sides] how many of them were open when the graph was locked, ``graph:NAME`` [sides] that graph as text, ``proposals:NAME`` [sides] what was still held beside it, as text, ``bill:NAME`` [sides, 2] candidates looked at (rejects
    included) and rejected, ``read:NAME`` [sides, 2, 512, k] forecasts of the graph fitted on 16 and on 32. Arms that fork from one state are named STATE/ARM: same first forecasts, same tape. An arm that saw no more than eight labels has to be the same for twins.
    -> list of what is wrong"""
    Z, K, E, bad = np.load(pub, allow_pickle=False), {q["key"]: q for q in json.load(open(key))["sides"]}, dict(np.load(export, allow_pickle=False)), []
    if "key" not in E or "print" not in E or len(E["key"]) != len(E["print"]):
        return ["key or print missing"]
    have = [str(q) for q in E["key"]]
    if len(set(have)) != len(have) or set(have) != set(K):
        return [f"sides: {len(set(have) & set(K))} of {len(K)}, {len(have) - len(set(have))} twice, {len(set(have) - set(K))} unknown"]
    bad += [f"{q}: other inputs or labels" for q, p in zip(have, E["print"]) if str(p) != print_of(Z, K[q]["pair"], K[q]["side"])]
    at = {(K[q]["pair"], K[q]["side"]): j for j, q in enumerate(have)}
    one, two = (np.array([at[i, t] for i in range(len(Z["names"]))]) for t in (0, 1))
    k = np.array([Z["k"][K[q]["pair"]] for q in have]).astype(int)
    arms = list(dict.fromkeys(q.split(":", 1)[1] for q in E if q.split(":", 1)[0] in FIELDS and ":" in q))
    if not arms:
        bad.append("no arm")
    state = {}
    for a in arms:
        gone = [f for f in FIELDS if f"{f}:{a}" not in E or len(E[f"{f}:{a}"]) != len(have)]
        if gone:
            bad.append(f"{a}: missing or of another length: {', '.join(gone)}")
            continue
        first, tape, seen, graph, held, bill, read = (E[f"{f}:{a}"] for f in FIELDS)
        c = first.shape[-1]
        if first.shape != (len(have), ASK, c) or read.shape != (len(have), 2, ASK, c) or any(not np.isfinite(p).all() or (p < 0).any() or np.abs(p.astype(float).sum(-1) - 1).max() > 2e-3 for p in (first, read)) or any(read[i, :, :, m:].any() for i, m in enumerate(k)):
            bad.append(f"{a}: not probabilities of the classes for all {ASK} questions")
            continue
        far = np.abs(first[one].astype(float) - first[two]).max((1, 2)) > 1e-6
        if far.any():
            bad.append(f"{a}: twins told apart after the first eight labels in {far.sum()} pairs")
        if tape.shape[1] != READ[-1] or any(len(set(r.tolist())) != len(r) or set(r[:FIRST].tolist()) != set(range(FIRST)) or r.min() < 0 or r.max() >= POOL for r in tape):
            bad.append(f"{a}: not {READ[-1]} rows, a row used twice, or not the common first eight")
        if not set(np.unique(seen).tolist()) <= set(READ):
            bad.append(f"{a}: locked after another number of labels than {READ}")
        if any(not str(g).strip() for v in (graph, held) for g in v):
            bad.append(f"{a}: a graph or the proposals are empty")
        if bill.shape != (len(have), 2) or not np.isfinite(bill.astype(float)).all() or (bill[:, 0] <= 0).any() or (bill[:, 1] < 0).any() or (bill[:, 1] >= bill[:, 0]).any():
            bad.append(f"{a}: a bill is empty or without its rejects")
        w = (seen[one] <= FIRST) & (seen[two] <= FIRST)                                      # nothing was seen by which twins differ: graph, proposals and work must not either
        far = [i for i in np.flatnonzero(w) if str(graph[one[i]]) != str(graph[two[i]]) or str(held[one[i]]) != str(held[two[i]]) or not np.array_equal(bill[one[i]], bill[two[i]])]
        if far:
            bad.append(f"{a}: locked on eight labels, yet other graphs, proposals or work for twins in {len(far)} pairs")
        if "/" in a:
            b, f, p = state.setdefault(a.split("/")[0], (a, first, tape))
            if f.shape != first.shape or np.abs(f.astype(float) - first).max() > 1e-6 or not np.array_equal(p, tape):
                bad.append(f"{a}: other first forecasts or other rows than {b}")
    return bad


def dictionary(d):
    """The fixed rival of review R000104: for every four of d columns the three ways to pair them, as product of differences and as sum of squared differences -> [(form, a, b, c, d)], at most 1,260 at ten columns"""
    return [(f, *p, *q) for four in itertools.combinations(range(d), 4) for p, q in (((four[0], four[1]), (four[2], four[3])), ((four[0], four[2]), (four[1], four[3])), ((four[0], four[3]), (four[1], four[2]))) for f in ("product", "squares")]


def said(q, X):
    f, a, b, c, d = q
    u, v = X[..., a] - X[..., b], X[..., c] - X[..., d]
    return u * v if f == "product" else u ** 2 + v ** 2


def fixed(X, y, k, m, asked):
    """The fixed rival on the columns as they are given (review R000105: columns put on one scale each say another product). The likeliest 24 of its programs at m labels are one belief; locked is the program that loses least under it on unlabelled rows of the pool.
    -> the program, its number at ``asked`` and at the first rows, both in units of the pool"""
    import torch
    from swm2.v3cpu import readers as RE
    D = dictionary(X.shape[1])
    V = np.stack([said(q, X.astype(np.float64)) for q in D])
    mean, std = V.mean(1), V.std(1)
    T = torch.tensor((V - mean[:, None]) / std[:, None], dtype=torch.float32)
    e = RE.Heard(y[:m], k).evidence(T[:, :m])
    best = e.topk(min(24, len(e))).indices.tolist()
    w = torch.softmax(e[best], 0).numpy()
    P = np.stack([RE.Heard(y[:m], k).tell(T[b, :m], T[b, POOL // 2:])[0].numpy() for b in best])
    b = best[int(np.einsum("rk,hrk->h", np.einsum("h,hrk->rk", w, P), np.log(np.maximum(P, 1e-4))).argmax())]
    return D[b], torch.tensor((said(D[b], asked.astype(np.float64)) - mean[b]) / std[b], dtype=torch.float32), T[b]


FORK = {"empty, no exchanges": dict(held=False, anew=True, swaps=False), "empty": dict(held=False, anew=True, swaps=True), "carried": dict(held=True, anew=True, swaps=True), "carried, nothing put forward anew": dict(held=True, anew=False, swaps=True)}
REPLAY, SWAP, CUT, SHAM, BACK = "same eight labels, more search", "carried, labels 9 to 16 of the twin", "carried, two wires exchanged", "carried, written in another order", "carried, restored"


def turned(e):
    """The same expression written down in another order"""
    return tuple((b, turned(q), w) for b, q, w in e[0]), tuple(reversed(e[1]))


def side(Z, i, t, L, first):
    """One side, all arms -> {arm: dict(graph, proposals (texts), seen: labels open when it was locked, looked: candidates looked at, held: of them kept, read: forecasts fitted on 8, 16, 32, number: at the questions)}. ``first``: found on the common eight labels, filled once a pair.
    The number of further candidates (``cap``) is what the common search on eight labels looked at: known before a ninth label is (review R000106); only the ordinary restart ends by itself"""
    from swm2.v3cpu import chains as CH, readers as RE
    d, k, y, out = int(Z["d"][i]), int(Z["k"][i]), Z["y"][i, t].astype(int), {}
    X, Q = Z["X"][i, :, :d].astype(np.float32), Z["Z"][i, :, :d].astype(np.float32)
    U, A = (X - X.mean(0)) / X.std(0), (Q - X.mean(0)) / X.std(0)

    def note(name, M, H, seen, looked):
        h = M.lock(H, U[POOL // 2:])
        out[name] = dict(graph=json.dumps(CH.listed(h[1])), proposals=json.dumps([[round(v, 4), CH.listed(e)] for v, (_, e) in H]), seen=seen, looked=looked, held=len(H), read=M.reading(h, U[:32], y, A, READ), number=M.number(h, A).numpy())
        return h
    for q, G in L.items():
        at = lambda n: CH.Speaker([G], U[:n], y[:n], k, seed=i)
        M = at(FIRST)
        if q not in first:
            H = M.search()
            w, P = M.forecasts(H, A)
            first[q] = H, M.by[0].tried, np.einsum("h,hrk->rk", w, P)
        H8, cap = first[q][:2]
        held = [e for _, (_, e) in H8[:12]]
        note(f"{q}/locked at 8", M, H8, FIRST, cap)
        N = at(LOCK)
        H = N.search()
        note(f"{q}/restart", N, H, LOCK, cap + N.by[0].tried)
        if q != "own":
            continue

        def go(n, f):
            C = CH.Chains(G, U[:n], y[:n], k, seed=i)
            H = [(v, (0, e)) for v, e in C.search(held if f["held"] else (), anew=f["anew"], swaps=f["swaps"], work=cap)[:24]]
            return H, cap + C.tried
        H, w = go(FIRST, FORK["carried"])
        note(f"{q}/{REPLAY}", M, H, FIRST, w)
        for a, f in FORK.items():
            H, w = go(LOCK, f)
            note(f"{q}/{a}", N, H, LOCK, w)
        F = at(READ[-1])
        note(f"{q}/restart on 32", F, F.search(), READ[-1], cap + F.by[0].tried)
        g, base = CH.unlisted(json.loads(out[f"{q}/carried"]["graph"])), out[f"{q}/carried"]
        p, c = CH.pattern(g)
        T = N.number((0, g), U[POOL // 2:]).numpy()
        two = [CH.placed(p, [c[b] if x == a else c[a] if x == b else c[x] for x in range(len(c))]) for a in range(len(c)) for b in range(a)]
        like = lambda e: abs((z(N.number((0, e), U[POOL // 2:]).numpy()) * z(T)).mean())
        worst = min(two, key=like, default=g)
        if like(worst) > .95:                                                                # exchanging two of its own columns says the same: one goes to a column it does not use
            worst = min(N.by[0].exchanged(g)[0], key=like)
        for name, e in ((CUT, worst), (SHAM, turned(g)), (BACK, g)):
            out[f"{q}/{name}"] = base | dict(graph=json.dumps(CH.listed(e)), read=N.reading((0, e), U[:32], y, A, READ), number=N.number((0, e), A).numpy())
    if d >= 4:
        for m, a in ((FIRST, "locked at 8"), (LOCK, "restart")):
            g, v, T = fixed(X, y, k, m, Q)
            out[f"fixed pairs/{a}"] = dict(graph=" ".join(map(str, g)), proposals="all of the list", seen=m, looked=len(dictionary(d)), held=1, read=np.stack([RE.Heard(y[:n], k).tell(T[:n], v)[0].numpy() for n in READ]), number=v.numpy())
    return out


def swapped(Z, i, t, G, twin):
    """The graph the twin locked, on this side's labels: rows and the first eight labels are the same, so this is the fork with labels 9 to 16 exchanged"""
    from swm2.v3cpu import chains as CH
    d, k, y = int(Z["d"][i]), int(Z["k"][i]), Z["y"][i, t].astype(int)
    X, Q = Z["X"][i, :, :d].astype(np.float32), Z["Z"][i, :, :d].astype(np.float32)
    U, A = (X - X.mean(0)) / X.std(0), (Q - X.mean(0)) / X.std(0)
    N, h = CH.Speaker([G], U[:LOCK], y[:LOCK], k, seed=i), (0, CH.unlisted(json.loads(twin["graph"])))
    return twin | dict(read=N.reading(h, U[:32], y, A, READ), number=N.number(h, A).numpy())


def run(pub, folder, out, part=0, parts=1):
    """My learner on every side, one file a pair in OUT. ``folder`` holds lang_own_J.pt and lang_alien_J.pt, languages of four folds of families of volume I (chains.learned), and folds.json: family -> the fold whose language never met it"""
    import torch
    from swm2.v3cpu import chains as CH
    torch.set_num_threads(1)
    os.makedirs(out, exist_ok=True)
    Z, fold = dict(np.load(pub, allow_pickle=False)), json.load(open(os.path.join(folder, "folds.json")))
    G = {(q, j): torch.load(os.path.join(folder, f"lang_{q}_{j}.pt"), weights_only=False)[0] for q in ("own", "alien") for j in range(4)}
    for i in range(len(Z["names"]))[int(part)::int(parts)]:
        f = os.path.join(out, f"{i}.pt")
        if os.path.exists(f):
            continue
        j, first = fold.get(str(Z["family"][i]), 0), {}
        L = {"own": G["own", j], "alien": G["alien", j], "person": CH.person(), "untaught": CH.Grammar(*CH.start(seed=30 + j))}
        R = [side(Z, i, t, L, first) for t in ((0,) if Z["null"][i] else (0, 1))]            # the sides of a null pair are the same problem to the bit
        R = R * 2 if Z["null"][i] else R
        for t, v in enumerate([swapped(Z, i, t, L["own"], R[1 - t]["own/carried"]) for t in (0, 1)]):
            R[t] = R[t] | {f"own/{SWAP}": v}
        torch.save((R, {q: v[1:] for q, v in first.items()}), f + ".part")
        os.replace(f + ".part", f)
        print(i, Z["names"][i], flush=True)


def nothing(k):
    """Where the fixed list is empty (under four columns)"""
    return dict(graph="none", proposals="none", seen=LOCK, looked=1, held=0, read=np.full((3, ASK, k), 1 / k), number=None)


def join(pub, key, out, export):
    """The export that check() asks for, of my own run"""
    import torch
    Z, K = dict(np.load(pub, allow_pickle=False)), json.load(open(key))["sides"]
    n, E = len(K), {"key": np.array([q["key"] for q in K]), "print": np.array([print_of(Z, q["pair"], q["side"]) for q in K])}
    for s, q in enumerate(K):
        R, first = torch.load(os.path.join(out, f"{q['pair']}.pt"), weights_only=False)
        R, k = R[q["side"]], int(Z["k"][q["pair"]])
        for a in dict.fromkeys([*R, "fixed pairs/locked at 8", "fixed pairs/restart"]):
            r = R.get(a) or nothing(k)
            for name, shape, kind in (("first", (n, ASK, 5), np.float32), ("tape", (n, READ[-1]), np.int16), ("seen", n, np.int16), ("bill", (n, 2), np.float64), ("read", (n, 2, ASK, 5), np.float32)):
                E.setdefault(f"{name}:{a}", np.zeros(shape, kind))
            for name in ("graph", "proposals"):
                E.setdefault(f"{name}:{a}", [""] * n)[s] = r[name]
            E[f"tape:{a}"][s], E[f"seen:{a}"][s], E[f"bill:{a}"][s] = np.arange(READ[-1]), r["seen"], (r["looked"], r["looked"] - max(r["held"], 1))
            E[f"read:{a}"][s, :, :, :k] = r["read"][1:]
            w = a.split("/")[0]
            E[f"first:{a}"][s, :, :k] = first[w][1] if w in first else (R.get("fixed pairs/locked at 8") or nothing(k))["read"][0]
    np.savez_compressed(export, **{q: np.array(v) if isinstance(v, list) else v for q, v in E.items()})
    print(check(pub, key, export) or "complete")


def read(pub, out):
    import torch
    from swm2.v3cpu import revise as RV
    Z = np.load(pub, allow_pickle=False)
    n, null, fam, L, near, work = len(Z["names"]), Z["null"], Z["family"], {}, {}, {}
    for i in range(n):
        R = torch.load(os.path.join(out, f"{i}.pt"), weights_only=False)[0]
        k = int(Z["k"][i])
        for t in (0, 1):
            yq, T = Z["yq"][i, t].astype(int), Z["valueq"][i].astype(float)
            for a in dict.fromkeys([*R[t], "fixed pairs/locked at 8", "fixed pairs/restart"]):
                r = R[t].get(a) or nothing(k)
                w, P, v = r["looked"], r["read"], r["number"]
                L.setdefault(a, np.full((n, 2, 3), np.nan))[i, t] = -np.log(np.maximum(P[:, np.arange(ASK), yq], 1e-4)).mean(1)
                near.setdefault(a, np.full((n, 2), np.nan))[i, t] = np.nan if v is None else abs((z(v) * z(T[t])).mean()) > abs((z(v) * z(T[1 - t])).mean())
                work.setdefault(a, np.full((n, 2), np.nan))[i, t] = w
    say = lambda d, w: [[round(float(v), 4) for v in RV.interval(np.array([d[w & (fam == f)][:, j].mean() for f in dict.fromkeys(fam[w].tolist())]))] for j in (1, 2)]
    res = {}
    for name, w in (("wired otherwise", ~null), ("null pairs", null)):
        M = {a: v.mean(1) for a, v in L.items()}
        o = res[name] = {"pairs": int(w.sum()), "families": len(set(fam[w].tolist())), "loss of one graph read with 8, 16, 32": {a: np.round(v[w].mean(0), 3).tolist() for a, v in M.items()}, "expressions looked at, thousands": {a: round(float(np.nanmean(v[w]) / 1e3), 1) for a, v in work.items()}}
        if name == "wired otherwise":
            o["nearer to its own wiring than to the twin's"] = {a: round(float(np.nanmean(v[w])), 3) for a, v in near.items()}
        over = lambda a, b: say(M[b] - M[a], w)
        o["differences, read with 16 and 32"] = {f"{a} over {b}": over(a, b) for a, b in [
            ("own/carried", f"own/{REPLAY}"), ("own/restart", "own/locked at 8"),            # eight more labels, at equal work | as a learner would use them
            ("own/carried", f"own/{SWAP}"), ("own/carried", f"own/{CUT}"), ("own/carried", f"own/{SHAM}"), ("own/carried", f"own/{BACK}"),
            ("own/carried", "own/empty"), ("own/carried", "own/carried, nothing put forward anew"), ("own/empty", "own/empty, no exchanges"), ("own/carried", "own/restart"),      # what was held | what is put forward anew | the exchanges | all together
            ("own/restart on 32", "own/restart"), (f"own/{REPLAY}", "own/locked at 8"),
            *[(f"own/{q}", f"{r}/restart") for q in ("restart", "carried") for r in ("alien", "person", "untaught", "fixed pairs")]]}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    pins.preflight()
    {"draw": draw, "again": again, "keys": keys, "check": lambda *a: print(json.dumps(check(*a), indent=1)), "run": run, "join": join, "read": read}[sys.argv[1]](*sys.argv[2:])
