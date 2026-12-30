"""Independent replay of locked graphs from their text (reviews R000104 to R000107): own interpreter of the GPU worker's postfix programs and own lines for their published readout, nothing of theirs is imported
  regrade.py fork EXPORT.npz [expected=FORK57_expected.json] [bank=LIBRARY1.npz]      every lock of a fork57 export (programs and items of the library) fitted afresh on the rows it names, against its published chances; refuses with the reasons (R000108/F161)
A program is a list of numbers of ``words`` (0 nothing); the readout: rank of the value among the questions as a normal score, every order of the names, borders at any place between labelled rows or on a grid of 33, noise .02, .1 or .3, one percent of doubt.
Forecasts cannot prove a tape: for a program that is the law, a row well inside its class says almost nothing, and exchanged for another one it is seen in part of the cases only (the plant counts how many). Rows have to be compared with the purchases themselves"""
import functools
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from scipy.special import logsumexp, ndtr, ndtri                                             # noqa: E402

from swm2.v3cpu import formulas as FM, pins                                                                  # noqa: E402

ONE = {"neg": lambda a: -a, "inv": lambda a: 1 / a, "square": lambda a: a * a, "root": lambda a: np.exp(.5 * np.log(a)), "exp": lambda a: np.exp(np.minimum(a, 60)), "log": np.log, "sin": np.sin, "cos": np.cos}
TWO = {"add": lambda b, a: b + a, "sub": lambda b, a: b - a, "mul": lambda b, a: b * a, "div": lambda b, a: b / a}
NOISES, CLOSE = (.02, .1, .3), .0015                                                         # chances are exported in half precision


def value(program, words, X, kind=np.float64):
    """Postfix program on rows X -> its number, or None where it has none (their rule: finite, below 1e20, not constant). ``kind``: float32 is what they compute with; steep programs differ in float64"""
    S = []
    with np.errstate(all="ignore"):
        for w in (str(words[int(i)]) for i in program if int(i) > 0):
            if w in ONE:
                S.append(ONE[w](S.pop()))
            elif w in TWO:
                a, b = S.pop(), S.pop()
                S.append(TWO[w](b, a))
            else:
                S.append(X[:, int(w[1:])].astype(kind) if w[0] == "x" else np.full(len(X), np.pi if w == "3.142" else float(w), kind))
    v = S[0]
    good = len(S) == 1 and np.isfinite(v).all() and np.abs(v).max() < 1e20 and np.ptp(v) > 1e-5 * max(np.abs(v).max(), 1e-20)
    return v if good else None


def place(v, ref):
    s = np.sort(ref)
    return ndtri(((np.searchsorted(s, v) + np.searchsorted(s, v, side="right")) / 2 + .5) / (len(ref) + 1))


def readout(t, y, k, new):
    """Scores t [n] of rows with names y -> chances [m, k] at scores new. Subsets of names are laid from left to right (A) and from right to left (B); a stretch belongs to a name with the product of both"""
    s, o = np.array(NOISES), np.sort(t)
    u = np.sort(np.r_[ndtr((o[1:] + o[:-1]) / 2), np.linspace(.02, .98, 33)])
    e = np.r_[0, u, 1]
    size = np.r_[0, (e[2:] - e[:-2]) / 2, 0]                                                 # share of the sizes an inner border stands for
    edge = lambda q: np.concatenate([np.zeros((len(q), 1, 3)), ndtr((ndtri(u)[None, :, None] * np.sqrt(1 + s ** 2) - q[:, None, None]) / s), np.ones((len(q), 1, 3))], 1)      # [rows, borders, noises]
    c, G = edge(t), len(u) + 2
    F = np.zeros((k, 3, G, G))
    for i, j in enumerate(y):
        F[j] += np.log(np.maximum(c[i][None] - c[i][:, None], 0) * .99 + .01 / k).transpose(2, 0, 1)      # from (first), to (second)
    top = F.max((2, 3), keepdims=True)
    E = np.exp(F - top) * np.triu(np.ones((G, G)), 1)
    full = 2 ** k - 1
    A, B = {0: np.zeros((3, G))}, {full: np.zeros((3, G))}
    A[0][:, 0], B[full][:, -1] = 1, 1
    for q in sorted(range(1, full + 1), key=lambda q: bin(q).count("1")):
        a = sum(np.einsum("sg,sgh->sh", A[q ^ (1 << j)], E[j]) for j in range(k) if q >> j & 1)
        A[q] = a if q == full else a * size
    for q in sorted(range(full), key=lambda q: -bin(q).count("1")):
        b = sum(np.einsum("sgh,sh->sg", E[j], B[q | (1 << j)]) for j in range(k) if not q >> j & 1)
        B[q] = b if q == 0 else b * size
    Z = A[full][:, -1]
    w = np.log(np.maximum(Z, 1e-300)) + top[:, :, 0, 0].sum(0)
    w = np.exp(w - logsumexp(w))
    W = np.stack([sum(A[q][:, :, None] * E[j] * B[q | (1 << j)][:, None, :] for q in range(full) if not q >> j & 1) for j in range(k)])      # [names, noises, from, to]; every border is counted once: the left one in A, the right one in B
    W = W / np.maximum(W.sum((2, 3), keepdims=True), 1e-300)
    P = np.einsum("s,mgs,ksg->mk", w, edge(new), W.sum(2) - W.sum(3))                        # up to its right border less up to its left one
    P = np.maximum(P, 0) * .99 + .01 / k
    return P / P.sum(1, keepdims=True)


def item(bank, i, columns, X, pool):
    """A computation of the frozen bank (LIBRARY1.npz) at these columns, in the order of its inputs -> its number on rows X; a column is counted from the mean of the pool in its deviations"""
    n = int(bank["n"][i])
    at = [int(c) for c in columns if int(c) >= 0]
    if len(at) != n or len(set(at)) != n:
        raise ValueError(f"item {i} takes {n} different columns, not {at}")
    u = (X[:, at] - pool[:, at].mean(0)) / pool[:, at].std(0, ddof=1)
    return (np.tanh(np.tanh(u @ bank["A"][i, :n] + bank["a"][i]) @ bank["B"][i] + bank["b"][i]) @ bank["c"][i])[..., 0]


def refit(lock, words, X, y, k, Z, rows, bank=None, against="questions", kind=np.float64):
    """A lock fitted on these rows only -> chances at the questions Z (all names alike where a program has no value). lock: a list of words, or (item, columns) of the bank. ``against``: the rows among which a value is ranked"""
    n, m = len(rows), len(Z)
    if isinstance(lock, tuple):
        v = item(bank, *lock, np.concatenate([X[rows], Z, X]), X)
    else:
        if not any(int(w) > 0 for w in lock):
            raise ValueError("an empty program is no lock")
        v = value(lock, words, np.concatenate([X[rows], Z, X]) if against == "pool" else np.concatenate([X[rows], Z, X[-256:]]), kind)
    if v is None:
        return np.full((m, k), 1 / k)
    ref = v[n + m:] if against == "pool" else v[n:n + m]
    return readout(place(v[:n], ref), y[rows], k, place(v[n:n + m], ref))


BASE = ("formulas", "words", "locks", "k", "X", "y", "Z", "yq")
ARMS = ("investigator", "failures swapped", "trained blind", "ordinary search", "pooled restart", "graph from before", "library lookup", "common state")
LOOK = "library lookup"
kin = functools.cache(FM.families)                                                           # formula -> first formula with the same ordering, up to the order of its inputs


def expected(formulas=None, horizons=((8, 16, 32), (32, 64, 128)), arms=ARMS, bank=None, draw=None):
    """What an export has to hold, fixed before it is made (FORK57_expected.json): nothing of this is taken from the export. horizons: labels at the start (the first rows of the pool in their order), at the lock, at the last fit.
    draw: {formula: ``drawn`` of its problem}, sent by the maker of the problems before the run (they come from a generator that runs on a card only)"""
    return {"formulas": sorted(formulas or [n for n in FM.F if n.startswith("I.")]), "horizons": [list(h) for h in horizons], "arms": list(arms), "bank": bank, "draw": draw}


def drawn(X, y, Z, yq):
    """Digest of one problem"""
    h = hashlib.sha256()
    for v, kind in ((X, "<f4"), (y, "<i8"), (Z, "<f4"), (yq, "<i8")):
        h.update(np.ascontiguousarray(np.asarray(v).astype(kind)).tobytes())
    return h.hexdigest()


def fork(path, want, bank):
    """Every lock of the export against its own published chances, both fits. Faults (any one refuses the export): an arm, a formula or a field is missing; an empty program; a loss that is not a number; other targets, horizons or arms than ``want`` names, or any other number of labels at the start, at the lock, at the last fit, on the receipts (R000110/F163); a paid row without its forecast; an item of the bank that orders rows like the asked formula (looked up here by the two names in my own map, whatever family the export states: R000109/F162); the library lock without item and columns, or
    with a bank other than the frozen one; rows that are not the paid receipts in their order; two arms ranked against different rows; a chance off by more than CLOSE. Plants: how often one exchanged row, one exchanged pair of columns is seen"""
    E, fault, out, arms, digest = dict(np.load(path, allow_pickle=False)), [], {}, want["arms"], want["bank"]
    miss = [q for q in BASE if q not in E]
    if miss:
        return {"accepted": False, "faults": [f"missing {q}" for q in miss]}
    words, names, B = E["words"].tolist(), E["formulas"].tolist(), len(E["formulas"])
    if len(set(names)) != B:
        fault.append("a formula stands twice")
    if sorted(set(names)) != want["formulas"]:
        fault.append(f"targets: missing {sorted(set(want['formulas']) - set(names))}, not asked for {sorted(set(names) - set(want['formulas']))}")
    if E["locks"].tolist() != [h[1] for h in want["horizons"]]:
        fault.append(f"horizons {E['locks'].tolist()}, asked for {want['horizons']}")
    if want.get("draw") is not None:
        fault += [f"{n}: another problem than the one that was announced" for i, n in enumerate(names) if want["draw"].get(n) != drawn(E["X"][i], E["y"][i], E["Z"][i], E["yq"][i])]
    width = {h[1]: h for h in want["horizons"]}
    fam = kin()
    if [n for n in names if n not in fam]:
        return {"accepted": False, "faults": fault + [f"no such formula {n}" for n in names if n not in fam]}
    held, true = dict(np.load(bank, allow_pickle=False)), hashlib.sha256(open(bank, "rb").read()).hexdigest()
    if true != digest:
        return {"accepted": False, "faults": fault + ["the bank here is not the frozen one"]}
    have = lambda q, shape: q in E and E[q].shape[:len(shape)] == shape
    for n in E["locks"].tolist():
        if not all(have(f"{n}/{q}", (B,)) for q in ("rows", "more")):
            fault.append(f"{n}: rows missing")
            continue
        if n not in width:
            continue
        first, lock_at, far = width[n]
        wide = {q: E[f"{n}/{q}"].shape[1:] if f"{n}/{q}" in E else None for q in ("rows", "more", "receipts", "foretold", "worth")}
        if wide != {"rows": (lock_at,), "more": (far,), "receipts": (far,), "foretold": (lock_at - first,), "worth": (lock_at - first,)}:      # F163: labels are counted against the freeze, not against the name of the field
            fault.append(f"{n}: widths {wide}, asked for {first}, {lock_at}, {far}")
            continue
        if not all(np.issubdtype(E[f"{n}/{q}"].dtype, np.integer) for q in ("rows", "more", "receipts")):
            fault.append(f"{n}: rows are no whole numbers")
            continue
        if (E[f"{n}/rows"][:, :first] != np.arange(first)).any():
            fault.append(f"{n}: the start is not the first {first} rows of the pool")
        if not np.isfinite(E[f"{n}/foretold"]).all() or (E[f"{n}/foretold"] > 1e-6).any() or not np.isfinite(E[f"{n}/worth"]).all():
            fault.append(f"{n}: a paid row without a forecast written down before")
        rows, more, paid = E[f"{n}/rows"].astype(int), E[f"{n}/more"].astype(int), E.get(f"{n}/receipts")
        for i in range(B):
            if len(set(more[i].tolist())) != more.shape[1] or more[i, :rows.shape[1]].tolist() != rows[i].tolist() or more[i].min() < 0 or more[i].max() >= E["X"].shape[1]:
                fault.append(f"{n} {names[i]}: the later rows do not go on from the earlier ones, each once")
        if paid is None:
            fault.append(f"{n}: no receipts")
        elif paid.shape != more.shape or (paid.astype(int) != more).any():
            fault.append(f"{n}: rows fitted are not the rows paid")
        against = {a: str(E.get(f"{n}/{a}/against", "pool" if a == LOOK else "questions")) for a in arms if f"{n}/{a}/loss" in E}
        if len(set(against.values())) > 1:
            fault.append(f"{n}: arms ranked against different rows {against}")
        for a in arms:
            b, C, off, sees, turned, ties = f"{n}/{a}/", [], [], [], [], 0
            need = [q for q in ("loss", "chances0", "chances1", "bill", *(("item", "columns", "bank") if a == LOOK else ("program",))) if q not in ("bill",) * (a == "common state") and b + q not in E]
            if need:
                fault.append(f"{b} missing {need}")
                continue
            if not (np.isfinite(E[b + "loss"]).all() and np.isfinite(E[b + "chances0"]).all() and np.isfinite(E[b + "chances1"]).all() and have(b + "loss", (B, 2)) and np.isfinite(E.get(b + "bill", np.zeros(1))).all() and (E.get(b + "bill", np.zeros(1)) >= 0).all()):
                fault.append(f"{b} losses, chances or bills missing or no numbers")
                continue
            if a == LOOK and str(E[b + "bank"]) != digest:
                fault.append(f"{b} bank {str(E[b + 'bank'])[:16]} is not the frozen one")
                continue
            for i, k in enumerate(E["k"].astype(int).tolist()):
                X, y, Z, yq = E["X"][i].astype(np.float64), E["y"][i].astype(int), E["Z"][i].astype(np.float64), E["yq"][i].astype(int)
                go = lambda lock, r, kind=np.float64: refit(lock, words, X, y, k, Z, r, held, against[a], kind)
                try:
                    lock = (int(E[b + "item"][i]), E[b + "columns"][i].tolist()) if a == LOOK else E[b + "program"][i].tolist()
                    if a == LOOK and fam[str(held["source"][lock[0]])] == fam[names[i]]:
                        fault.append(f"{b} {names[i]}: the item of {held['source'][lock[0]]} is of the asked family")
                    P = [go(lock, r) for r in (rows[i], more[i])]
                except (ValueError, IndexError) as e:
                    fault.append(f"{b} {names[i]}: {e}")
                    continue
                far = []
                for f, r in ((0, rows[i]), (1, more[i])):                                    # two rows whose values differ in the eighth digit stand in another order in their single precision: a question may agree in either
                    d = [np.abs(q - E[f"{b}chances{f}"][i, :, :k].astype(float)).max(1) for q in (P[f], *([go(lock, r, np.float32)] if a != LOOK else []))]
                    far.append(np.min(d, 0).max())
                    ties += int((d[0] > CLOSE).sum()) if far[-1] <= CLOSE else 0
                C, off = C + far, off + [abs(-np.log(np.maximum(P[f][np.arange(len(yq)), yq], 1e-4)).mean() - float(E[b + "loss"][i, f])) for f in (0, 1)]
                fault += [f"{b} {names[i]}: fit {f} off by {far[f]:.4f} in a chance, {off[f - 2]:.4f} in the loss" for f in (0, 1) if max(far[f], off[f - 2]) > CLOSE]
                other = rows[i].copy()                                                       # plant: another row stands where the last paid one stood
                other[-1] = next(j for j in range(len(X)) if j not in other and y[j] != y[other[-1]])
                sees.append(np.abs(go(lock, other) - P[0]).max() > CLOSE)
                if a == LOOK and len([c for c in lock[1] if c >= 0]) > 1:                    # plant: two inputs of the item exchanged
                    turned.append(max(np.abs(go((lock[0], [lock[1][q[0]], lock[1][q[1]], *lock[1][2:]]), rows[i]) - P[0]).max() for q in ((1, 0),)) > CLOSE)
            if C:
                out[b[:-1]] = {"largest difference of a chance": float(np.max(C)), "of a loss": float(np.max(off)), "fits": len(C), "questions that agree in single precision only": ties, "a row exchanged is seen in": f"{int(sum(sees))} of {len(sees)}"} | ({"two inputs exchanged are seen in": f"{int(sum(turned))} of {len(turned)}"} if turned else {})
                if len(C) != 2 * B:
                    fault.append(f"{b}: {len(C)} fits of {2 * B}")
    return {"accepted": not fault, "faults": fault, "not bound beforehand": [] if want.get("draw") else ["the problems themselves (draw)"], **out}


if __name__ == "__main__":
    receipt = pins.preflight()
    a, kw = [q for q in sys.argv[1:] if "=" not in q], dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q)
    home = os.path.join(HERE, "..", "..", "..", "results", "swm3", "v3cpu")
    bank = kw.get("bank", os.path.join(home, "LIBRARY1.npz"))
    if a[0] == "expect":                                                                     # regrade.py expect OUT.json [formulas=a,b horizons=8:16:32,32:64:128 arms=.. problems=FILE.npz]
        q = lambda s, f=str: [f(v) for v in kw[s].split(",")] if s in kw else None
        P = dict(np.load(kw["problems"], allow_pickle=False)) if "problems" in kw else None    # formulas, X, y, Z, yq alone, written before anything is run on them
        draw = {n: drawn(P["X"][i], P["y"][i], P["Z"][i], P["yq"][i]) for i, n in enumerate(P["formulas"].tolist())} if P else None
        json.dump(expected(q("formulas"), [tuple(map(int, h.split(":"))) for h in kw.get("horizons", "8:16:32,32:64:128").split(",")], q("arms") or ARMS, hashlib.sha256(open(bank, "rb").read()).hexdigest(), draw), open(a[1], "w"), indent=1)
        sys.exit()
    want = json.load(open(kw.get("expected", os.path.join(home, "FORK57_expected.json"))))
    r = fork(a[1], want, bank)
    print(json.dumps({"checked_with": receipt, "expected": want, **r}, indent=1))
    sys.exit(not r["accepted"])
