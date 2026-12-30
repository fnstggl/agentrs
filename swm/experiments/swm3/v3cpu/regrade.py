"""Independent replay of locked graphs from their text (reviews R000104 to R000107): own interpreter of the GPU worker's postfix programs and own lines for their published readout, nothing of theirs is imported
  regrade.py fork EXPORT.npz [arms, comma separated]      every locked program of a fork57 export, fitted afresh on the rows it names -> largest differences, and what plants do
A program is a list of numbers of ``words`` (0 nothing); the readout: rank of the value among the questions as a normal score, every order of the names, borders at any place between labelled rows or on a grid of 33, noise .02, .1 or .3, one percent of doubt.
Forecasts cannot prove a tape: for a program that is the law, a row well inside its class says almost nothing, and exchanged for another one it is seen in part of the cases only (the plant counts how many). Rows have to be compared with the purchases themselves"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from scipy.special import logsumexp, ndtr, ndtri                                             # noqa: E402

from swm2.v3cpu import pins                                                                  # noqa: E402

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


def refit(program, words, X, y, k, Z, rows):
    """The program fitted on these rows only -> chances at the questions Z (all names alike where it has no value)"""
    v = value(program, words, np.concatenate([X[rows], Z, X[-256:]]))
    if v is None:
        return np.full((len(Z), k), 1 / k)
    n, m = len(rows), len(Z)
    return readout(place(v[:n], v[n:n + m]), y[rows], k, place(v[n:n + m], v[n:n + m]))


def fork(path, arms=None):
    """Every locked program of the export, on 16 (or 32 ..) and on the larger number of rows it names -> per arm the largest difference to the published chances and losses; plants: the first late row exchanged, one word changed"""
    E = dict(np.load(path, allow_pickle=False))
    words, out = E["words"].tolist(), {}
    have = list(dict.fromkeys(q.split("/")[1] for q in E if q.endswith("/program")))
    for n in E["locks"].tolist():
        rows, more = E[f"{n}/rows"].astype(int), E[f"{n}/more"].astype(int)
        bad = [i for i in range(len(rows)) if len(set(more[i].tolist())) != more.shape[1] or more[i, :rows.shape[1]].tolist() != rows[i].tolist()]
        for a in arms or have:
            b, gap, off, sees = f"{n}/{a}/", [], [], []
            if b + "program" not in E:
                continue
            for i, k in enumerate(E["k"].astype(int).tolist()):
                X, y, Z, yq, p = E["X"][i].astype(np.float64), E["y"][i].astype(int), E["Z"][i].astype(np.float64), E["yq"][i].astype(int), E[b + "program"][i]
                for f, r in ((0, rows[i]), (1, more[i])):
                    P = refit(p, words, X, y, k, Z, r)
                    gap.append(np.abs(P - E[f"{b}chances{f}"][i, :, :k].astype(float)).max())
                    off.append(abs(-np.log(P[np.arange(len(yq)), yq]).mean() - float(E[b + "loss"][i, f])))
                other = rows[i].copy()                                                       # plant: another row stands where the last paid one stood
                other[-1] = next(j for j in range(len(X)) if j not in other and y[j] != y[other[-1]])
                sees.append(np.abs(refit(p, words, X, y, k, Z, other) - E[f"{b}chances0"][i, :, :k].astype(float)).max())
            out[f"{n}/{a}"] = {"largest difference of a chance": float(np.max(gap)), "of a loss": float(np.max(off)), "fits that do not follow": int((np.array(gap) > CLOSE).sum()), "fits": len(gap), "a row exchanged is seen in": f"{int((np.array(sees) > CLOSE).sum())} of {len(sees)}"}
        out[f"{n}: tapes that are not one row each, or not continued"] = len(bad)
    return out


if __name__ == "__main__":
    receipt = pins.preflight()
    a = sys.argv[1:]
    print(json.dumps({"checked_with": receipt, **fork(a[1], a[2].split(",") if len(a) > 2 else None)}, indent=1))
