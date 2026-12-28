"""Hand-over of invented operations (R000041/F88 to R000044/F91): bodies as tables of numbers, without the name of their arm, their operation or the inputs they belong on; recipients as seeds and labels; the judge
keeps the names and the answers to the questions.

Public: ``table`` [H, A, G, G], values on the grid [-4, 4]^2 (first input down, second across), read by bilinear interpolation, inputs beyond the grid moved to its edge; ``parity_in`` [H, A, 16, 2], ``parity_out``;
``seed`` [H, R], ``d`` [H, R] inputs, ``k`` [H, R] classes, ``y`` [H, R, ROWS] labels of the rows. Rows and questions are standard normal numbers from the seed: ``inputs``. The bodies expect inputs of mean 0 and
variance 1, which these are. In a recipient two hidden quantities, each one operation of its history's kind on two inputs, decide the class."""
import hashlib

import numpy as np
from scipy import stats

ROWS, ASKED, GRID, HALF = 2048, 256, 65, 4.0
ARMS = ("learned", "blind", "random", "random, again", "true", "other")
STATES = ("8", "new", "replay", "reset", "restart", "all")
"""8: deployed from the snapshot at eight rows. new: the same snapshot goes on with 24 further rows. replay: it goes on with its own eight rows three times. reset: the same 32 rows, operations, prices, remaining work and
draws as new, but the state of the research (graphs, beliefs, memory) is emptied at the fork (R000045/F92). restart: 32 rows from the beginning under the whole budget. all: 2048 rows from the beginning"""


def inputs(seed, d, n=ROWS + ASKED):
    """Rows first, questions behind them -> [n, d]"""
    return np.random.default_rng(int(seed)).normal(0, 1, (n, int(d))).astype(np.float32)


def table(op):
    g = np.linspace(-HALF, HALF, GRID)
    a, b = np.meshgrid(g, g, indexing="ij")
    return np.round(np.asarray(op(a.ravel(), b.ravel()), np.float64).reshape(GRID, GRID), 3).astype(np.float32)


def read(t, a, b):
    """The operation a table stands for"""
    u, v = ((np.clip(np.asarray(x, np.float64), -HALF, HALF) + HALF) * (GRID - 1) / (2 * HALF) for x in (a, b))
    i, j = np.minimum(u.astype(int), GRID - 2), np.minimum(v.astype(int), GRID - 2)
    p, q = u - i, v - j
    return (1 - p) * (1 - q) * t[i, j] + p * (1 - q) * t[i + 1, j] + (1 - p) * q * t[i, j + 1] + p * q * t[i + 1, j + 1]


def recipient(op, key, public_seed, fams, classes, score, ref=512):
    """-> labels of all rows and questions, number of inputs, of classes. Two quantities op(a, b) on inputs of their own"""
    for i in range(200):
        r = np.random.default_rng(int.from_bytes(hashlib.sha256(repr((key, i)).encode()).digest()[:8], "big"))
        d, k, fam = int(r.integers(6, 13)), int(r.integers(2, classes + 1)), str(fams[int(r.integers(len(fams)))])
        X = np.concatenate([inputs(public_seed, d).astype(np.float64), r.normal(0, 1, (ref, d))])
        p = [r.permutation(d)[:2] for _ in range(2)]
        Z = np.stack([op(X[:, a], X[:, b]) for a, b in p], 1)
        s = score(fam, r, (Z - Z[-ref:].mean(0)) / (Z[-ref:].std(0) + 1e-9))
        s = (s - s[-ref:].mean()) / (s[-ref:].std() + 1e-9) + r.choice([0, 0.1, 0.3]) * r.normal(0, 1, len(X))
        y = r.permutation(k)[np.searchsorted(np.quantile(s[-ref:], np.linspace(0, 1, k + 1)[1:-1]), s)]
        if np.bincount(y[:32], minlength=k).max() <= 0.86 * 32 and len(np.unique(y[:8])) >= 2:
            return y[:-ref], d, k, [tuple(int(x) for x in q) for q in p]
    raise RuntimeError(fam)


def pack(histories, key, recipients, fams, classes, score):
    """``histories``: [(operation, training, {arm: function})]; ``recipients``: per history -> public, private (dicts of arrays). ``key``: secret bytes"""
    r = np.random.default_rng(int.from_bytes(hashlib.sha256(b"swap" + key).digest()[:8], "big"))
    H, A = len(histories), len(ARMS)
    pub = {"table": np.zeros((H, A, GRID, GRID), np.float32), "parity_in": np.round(r.normal(0, 1.5, (H, A, 16, 2)), 3), "parity_out": np.zeros((H, A, 16)), "seed": r.integers(0, 2 ** 62, (H, recipients)),
           "d": np.zeros((H, recipients), np.int64), "k": np.zeros((H, recipients), np.int64), "y": np.zeros((H, recipients, ROWS), np.uint8)}
    prv = {"arm": np.zeros((H, A), np.int64), "y": np.zeros((H, recipients, ASKED), np.uint8), "operation": np.array([h[0] for h in histories]), "training": np.array([h[1] for h in histories]), "pairs": np.zeros((H, recipients, 2, 2), np.int64)}
    order = r.permutation(H)                                                                 # the place of a history says nothing
    for i, j in enumerate(order):
        op, training, bodies = histories[j]
        prv["operation"][i], prv["training"][i], prv["arm"][i] = op, training, r.permutation(A)
        for a, w in enumerate(prv["arm"][i]):
            pub["table"][i, a] = table(bodies[ARMS[w]])
            pub["parity_out"][i, a] = read(pub["table"][i, a], *pub["parity_in"][i, a].T)
        for c in range(recipients):
            y, pub["d"][i, c], pub["k"][i, c], prv["pairs"][i, c] = recipient(bodies["true"], (key.hex(), i, c), pub["seed"][i, c], fams, classes, score)
            pub["y"][i, c], prv["y"][i, c] = y[:ROWS], y[ROWS:]
    return pub, prv


def judge(pub, prv, answers):
    """``answers["logp"]`` [H, R, A + 1, S, ASKED, classes]: log probabilities, arms in the order of the tables and last the same procedure WITHOUT any body; states: STATES. ``answers["decision"]`` [H, R, A + 1, S], if
    given: a number for the first paid action after the fork. -> per state and contrast: difference of the loss, the operations of a training averaged first, Student's t over trainings (R000043/F90)"""
    lp = np.asarray(answers["logp"], np.float64)
    if lp.ndim != 6 or lp.shape[4] != ASKED or lp.shape[5] < pub["k"].max():
        raise ValueError("shape of the answers")
    H, R, A, S = lp.shape[:4]
    if (H, R, A) != (*prv["y"].shape[:2], len(ARMS) + 1) or S != len(STATES) or not np.isfinite(lp.max(-1)).all():
        raise ValueError("shape of the answers, or an answer without any probability")
    lp = np.where(np.arange(lp.shape[-1]) < pub["k"][:, :, None, None, None, None], lp, -np.inf)
    if np.abs(np.logaddexp.reduce(lp, -1)).max() > 1e-3:
        raise ValueError("probabilities do not sum to one over the classes of the problem")
    q = np.take_along_axis(lp, np.broadcast_to(prv["y"][:, :, None, None, :, None], (*lp.shape[:-1], 1)).astype(np.int64), -1)[..., 0]
    loss = np.zeros((H, R, A, S))
    raw = -np.maximum(q, np.log(1e-4)).mean(-1)
    for i in range(H):
        loss[i][:, prv["arm"][i]] = raw[i][:, :-1]
    loss[:, :, -1] = raw[:, :, -1]
    names, T = [*ARMS, "none"], sorted(set(prv["training"].tolist()))

    def blocks(d):
        c = np.array([d[prv["training"] == t].mean() for t in T])
        h = float(stats.t.ppf(.975, len(c) - 1) * c.std(ddof=1) / len(c) ** .5)
        return [round(float(c.mean()), 4), round(float(c.mean()) - h, 4), round(float(c.mean()) + h, 4)]
    over = lambda a, b, s: blocks((loss[:, :, names.index(b), s] - loss[:, :, names.index(a), s]).mean(1))
    at = STATES.index
    fork = {f"{x} over {y}": {n: blocks((loss[:, :, i, at(y)] - loss[:, :, i, at(x)]).mean(1)) for i, n in enumerate(names)} for x, y in (("new", "8"), ("new", "replay"), ("new", "reset"), ("new", "restart"))}
    moved = {}
    if "decision" in answers:
        w = np.asarray(answers["decision"])
        if w.shape != (H, R, A, S):
            raise ValueError("shape of the decisions")
        v = np.zeros_like(w)
        for i in range(H):
            v[i][:, prv["arm"][i]] = w[i][:, :-1]
        v[:, :, -1] = w[:, :, -1]
        moved = {f"first paid action differs, new and {y}": {n: round(float((v[:, :, i, at("new")] != v[:, :, i, at(y)]).mean()), 3) for i, n in enumerate(names)} for y in ("replay", "reset")}
    return {"what the state is worth (paired in every arm)": fork, "decisions": moved, "loss": {n: dict(zip(STATES, np.round(loss[:, :, i].mean((0, 1)), 4).tolist())) for i, n in enumerate(names)},
            "over": {f"{a} over {b}": {s: over(a, b, i) for i, s in enumerate(STATES)} for a, b in (("learned", "blind"), ("learned", "random"), ("random, again", "random"), ("learned", "none"), ("learned", "other"), ("true", "none"), ("true", "learned"))},
            "by operation at new": {o: {n: round(float(loss[prv["operation"] == o][:, :, i, 1].mean()), 4) for i, n in enumerate(names)} for o in sorted(set(prv["operation"].tolist()))}}
