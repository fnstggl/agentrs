"""Blind challenge C3 for research where rows are plenty and trainings scarce (asked for by the GPU worker, 2026-12-28 15:39 UTC). Two problems, "twins", share their first 128 rows, inputs and answers, to the last bit: what is
read from rows cannot tell them apart, only what trainings on the later rows bring back. Protocol, public part, judge; laws, kinds and answers to the queries stay with the judge until the forecasts are in.

  differ  two different laws; the later rows have the same inputs and other answers
  same    one law, but other later rows: outcomes heard from the twin should do no harm
  noise   answers after row 128 follow no law: nothing that is paid for can help

Handed over: a seed for the inputs of every pair, which of its rows are the problem's, and the answers. ``rows`` makes the arrays."""
import hashlib

import numpy as np

from . import transfer as TR
from .challenge import C, Refused, digest

FIRST, N, Q, POOL = 128, 2048, 256, 8192
KINDS = ("differ", "same", "noise")
NEED = {"own": "the investigator hears its own trainings", "twin": "it hears the outcomes of the twin's trainings, for its own graphs", "mute": "it is told rows only", "evolution": "chance changes of the best, the rival",
        "practice": "a policy trained apart that is told nothing about the problem", "deploy": "the first graphs only"}


def pair(r, mechanism, i, kind, noise=.05, most=.35):
    for t in range(400):
        k, seed = int(r.integers(2, C + 1)), int(r.integers(2 ** 31))
        x = TR.inputs(seed, 0, POOL - TR.Q).astype(float)
        a = mechanism(r, i)
        f = [a[2](r)]
        b = a if kind != "differ" else next(m for m in (mechanism(r, int(r.integers(10 ** 6))) for _ in range(10 ** 4)) if m[0] != a[0])
        f.append(b[2](r) if kind == "differ" else f[0])
        z = [g(x) for g in f]
        rank = [np.argsort(np.argsort(v)) for v in z]
        if kind == "differ" and abs(np.corrcoef(rank)[0, 1]) > most:
            continue
        names = r.permutation(k)
        y = [names[np.searchsorted(np.quantile(v, np.arange(1, k) / k), v)] for v in z]
        flip, other = r.random(POOL) < noise, r.integers(0, k, POOL)
        y = [np.where(flip, other, v) for v in y]
        order = r.permutation(np.arange(Q, POOL))
        start = order[y[0][order] == y[1][order]][:FIRST]
        rest = order[~np.isin(order, start)]
        if len(start) < FIRST or np.bincount(y[0][start], minlength=k).min() < 8:
            continue
        later = [rest[:N - FIRST]] * 2 if kind != "same" else [rest[:N - FIRST], rest[N - FIRST:2 * (N - FIRST)]]
        at = [np.concatenate([start, l]) for l in later]
        Y, Yq = [v[j].copy() for v, j in zip(y, at)], [v[:Q].copy() for v in y]
        if kind == "noise":
            for u, v in zip(Y, Yq):
                u[FIRST:], v[:] = r.integers(0, k, N - FIRST), r.integers(0, k, Q)
        return dict(seed=seed, k=k, at=np.stack(at).astype(np.uint16), y=np.stack(Y).astype(np.uint8)), dict(yq=np.stack(Yq).astype(np.uint8), kind=kind, family=f"{a[0]}/{b[0]}")
    raise RuntimeError("no pair found")


def make(mechanism, key, share=(48, 8, 8)):
    """``mechanism(r, i)`` -> (family, structure, draw), draw(r) -> law. -> public, private"""
    r = np.random.default_rng(np.frombuffer(hashlib.sha256(key).digest(), np.uint32))
    P = [pair(r, mechanism, i, kind) for i, kind in enumerate(np.repeat(KINDS, share))]
    P = [P[i] for i in r.permutation(len(P))]
    return tuple({k: np.stack([p[j][k] for p in P]) for k in P[0][j]} for j in (0, 1))


def rows(pub):
    """-> X [pairs, 2, 2048, 8, 4], Xq [pairs, 256, 8, 4] (the queries of both twins are the same)"""
    x = [TR.inputs(s, 0, POOL - TR.Q) for s in pub["seed"]]
    return np.stack([a[i.astype(int)] for a, i in zip(x, pub["at"])]), np.stack([a[:Q] for a in x])


def judge(pub, private, answers, margin=.01, rounds=4000):
    """``answers``: "digest" and for every condition of ``NEED`` "NAME/logp" [pairs, 2, 256, C] and "NAME/work" [pairs, 2], whole operations with everything charged -> report"""
    if answers.get("digest") != digest(pub):
        raise Refused("answers to other rows")
    miss = [f"{c}/{w}" for c in NEED for w in ("logp", "work") if f"{c}/{w}" not in answers]
    if miss:
        raise Refused(f"missing: {miss}")
    r, kind, L, W = np.random.default_rng(0), private["kind"], {}, {}
    for c in sorted({a.split("/")[0] for a in answers if "/" in a}):
        l = np.asarray(answers[f"{c}/logp"], float)
        if l.shape != (len(kind), 2, Q, C):
            raise Refused(f"{c}: shape {l.shape}")
        L[c] = np.stack([TR._loss(l[:, t], private["yq"][:, t], pub["k"], c) for t in (0, 1)], 1).mean(1)
        W[c] = np.asarray(answers[f"{c}/work"])
        if W[c].dtype.kind not in "iu" or W[c].shape != (len(kind), 2) or (W[c] <= 0).any():
            raise Refused(f"{c}: work is charged in positive whole units")
    if (W["own"].mean(1) > W["evolution"].mean(1) * 1.01).any() or (W["own"] > W["twin"] * 1.01).any():
        raise Refused("the investigator was given more work than its rival or its own exchange")

    def interval(d):
        b = d[r.integers(0, len(d), (rounds, len(d)))].mean(1)
        return [round(float(v), 4) for v in (d.mean(), np.quantile(b, .025), np.quantile(b, .975))]
    out = {t: {"pairs": int((kind == t).sum()), "loss": {c: round(float(v[kind == t].mean()), 4) for c, v in L.items()}, "own over": {c: interval(v[kind == t] - L["own"][kind == t]) for c, v in L.items() if c != "own"}} for t in KINDS if (kind == t).any()}
    d = out["differ"]["own over"]
    harm = max(0.0, -out["noise"]["own over"]["deploy"][0]) if "noise" in out else None
    better = d["evolution"][0] >= margin and all(d[c][1] > 0 for c in ("evolution", "twin", "mute", "practice"))
    v = "SUPPORTED" if better and harm is not None and harm <= margin else "UNSUPPORTED" if d["evolution"][2] < margin or d["twin"][2] <= 0 else "INCONCLUSIVE"
    return {"verdict": v, "harm of research on noise": None if harm is None else round(harm, 4), "work": {c: float(w.mean()) for c, w in W.items()}, **out}
