"""Blind challenge for a researcher (contract: independent challenge; R000036/F83). Two problems, "twins", share their first 8 rows to the last bit, inputs and answers, so any researcher is in the same state and has the
same loss on both. The inputs of all later rows are the same too; only the answers follow two different laws. What is right for one twin is wrong for the other, and only messages after row 8 can tell.
Among them, unmarked, are null pairs: ``same`` (one law for both; a different computation for the twins is a reaction to noise) and ``noise`` (answers after row 8 follow no law; nothing beats the base rate, every
change is wasted).

This file is public: how twins are made from laws, what is handed over, how answers are judged. The laws of the challenge and its key are not: only their hashes are published before the researcher is frozen.
A law is a function of examples x [n, 8 positions, 4 numbers] -> scores [n]; classes are its quantiles."""
import hashlib
import json

import numpy as np

L, CH, C, FIRST = 8, 4, 4, 8
KINDS = ("reversed", "same", "noise")
NEED = ("own", "restart", "stop", "reweight", "fixed", "late", "graph", "blind", "noprobe")
WHAT = {"own": "the whole researcher", "restart": "a fresh start from all bought rows, no carried state", "stop": "nothing done after row 8 but buying the same rows: what stood at row 8 is fitted to them", "reweight": "only the weights of the ensemble follow the new rows",
        "fixed": "the strongest affordable control without reading (the whole library with its leave-one-out weights, or the fixed 64)", "late": "every message after row 8 from the twin, deployment on the own rows",
        "graph": "only the proposed graph of the twin, everything else the own", "blind": "rival trained without messages after row 8", "noprobe": "no trials, their work given back"}


class Refused(ValueError):
    pass


def examples(r, n):
    """Inputs in one of four looks; the look says nothing about the law"""
    x = r.normal(size=(n, L, CH))
    s = int(r.integers(4))
    if s == 1:
        x = np.eye(CH)[r.integers(0, CH, (n, L))] * 2 - .5 + .3 * x
    elif s == 2:
        x[:, 1:] = .6 * x[:, 1:] + .8 * x[:, :-1]
    elif s == 3:
        x = x * np.exp(.5 * r.normal(size=(n, L, 1)))
    return x.astype(np.float32)


def twins(r, laws, kind, n=128, q=256, ref=2048, noise=.05, most=.35):
    """One pair -> public (X, y of both, k, Xq) and private (yq of both) parts. ``laws``: function of a generator -> a fresh law"""
    for _ in range(400):
        k, x = int(r.integers(2, C + 1)), examples(r, ref + q + 6 * n)
        f = [laws(r)]
        f.append(laws(r) if kind != "same" else f[0])
        z = [np.asarray(g(x), float) + 1e-6 * x[:, 0, 0] for g in f]
        rank = [np.argsort(np.argsort(a)) for a in z]
        if any(len(np.unique(np.round(a, 5))) < 5 for a in z) or (kind != "same" and abs(np.corrcoef(rank)[0, 1]) > most):
            continue
        names = r.permutation(k)
        y = [names[np.searchsorted(np.quantile(a[:ref], np.arange(1, k) / k), a)] for a in z]
        flip = r.random(len(x)) < noise
        y = [np.where(flip, r.integers(0, k, len(x)), a) for a in y]
        pool, Q = np.arange(ref + q, len(x)), slice(ref, ref + q)
        start = pool[y[0][pool] == y[1][pool]][:FIRST]                                        # the twins agree on the first eight rows
        if len(start) < FIRST or len(set(y[0][start])) < 2:
            continue
        rows = np.concatenate([start, pool[~np.isin(pool, start)][:n - FIRST]])
        Y, Yq = [a[rows].copy() for a in y], [a[Q].copy() for a in y]
        if kind == "noise":
            for a, b in zip(Y, Yq):
                a[FIRST:], b[:] = r.integers(0, k, n - FIRST), r.integers(0, k, q)
        return dict(X=x[rows], y=np.stack(Y), k=k, Xq=x[Q]), dict(yq=np.stack(Yq), kind=kind)
    raise RuntimeError("no pair of laws found")


def make(laws, key, pairs=96, share=(.5, .25, .25), **how):
    """-> what the researcher gets, what the judge keeps. Which pair is of which kind stays with the judge"""
    r = np.random.default_rng(np.frombuffer(hashlib.sha256(key).digest(), np.uint32))
    kinds = r.permutation(np.repeat(KINDS, [round(pairs * s) for s in share]))
    P = [twins(r, laws, k, **how) for k in kinds]
    pub = {k: np.stack([p[k] for p, _ in P]) for k in ("X", "y", "k", "Xq")}
    return pub, {"yq": np.stack([p["yq"] for _, p in P]), "kind": np.array([p["kind"] for _, p in P])}


def digest(a):
    h = hashlib.sha256()
    for k in sorted(a):
        v = np.ascontiguousarray(a[k])
        h.update(json.dumps([k, str(v.dtype), v.shape]).encode() + v.tobytes())
    return h.hexdigest()


def judge(pub, private, answers, margin=.01, rounds=4000):
    """``answers`` {condition: {"logp" [pairs, 2, q, C], "graph" [pairs, 2] names of what was deployed, "action" [pairs, 2] what was done after row 8, "work" [pairs, 2] whole units, everything charged}},
    and "digest": that of the public part they were computed from. Losses by pair, both twins alike -> report"""
    if answers.get("digest") != digest(pub):
        raise Refused("answers to other rows")
    A = {k: v for k, v in answers.items() if k != "digest"}
    if set(NEED) - set(A):
        raise Refused(f"conditions missing: {sorted(set(NEED) - set(A))}")
    P, q, y, kind = len(pub["k"]), pub["Xq"].shape[1], private["yq"], private["kind"]
    on, loss = np.arange(C)[None] < pub["k"][:, None], {}
    for c, a in A.items():
        l = np.asarray(a["logp"], float)
        if l.shape != (P, 2, q, C) or np.isnan(l).any() or not np.allclose((np.exp(l) * on[:, None, None]).sum(-1), 1, atol=1e-3):
            raise Refused(f"{c}: forecasts are no probabilities over the classes of the problem")
        if np.asarray(a["work"]).dtype.kind not in "iu" or (np.asarray(a["work"]) <= 0).any():
            raise Refused(f"{c}: work is charged in positive whole units")
        loss[c] = -np.clip(np.take_along_axis(l, y[..., None], -1)[..., 0], -20, 0).mean(2)      # [pairs, 2]
    if any((np.asarray(A[c]["work"]) > np.asarray(A["own"]["work"]) * 1.001).any() for c in ("late", "graph")):
        raise Refused("an exchange costs more than the original")
    r = np.random.default_rng(0)

    def interval(d):
        d = d.mean(1)
        b = d[r.integers(0, len(d), (rounds, len(d)))].mean(1)
        return [round(float(v), 4) for v in (d.mean(), np.quantile(b, .025), np.quantile(b, .975))]
    out = {}
    for t in KINDS:
        i = kind == t
        differ = lambda c, f: round(float(np.mean([a[0] != a[1] for a in np.asarray(A[c][f])[i]])), 3)
        out[t] = {"pairs": int(i.sum()), "loss": {c: round(float(v[i].mean()), 4) for c, v in loss.items()}, "own over": {c: interval(v[i] - loss["own"][i]) for c, v in loss.items() if c != "own"},
                  "twins deploy different graphs": differ("own", "graph"), "twins act differently": differ("own", "action"), "work of own": float(np.mean(np.asarray(A["own"]["work"])[i]))}
    o, rivals = out["reversed"]["own over"], [c for c in A if c not in ("own", "late", "graph")]
    s = min(rivals, key=lambda c: o[c][0])
    harm = {t: max(0.0, -min(out[t]["own over"][c][0] for c in ("stop", "reweight", "fixed"))) for t in ("same", "noise")}
    v = "SUPPORTED" if o[s][0] >= margin and o[s][1] > 0 and o["late"][1] > 0 and o["graph"][1] > 0 and harm["noise"] <= margin else "UNSUPPORTED" if o[s][2] < margin or o["late"][2] <= 0 or o["graph"][2] <= 0 else "INCONCLUSIVE"
    return {"verdict": v, "strongest control": s, "harm on null pairs": {k: round(x, 4) for k, x in harm.items()}, "only the weights are needed": bool(o["reweight"][1] <= 0), **out}
