"""Kinds that nobody marks: a stream of past problems from several kinds, shuffled, without boundaries, names or twins; new problems of the same kinds and of absent ones (DESIGN_STREAMS.md, R000083/F132).
streams.py draw SALT STREAMS PUBLIC PRIVATE
streams.py answer PUBLIC FOLDER STREAM ...          reads the public file only
streams.py told PUBLIC PRIVATE FOLDER STREAM ...    privileged: the kinds of the past problems are given
streams.py judge PUBLIC PRIVATE FOLDER"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import kinds as KP                                                                           # noqa: E402
from swm2.investigation import sources as S                                                  # noqa: E402
from swm2.v3cpu import kinds as KI, manner as MA, pins, revise as RV                         # noqa: E402

FEW, ABSENT, EACH, NEW, ASK, AT = 4, 2, 256, 16, slice(KP.PAID, KP.PAID + KP.ASKED), KP.AT
POOL = dict(rounds=300, weight=4., over=1.8)
FIND = dict(G=6, rounds=40)
WIDE = .1                                                                                    # the pooled reader keeps this share of the belief beside the kinds


def draw(salt, count, each=EACH, new=NEW):
    count, g = int(count), S.rng("v3 streams readouts", salt)
    pool = [KI.Readout(g) for _ in range(256)]
    of = {R.W.tobytes(): j for j, R in enumerate(pool)}
    kinds, _ = KI.draw(salt, count * (FEW + ABSENT))
    pub, prv = [], []
    for s in range(count):
        ops = [KI.either(op) for op, _ in kinds[s * (FEW + ABSENT):(s + 1) * (FEW + ABSENT)]]
        r, a, b = S.rng("v3 streams order", salt, s), {}, {}
        for part, use, n, asked in (("past", ops[:FEW], each * FEW, 0), ("new", ops, new * len(ops), KP.ASKED)):
            D, o = KI.world(use, (salt, "stream", part, s), n, KP.SEEN if part == "past" else KP.PAID, asked, pool=pool), r.permutation(n)
            a |= {f"{part}_x": D["x"][o].astype(np.float16), f"{part}_v": D["v"][o].astype(np.float16), f"{part}_r": np.array([of[w.tobytes()] for w in D["W"]], np.uint8)[o], f"{part}_y": D["y"][o, :D["rows"]].astype(np.uint8)}
            b[f"{part}_kind"] = (np.arange(n) % len(use))[o]
            if asked:
                b["asked_y"] = D["y"][o, KP.PAID:].astype(np.uint8)
        pub.append(a), prv.append(b)
    st = lambda L: {q: np.stack([d[q] for d in L]) for q in L[0]}
    return st(pub) | {f"readout_{q}": np.array([getattr(R, q) for R in pool]) for q in KP.R_KEYS}, st(prv) | {"salt": np.array(salt)}


def learned(pub, s, folder):
    """The pooled learner and the kinds it found, from the stream alone"""
    f = os.path.join(folder, f"found.{s}.npz")
    if not os.path.exists(f):
        P, t = KP.problems(pub, "past", s), time.time()
        M, _ = MA.practise(MA.Manner(), P, **POOL)
        a, t = time.time() - t, time.time()
        Q, book = MA.sorted_out(M, P, seed=s, **FIND)
        np.savez(f + f".{os.getpid()}.npz", m=np.stack([q.m.numpy() for q in (M, *Q.parts)]), L=np.stack([q.L.numpy() for q in (M, *Q.parts)]), share=Q.share, seconds=np.array([a, time.time() - t]), book=np.array(json.dumps(book)))
        os.replace(f + f".{os.getpid()}.npz", f)
    z, out = np.load(f), []
    for m, L in zip(z["m"], z["L"]):
        out.append(MA.Manner())
        out[-1].m, out[-1].L = torch.tensor(m), torch.tensor(L)
    return out[0], out[1:], z["share"], z["seconds"]


def answer(pub, s, folder):
    """Forecasts of every part apart and what each had said of the labels: which part speaks is decided later, from ``evidence`` alone"""
    pooled, parts, share, sec = learned(pub, s, folder)
    T, t = KP.problems(pub, "new", s), time.time()
    keep = [i for i, w in enumerate(share) if w > .02]
    said = [KP.forecasts(M, T, ASK, s) for M in (pooled, *(parts[i] for i in keep), MA.Manner())]
    return {"p": np.stack([p for p, _ in said]).astype(np.float16), "evidence": np.stack([e for _, e in said]), "share": share[keep] / share[keep].sum(), "seconds": np.array([*sec, time.time() - t])}


def told(pub, prv, s, folder):
    """The marks given: every kind learned from its own 256 problems on top of the pooled reader; a new problem of kind i is read by reader i"""
    pooled, *_ = learned(pub, s, folder)
    P, T, out = KP.problems(pub, "past", s), KP.problems(pub, "new", s), None
    for i in range(FEW):
        M, _ = MA.practise(pooled, MA.part(P, np.flatnonzero(prv["past_kind"][s] == i)), rounds=100, weight=24., over=1.8, seed=s)
        at = np.flatnonzero(prv["new_kind"][s] == i)
        p, _ = KP.forecasts(M, MA.part(T, at), ASK, s)
        out = np.zeros((p.shape[0], len(T["y"]), *p.shape[2:]), np.float16) if out is None else out
        out[:, at] = p
    return {"p": out}


def spoken(z, how, kind=None, seed=0):
    """Forecasts of the learner [labels, problems, questions, C] when the parts are weighed by: ``evidence`` (what each had said of this problem's labels), ``blind`` (shares only), ``crossed`` (the weights of a problem of another kind)"""
    share, E = np.r_[WIDE, (1 - WIDE) * z["share"]], z["evidence"][:-1]                      # the last part is the reader without experience
    l = np.log(share)[:, None, None] + (0 if how == "blind" else 1) * E
    w = np.exp(l - l.max(0))
    w /= w.sum(0)
    if how == "crossed":
        r = np.random.default_rng(seed)
        w = w[:, :, [int(r.choice(np.flatnonzero((kind != k) & (kind < FEW)))) for k in kind]]
    return (w[..., None, None] * z["p"][:-1].astype(float)).sum(0), w


def judge(pub, prv, folder):
    n, L, seconds, right = len(prv["asked_y"]), {}, [], []
    for s in range(n):
        z, k, y = np.load(os.path.join(folder, f"stream.{s}.npz")), prv["new_kind"][s], prv["asked_y"][s]
        said = {"none": z["p"][-1], "pooled": z["p"][0], "found": spoken(z, "evidence")[0], "blind": spoken(z, "blind")[0], "crossed": spoken(z, "crossed", k, s)[0], "told": np.load(os.path.join(folder, f"told.{s}.npz"))["p"]}
        for a, p in said.items():
            l = KP.loss(p, y)                                                                # [labels, problems]
            for part, at in (("recurring", k < FEW), ("absent", k >= FEW)):
                if a != "told" or part == "recurring":
                    L.setdefault((part, a), []).append(l[:, at].mean(1))
        w = spoken(z, "evidence")[1]                                                         # do problems of one kind go the same way? chance that two problems of a kind share their first part, against two of different kinds
        for j in (2, 4, 6):
            q = w[1:, j][:, k < FEW]
            q, c = q / np.maximum(q.sum(0), 1e-9), k[k < FEW]
            G, same = q.T @ q, c[:, None] == c[None]
            right.append((j, G[same & ~np.eye(len(c), dtype=bool)].mean(), G[~same].mean()))
        seconds.append(z["seconds"])
    V = {q: np.array(v) for q, v in L.items()}                                               # [streams, labels]
    say = lambda d: [round(float(x), 4) for x in RV.interval(d)] + [int((d > 0).sum())]
    C = {f"{part}: {a} over {b}": {str(m): say(V[part, b][:, j] - V[part, a][:, j]) for j, m in enumerate(AT)} for part in ("recurring", "absent") for a, b in
         (("found", "pooled"), ("found", "blind"), ("found", "crossed"), ("told", "found"), ("told", "pooled"), ("pooled", "none")) if (part, a) in V and (part, b) in V}
    low = lambda q, *at, over=0.: all(C[q][str(m)][1] > over for m in at)
    return {"streams": n, "labels": AT, "loss": {f"{part}: {a}": np.round(v.mean(0), 4).tolist() for (part, a), v in V.items()}, "contrasts": C,
            "two problems go to the same part, of one kind and of two": {str(AT[j]): [round(float(np.mean([r[i] for r in right if r[0] == j])), 3) for i in (1, 2)] for j in (2, 4, 6)},
            "seconds: pooled, finding kinds, answers": np.round(np.mean(seconds, 0)).tolist(),
            "verdicts": {"1 kinds found in the stream help problems of the same kinds: found over pooled at 8, 16, 24": low("recurring: found over pooled", 8, 16, 24),
                         "2 by what the labels say: found over blind and over crossed at 8, 16, 24": low("recurring: found over blind", 8, 16, 24) and low("recurring: found over crossed", 8, 16, 24),
                         "3 as good as with the marks: found no worse than told by .005 at 8, 16, 24": all(C["recurring: told over found"][str(m)][2] < .005 for m in (8, 16, 24)),
                         "4 harmless on absent kinds: found over pooled above -.01 everywhere": low("absent: found over pooled", *AT, over=-.01)}}


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    torch.set_num_threads(1)
    if a[0] == "draw":
        pub, prv = draw(a[1], a[2])
        np.savez_compressed(a[3], **pub), np.savez_compressed(a[4], **prv)
        print({q: v.shape for q, v in pub.items()})
    elif a[0] == "judge":
        print(json.dumps({"read_with": receipt, **judge(dict(np.load(a[1])), dict(np.load(a[2])), a[3])}, indent=1).replace("\n    ", " "))
    else:
        pub, private = dict(np.load(a[1])), a[0] == "told"
        folder, S_ = a[3 if private else 2], a[4 if private else 3:]
        os.makedirs(folder, exist_ok=True)
        for s in map(int, S_):
            f = os.path.join(folder, f"{'told' if private else 'stream'}.{s}.npz")
            if not os.path.exists(f):
                np.savez_compressed(f + ".part.npz", **(told(pub, dict(np.load(a[2])), s, folder) if private else answer(pub, s, folder)))
                os.replace(f + ".part.npz", f)
                print("finished", a[0], s, flush=True)
