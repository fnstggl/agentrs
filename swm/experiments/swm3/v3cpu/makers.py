"""A kind held as a learned maker of operations against a covariance (results/swm3/v3cpu/DESIGN_MAKER.md). The packet and its judge are those of kinds.py
makers.py answer PUBLIC FOLDER KIND ...           my learners; the public file only
makers.py told PUBLIC PRIVATE FOLDER KIND ...     privileged: covariance of 3,000 true operations; 20,000 true operations as hypotheses
makers.py judge PUBLIC PRIVATE FOLDER"""
import glob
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
from swm2.v3cpu import kinds as KI, maker as MK, manner as MA, pins, revise as RV            # noqa: E402

AT, ASK, PAST = KP.AT, slice(KP.PAID, KP.PAID + KP.ASKED), KP.PAST
CODES = 8192
MAKE = dict(steps=2000, lr=7e-3, check=250)
LONG = dict(rounds=1200, weight=4., over=1.8, check=50)                                                # the covariance with as much time as the maker


def kept(f, make):
    """A learner from the folder, or learned and put there"""
    if not os.path.exists(f):
        t = time.process_time()
        M, book = make()
        torch.save({"M": M, "seconds": time.process_time() - t, "book": book}, f + f".{os.getpid()}")
        os.replace(f + f".{os.getpid()}", f)
    z = torch.load(f, weights_only=False)
    return z["M"], round(z["seconds"], 1), z["book"]


def forecasts(M, T, seed):
    """-> [labels, problems, questions, C]"""
    return np.stack([MK.forecast(M, T, l, ASK, seed=seed + l, codes=CODES) if isinstance(M, MK.Maker) else MA.answers(M, T, l, ASK, seed=seed)[0] for l in AT])


def learners(pub, i, folder):
    def P(j, m=PAST):
        D = KP.problems(pub, "mixed") if j is None else KP.problems(pub, "past", j)
        return MA.part(D, np.arange(min(m, len(D["y"]))))
    n = len(pub["past_y"])
    maker = lambda j, m=PAST: (lambda: MK.schooled(P(j, m), seed=0 if j is None else j, **MAKE))
    cov = lambda j: (lambda: MA.practise(MA.Manner(), P(j), **LONG))
    f = lambda *q: os.path.join(folder, ".".join(map(str, q)) + ".pt")
    return {"maker, own 1024": (f("maker", i, 1024), maker(i)), "maker, own 256": (f("maker", i, 256), maker(i, 256)), "maker, own 64": (f("maker", i, 64), maker(i, 64)), "maker, mixed": (f("maker", "mixed"), maker(None)),
            "maker, foreign": (f("maker", (i + 1) % n, 1024), maker((i + 1) % n)), "covariance, own 1024": (f("covariance", i), cov(i)), "covariance, mixed": (f("covariance", "mixed"), cov(None))}


def answer(pub, i, folder):
    T, out, facts = KP.problems(pub, "new", i), {}, {"seconds": {}, "book": {}}
    for a, (f, make) in learners(pub, i, folder).items():
        M, sec, book = kept(f, make)
        t = time.process_time()
        out[a] = forecasts(M, T, i).astype(np.float16)
        facts["seconds"][a], facts["book"][a] = [sec, round(time.process_time() - t, 1)], [round(float(b[1]), 4) for b in book]
        if a == "maker, own 1024":                                                           # after 8 labels: 24 new ones, the twin's replies, the old ones again
            y = T["y"].copy()
            y[:, 8:32] = pub["crossed_y"][i]
            out["crossed"] = MK.forecast(M, {**T, "y": y}, 32, ASK, seed=i + 32, codes=CODES)[None].astype(np.float16)
    return out, facts


def exact(op, T, seed, count=20000):
    """The kind known: true operations as hypotheses, either sign -> [labels, problems, questions, C]; and the likeness of the kind's operations"""
    g, fs = np.random.default_rng(seed), []
    while len(fs) < count:
        f = op(g)
        if f is not None:
            fs.append(f)
    P = np.zeros((len(AT), len(T["y"]), KP.ASKED, KI.C), np.float32)
    cu, cq = MA.heard(T, slice(0, KP.PAID)), torch.as_tensor(T["curves"][:, ASK])
    for b in range(len(T["y"])):
        U = torch.tensor(np.stack([f(T["x"][b]) for f in fs]), dtype=torch.float32)
        l = MA.fits(U[None, :, :KP.PAID], cu[b:b + 1])[0].clamp(min=1e-6).log()
        q = torch.stack([MA.fits(U[None, :, ASK], cq[b:b + 1, :, c])[0] for c in range(KI.C)], 2)
        for a, m in enumerate(AT):
            P[a, b] = torch.einsum("s,sqc->qc", torch.softmax(l[:, :m].sum(1), 0), q).numpy()
    return P


def judge(pub, prv, folder):
    y, L, sec = prv["asked_y"], {}, {}
    for i in range(len(y)):
        for f in (f"kind.{i}.npz", f"told.{i}.npz"):
            z = np.load(os.path.join(folder, f))
            for a in z.files:
                if a != "facts":
                    L.setdefault(a, []).append(KP.loss(z[a], y[i]))                          # [labels, problems]
            if "facts" in z.files:
                for a, s in json.loads(str(z["facts"]))["seconds"].items():
                    sec.setdefault(a, []).append(s)
    J, V = {m: j for j, m in enumerate(AT)}, {a: np.array(v) for a, v in L.items()}          # [kinds, labels, problems]
    say = lambda d: [round(float(q), 4) for q in RV.interval(d)] + [int((d > 0).sum())]
    over = lambda a, b, w=None: {str(m): say((V[b][:, J[m]] - V[a][:, J[m]]).mean(1) if w is None else np.array([(V[b][i, J[m]] - V[a][i, J[m]])[w[i]].mean() for i in range(len(y))])) for m in AT}
    top = "maker, own 1024"
    near = np.array([likeness(pub, prv, i) for i in range(len(y))])                          # [kinds, problems]: how like the most similar past operation of the kind
    far = near <= np.median(near, 1, keepdims=True)
    C = {f"{top} over {b}": over(top, b) for b in ("covariance, own 1024", "covariance, mixed", "maker, mixed", "maker, foreign", "maker, own 256", "covariance told", "exact")}
    C |= {"maker, own 256 over maker, own 64": over("maker, own 256", "maker, own 64"), "maker, mixed over covariance, mixed": over("maker, mixed", "covariance, mixed"), "maker, own 256 over covariance, own 1024": over("maker, own 256", "covariance, own 1024"),
          f"{top} over covariance, own 1024, operations least like any past one": over(top, "covariance, own 1024", far)}
    low = lambda q, *at: all(C[q][str(m)][1] > 0 for m in at)
    j = J[32]
    return {"kinds": len(y), "labels": AT, "loss": {a: np.round(v.mean((0, 2)), 4).tolist() for a, v in V.items()}, "contrasts": C,
            "after 8 labels, 24 more: own labels over the twin's": say((V["crossed"][:, 0] - V[top][:, j]).mean(1)), "24 more over none": say((V[top][:, J[8]] - V[top][:, j]).mean(1)),
            "lead over the learned covariance, change": {f"{a} to {b}": say(((V["covariance, own 1024"] - V[top])[:, J[b]] - (V["covariance, own 1024"] - V[top])[:, J[a]]).mean(1)) for a, b in ((0, 8), (8, 24), (24, 48))},
            "likeness to the nearest past operation, median": round(float(np.median(near)), 3), "seconds [learning, all answers]": {a: np.round(np.mean(s, 0)).tolist() for a, s in sec.items()},
            "by kind, over the learned covariance at 8, 24, 48": np.round((V["covariance, own 1024"] - V[top]).mean(2)[:, [J[8], J[24], J[48]]], 3).tolist(),
            "verdicts": {"1 a maker is the better form of a kind: over the covariance learned from the same past with as much time, at 8, 24, 48": low(f"{top} over covariance, own 1024", 8, 24, 48),
                         "2 better than any covariance could be: over the covariance of 3,000 true operations at 8, 24, 48": low(f"{top} over covariance told", 8, 24, 48),
                         "3 experience with the kind, not capacity: over the maker of a mixed past and of a foreign kind at 8, 24, 48": low(f"{top} over maker, mixed", 8, 24, 48) and low(f"{top} over maker, foreign", 8, 24, 48),
                         "4 it grows: 1024 over 256 and 256 over 64 past problems at 8 and 24": low(f"{top} over maker, own 256", 8, 24) and low("maker, own 256 over maker, own 64", 8, 24),
                         "5 it goes on using labels: 24 more labels after 8 over none, and over the twin's": say((V[top][:, J[8]] - V[top][:, j]).mean(1))[1] > 0 and say((V["crossed"][:, 0] - V[top][:, j]).mean(1))[1] > 0}}


def likeness(pub, prv, i, points=400):
    """For every new operation the largest correlation (either sign) with a past operation of its kind; both are drawn again from the generator with the packet's salt"""
    salt, n, new = str(prv["salt"]), len(pub["past_y"]), KP.NEW
    g = S.rng("v3 kinds readouts", salt)
    pool = [KI.Readout(g) for _ in range(256)]
    op = KI.either(KI.draw(salt, n)[0][i][0])
    x = np.random.default_rng(0).normal(size=(points, 2))
    U = []
    for key, count, rows, asked in (("past", PAST, KP.SEEN, 0), ("new", new, KP.PAID, KP.ASKED)):
        r, u = S.rng("v3 kinds problems", salt, key, i), []
        for _ in range(count):
            u.append(KI.problem(op, r, rows, asked, pool, probe=x)["probe"])
        u = np.array(u)
        U.append((u - u.mean(1, keepdims=True)) / (u.std(1, keepdims=True) + 1e-9))
    c = np.abs(U[1] @ U[0].T / points).max(1)
    return np.r_[c, c][prv["order"][i]]


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    torch.set_num_threads(1)
    pub = dict(np.load(a[1]))
    if a[0] == "judge":
        print(json.dumps({"read_with": receipt, **judge(pub, dict(np.load(a[2])), a[3])}, indent=1).replace("\n    ", " "))
        raise SystemExit
    private = a[0] == "told"
    folder = a[3 if private else 2]
    os.makedirs(folder, exist_ok=True)
    if private:
        salt = str(np.load(a[2])["salt"])
        K = KI.draw(salt, len(pub["past_y"]))[0]
    for i in map(int, a[4 if private else 3:]):
        f = os.path.join(folder, f"{'told' if private else 'kind'}.{i}.npz")
        if os.path.exists(f):
            continue
        if private:
            T, op = KP.problems(pub, "new", i), KI.either(K[i][0])
            out = {"covariance told": forecasts(KP.told_prior(K[i][0], i), T, i).astype(np.float16), "exact": exact(op, T, i).astype(np.float16)}
        else:
            out, facts = answer(pub, i, folder)
            out["facts"] = np.array(json.dumps({**facts, "code": receipt}))
        np.savez_compressed(f + f".{os.getpid()}.npz", **out)
        os.replace(f + f".{os.getpid()}.npz", f)
        print("finished", a[0], i, flush=True)
