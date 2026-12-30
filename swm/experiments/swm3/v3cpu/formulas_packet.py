"""BOOK1: the book of physics formulas as a closed packet for any learner (results/swm3/v3cpu/DESIGN_FORMULAS.md)
  formulas_packet.py draw SALT PUBLIC PRIVATE        41 lived problems of volume I with 1,024 labels each; asked: two new problems of every formula of volumes II and III and one more of every lived formula, in one shuffled order, 128 labels each; inputs between 1 and 5 as in the public list, in unknown units with an unknown zero, classes of varied size, noise 0, .1 or .3
  formulas_packet.py answer PUBLIC OUT               my frozen learner; reads the public file and nothing else
  formulas_packet.py judge PUBLIC PRIVATE FILE ...   losses and intervals over formulas
An answer file holds arm:NAME [problems, labels, 256, 5]: probabilities at the asked rows after the first 16, 24, 32, 64, 128 labels (classes above k: 0). Every problem is answered by itself: from the lived problems and its own rows, not from other
asked problems; at n labels only the first n are used. Rows 0 to 127 of a problem have labels, 128 to 255 are inputs only, 256 to 511 are asked. It may hold one:NAME [problems, 2, 256, 5]: ONE computation locked at the first 16 labels, its reading
renewed from the first 16 and the first 32; "one:NAME, cut" (its learned part exchanged for an untaught one, places and labels the same) and "one:NAME, restored" (put back: refused unless equal to one:NAME to the bit). work:NAME [problems]: seconds
or evaluations with all rejects, any unit, one unit a file"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.investigation import sources as S                                                  # noqa: E402
from swm2.v3cpu import book as BK, formulas as FM, pins, revise as RV, sharp as SP, single as SI      # noqa: E402

D, K, PAID, ASK, LOCK, ONE = 14, 5, 128, slice(256, 512), 16, (16, 32)


def draw(salt):
    pad = lambda X: np.pad(X, ((0, 0), (0, D - X.shape[1]))).astype(np.float32)
    lived, r = [n for n in FM.F if n.startswith("I.")], S.rng("v3 book order", salt)
    new = [(n, j) for n in FM.F if not n.startswith("I.") for j in range(2)] + [(n, "again") for n in lived]
    order = r.permutation(len(new))
    P, Q = [FM.problem(n, (salt, "lived"), cuts="varied") for n in lived], [FM.problem(new[i][0], (salt, "asked", new[i][1]), cuts="varied") for i in order]
    pub = {"past_X": np.stack([pad(q[0][:1024]) for q in P]), "past_y": np.stack([q[1][:1024] for q in P]).astype(np.uint8), "past_d": np.array([q[0].shape[1] for q in P]), "past_k": np.array([q[2] for q in P]),
           "new_X": np.stack([pad(q[0][:512]) for q in Q]), "new_y": np.stack([q[1][:PAID] for q in Q]).astype(np.uint8), "new_d": np.array([q[0].shape[1] for q in Q]), "new_k": np.array([q[2] for q in Q]), "labels": np.array(BK.AT)}
    prv = {"asked_y": np.stack([q[1][ASK] for q in Q]).astype(np.uint8), "value": np.stack([q[3][:512] for q in Q]).astype(np.float32), "formula": np.array([new[i][0] for i in order]), "met": np.array([new[i][1] == "again" for i in order]),
           "columns": np.array([json.dumps(q[4].tolist()) for q in Q]), "past_formula": np.array(lived), "salt": np.array(salt)}
    return pub, prv


def answer(pub, out, limit=None):
    """One life through the lived problems in their order, as in ``formulas_life.py``; then every asked problem by itself with that memory and trust. The alien memory is found by the same learner in as many problems of its own making, with as many inputs"""
    torch.set_num_threads(1)
    know = {"own": {}, "alien": {}, "untaught": {}, "person": BK.person()}
    L = BK.Life(know)
    for p in range(len(pub["past_X"]))[:limit]:
        d, k, y = int(pub["past_d"][p]), int(pub["past_k"][p]), pub["past_y"][p].astype(int)
        X = pub["past_X"][p][:, :d].astype(np.float64)
        U = BK.unit(X)
        for n, arms, tops, _ in L.forecast(U, y, k, U[512:1024], seed=p):
            L.score(n, arms, tops, slice(0, 512), y[512:1024], d, n == BK.AT[-1])
        c, _ = BK.store(know["own"], f"lived {p}", X, y, k)
        know["untaught"][f"untaught {p}"] = BK.blank(len(c), p)
        aX, ay, ak, _, _ = FM.problem(f"alien {p}", ("packet",), law=(len(c), FM.alien(len(c), ("packet", p))), cuts="varied")
        BK.store(know["alien"], f"alien {p}", aX, ay, ak)
        print("lived", p + 1, flush=True)
    A, N = {}, len(pub["new_X"])
    for i in range(N)[:limit]:
        d, k = int(pub["new_d"][i]), int(pub["new_k"][i])
        U = BK.unit(pub["new_X"][i][:, :d].astype(np.float64))
        for j, (n, arms, _, _) in enumerate(L.forecast(U, pub["new_y"][i].astype(int), k, U[ASK], seed=1000 + i)):
            for q, P in arms.items():
                A.setdefault(q, np.zeros((N, len(BK.AT), 256, K), np.float32))[i, j, :, :k] = L.mix(q, n, P)
        y, one = pub["new_y"][i].astype(int), lambda q, v: A.setdefault(q, np.zeros((N, len(ONE), 256, K), np.float32))[i].__setitem__((..., slice(0, k)), v)
        for q, items in know.items():
            z = time.process_time()
            R, H = SI.recall(items, U[:LOCK], y[:LOCK], k, 1000 + i, L.blur[q])
            g = SI.lock(R, H, U[128:256])
            A.setdefault(f"work:{q}", np.zeros(N, np.float32))[i] = time.process_time() - z
            here = SI.reading(R, *g, U[:32], y, U[ASK], ONE)
            one(f"one:{q}", here)
            if q == "own":
                T, *h = SI.cut(R, *g)
                one("one:own, cut", SI.reading(T, *h, U[:32], y, U[ASK], ONE))
                one("one:own, restored", SI.reading(SP.Sharp({g[0]: items[g[0]]}, U[:LOCK], y[:LOCK], k, blur=L.blur[q]), *g, U[:32], y, U[ASK], ONE))
        print("asked", i + 1, flush=True)
    np.savez_compressed(out + ".part.npz", **{q if ":" in q else f"arm:{q}": v for q, v in A.items()}, receipt=np.array(json.dumps(pins.preflight())))
    os.replace(out + ".part.npz", out)


def judge(pub, prv, files, ref=()):
    """Mixtures (arm:) and single graphs (one:) apart; ``ref``: arms every other one is compared with, beside the conventional learner"""
    y, name, met = prv["asked_y"].astype(int), prv["formula"], prv["met"]
    L, G = {}, {}
    for f in files:
        z, tag = np.load(f), os.path.splitext(os.path.basename(f))[0]
        for q in z.files:
            if q.startswith(("arm:", "one:")):
                p, many = z[q].astype(float), len(BK.AT) if q.startswith("arm:") else len(ONE)
                if p.shape != (len(y), many, 256, K) or (p < 0).any() or np.abs(p.sum(-1) - 1).max() > 1e-3 or any(p[i, :, :, int(k):].any() for i, k in enumerate(pub["new_k"])):
                    raise ValueError(f"{f} {q}: not probabilities of the classes")
                if q.endswith(", restored") and not np.array_equal(z[q], z[q.removesuffix(", restored")]):
                    raise ValueError(f"{f} {q}: not the locked graph")
                (L if q.startswith("arm:") else G)[f"{tag}/{q[4:]}"] = -np.log(np.maximum(np.take_along_axis(p, y[:, None, :, None], 3)[..., 0], 1e-4)).mean(2)
    out, fam = {}, FM.families()                                                             # the same ordering under another name is no new computation (review R000098, F147); told to the judge only
    known, kin = {fam[n] for n in FM.F if n.startswith("I.")}, np.array([fam[n] for n in name.tolist()])
    old = np.array([f in known for f in kin])
    for group, W, unit in (("new families only (volumes II and III, no ordering of volume I)", ~met & ~old, kin), ("new formulas (volumes II and III)", ~met, name), ("old orderings under new names", ~met & old, kin), ("formulas lived once (volume I)", met, name)):
        F = list(dict.fromkeys(unit[W].tolist()))
        if len(F) < 2:
            continue
        M = {a: np.stack([v[W & (unit == f)].mean(0) for f in F]) for a, v in L.items()}
        say = lambda d: {str(n): [round(float(v), 4) for v in RV.interval(d[:, j])] for j, n in enumerate(BK.AT)}
        base = [a for a in M if a.endswith("/conventional")]
        out[group] = {"units": len(F), "problems": int(W.sum()), "loss": {a: np.round(v.mean(0), 4).tolist() for a, v in M.items()}, "over": {f"{a} over {b}": say(M[b] - M[a]) for a in M for b in dict.fromkeys([*base, *[r for r in ref if r in M]]) if a != b}}
        M = {a: np.stack([v[W & (unit == f)].mean(0) for f in F]) for a, v in G.items()}
        if M:                                                                                # every own graph against every other one of the same file
            out[group]["one graph"] = {"loss": {a: np.round(v.mean(0), 4).tolist() for a, v in M.items()}, "over": {f"{a} over {b}": {str(n): [round(float(v), 4) for v in RV.interval((M[b] - M[a])[:, j])] for j, n in enumerate(ONE)}
                                                                                                                 for a in M if a.endswith("/own") for b in M if b.split("/")[0] == a.split("/")[0] and a != b}}
    return out


if __name__ == "__main__":
    receipt = pins.preflight()
    a = sys.argv[1:]
    if a[0] == "draw":
        pub, prv = draw(a[1])
        np.savez_compressed(a[2], **pub)
        np.savez_compressed(a[3], **prv)
        print({q: v.shape for q, v in pub.items()})
    elif a[0] == "answer":
        answer(dict(np.load(a[1])), a[2])
    else:
        files = [f for f in a[3:] if not f.startswith("ref=")]
        print(json.dumps({"read_with": receipt, **judge(dict(np.load(a[1])), dict(np.load(a[2])), files, [f[4:] for f in a[3:] if f.startswith("ref=")])}, indent=1))
