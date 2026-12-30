"""BOOK1: the book of physics formulas as a closed packet for any learner (results/swm3/v3cpu/DESIGN_FORMULAS.md)
  formulas_packet.py draw SALT PUBLIC PRIVATE        41 lived problems of volume I with 1,024 labels each; asked: two new problems of every formula of volumes II and III and one more of every lived formula, in one shuffled order, 128 labels each; every input on a range of its own (``ranges="moved"``), classes of varied size
  formulas_packet.py answer PUBLIC OUT               my frozen learner; reads the public file and nothing else
  formulas_packet.py judge PUBLIC PRIVATE FILE ...   losses and intervals over formulas
An answer file holds arm:NAME [problems, labels, 256, 5]: probabilities at the asked rows after the first 16, 24, 32, 64, 128 labels (classes above k: 0). Every problem is answered by itself: from the lived problems and its own rows, not from other
asked problems; at n labels only the first n are used. Rows 0 to 127 of a problem have labels, 128 to 255 are inputs only, 256 to 511 are asked"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.investigation import sources as S                                                  # noqa: E402
from swm2.v3cpu import book as BK, formulas as FM, pins, revise as RV                        # noqa: E402

D, K, PAID, ASK = 14, 5, 128, slice(256, 512)


def draw(salt):
    pad = lambda X: np.pad(X, ((0, 0), (0, D - X.shape[1]))).astype(np.float32)
    lived, r = [n for n in FM.F if n.startswith("I.")], S.rng("v3 book order", salt)
    new = [(n, j) for n in FM.F if not n.startswith("I.") for j in range(2)] + [(n, "again") for n in lived]
    order = r.permutation(len(new))
    P, Q = [FM.problem(n, (salt, "lived"), cuts="varied", ranges="moved") for n in lived], [FM.problem(new[i][0], (salt, "asked", new[i][1]), cuts="varied", ranges="moved") for i in order]
    pub = {"past_X": np.stack([pad(q[0][:1024]) for q in P]), "past_y": np.stack([q[1][:1024] for q in P]).astype(np.uint8), "past_d": np.array([q[0].shape[1] for q in P]), "past_k": np.array([q[2] for q in P]),
           "new_X": np.stack([pad(q[0][:512]) for q in Q]), "new_y": np.stack([q[1][:PAID] for q in Q]).astype(np.uint8), "new_d": np.array([q[0].shape[1] for q in Q]), "new_k": np.array([q[2] for q in Q]), "labels": np.array(BK.AT)}
    prv = {"asked_y": np.stack([q[1][ASK] for q in Q]).astype(np.uint8), "value": np.stack([q[3][:512] for q in Q]).astype(np.float32), "formula": np.array([new[i][0] for i in order]), "met": np.array([new[i][1] == "again" for i in order]),
           "columns": np.array([json.dumps(q[4].tolist()) for q in Q]), "past_formula": np.array(lived), "salt": np.array(salt)}
    return pub, prv


def answer(pub, out, limit=None):
    """One life through the lived problems in their order, as in ``formulas_life.py``; then every asked problem by itself with that memory, habit and trust"""
    torch.set_num_threads(1)
    know = {"own": {}, "untaught": {}, "person": BK.person()}
    L = BK.Life(know)
    for p in range(len(pub["past_X"]))[:limit]:
        d, k, y = int(pub["past_d"][p]), int(pub["past_k"][p]), pub["past_y"][p].astype(int)
        X = pub["past_X"][p][:, :d].astype(np.float64)
        U = BK.unit(X)
        for n, arms, tops, _ in L.forecast(U, y, k, U[512:1024], seed=p):
            L.score(n, arms, tops, slice(0, 512), y[512:1024], d, n == BK.AT[-1])
        c, _ = BK.store(know["own"], f"lived {p}", X, y, k)
        know["untaught"][f"untaught {p}"] = BK.blank(len(c), p)
        print("lived", p + 1, flush=True)
    A, N = {}, len(pub["new_X"])
    for i in range(N)[:limit]:
        d, k = int(pub["new_d"][i]), int(pub["new_k"][i])
        U = BK.unit(pub["new_X"][i][:, :d].astype(np.float64))
        for j, (n, arms, _, _) in enumerate(L.forecast(U, pub["new_y"][i].astype(int), k, U[ASK], seed=1000 + i)):
            for q, P in arms.items():
                A.setdefault(q, np.zeros((N, len(BK.AT), 256, K), np.float32))[i, j, :, :k] = L.mix(q, n, P)
        print("asked", i + 1, flush=True)
    np.savez_compressed(out + ".part.npz", **{f"arm:{q}": v for q, v in A.items()}, receipt=np.array(json.dumps(pins.preflight())))
    os.replace(out + ".part.npz", out)


def judge(pub, prv, files, ref=()):
    y, name, met = prv["asked_y"].astype(int), prv["formula"], prv["met"]
    L = {}
    for f in files:
        z, tag = np.load(f), os.path.splitext(os.path.basename(f))[0]
        for q in z.files:
            if q.startswith("arm:"):
                p = z[q].astype(float)
                if p.shape != (len(y), len(BK.AT), 256, K) or (p < 0).any() or np.abs(p.sum(-1) - 1).max() > 1e-3 or any(p[i, :, :, int(k):].any() for i, k in enumerate(pub["new_k"])):
                    raise ValueError(f"{f} {q}: not probabilities of the classes")
                L[f"{tag}/{q[4:]}"] = -np.log(np.maximum(np.take_along_axis(p, y[:, None, :, None], 3)[..., 0], 1e-4)).mean(2)
    out = {}
    for group, W in (("new formulas (volumes II and III)", ~met), ("formulas lived once (volume I)", met)):
        F = list(dict.fromkeys(name[W].tolist()))
        M = {a: np.stack([v[W & (name == f)].mean(0) for f in F]) for a, v in L.items()}
        say = lambda d: {str(n): [round(float(v), 4) for v in RV.interval(d[:, j])] for j, n in enumerate(BK.AT)}
        base = [a for a in M if a.endswith("/conventional")]
        out[group] = {"formulas": len(F), "loss": {a: np.round(v.mean(0), 4).tolist() for a, v in M.items()}, "over": {f"{a} over {b}": say(M[b] - M[a]) for a in M for b in dict.fromkeys([*base, *[r for r in ref if r in M]]) if a != b}}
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
