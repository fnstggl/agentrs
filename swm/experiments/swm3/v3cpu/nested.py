"""Twins g(f(a, b), c) for the shared path (src/swm2/v3cpu/nested.py)
nested.py pack SECRET OUTER_SALT HISTORIES_SALT HISTORIES_DIR EACH PUBLIC REPLIES PRIVATE     the outer operations are drawn from OUTER_SALT
nested.py judge PUBLIC PRIVATE FILE.npz [ARM:OVER:ARM ...]     FILE: ``arm:NAME`` [pairs, 2 twins, 256 questions, 4] probabilities; intervals over histories"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import nested as NE, pins, population as PO, revise as RV                    # noqa: E402


def material(salt, folder):
    """Operations and words of every history, the most used words first"""
    import founder as FO
    H, F, W = len(json.load(open(os.path.join(FO.OUT, f"POPULATION_{salt}.json")))["operations"]) // 2, [], []
    for h in range(H):
        z, kin = np.load(os.path.join(folder, f"words.{h}.npz")), json.load(open(os.path.join(folder, f"life.{h}.json")))["kin"]
        F.append(tuple(FO.operations(salt, h).values()))
        W.append({b: [(m, z[f"{b}|{m}"]) for m in sorted(kin[b], key=lambda m: (-len(kin[b][m]), m))] for b in NE.BANKS[:2]})
    return F, W


def exchanged(z):
    """Arms that exist for both blocks as one: ``X/same`` (chosen and fitted on one block) and ``X/other`` (chosen on one block, fitted on the other), as pairs of arms to be averaged in loss"""
    out = {}
    for a in z:
        if a.startswith("arm:") and "chosen on A" in a and "fitted on" in a:
            b = a.replace("chosen on A", "chosen on B").replace("fitted on A", "fitted on ?").replace("fitted on B", "fitted on A").replace("fitted on ?", "fitted on B")
            if b in z:
                out[a[4:].replace(", chosen on A", "").replace(", one, fitted on A", "/same").replace(", one, fitted on B", "/other")] = (a[4:], b[4:])
    return out


def judge(pub, prv, z, ask=(), groups=None):
    """``groups``: {name: which twins of which pairs [pairs, 2]}; without them the two of NESTED1"""
    y, un, h, away = prv["yq"], prv["unseen"], pub["history"], prv["away"]
    groups = groups or {"shared": un == 0, "unseen": un == 1}
    H, out, L = sorted(set(h.tolist())), {}, {}
    for a in z:
        if a.startswith("arm:"):
            p = np.maximum(z[a].astype(float), 1e-6)
            l = -np.log(np.take_along_axis(p / p.sum(-1, keepdims=True), y[..., None].astype(int), -1)[..., 0])          # [pairs, twins, questions]
            w = np.broadcast_to(away[:, None], l.shape)
            L[a[4:]] = {"beyond": (l * w).sum(-1) / w.sum(-1), "within": (l * ~w).sum(-1) / (~w).sum(-1)}
    for a, (b, c) in exchanged(z).items():
        L[a] = {q: (L[b][q] + L[c][q]) / 2 for q in L[b]}
    for kind, w in groups.items():
        unit = lambda v: np.array([v[h == i][w[h == i]].mean() for i in H])
        out[kind] = {"loss beyond the border": {a: round(float(unit(v["beyond"]).mean()), 4) for a, v in L.items()}, "loss within": {a: round(float(unit(v["within"]).mean()), 4) for a, v in L.items()}}
        for q in ask:
            a, b = q.split(":OVER:")
            d = unit(L[b]["beyond"]) - unit(L[a]["beyond"])
            out[kind][f"{a} over {b}"] = [round(float(x), 4) for x in RV.interval(d)] + [int((d > 0).sum())]
    return out


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    if a[0] == "pack":
        F, W = material(a[3], a[4])
        n = len(F)
        G = list(PO.draw(a[2], 2 * n)[0].values())
        pub, rep, prv = NE.pack(a[1], F, W, G, [((h + 5) % n, (h + 1) % n) for h in range(n)], int(a[5]), E.HELD_FAM)
        np.savez_compressed(a[6], **NE.compact(pub)), np.savez_compressed(a[7], **rep), np.savez_compressed(a[8], **prv)
        print({q: v.shape for q, v in pub.items()})
    else:
        print(json.dumps({"read_with": receipt, **judge(dict(np.load(a[1])), dict(np.load(a[2])), dict(np.load(a[3])), a[4:])}, indent=1).replace("\n    ", " "))
