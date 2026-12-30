"""Laws from sources the learner never met (laws.py: chemistry, biology, engineering, statistics, economics, geometry, astronomy), asked of learners that are frozen already (results/swm3/v3cpu/DESIGN_ELSEWHERE.md)
  elsewhere.py draw SALT PUBLIC PRIVATE          two problems of every law whose ordering is met nowhere else, shuffled, in the format of the asked half of BOOK1: 128 rows with labels, 128 without, 256 asked
  elsewhere.py grow PUBLIC LANGUAGES DIR PART PARTS      the languages of growth.py (4 to 28 finds of volume I) and their controls, each alone, 16 to 128 labels
  elsewhere.py judge PUBLIC PRIVATE DIR [FILE ...]       FILE: answers in the format of BOOK1 (the frozen answer program run on PUBLIC); intervals over laws
The frozen BOOK1 learner itself is run by its own clone: book_answer.py new PUBLIC DIR .. with its languages and trust of volume I in DIR"""
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import ttest_1samp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import formulas_packet as FP                                                                 # noqa: E402
import growth as GR                                                                          # noqa: E402
from swm2.investigation import sources as S                                                  # noqa: E402
from swm2.v3cpu import chains as CH, formulas as FM, laws as LA, pins, revise as RV           # noqa: E402

AT, D, PAID, ASK, FREE = (16, 32, 64, 128), FP.D, FP.PAID, FP.ASK, slice(128, 256)


def draw(salt):
    names, r = LA.fresh(), S.rng("v3 elsewhere order", salt)
    new = [(n, j) for n in names for j in range(2)]
    order = r.permutation(len(new))
    Q = [FM.problem(new[i][0], (salt, "elsewhere", new[i][1]), law=LA.L[new[i][0]], cuts="varied") for i in order]
    pub = {"new_X": np.stack([np.pad(q[0][:512], ((0, 0), (0, D - q[0].shape[1]))).astype(np.float32) for q in Q]), "new_y": np.stack([q[1][:PAID] for q in Q]).astype(np.uint8), "new_d": np.array([q[0].shape[1] for q in Q]), "new_k": np.array([q[2] for q in Q]),
           "labels": np.array(FP.BK.AT), "life": np.array([(names.index(new[i][0]) + 2 * new[i][1]) % GR.FOLDS for i in order])}
    prv = {"asked_y": np.stack([q[1][ASK] for q in Q]).astype(np.uint8), "value": np.stack([q[3][:512] for q in Q]).astype(np.float32), "law": np.array([new[i][0] for i in order]), "salt": np.array(salt)}
    return pub, prv


def spoken(d, kind, t, i):
    """A frozen language: ``growth.ask`` builds them the same way"""
    if kind in ("person", "line"):
        return getattr(CH, kind)()
    G = torch.load(GR.file(d, "language", "own" if kind == "flat" else kind, t, i), weights_only=False)[0]
    return CH.Grammar(G.scales, G.bends) if kind == "flat" else G


ALL = [("line", 0), ("person", 0), *[("own", t) for t in GR.SIZES], *[(k, max(GR.SIZES)) for k in ("alien", "again", "counted", "flat")]]      # no random curves: they do harm and measure nothing (V108)


def grow(pub, languages, d, part, parts):
    for i in range(len(pub["new_X"]))[int(part)::int(parts)]:
        def make():
            m, k, y, out = int(pub["new_d"][i]), int(pub["new_k"][i]), pub["new_y"][i].astype(int), {}
            U = GR.BK.unit(pub["new_X"][i][:, :m].astype(np.float64))
            for kind, t in ALL:
                L = spoken(languages, kind, t, int(pub["life"][i]))
                for n in AT:
                    M = CH.Speaker([L], U[:n], y[:n], k, seed=2000 + i)
                    H = M.search()
                    w, P = M.forecasts(H, U[ASK])
                    h = M.lock(H, U[FREE])
                    out[f"{kind} {t}", n], out[f"one {kind} {t}", n] = np.einsum("h,hrk->rk", w, P).astype(np.float32), M.reading(h, U[:n], y, U[ASK], (n,))[0].astype(np.float32)
                    out[f"graph {kind} {t}", n], out[f"work {kind} {t}", n] = json.dumps([h[0], CH.listed(h[1])]), M.by[0].tried
            return out
        GR.kept(GR.file(d, "grow", i), make)
        print("grow", i, flush=True)


def judge(pub, prv, d, files=()):
    y, law, N = prv["asked_y"].astype(int), prv["law"].tolist(), len(prv["law"])
    U, L = list(dict.fromkeys(law)), {}
    loss = lambda P, i: float(-np.log(np.maximum(P[np.arange(256), y[i]], 1e-4)).mean())
    R = [torch.load(GR.file(d, "grow", i), weights_only=False) for i in range(N)]
    for q in dict.fromkeys(q for q, _ in R[0] if not q.startswith(("graph", "work"))):
        L[q] = np.array([[loss(R[i][q, n].astype(float), i) for n in AT] for i in range(N)])
    for f in files:
        z = np.load(f)
        for q in z.files:
            if q.startswith("arm:"):
                L["frozen " + q[4:]] = np.array([[loss(z[q][i, FP.BK.AT.index(n)].astype(float), i) for n in AT] for i in range(N)])
    M = {q: np.stack([v[[j for j in range(N) if law[j] == u]].mean(0) for u in U]) for q, v in L.items()}
    say = lambda v: {str(n): [round(float(x), 4) for x in RV.interval(v[:, j])] for j, n in enumerate(AT)}
    top, few = max(GR.SIZES), GR.FEW
    pairs = [(f"own {top}", f"{k} {t}") for k, t in ALL if (k, t) != ("own", top)] + [(f"counted {top}", "person 0"), (f"alien {top}", "line 0"), (f"again {top}", f"own {few}")]
    over = {f"{w}{a} over {w}{b}": say(M[w + b] - M[w + a]) for w in ("", "one ") for a, b in pairs if w + a in M and w + b in M}
    grown = lambda v, a, b: [round(float(x), 4) for x in RV.interval(v[:, AT.index(b)] - v[:, AT.index(a)])]
    over |= {f"{w}own {top} over {w}{b}, change with labels": {f"{i} to {j}": grown(M[w + b] - M[f"{w}own {top}"], i, j) for i, j in ((16, 64), (64, 128), (16, 128))} for w in ("", "one ") for b in ("line 0", f"alien {top}", f"own {few}", f"again {top}") if w + b in M}
    F = [q for q in M if q.startswith("frozen ")]
    over |= {f"{a} over {b}": say(M[b] - M[a]) for a in F if a in ("frozen own", "frozen own, words") for b in F if a != b and "alone" not in b}
    if "frozen own" in M:
        g = M["frozen conventional"] - M["frozen own"]
        over["frozen lead over conventional grows"] = {f"{a} to {b}": grown(g, a, b) for a, b in ((16, 32), (32, 64), (64, 128), (16, 64), (16, 128))}
    def odds(v):
        """Two sided chance of a mean this far from 0 (t, laws as units), for Holm's correction over the registered contrasts"""
        return float(ttest_1samp(v, 0).pvalue)
    j64 = AT.index(64)
    reg = {"P1 frozen own over conventional at 64": lambda: M["frozen conventional"][:, j64] - M["frozen own"][:, j64], "P2 this lead grows 16 to 64": lambda: (M["frozen conventional"] - M["frozen own"])[:, j64] - (M["frozen conventional"] - M["frozen own"])[:, 0], "P3 frozen own over alien at 64": lambda: M["frozen alien"][:, j64] - M["frozen own"][:, j64],
           "B1 own over line at 64": lambda: M["line 0"][:, j64] - M[f"own {top}"][:, j64], "B1 this lead grows 16 to 128": lambda: (M["line 0"] - M[f"own {top}"])[:, -1] - (M["line 0"] - M[f"own {top}"])[:, 0], "B2 own over alien at 64": lambda: M[f"alien {top}"][:, j64] - M[f"own {top}"][:, j64],
           "B3 28 finds over 4 at 64": lambda: M[f"own {few}"][:, j64] - M[f"own {top}"][:, j64], "B3 28 laws over 28 finds of 4 laws at 64": lambda: M[f"again {top}"][:, j64] - M[f"own {top}"][:, j64], "B4 one graph of 64, own over line": lambda: M["one line 0"][:, j64] - M[f"one own {top}"][:, j64], "B4 one graph of 64, own over alien": lambda: M[f"one alien {top}"][:, j64] - M[f"one own {top}"][:, j64]}
    if 64 in AT:
        reg = {q: f() for q, f in reg.items() if q[0] == "B" or "frozen own" in M}
        order, worst = sorted(reg, key=lambda q: odds(reg[q])), 0.
        for i, q in enumerate(order):
            worst = max(worst, min(1., odds(reg[q]) * (len(order) - i)))
            v = [round(float(x), 4) for x in RV.interval(reg[q])]
            reg[q] = {"interval": v, "holds": v[1] > 0, "chance after Holm": round(worst, 4), "median": round(float(np.median(reg[q])), 4), "laws ahead": f"{int((reg[q] > 0).sum())} of {len(U)}"}
    source = [u.split("/")[0] for u in U]
    lead = {s_: {q: np.round((M[b] - M[a])[[i for i, z in enumerate(source) if z == s_]].mean(0), 3).tolist() for q, a, b in (("own over alien", f"own {top}", f"alien {top}"), ("own over line", f"own {top}", "line 0"), ("frozen own over conventional", "frozen own", "frozen conventional")) if a in M and b in M} for s_ in dict.fromkeys(source)}
    return {"registered": reg if 64 in AT else None, "laws": len(U), "problems": N, "labels": AT, "loss": {q: np.round(v.mean(0), 4).tolist() for q, v in M.items()}, "over": over, "by source, means only": lead}


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    a = sys.argv[1:]
    if a[0] == "draw":
        pub, prv = draw(open(a[1]).read().strip() if os.path.exists(a[1]) else a[1])
        np.savez_compressed(a[2], **pub)
        np.savez_compressed(a[3], **prv)
        print({q: v.shape for q, v in pub.items()})
    elif a[0] == "grow":
        os.makedirs(a[3], exist_ok=True)
        grow(dict(np.load(a[1])), *a[2:])
    else:
        print(json.dumps({"read_with": receipt, **judge(dict(np.load(a[1])), dict(np.load(a[2])), a[3], a[4:])}, indent=1))
