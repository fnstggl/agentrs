"""Part D of the test on laws of other sources (results/swm3/v3cpu/DESIGN_ELSEWHERE.md): operations found in a life among volume I, offered to these laws; registered before any part was judged
  elsewhere_joined.py ask PUBLIC LANGUAGES LIVES DIR PART PARTS
  elsewhere_joined.py judge PUBLIC PRIVATE DIR FROZEN.npz
Arms as in join_life.py: sums (corrected theories), free (and free functions on two found parts), kept (and the operations of the own life), alien (operations of a life among functions no book holds), cut (own life without its most used operation), signed (told by me, a bound)"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import elsewhere as EL                                                                       # noqa: E402
import growth as GR                                                                          # noqa: E402
import join_life as JL                                                                       # noqa: E402
from swm2.v3cpu import joins as JO, pins, revise as RV                                       # noqa: E402

AT, ARMS = EL.AT, ("sums", "free", "kept", "alien", "cut", "signed")


def memories(lives, i):
    own, alien = (torch.load(GR.file(lives, "life", q, i), weights_only=False)["joins"] for q in ("own", "alien"))
    top = max(own, key=lambda j: j.use) if own else None
    return {"kept": own, "alien": alien, "cut": [j for j in own if j is not top], "signed": [JO.Join(torch.exp(.45 * JO.AT)[None], JO.AT[None])]}


def ask(pub, languages, lives, d, part, parts):
    for i in range(len(pub["new_X"]))[int(part)::int(parts)]:
        def make():
            m, k, y, life, out = int(pub["new_d"][i]), int(pub["new_k"][i]), pub["new_y"][i].astype(int), int(pub["life"][i]), {}
            U, own = GR.BK.unit(pub["new_X"][i][:, :m].astype(np.float64)), memories(lives, life)
            for n in AT:
                P, W = JL.answers(EL.spoken(languages, "own", max(GR.SIZES), life), own, U[:n], y[:n], k, U[EL.ASK], U[EL.FREE], n)
                out |= {(q, n): p.astype(np.float32) for q, p in P.items()} | {(f"weights {q}", n): w for q, w in W.items()}
            return out
        GR.kept(GR.file(d, "joined", i), make)
        print("joined", i, flush=True)


def contrasts(M):
    """M {arm: [laws, labels]} -> the registered contrasts, positive is better"""
    j = {n: i for i, n in enumerate(AT)}
    few = lambda a, b: (M[b] - M[a])[:, [j[32], j[64]]].mean(1)
    return {"D1 kept over free, mean of 32 and 64": few("kept", "free"), "D2 kept over alien, mean of 32 and 64": few("kept", "alien"), "D3 kept over cut, mean of 32 and 64": few("kept", "cut"),
            "D4 free over sums at 128": (M["sums"] - M["free"])[:, j[128]], "D5 kept over the frozen conventional learner, mean of 32 and 64": few("kept", "conventional")}


def judge(pub, prv, d, frozen):
    y, law = prv["asked_y"].astype(int), prv["law"].tolist()
    U, N, z = list(dict.fromkeys(law)), len(law), np.load(frozen)
    loss = lambda P, i: float(-np.log(np.maximum(P[np.arange(256), y[i]], 1e-4)).mean())
    R = [torch.load(GR.file(d, "joined", i), weights_only=False) for i in range(N)]
    L = {q: np.array([[loss(R[i][q, n].astype(float), i) for n in AT] for i in range(N)]) for q in ARMS}
    L["conventional"] = np.array([[loss(z["arm:conventional"][i, EL.FP.BK.AT.index(n)].astype(float), i) for n in AT] for i in range(N)])
    M = {q: np.stack([v[[i for i in range(N) if law[i] == u]].mean(0) for u in U]) for q, v in L.items()}
    iv = lambda v: [round(float(x), 4) for x in RV.interval(v)]
    C, out, worst = contrasts(M), {}, 0.
    odds = {q: float(EL.ttest_1samp(v, 0).pvalue) if np.ptp(v) > 0 else 1. for q, v in C.items()}
    for i, q in enumerate(sorted(odds, key=odds.get)):
        worst = max(worst, min(1., odds[q] * (len(odds) - i)))
        out[q] = {"interval": iv(C[q]), "holds": iv(C[q])[1] > 0, "chance after Holm": round(worst, 4), "median": round(float(np.median(C[q])), 4), "laws ahead": f"{int((C[q] > 0).sum())} of {len(U)}"}
    say = lambda a, b: {str(n): iv((M[b] - M[a])[:, i]) for i, n in enumerate(AT)}
    return {"registered": out, "harm of kept against sums at 16": say("kept", "sums").get("16"), "laws": len(U), "problems": N, "labels": AT, "loss": {q: np.round(v.mean(0), 4).tolist() for q, v in M.items()},
            "over": {f"{a} over {b}": say(a, b) for a, b in (("free", "sums"), ("kept", "sums"), ("kept", "free"), ("kept", "alien"), ("kept", "cut"), ("alien", "free"), ("signed", "free"), ("signed", "kept"), ("kept", "conventional"))},
            "weight of the operations": {q: np.round([np.mean([R[i][f"weights {q}", n].get("joins", 0) for i in range(N)]) for n in AT], 3).tolist() for q in ("kept", "alien", "signed")}}


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    a = sys.argv[1:]
    if a[0] == "ask":
        os.makedirs(a[4], exist_ok=True)
        ask(dict(np.load(a[1])), *a[2:])
    else:
        print(json.dumps(judge(dict(np.load(a[1])), dict(np.load(a[2])), *a[3:]) | {"receipt": receipt}, indent=1))
