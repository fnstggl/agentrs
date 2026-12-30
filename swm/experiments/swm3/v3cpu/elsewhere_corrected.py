"""Part C of the test on laws of other sources (results/swm3/v3cpu/DESIGN_ELSEWHERE.md): theories with a learned correction of their own systematic error (correction.py), on the problems of parts A and B, registered before either was judged
  elsewhere_corrected.py ask PUBLIC LANGUAGES DIR PART PARTS
  elsewhere_corrected.py judge PUBLIC PRIVATE DIR FROZEN.npz GROW_DIR
Arms: "own sum", "own either" (the same theories, the same sampler with twice as many steps, never a sum: equal numbers of likelihoods), "line sum" (plain straight columns with the correction), "alien sum" (64 and 128 labels); theory alone is "own 28" of part B"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import elsewhere as EL                                                                       # noqa: E402
import growth as GR                                                                          # noqa: E402
from swm2.v3cpu import chains as CH, correction as CO, pins, revise as RV                    # noqa: E402

AT, TOP = EL.AT, max(GR.SIZES)
ARMS = (("own", "sum", AT), ("own", "either", AT), ("line", "sum", AT), ("alien", "sum", (64, 128)))


def ask(pub, languages, d, part, parts):
    for i in range(len(pub["new_X"]))[int(part)::int(parts)]:
        def make():
            m, k, y, out, held = int(pub["new_d"][i]), int(pub["new_k"][i]), pub["new_y"][i].astype(int), {}, {}
            U = GR.BK.unit(pub["new_X"][i][:, :m].astype(np.float64))
            for lang, kind, at in ARMS:
                for n in at:
                    if (lang, n) not in held:
                        M = CH.Speaker([EL.spoken(languages, lang, 0 if lang == "line" else TOP, int(pub["life"][i]))], U[:n], y[:n], k, seed=2000 + i)
                        held[lang, n] = CO.theories(M.by[0], [(v, e) for v, (_, e) in M.search()], U[:n], U[EL.ASK])
                    c = CO.Corrected(*held[lang, n], U[:n], U[EL.ASK], y[:n], k, kind, seed=n)
                    p, share, _ = c.forecasts(**({"warm": 60, "steps": 80, "every": 4} if kind == "either" else {}))
                    alone, free = (sum(float(s) for s, q in zip(share, c.M) if q[j] == 0) for j in (1, 0))
                    out[f"{lang} {kind}", n], out[f"share {lang} {kind}", n] = p.astype(np.float32), (alone, 1 - alone - free, free)
            return out
        GR.kept(GR.file(d, "corrected", i), make)
        print("corrected", i, flush=True)


def contrasts(M):
    """M {arm: [laws, labels]} -> the registered contrasts, positive is better"""
    j = {n: i for i, n in enumerate(AT)}
    lead = lambda a, b, n: (M[b] - M[a])[:, j[n]]
    return {"C1 sum over either .. or at 64": lead("own sum", "own either", 64), "C1 sum over either .. or at 128": lead("own sum", "own either", 128),
            "C2 this lead grows 16 to 128": lead("own sum", "own either", 128) - lead("own sum", "own either", 16),
            "C3 over the frozen conventional learner at 128": lead("own sum", "conventional", 128),
            "C4 experience: over plain columns, both corrected, at 128": lead("own sum", "line sum", 128), "C4 experience: over alien finds, both corrected, at 128": lead("own sum", "alien sum", 128),
            "C5 against the falling lead: gain of plain columns by the correction, 32 to 128": lead("line sum", "line theory", 128) - lead("line sum", "line theory", 32)}


def judge(pub, prv, d, frozen, grown):
    y, law = prv["asked_y"].astype(int), prv["law"].tolist()
    U, N = list(dict.fromkeys(law)), len(law)
    loss = lambda P, i: float(-np.log(np.maximum(P[np.arange(256), y[i]], 1e-4)).mean())
    R, B, z, L = [torch.load(GR.file(d, "corrected", i), weights_only=False) for i in range(N)], [torch.load(GR.file(grown, "grow", i), weights_only=False) for i in range(N)], np.load(frozen), {}
    for lang, kind, at in ARMS:
        L[f"{lang} {kind}"] = np.array([[loss(R[i][f"{lang} {kind}", n].astype(float), i) if n in at else np.nan for n in AT] for i in range(N)])
    for q, a in (("own theory", f"own {TOP}"), ("line theory", "line 0"), ("alien theory", f"alien {TOP}")):
        L[q] = np.array([[loss(B[i][a, n].astype(float), i) for n in AT] for i in range(N)])
    for q in ("conventional", "own"):
        L["conventional" if q == "conventional" else "frozen own"] = np.array([[loss(z["arm:" + q][i, EL.FP.BK.AT.index(n)].astype(float), i) for n in AT] for i in range(N)])
    M = {q: np.stack([v[[i for i in range(N) if law[i] == u]].mean(0) for u in U]) for q, v in L.items()}
    iv = lambda v: [round(float(x), 4) for x in RV.interval(v)]
    C, out, worst = contrasts(M), {}, 0.
    odds = {q: float(EL.ttest_1samp(v, 0).pvalue) for q, v in C.items()}
    for i, q in enumerate(sorted(odds, key=odds.get)):
        worst = max(worst, min(1., odds[q] * (len(odds) - i)))
        out[q] = {"interval": iv(C[q]), "holds": iv(C[q])[1] > 0, "chance after Holm": round(worst, 4), "median": round(float(np.median(C[q])), 4), "laws ahead": f"{int((C[q] > 0).sum())} of {len(U)}"}
    say = lambda a, b: {str(n): iv((M[b] - M[a])[:, i]) for i, n in enumerate(AT) if np.isfinite((M[b] - M[a])[:, i]).all()}
    grow = lambda a, b, p, q: iv((M[b] - M[a])[:, AT.index(q)] - (M[b] - M[a])[:, AT.index(p)])
    return {"registered": out, "harm at 16 against the theory alone": {"interval": say("own sum", "own theory")["16"], "holds (lower bound above -.02)": say("own sum", "own theory")["16"][1] > -.02}, "laws": len(U), "problems": N, "labels": AT, "loss": {q: [None if not np.isfinite(x) else round(float(x), 4) for x in v.mean(0)] for q, v in M.items()},
            "over": {f"{a} over {b}": say(a, b) for a, b in (("own sum", "own either"), ("own sum", "own theory"), ("own sum", "conventional"), ("own theory", "conventional"), ("own sum", "frozen own"), ("own sum", "line sum"), ("own sum", "alien sum"), ("line sum", "line theory"), ("line sum", "conventional"), ("own either", "conventional"))},
            "lead over the conventional learner, change": {a: {f"{p} to {q}": grow(a, "conventional", p, q) for p, q in ((16, 32), (32, 64), (64, 128), (32, 128)) if p in AT and q in AT} for a in ("own sum", "own theory", "line sum")},
            "share alone, both, function alone": {f"{a} {b}": [[round(float(x), 3) for x in np.mean([R[i][f"share {a} {b}", n] for i in range(N)], 0)] for n in at] for a, b, at in ARMS}}


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    a = sys.argv[1:]
    if a[0] == "ask":
        os.makedirs(a[3], exist_ok=True)
        ask(dict(np.load(a[1])), *a[2:])
    else:
        print(json.dumps(judge(dict(np.load(a[1])), dict(np.load(a[2])), *a[3:]) | {"receipt": receipt}, indent=1))
