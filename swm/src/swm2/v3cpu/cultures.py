"""Parts of the world ("cultures") whose origins are made with one and the same operation the learner has no word for: other inputs, other units, other questions every time, the operation is what stays. A learner lives
through one origin after another. What does it invent, does it keep it, and does the next origin cost less because of it?

  given     the operations people gave it
  within    and one it invents for every origin anew, from that origin's problems only
  carried   and the words it has invented in earlier origins of this culture, validated on an origin that took no part in the fit, revised since
  others    the same with the words of another culture
  bank      the words of all cultures together: the right one has to be told from the others by evidence
  told      the operation itself (privileged)"""
import numpy as np
import torch

from . import invent as IN
from . import lives as LI
from . import programs as PG
from . import relations as RE

ARMS = ("given", "within", "carried", "others", "bank", "told")
CUTS = (8, 16, 32)


def problems(key, c, g, T, fams, op):
    return LI.life((*key, c, g), 1, T, fams=fams, steps=1, unknown=True, taste=(op,))[0]


@torch.no_grad()
def judged(m, eps, Z):
    """Losses of the sequential learner that sees each problem in the quantities Z -> [cultures, cuts]"""
    out = []
    for ep, z in zip(eps, Z):
        z = torch.as_tensor(z)[None]
        n = ep["X"].shape[1]
        o, _ = m.acquire(z[:, :n], ep["y"], ep["k"], CUTS, z[:, n:], False)
        out.append([float(-RE.right(x[0], ep["yq"]).mean()) for x in o])
    return out


def live(m, space, key, ops, N=8, T=9, fams=None, arms=ARMS, D=20, say=None):
    """``arms`` in the order of ARMS. One world of ``len(ops)`` cultures -> rows {origin, culture, arm, loss [T - 1][cuts], used, words} and what became of every proposal"""
    C, rows = len(ops), []
    voc, taste = [IN.Vocabulary(space=space, seed=c) for c in range(C)], {a: [PG.Taste() for _ in range(C)] for a in arms}
    for g in range(N):
        P = [problems(key, c, g, T, fams, ops[c]) for c in range(C)]
        words = {"given": lambda c: {}, "within": lambda c: {}, "carried": lambda c: voc[c].words, "others": lambda c: voc[(c + 1) % C].words, "told": lambda c: {"true": LI.UNKNOWN[ops[c]]},
                 "bank": lambda c: {f"{n}:{i}": w for i in range(C) for n, w in voc[i].words.items()}}
        same = {} if any(v.words for v in voc) else {a: "within" for a in ("carried", "others", "bank") if a in arms}      # nothing carried yet: the same learner
        L = {}
        for a in arms:                                                                       # what is proposed for this origin from its own problems is the same for all that carry words
            if a not in same:
                L[a] = [PG.Library(m, taste=taste[a][c], words=words[a](c), space=None if a in ("given", "told") else space, like=L["within"][c] if a in ("carried", "others", "bank") and "within" in L else None) for c in range(C)]
        loss = {a: [] for a in L}
        for t in range(T):
            eps = [P[c][t] for c in range(C)]
            for a, l in L.items():
                if t:
                    loss[a].append(judged(m, eps, [l[c].quantities(np.concatenate([ep["raw"][0], ep["rawq"][0]]), D) for c, ep in enumerate(eps)]))
                if t < T - 1:
                    for c, ep in enumerate(eps):
                        l[c].rest(ep["raw"][0], ep["y"][0].numpy(), int(ep["k"][0]), ep["sd"][0].numpy() > 0)
        for a, b in same.items():
            loss[a], L[a] = loss[b], L[b]
        for c in range(C):
            for a in arms:
                kept = [repr(p) for p in L[a][c].kept]
                rows.append(dict(culture=c, operation=ops[c], origin=g, arm=a, loss=[[round(x, 5) for x in r[c]] for r in loss[a]], kept=kept, words=len(L[a][c].words)))
                taste[a][c].learn(L[a][c].kept)
            voc[c].live(L["carried" if "carried" in arms else "within"][c])
            voc[c].consolidate(most=1)
        if say:
            say(g, rows)
    return rows, [v.log for v in voc]
