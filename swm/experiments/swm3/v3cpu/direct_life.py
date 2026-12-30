"""Is a discovery cheaper when the language learns from paid labels themselves? (results/swm3/v3cpu/DESIGN_DIRECT.md). The lives, the asked problems and the seeds are those of growth.py, whose arms stand beside these
  direct_life.py finds SALT DIR PART PARTS        nets fitted to 128 labels of every lived problem: the find route at equal labels
  direct_life.py language SALT DIR [LIVES]        one after another, skipped when there or held by another process: direct (128 labels of every lived problem), direct 32 (32 of them), short (the find route on the nets of 128 labels)
  direct_life.py ask SALT DIR PART PARTS
  direct_life.py read DIR GROWTH_DIR"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import growth as GR                                                                          # noqa: E402
from swm2.v3cpu import book as BK, chains as CH, direct as DI, formulas as FM, pins, revise as RV      # noqa: E402

PAID, ROUNDS, AT, ARMS = 128, 6, (16, 32, 64, 128), ("direct", "direct 32", "short")
file, kept = GR.file, GR.kept


def met(salt, n):
    """The lived problem of a formula (another draw than the asked one) -> X, y, k"""
    return FM.problem(n, (salt, "heard"), cuts="varied")[:3]


def finds(salt, d, part, parts):
    for n in GR.ONE[int(part)::int(parts)]:
        def make():
            X, y, k = met(salt, n)
            items = {}
            BK.store(items, "f", X, y, k, PAID)
            return items["f"]
        print(n, kept(file(d, "short", n), make)[1], flush=True)


def language(salt, d, only=None):
    L = GR.lives(salt)
    for i in [int(q) for q in only.split(",")] if only else range(len(L)):
        for arm in ARMS:
            f, lock = file(d, "language", arm, i), os.path.join(d, f"lock-{arm.replace(' ', '_')}-{i}")
            if os.path.exists(f):
                continue
            try:
                os.mkdir(lock)
            except FileExistsError:
                continue

            def make():
                t = time.process_time()
                if arm == "short":
                    return *CH.learned({n: torch.load(file(d, "short", n), weights_only=False) for n in L[i][1]}, rounds=3, seed=i), [], time.process_time() - t
                P, log = {}, []
                for n in L[i][1]:
                    X, y, k = met(salt, n)
                    m = 32 if arm == "direct 32" else PAID
                    P[n] = BK.unit(X)[:m], y[:m], k                                    # units from inputs alone
                note = lambda r, G, said: (log.append((G, float(np.mean([q[1] for q in said.values()])))), print(arm, i, "round", r, "log chance a label", round(log[-1][1], 4), flush=True))
                G, said = DI.learned(P, rounds=ROUNDS, seed=i, note=note)
                return G, said, log, time.process_time() - t
            kept(f, make)
            print(arm, i, "done", flush=True)


def ask(salt, d, part, parts):
    L = GR.lives(salt)
    for i, n in [(i, n) for i, (a, _) in enumerate(L) for n in a][int(part)::int(parts)]:
        def make():
            X, y, k, _, _ = FM.problem(n, (salt, "asked"), cuts="varied")
            U, out = BK.unit(X), {}
            A, yq = U[512:1536], y[512:1536]
            lo = lambda p: float(-np.log(np.maximum(p[np.arange(1024), yq], 1e-4)).mean())
            Q = {q: torch.load(file(d, "language", q, i), weights_only=False)[0] for q in ARMS}
            for kind, G in Q.items():
                for m in AT:
                    M = CH.Speaker([G], U[:m], y[:m], k, seed=GR.ONE.index(n))
                    H = M.search()
                    w, P = M.forecasts(H, A)
                    out[f"{kind}|{m}"], out[f"locked {kind}|{m}"] = lo(np.einsum("h,hrk->rk", w, P)), lo(M.reading(M.lock(H, U[256:512]), U[:m], y, A, (m,))[0])
            return out
        kept(file(d, "ask", n), make)
        print(i, n, flush=True)


def read(d, growth):
    fam, at = FM.families(), GR.AT
    have = [n for n in GR.ONE if os.path.exists(file(d, "ask", n)) and os.path.exists(file(growth, "ask", n))]
    R = {n: torch.load(file(d, "ask", n), weights_only=False) | torch.load(file(growth, "ask", n), weights_only=False) for n in have}
    U = list(dict.fromkeys(fam[n] for n in have))
    get = lambda q: np.array([np.mean([[R[n][f"{q}|{m}"] for m in at] for n in have if fam[n] == f], 0) for f in U])
    say = lambda v: {str(m): [round(float(x), 4) for x in RV.interval(v[:, j])] for j, m in enumerate(at)}
    top = max(GR.SIZES)
    names = [*ARMS, "own 4", f"own {top}", f"alien {top}", "line 0", "person 0"]
    return {"formulas": len(have), "families": len(U), "loss": {w + q: np.round(get(w + q).mean(0), 4).tolist() for w in ("", "locked ") for q in names},
            "over": {f"{w}direct over {q}": say(get(w + q) - get(w + "direct")) for w in ("", "locked ") for q in names if q != "direct"} | {f"{w}direct 32 over {q}": say(get(w + q) - get(w + "direct 32")) for w in ("", "locked ") for q in ("own 4", "short", "line 0")}, "labels paid for a language": {"direct": PAID * top, "direct 32": 32 * top, "short": PAID * top, "own 4": BK.LABELS * 4, f"own {top}": BK.LABELS * top}}


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    a = sys.argv[1:]
    if a[0] == "read":
        print(json.dumps({"read_with": receipt, **read(a[1], a[2])}, indent=1))
    else:
        os.makedirs(a[2], exist_ok=True)
        {"finds": finds, "language": language, "ask": ask}[a[0]](*a[1:])
