"""How much does each further problem teach, when every label is counted? (results/swm3/v3cpu/DESIGN_DIRECT.md, "school") Languages by climbing on paid labels alone (direct.py), practice, the lives of growth.py
  school.py language SALT DIR            arms of ARMS, one after another, skipped when there or held by another process
  school.py ask SALT DIR PART PARTS      the 41 asked problems, theories alone
  school.py read DIR DIRECT_DIR GROWTH_DIR
Arms (problems, labels each): own 4, own 8, own 16 (the first problems of the life, 32 labels), own 28 at 16 labels, again (the first four laws in seven draws, 32 labels), alien (28 functions no book holds, 32 labels). "direct 32" of direct_life.py is own 28 at 32 labels"""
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

ARMS, ROUNDS, AT = {"own 4": (4, 32), "own 8": (8, 32), "own 16": (16, 32), "own 28 half": (28, 16), "again": (28, 32), "alien": (28, 32)}, 6, (16, 32, 64, 128)


def lived(salt, arm, life):
    """{name: (U, y, k)}: the labelled rows of a school, nothing else"""
    t, m = ARMS[arm]
    names, P = GR.lives(salt)[life][1][:t], {}
    for j, n in enumerate([names[j % GR.FEW] for j in range(t)] if arm == "again" else names):
        law = (FM.F[n][0], FM.alien(FM.F[n][0], (salt, n))) if arm == "alien" else None
        X, y, k = FM.problem(f"alien {n}" if law else n, (salt, "heard", j) if arm == "again" and j >= GR.FEW else (salt, "heard"), law=law, cuts="varied")[:3]
        P[f"{n} {j}"] = BK.unit(X)[:m], y[:m], k
    return P


def language(salt, d):
    for arm in ARMS:
        for i in range(GR.FOLDS):
            f, lock = GR.file(d, "language", arm, i), os.path.join(d, f"lock-{arm.replace(' ', '_')}-{i}")
            if os.path.exists(f):
                continue
            try:
                os.mkdir(lock)
            except FileExistsError:
                continue

            def make():
                t = time.process_time()
                return *DI.learned(lived(salt, arm, i), rounds=ROUNDS, seed=i), time.process_time() - t
            GR.kept(f, make)
            print(arm, i, "done", flush=True)


def ask(salt, d, part, parts):
    for i, n in [(i, n) for i, (a, _) in enumerate(GR.lives(salt)) for n in a][int(part)::int(parts)]:
        def make():
            X, y, k, _, _ = FM.problem(n, (salt, "asked"), cuts="varied")
            U, out = BK.unit(X), {}
            for arm in ARMS:
                G = torch.load(GR.file(d, "language", arm, i), weights_only=False)[0]
                for m in AT:
                    M = CH.Speaker([G], U[:m], y[:m], k, seed=GR.ONE.index(n))
                    w, P = M.forecasts(M.search(), U[512:1536])
                    out[f"{arm}|{m}"] = float(-np.log(np.maximum(np.einsum("h,hrk->rk", w, P)[np.arange(1024), y[512:1536]], 1e-4)).mean())
            return out
        GR.kept(GR.file(d, "ask", n), make)
        print(i, n, flush=True)


def read(d, direct, growth):
    fam, at = FM.families(), GR.AT
    R = {n: {f"school {q}": v for q, v in torch.load(GR.file(d, "ask", n), weights_only=False).items()} | {q: v for e in (direct, growth) for q, v in torch.load(GR.file(e, "ask", n), weights_only=False).items()} for n in GR.ONE}
    F = list(dict.fromkeys(fam[n] for n in GR.ONE))
    g = lambda q: np.array([np.mean([[R[n][f"{q}|{m}"] for m in at] for n in GR.ONE if fam[n] == f], 0) for f in F])
    say = lambda v: {str(m): [round(float(x), 4) for x in RV.interval(v[:, j])] for j, m in enumerate(at)}
    names = [f"school {q}" for q in ARMS]
    paid = {f"school {q}": t * m for q, (t, m) in ARMS.items()} | {"direct 32": 896, "line 0": 0, "own 4": 4096, "own 28": 28672}
    slope = np.log2([4, 8, 16, 28])
    X = np.stack([g("school own 4"), g("school own 8"), g("school own 16"), g("direct 32")])      # [size, family, labels]
    fall = -np.tensordot((slope - slope.mean()) / ((slope - slope.mean()) ** 2).sum(), X, 1)      # loss saved by every doubling of the problems lived
    return {"formulas": len(R), "families": len(F), "labels asked with": at, "labels paid for the language": paid, "loss": {q: np.round(g(q).mean(0), 4).tolist() for q in [*names, "direct 32", "line 0", "own 4", "own 28", "alien 28"]},
            "saved by every doubling of the problems, 4 to 28": say(fall), "over plain columns": {q: say(g("line 0") - g(q)) for q in [*names, "direct 32"]},
            "own 28 over": {q: say(g(q) - g("direct 32")) for q in names}}


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    a = sys.argv[1:]
    if a[0] == "read":
        print(json.dumps(read(*a[1:]) | {"receipt": receipt}, indent=1))
    else:
        os.makedirs(a[2], exist_ok=True)
        {"language": language, "ask": ask}[a[0]](*a[1:])
