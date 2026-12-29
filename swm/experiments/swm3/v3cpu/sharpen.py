"""Do abstractions of a fixed precision explain the lead that falls with rows, and can words go on learning? (results/swm3/v3cpu/DESIGN_SHARPEN.md)
  sharpen.py run SALT OUT.jsonl FROM TO [STEPS]     worlds FROM..TO (operation = world mod 4)
  sharpen.py read OUT.jsonl ..."""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src")]
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import ask as AS                                                             # noqa: E402
from swm2.v3cpu import family as FA                                                          # noqa: E402
from swm2.v3cpu import lives as LI                                                           # noqa: E402
from swm2.v3cpu import pins                                                                  # noqa: E402
from swm2.v3cpu import revise as RV                                                          # noqa: E402
from swm2.v3cpu import sharpen as SH                                                         # noqa: E402
from swm2.v3cpu import space as SP                                                           # noqa: E402

OPS, SMALL, RICH, TESTS = ("length", "wave", "angle", "nearer"), 8, (1, 4, 16), 8
WORDS = ("frozen", "best point", *(f"sharpened {n}" for n in RICH), *(f"network {n}" for n in RICH), "true")


def small(key, op, fams):
    """The small origins, their pairs in the told order"""
    out = []
    for g in range(SMALL):
        dom = LI.made((*key, "origin", g), fams, 1, True, (op,))
        _, _, P = AS.world((*key, "origin", g), op, fams, 6)
        o = AS.seen([p[1:] for p in dom["made"]], [(X[:AS.ROWS], y[:AS.ROWS], k) for X, y, k in P])
        out.append(o)
    return out


def turned(word):
    """The same free network with exchanged inputs (weights of the inputs exchanged, no change of the function)"""
    return SH.Turned(word)


def world(salt, w, steps, log):
    space, op, key = SP.load("space.waves12"), OPS[w % 4], ("v3 sharpen", salt, w)
    O = small(key, op, E.TRAIN_FAM)
    z = FA.invent(space, O, FA.Prior(space.d), seed=w).z
    back = SH.flip(space, z, O)
    rich = [SH.problem((*key, "rich", i), op, E.TRAIN_FAM) for i in range(max(RICH))]
    if back:                                                                                 # the word reads b, a: so do its problems
        swap = lambda X: X[:, [1, 0, 3, 2]]
    else:
        swap = lambda X: X
    mine = [(swap(X), y, k) for X, y, k in rich]
    wrap = turned if back else (lambda f: f)
    words = {"frozen": wrap(SP.Point(space, z)), "best point": SP.Point(space, FA.closest(space, LI.UNKNOWN[op], seed=99, best=12, steps=300)[0]), "true": LI.UNKNOWN[op]}
    trace = {}
    for n in RICH:
        t = []
        words[f"sharpened {n}"] = wrap(SH.sharpen(SH.Free(space, z), mine[:n], steps, seed=w, trace=t))
        words[f"network {n}"] = SH.sharpen(SH.Free(space, None, seed=1000 + w), rich[:n], steps, seed=w, trace=t)
        trace[n] = t
    loss = {}
    for t in range(TESTS):
        X, y, k = SH.problem((*key, "test", t), op, E.HELD_FAM)
        see = {"raw": X, **{q: np.stack([f(X[:, 0], X[:, 1]), f(X[:, 2], X[:, 3])], 1) for q, f in words.items()}}
        see |= {f"{q} and raw": np.c_[see[q], X] for q in words}
        for q, V in see.items():
            V = np.nan_to_num(np.asarray(V, np.float32))
            loss.setdefault(q, []).append([round(float(-np.log(np.maximum(SH.readout(V[:n], y[:n], k, V[SH.ROWS:])[np.arange(SH.ASKED), y[SH.ROWS:]], 1e-4)).mean()), 4) for n in SH.AT])
    x = np.random.default_rng(0).normal(size=(2, 4000))
    like = {q: round(float(abs(np.corrcoef(np.argsort(np.argsort(f(*x))), np.argsort(np.argsort(LI.UNKNOWN[op](*x))))[0, 1])), 3) for q, f in words.items()}
    return dict(world=w, op=op, loss=loss, like=like, trace=trace, turned=back)


def run(salt, out, a, b, steps=600):
    with open(out, "a") as h:
        for w in range(int(a), int(b)):
            t = time.process_time()
            r = world(salt, w, int(steps), h)
            h.write(json.dumps(dict(r, steps=int(steps), seconds=round(time.process_time() - t))) + "\n")
            h.flush()


def read(*files):
    R = sorted((json.loads(l) for f in files for l in open(f)), key=lambda r: r["world"])
    assert len({r["world"] for r in R}) == len(R)
    L = lambda q: np.array([np.mean(r["loss"][q], 0) for r in R])                            # [worlds, rows]
    lead = lambda q: L("raw") - L(q)
    I, at = RV.interval, {n: i for i, n in enumerate(SH.AT)}
    o = {"worlds": len(R), "operations": {q: sum(r["op"] == q for r in R) for q in OPS}, "loss at rows": {q: dict(zip(map(str, SH.AT), L(q).mean(0).round(4).tolist())) for q in R[0]["loss"]},
         "lead over raw inputs": {q: {n: I(lead(q)[:, i]) for n, i in at.items()} for q in ("frozen and raw", "best point and raw", "sharpened 16 and raw", "network 16 and raw", "true and raw")},
         "fall of the lead, 32 to 1024 rows": {q: I(lead(q)[:, at[32]] - lead(q)[:, at[1024]]) for q in ("frozen and raw", "best point and raw", "sharpened 16 and raw", "true and raw")},
         "falls more than the lead of the true operation": I((lead("frozen and raw") - lead("true and raw"))[:, at[32]] - (lead("frozen and raw") - lead("true and raw"))[:, at[1024]])}
    for tail in ("", " and raw"):
        gap = L("frozen" + tail) - L("true" + tail)
        o["words" + (tail or " alone")] = {"sharpened over frozen": {n: {m: I((L("frozen" + tail) - L(f"sharpened {n}{tail}"))[:, i]) for m, i in at.items()} for n in RICH},
                                          "share of the gap to the truth closed by 16": {m: round(float((L("frozen" + tail) - L("sharpened 16" + tail))[:, i].mean() / gap[:, i].mean()), 3) for m, i in at.items()},
                                          "16 over 1 rich problems": {m: I((L("sharpened 1" + tail) - L("sharpened 16" + tail))[:, i]) for m, i in at.items()},
                                          "start from the space over a random start": {n: {m: I((L(f"network {n}{tail}") - L(f"sharpened {n}{tail}"))[:, i]) for m, i in at.items()} for n in RICH}}
    o["rank correlation with the truth"] = {q: {p: round(float(np.mean([r["like"][q] for r in R if r["op"] == p])), 3) for p in OPS if any(r["op"] == p for r in R)} for q in WORDS}
    f, late = o["fall of the lead, 32 to 1024 rows"]["frozen and raw"], o["words and raw"]
    o["verdicts"] = {"1 precision is a cause of the falling lead": bool(f[1] > 0 and o["falls more than the lead of the true operation"][1] > 0),
                     "2 sharpening works": bool(all(late["share of the gap to the truth closed by 16"][m] >= .5 and late["sharpened over frozen"][16][m][1] > 0 for m in (512, 1024)) and all(late["sharpened over frozen"][16][m][0] > -.01 for m in (8, 32))),
                     "5 the lead of sharpened words does not fall": bool(-o["fall of the lead, 32 to 1024 rows"]["sharpened 16 and raw"][2] > -.01),
                     "3 growth with rich problems": bool(all(late["16 over 1 rich problems"][m][1] > 0 for m in (512, 1024)))}
    o["seconds a world"] = round(float(np.mean([r["seconds"] for r in R])))
    return o


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    run(*sys.argv[2:]) if sys.argv[1] == "run" else print(json.dumps({"read_with": receipt, **read(*sys.argv[2:])}, indent=1))
