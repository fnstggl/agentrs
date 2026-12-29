"""Do words ripen in use, without being told where they belong? (results/swm3/v3cpu/DESIGN_RIPEN.md)
  ripen.py run SALT OUT.jsonl WORLD ...     world = stream (mod 6), history (div 6)
  ripen.py read OUT.jsonl ...
  ripen.py grow OUT.npz                     the second bank of packet V6: every stream of WORDS_V5 ripens in 16 problems of its own operations, unlabelled; tables [rough or ripe, words, 65, 65]"""
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src")]
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import family as FA                                                          # noqa: E402
from swm2.v3cpu import lives as LI                                                           # noqa: E402
from swm2.v3cpu import pins                                                                  # noqa: E402
from swm2.v3cpu import revise as RV                                                          # noqa: E402
from swm2.v3cpu import ripen as RI                                                           # noqa: E402
from swm2.v3cpu import roles as RO                                                           # noqa: E402
from swm2.v3cpu import sharpen as SH                                                         # noqa: E402
from swm2.v3cpu import space as SP                                                           # noqa: E402
from swm2.v3cpu import swap                                                                  # noqa: E402

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "swm3", "v3cpu", "WORDS_V5.npz")
STREAMS = ((1, 1), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0))                                   # (training, stream) that hold words of both of their operations
LOOK, PROBLEMS, TESTS, AT = (4, 16), 16, 6, (32, 128, 1024)
ARMS = ("frozen", "ripened 4", "ripened 16", "crossed 4", "crossed 16", "told 4", "told 16", "drawn 4", "drawn 16", "true")


def names(w):
    """The operations of a world's stream (host)"""
    z, (t, s) = np.load(FILE), STREAMS[w % 6]
    return [str(n) for n, k in zip(z["names"], z["kin"]) if tuple(k[2:]) == (s, t)]


def words(space, w):
    """The words of a stream (a number, or training and stream), back as points of the space -> {name: Free}, {name: operation} (for the host), how closely the point writes the table again"""
    z, (t, s) = np.load(FILE), STREAMS[w % 6] if isinstance(w, int) else w
    at = [i for i, k in enumerate(z["kin"]) if tuple(k[2:]) == (s, t)]
    back = [FA.closest(space, lambda a, b, i=i: swap.read(z["tables"][i], a, b), seed=i, best=16, steps=600) for i in at]
    return {f"word{j}": SH.Free(space, p) for j, (p, _) in enumerate(back)}, {f"word{j}": str(z["names"][i]) for j, i in enumerate(at)}, [round(e, 4) for _, e in back]


def told(W, stands, op, P, made):
    """The host says word and inputs; the order of the inputs is found by evidence"""
    X, y, k = P
    best = None
    for n in [n for n in W if stands[n] == op]:
        for o in itertools.product((0, 1), repeat=2):
            q = [(n, p[::-1] if t else p) for p, t in zip(made, o)]
            V = torch.stack([RI.columns(W[n], X[:192], [p])[0] for _, p in q], -1)[None]
            l = float(RI.losses(V, torch.as_tensor(y[:192]).long(), k))
            if best is None or l < best[0]:
                best = (l, q)
    return best[1]


def world(salt, w, steps):
    space, key = SP.load("space.waves12"), ("v3 ripen", salt, w)
    W0, stands, back = words(space, w)
    ops = sorted(set(stands.values()))
    r = LI.S.rng(*key, "operations")
    order = [ops[i] for i in r.permutation(np.arange(PROBLEMS) % len(ops))]
    P = [RI.problem((*key, "live", i), o, E.TRAIN_FAM) for i, o in enumerate(order)]
    state, count, trace = {"frozen": W0}, [], {}
    g = torch.Generator().manual_seed(1000 + w)
    drawn = {n: SH.Free(space, torch.randn(space.d, generator=g)) for n in W0}               # as many words, but points nobody discovered
    for arm in ("ripened", "crossed", "told", "drawn"):
        W, kin = drawn if arm == "drawn" else W0, []
        for i, ((X, y, k), made) in enumerate(P):
            if arm == "crossed":                                                             # the labels of the next problem: no word of theirs is about these inputs
                _, y, k = P[(i + 1) % PROBLEMS][0]
            q = told(W, stands, order[i], (X, y, k), made) if arm == "told" else RI.explain(W, X, y, k)[0]
            kin.append((X, y, k, q))
            if arm == "ripened":
                count.append(dict(problem=i, op=order[i], word=[stands[n] == order[i] for n, _ in q], inputs=len({frozenset(p) for _, p in q} & {frozenset(p) for p in made}) / len({frozenset(p) for p in made})))
            if (i + 1) & i == 0:                                                             # after 1, 2, 4, 8 and 16 problems
                W, log = RI.ripen(W, kin, steps, seed=w)
                trace.setdefault(arm, []).append(log)
            if i + 1 in LOOK:
                state[f"{arm} {i + 1}"] = W
    state["true"] = {o: LI.UNKNOWN[o] for o in ops}
    loss, right = {}, {}
    for t in range(TESTS):
        op = ops[t % len(ops)]
        (X, y, k), made = RI.problem((*key, "test", t), op, E.HELD_FAM)
        cell = lambda V, n: round(float(-np.log(np.maximum(SH.readout(V[:n], y[:n], k, V[SH.ROWS:])[np.arange(SH.ASKED), y[SH.ROWS:]], 1e-4)).mean()), 4)
        loss.setdefault("raw", []).append([cell(X, n) for n in AT])
        for a, W in state.items():
            l, l2, h = [], [], []
            for n in AT:
                q, _ = RI.explain(W, X, y[:SH.ROWS], k, rows=min(n, 192))
                V = np.stack([RI.columns(W[m], X, [p])[0].numpy() for m, p in q], 1)
                l.append(cell(np.c_[V, X], n))
                l2.append(cell(V, n))
                h.append(len({frozenset(p) for _, p in q} & {frozenset(p) for p in made}) / len({frozenset(p) for p in made}))
            loss.setdefault(f"{a} and raw", []).append(l)
            loss.setdefault(a, []).append(l2)
            right.setdefault(a, []).append(h)
    x = np.random.default_rng(0).normal(size=(2, 4000))
    rank = lambda v: np.argsort(np.argsort(v))
    like = {a: {n: round(max(float(abs(np.corrcoef(rank(np.asarray(f(*u))), rank(LI.UNKNOWN[stands[n]](*x)))[0, 1])) for u in (x, x[::-1])), 3) for n, f in W.items()} for a, W in state.items() if a != "true" and "drawn" not in a}
    return dict(world=w, stream=STREAMS[w % 6], ops=ops, stands=stands, back=back, loss=loss, right=right, count=count, trace=trace, like=like)


def grow(out, steps=400, problems=PROBLEMS):
    """Everything as in ``world``, arm *ripened*; nothing of a packet is seen here"""
    space, z = SP.load("space.waves12"), np.load(FILE)
    ripe, a = np.array(z["tables"]), np.meshgrid(RO.GRID, RO.GRID, indexing="ij")
    for t, s in sorted({(int(k[3]), int(k[2])) for k in z["kin"]}):
        at = [i for i, k in enumerate(z["kin"]) if tuple(k[2:]) == (s, t)]
        W, stands, back = words(space, (t, s))
        ops, kin, right = sorted(set(stands.values())), [], []
        order = [ops[i] for i in LI.S.rng("v3 ripen", "V6", t, s, "operations").permutation(np.arange(problems) % len(ops))]
        for i, o in enumerate(order):
            (X, y, k), made = RI.problem(("v3 ripen", "V6", t, s, i), o, E.TRAIN_FAM)
            kin.append((X, y, k, RI.explain(W, X, y, k)[0]))
            right.append(all(stands[n] == o for n, _ in kin[-1][3]))
            if (i + 1) & i == 0:
                W, log = RI.ripen(W, kin, steps, seed=t * 10 + s)
        for j, i in enumerate(at):
            ripe[i] = W[f"word{j}"](a[0].ravel(), a[1].ravel()).reshape(a[0].shape)
        print(t, s, stands, "problems given to a word of the right operation", round(float(np.mean(right)), 2), "loss on rows kept back", log[0], min(log), flush=True)
    np.savez_compressed(out, names=z["names"], kin=z["kin"], tables=np.stack([z["tables"], ripe]).astype(np.float32))


def run(salt, out, *which, steps=400):
    with open(out, "a") as h:
        for w in map(int, which):
            t = time.process_time()
            h.write(json.dumps(dict(world(salt, w, steps), steps=steps, seconds=round(time.process_time() - t))) + "\n")
            h.flush()


def read(*files):
    R = sorted((json.loads(l) for f in files for l in open(f)), key=lambda r: r["world"])
    assert len({r["world"] for r in R}) == len(R)
    L, H = (lambda q: np.array([np.mean(r["loss"][q], 0) for r in R])), (lambda q: np.array([np.mean(r["right"][q], 0) for r in R]))
    I, at = RV.interval, {n: i for i, n in enumerate(AT)}
    over = lambda a, b: {n: I((L(b) - L(a))[:, i]) for n, i in at.items()}
    fall = lambda q: I((L("raw") - L(q))[:, at[32]] - (L("raw") - L(q))[:, at[1024]])
    o = {"worlds": len(R), "loss at rows": {q: dict(zip(map(str, AT), L(q).mean(0).round(4).tolist())) for q in R[0]["loss"]}, "share of right inputs found": {q: dict(zip(map(str, AT), H(q).mean(0).round(3).tolist())) for q in ARMS}}
    for t in (" and raw", ""):
        o["words" + (t or " alone")] = {"16 problems over frozen": over("ripened 16" + t, "frozen" + t), "16 over 4": over("ripened 16" + t, "ripened 4" + t), "over crossed": over("ripened 16" + t, "crossed 16" + t), "crossed over frozen": over("crossed 16" + t, "frozen" + t),
                                          "over drawn": over("ripened 16" + t, "drawn 16" + t), "drawn over raw": over("drawn 16" + t, "raw"), "told over ripened": over("told 16" + t, "ripened 16" + t), "true over ripened": over("true" + t, "ripened 16" + t), "over raw": over("ripened 16" + t, "raw"), "frozen over raw": over("frozen" + t, "raw"),
                                          "fall of the lead over raw, 32 to 1024 rows": {q: fall(q + t) for q in ("frozen", "ripened 16", "told 16", "true")}}
    o["right inputs, ripened over frozen"] = {n: I((H("ripened 16") - H("frozen"))[:, i]) for n, i in at.items()}
    c = [q for r in R for q in r["count"]]
    o["stages (problems 1-4, 5-16)"] = {s: [round(float(np.mean([np.mean(q[s]) for q in c if (q["problem"] < 4) == e])), 3) for e in (True, False)] for s in ("word", "inputs")}
    o["rank correlation with the operation"] = {p: {a: round(float(np.mean([v for r in R for n, v in r["like"][a].items() if r["stands"][n] == p])), 3) for a in ARMS[:-1] if "drawn" not in a} for p in sorted({p for r in R for p in r["stands"].values()})}
    m = o["words and raw"]
    g, f = m["16 problems over frozen"], m["fall of the lead over raw, 32 to 1024 rows"]
    o["verdicts"] = {"1 learns from experience": bool(g[128][1] > 0 and g[1024][1] > 0 and g[32][0] > -.01), "2 it is the evidence": bool(m["over crossed"][1024][1] > 0), "3 growth": bool(m["16 over 4"][1024][1] > 0),
                     "4 the lead does not fall, that of frozen words does": bool(-f["ripened 16"][2] > -.01 and f["frozen"][1] > 0), "6 the discovery in small origins mattered": bool(m["over drawn"][1024][1] > 0), "5 the loop": bool(o["right inputs, ripened over frozen"][128][1] > 0)}
    o["seconds a world"] = round(float(np.mean([r["seconds"] for r in R])))
    return o


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    {"run": run, "grow": grow}[sys.argv[1]](*sys.argv[2:]) if sys.argv[1] in ("run", "grow") else print(json.dumps({"read_with": receipt, **read(*sys.argv[2:])}, indent=1))
