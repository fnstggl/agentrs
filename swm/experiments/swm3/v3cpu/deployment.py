"""NESTED2, the pack of the shared deployment test (R000085/F134, asked for by the GPU worker 23:05 UTC 2026-12-29): every history is about one secret kind of operation. Its past: 1,024 problems of 24 labels with places and readout known, no operation
twice (format of KINDS1), and a bank of words the learner of ``born.py`` found in 16 full problems with places and readouts unknown, eight for each of two operations of the kind. Its tests: donor's laws of the two lived operations, and beyond a border
g(f(a, b), c) with g new and f lived (*recurring*) or new (*novel*), else equal to the last digit; and one pair a history from a kind nobody met (*strange*).
deployment.py live SECRET KINDS PRIVATE_FOLDER HISTORY ...
deployment.py pack SECRET KINDS PRIVATE_FOLDER EACH PAST PUBLIC REPLIES PRIVATE
deployment.py judge PUBLIC PRIVATE FILE.npz [ARM:OVER:ARM | ARM:SAME:ARM ...]     FILE: ``arm:NAME`` [pairs, 2 twins, 256 questions, 4]; ``cost:NAME`` [pairs, 2] and ``graph:NAME`` [pairs, 2, fields] if any; intervals over histories.
    ``used:NAME`` [pairs, 2, 64 lot rows]: every row whose label reached this arm on any way (selection, ranking, fit), and ``budget:NAME``: the labels it may have seen in all. The eight prefix labels always count (F136): an arm of 16 has eight purchases.
    An arm over its budget in a single twin, or without these two, is refused in contrasts.
    A:SAME:B compares every field of the graph and every forecast (restored runs, permuted labels that must not matter: F135)"""
import functools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import kindred as KE                                                                         # noqa: E402
import kinds as KP                                                                           # noqa: E402
import nested as NS                                                                          # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import born as BO, kinds as KI, lives as LI, nested as NE, pins, swap        # noqa: E402

N, LOOKS = 16, (4, 16)


def lived(secret, count, h):
    """The two operations a history lives with"""
    op = KE.drawn(secret, count)[h]
    return [KE.operation(op, "deployment", secret, h, "lived", c) for c in range(2)]


def live(secret, count, folder, h, steps=400):
    F, names = lived(secret, count, h), [f"deployment {h} {c}" for c in range(2)]
    LI.UNKNOWN.update(zip(names, F))
    order, L, out, facts = LI.S.rng("v3 deployment", secret, h, "order").permutation(np.arange(N) % 2), BO.Founder(seed=h, steps=steps), {}, {}
    try:
        for i, c in enumerate(order):
            L.live(*KE.FO.lived(KE.FO.raw_problem(("v3 deployment", secret, h, "live", i), names[c], E.TRAIN_FAM)))
            if i + 1 in LOOKS:
                use = [int(m) for *_, q in L.kin for m, _ in q]
                for m, w in L.words.items():
                    out[f"after {i + 1}|{use.count(m)}|{m}"] = np.asarray(w(*(a.ravel() for a in KE.A))).reshape(KE.A[0].shape).astype(np.float32)
        a, b = np.random.default_rng(0).normal(size=(2, 4000))
        T = [f(a, b) for f in F]
        for q in (q for q in out if q.startswith("after 16")):                               # for the judge: which operation a word is, and how well
            w = [swap.read(out[q], *v) for v in ((a, b), (b, a))]
            facts[q] = [round(max(abs(float(np.corrcoef(t, v)[0, 1])) for v in w), 3) for t in T]
    finally:
        for n in names:
            LI.UNKNOWN.pop(n)
    np.savez_compressed(os.path.join(folder, f"life.{h}.npz"), **out, facts=np.array(json.dumps({"likeness of every word to the two operations": facts, "log": L.log})))


def words(folder, h):
    """{"after 4", "after 16"}: [(name, table)], the most used first"""
    z = np.load(os.path.join(folder, f"life.{h}.npz"))
    K = [q.split("|") for q in z.files if q != "facts"]
    return {b: [(m, z["|".join((a, n, m))]) for a, n, m in sorted((k for k in K if k[0] == b), key=lambda k: (-int(k[1]), int(k[2])))] for b in NE.BANKS[:2]}


@functools.lru_cache(None)
def strange_kinds(secret, count):
    return [KI.either(op) for op, _ in KI.draw(f"{secret} strange", count)[0]]


def pack(secret, count, folder, each, fams=E.HELD_FAM, **sizes):
    past, asked, _ = KP.draw(secret, count, **({"new": 1} | sizes))
    past = {q: v for q, v in past.items() if not q.startswith(("new_", "crossed_"))}
    fresh = lambda h, *key: KE.operation(KE.drawn(secret, count)[h], "deployment", secret, h, "test", *key)
    strange = lambda h, *key: KE.operation(strange_kinds(secret, count)[h], "deployment", secret, h, "strange", *key)
    pub, rep, prv = NE.pack_kinds(secret, [lived(secret, count, h) for h in range(count)], [words(folder, h) for h in range(count)], fresh, strange, [(h + 1) % count for h in range(count)], each, fams)
    return past, pub, rep, {**prv, "salt": np.array(secret), "kinds": asked["kinds"]}


WAYS = "released", "fitted", "used"


def seen(z, first=NE.FIRST):
    """Distinct labels of every arm with the prefix, rebuilt from every way a label can have come in (rows that left the shop, rows its fit has read, rows it says it used) -> {arm: facts}. An arm that says less than it has seen is refused, whatever its budget"""
    out = {}
    for a in (q[4:] for q in z if q.startswith("arm:")):
        have = [w for w in WAYS if f"{w}:{a}" in z]
        if "used" not in have or f"budget:{a}" not in z:
            out[a] = {"allowed": False, "why": "no list of labels"}
            continue
        M = {w: np.asarray(z[f"{w}:{a}"]).astype(bool) for w in have}
        all_, b = np.logical_or.reduce(list(M.values())), int(np.max(z[f"budget:{a}"]))
        n, hidden = first + all_.sum(-1), int((all_ & ~M["used"]).sum())
        why = (["more labels than its budget"] if n.max() > b else []) + ([f"{hidden} labels seen and not told"] if hidden else [])
        out[a] = {"allowed": not why, "budget": b, "labels, mean and most": [round(float(n.mean()), 2), int(n.max())], "ways": have} | ({"why": ", ".join(why)} if why else {})
    return out


def alike(z, a, b, graphs=None):
    """Are two arms the same artifact? Every field of the full graphs decides, forecasts are compared beside them; an arm without a graph is not the same as anything"""
    g, names = dict(z) | dict(graphs or {}), {}
    for q, w in np.asarray(g["graph_of"]).tolist() if "graph_of" in g else ():
        names[q] = w
    far = float(np.abs(z[f"arm:{a}"].astype(float) - z[f"arm:{b}"].astype(float)).max())
    G = [g.get(f"graph:{names.get(n) or n}") for n in (a, b)]
    if G[0] is None or G[1] is None or G[0].shape != G[1].shape:
        return {"same": False, "why": "no two graphs to compare", "largest difference of a forecast": far}
    bad = (np.asarray(G[0]) != np.asarray(G[1])).reshape(-1, G[0].shape[-1])
    return {"same": bool(not bad.any() and far == 0), "graphs alike in every field": round(float(1 - bad.any(1).mean()), 4), "fields that ever differ": np.flatnonzero(bad.any(0)).tolist()[:20], "fields": int(G[0].shape[-1]), "precision": str(G[0].dtype), "largest difference of a forecast": far}


def judge(pub, prv, z, ask=(), graphs=None):
    S = seen(z)
    over = [q for q in ask if ":OVER:" in q]
    refused = [q for q in over if not all(S[a]["allowed"] for a in q.split(":OVER:"))]
    own = prv["part"][:, None] == 0
    G = {"recurring": own & (prv["unseen"] == 0), "novel": own & (prv["unseen"] == 1), "strange": np.repeat(~own, 2, 1)}
    out = NS.judge(pub, prv, z, [q for q in over if q not in refused], G)
    out["labels"], out["refused"] = S, refused
    for a, b in (q.split(":SAME:") for q in ask if ":SAME:" in q):
        out.setdefault("same", {})[f"{a} and {b}"] = alike(z, a, b, graphs)
    H = sorted(set(pub["history"].tolist()))
    out["costs"] = {g: {a[5:]: round(float(np.mean([z[a][pub["history"] == h][w[pub["history"] == h]].mean() for h in H])), 3) for a in z if a.startswith("cost:")} for g, w in G.items()}
    return out


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    if a[0] == "live":
        import torch
        torch.set_num_threads(1)
        os.makedirs(a[3], exist_ok=True)
        for h in map(int, a[4:]):
            if not os.path.exists(os.path.join(a[3], f"life.{h}.npz")):
                live(a[1], int(a[2]), a[3], h)
                print("finished life", h, flush=True)
    elif a[0] == "pack":
        past, pub, rep, prv = pack(a[1], int(a[2]), a[3], int(a[4]))
        np.savez_compressed(a[5], **past), np.savez_compressed(a[6], **NE.compact(pub)), np.savez_compressed(a[7], **rep), np.savez_compressed(a[8], **prv)
        print({q: v.shape for q, v in (past | pub).items()})
    else:
        print(json.dumps({"read_with": receipt, **judge(dict(np.load(a[1])), dict(np.load(a[2])), dict(np.load(a[3])), [q for q in a[4:] if not q.startswith("graphs=")], next((dict(np.load(q[7:])) for q in a[4:] if q.startswith("graphs=")), None))}, indent=1).replace("\n    ", " "))
