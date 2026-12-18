"""$0 diagnostic (uses concept labels ONLY to score): can label-free similarity find same-concept experience?
For each DEV task, rank the 64 EXP tasks; report precision@3 of same-group retrieval, per similarity."""
import json, sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer"))
import common  # noqa
import data as D
from swm2.cl.features import features, _objects

def vec(pairs):
    """Richer structural description of what changes (fixed, generic)."""
    v = {}
    def add(k, x): v[k] = v.get(k, 0.0) + x / len(pairs)
    for x, y in pairs:
        hx, wx, hy, wy = len(x), len(x[0]), len(y), len(y[0])
        add("same_shape", float((hx, wx) == (hy, wy)))
        add("area_ratio", math.log((hy * wy) / (hx * wx)))
        cx = {c for r in x for c in r}; cy = {c for r in y for c in r}
        add("n_col_in", len(cx)); add("n_col_out", len(cy)); add("new_col", len(cy - cx)); add("lost_col", len(cx - cy))
        bg = max(range(10), key=lambda c: sum(r.count(c) for r in x))
        fx = sum(c != bg for r in x for c in r) / (hx * wx); fy = sum(c != bg for r in y for c in r) / (hy * wy)
        add("fg_in", fx); add("fg_out", fy); add("fg_delta", fy - fx)
        ox, oy = _objects(x), _objects(y)
        add("obj_in", math.log1p(ox)); add("obj_out", math.log1p(oy)); add("obj_delta", math.log1p(oy) - math.log1p(ox))
        if (hx, wx) == (hy, wy):
            ch = [(i, j) for i in range(hx) for j in range(wx) if x[i][j] != y[i][j]]
            add("changed", len(ch) / (hx * wx))
            add("to_bg", sum(y[i][j] == bg for i, j in ch) / max(1, len(ch)))
            add("from_bg", sum(x[i][j] == bg for i, j in ch) / max(1, len(ch)))
            add("recol", sum(x[i][j] != bg and y[i][j] != bg for i, j in ch) / max(1, len(ch)))
    return v

def cos(a, b):
    ks = set(a) | set(b)
    num = sum(a.get(k, 0) * b.get(k, 0) for k in ks)
    return num / (math.sqrt(sum(x * x for x in a.values())) * math.sqrt(sum(x * x for x in b.values())) + 1e-9)

def zscore(vs):
    ks = set().union(*vs)
    mu = {k: sum(v.get(k, 0) for v in vs) / len(vs) for k in ks}
    sd = {k: math.sqrt(sum((v.get(k, 0) - mu[k]) ** 2 for v in vs) / len(vs)) + 1e-6 for k in ks}
    return [{k: (v.get(k, 0) - mu[k]) / sd[k] for k in ks} for v in vs]

exp = D.ids("EXP"); dev = D.ids("DEV")
P = {t: D.load(t)["train"] for t in exp + dev}
grp = {t: D.SPLIT["tasks"][t]["group"] for t in exp + dev}
tok = {t: set(features(P[t])) for t in exp + dev}
allv = zscore([vec(P[t]) for t in exp + dev]); V = dict(zip(exp + dev, allv))
sims = {"tokens_jaccard": lambda a, b: len(tok[a] & tok[b]) / len(tok[a] | tok[b]),
        "structural_cosine": lambda a, b: cos(V[a], V[b])}
for name, f in sims.items():
    prec = []
    for d in dev:
        top = sorted(exp, key=lambda e: -f(d, e))[:3]
        prec.append(sum(grp[e] == grp[d] for e in top) / 3)
    print(f"{name:18s} precision@3 same group: {sum(prec) / len(prec):.3f}  (chance {4 / 64:.3f})  tasks with >=1 hit: {sum(p > 0 for p in prec)}/{len(prec)}")
