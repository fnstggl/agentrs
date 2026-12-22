"""Cycle 8: learning the update rule itself. A rule turns the learner's own verified programs into probabilities for the next
search; its parameters are fitted by how well it predicted EARLIER solutions, and judged on later ones with the same evidence.

    bits = -log2 p(solution | evidence, rule), the quantity search time grows with.
"""
from __future__ import annotations

import json
import math
import pickle
from collections import defaultdict

import numpy as np

import p8common as C
from p8common import P8, RES, Stream, prefix_scale

from swm2.sl.context import pooled
from swm2.sl.substrate import rich_language
from swm2.ws import dsl

_L = rich_language()
TYPE = {n: p.ret for n, p in _L.prims.items()}
TYPE["x"] = "G"
_by = defaultdict(list)
_by["G"].append("x")
for _n, _p in _L.prims.items():
    if pooled(_n) not in _by[_p.ret]:
        _by[_p.ret].append(pooled(_n))
TYPE[pooled("c1")] = "C"
INNATE = {n: math.exp(_L.logw.get(n, 0.0)) / sum(math.exp(_L.logw.get(m, 0.0)) for m in ns) for ns in _by.values() for n in ns}


class Data:
    """One stream's solved tasks in order. Row = one edge of a solution; columns = the solved tasks that may be evidence."""

    def __init__(self, order, arm="edges"):
        with (P8 / "frozen" / f"{order}_{arm}_E1071.pkl").open("rb") as g:                # written by p8_frozen.py
            s = pickle.load(g)
        st = Stream(order)
        self.F = np.array(s["F"])
        pos = {f.tobytes(): i + 1 for i, f in enumerate(np.asarray(s["F"]))}
        self.pos = np.array([pos[np.asarray(f).tobytes()] for f, _ in s["edge_mem"]])
        self.fam = [st.fam[p - 1] for p in self.pos]
        es = [list(e) for _, e in s["edge_mem"]]
        n = len(es)
        cnt = {k: defaultdict(lambda: np.zeros(n)) for k in ("e", "et", "u", "ut")}
        for i, e in enumerate(es):
            for ctx, m in e:
                t = TYPE[m]
                for k, key in (("e", (ctx, m)), ("et", (ctx, t)), ("u", m), ("ut", t)):
                    cnt[k][key][i] += 1
        rows = [(j, ctx, m) for j, e in enumerate(es) for ctx, m in e]
        self.j = np.array([r[0] for r in rows])
        self.base = np.array([INNATE[m] for _, _, m in rows])
        self.N = [np.array([cnt[k][f(ctx, m)] for _, ctx, m in rows]) for k, f in
                  (("e", lambda c, m: (c, m)), ("et", lambda c, m: (c, TYPE[m])), ("u", lambda c, m: m), ("ut", lambda c, m: TYPE[m]))]
        X = np.array([f for f, _ in s["edge_mem"]])
        self.D = np.zeros((n, n, X.shape[1]))                      # squared feature differences on the scale known at the time
        for j in range(n):
            sc = prefix_scale(self.F[:self.pos[j]])
            self.D[j] = ((X - X[j]) * sc) ** 2 / X.shape[1]
        self.n = n


THETA0 = {"lt": math.log(0.25), "la": math.log(2.0), "le": 0.0, "lr": -20.0}               # today's hand-set rule


def unpack(v, k):
    return {"lt": v[0], "la": v[1], "le": v[2], "lr": v[3], "s": v[4:4 + k]}


def bits(d: Data, th: dict, lo_ev=0, rows=None, grad=False):
    """Bits per solution. lt: kernel width; la / le: trust in counts / edges; lr: forgetting per solved task; s: log feature weights."""
    s = np.exp(th.get("s", np.zeros(d.D.shape[2])))
    idx = np.arange(d.n)
    dist = d.D @ s
    age = idx[:, None] - idx[None, :]
    logw = -dist / math.exp(th["lt"]) - math.exp(th["lr"]) * np.maximum(age - 1, 0)
    W = np.exp(logw) * (age > 0) * (d.pos[None, :] > lo_ev)
    w = W[d.j]
    a, b = math.exp(th["la"]), math.exp(th["le"])
    ce, ct, cu, cut = ((w * n).sum(1) for n in d.N)
    u = (cu + a * d.base) / (cut + a)
    p = (ce + b * u) / (ct + b)
    B = np.bincount(d.j, -np.log2(p), d.n)
    if not grad:
        return B
    # gradient of the row losses with respect to the kernel weights, then the parameters
    dp_u, k = b / (ct + b), -1 / (p * math.log(2))
    gw = k[:, None] * (d.N[0] / (ct + b)[:, None] - (p / (ct + b))[:, None] * d.N[1] + (dp_u / (cut + a))[:, None] * (d.N[2] - u[:, None] * d.N[3]))
    g_la = k * dp_u * a * (d.base - u) / (cut + a)
    g_le = k * b * (u - p) / (ct + b)
    return B, gw * w, g_la, g_le, dist, age


def fit(d: Data, upto_pos: int, l2=0.02, use=("lt", "la", "le", "lr", "s"), steps=250, lr=0.05, lo=0, target=None):
    """Regularised towards the hand-set rule. Targets: solutions at positions <= upto_pos; evidence: whatever preceded each."""
    k = d.D.shape[2]
    v = np.concatenate([[THETA0["lt"], THETA0["la"], THETA0["le"], -5.0 if "lr" in use else THETA0["lr"]], np.zeros(k)])
    v0, m, q = v.copy(), np.zeros_like(v), np.zeros_like(v)
    sel = (d.pos <= upto_pos) & (d.pos > lo) & (np.arange(d.n) >= 5)
    r = sel[d.j].astype(float) / max(1, sel.sum())
    on = np.concatenate([[float(x in use) for x in ("lt", "la", "le", "lr")], np.full(k, float("s" in use))])
    for t in range(1, steps + 1):
        th = unpack(v, k)
        _, gww, gla, gle, dist, age = bits(d, th, grad=True)
        gww = gww * r[:, None]
        G = np.zeros((d.n, d.n))
        np.add.at(G, d.j, gww)
        tau = math.exp(th["lt"])
        g = np.concatenate([[(G * dist).sum() / tau, (gla * r).sum(), (gle * r).sum(), -(G * np.maximum(age - 1, 0)).sum() * math.exp(th["lr"])],
                            -np.einsum("ij,ijk->k", G, d.D) * np.exp(th["s"]) / tau])
        g = (g + 2 * l2 * (v - v0)) * on
        m, q = 0.9 * m + 0.1 * g, 0.99 * q + 0.01 * g * g
        v = v - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(q / (1 - 0.99 ** t)) + 1e-8)
    return unpack(v, k)


def check_gradient(d):
    k = d.D.shape[2]
    rng = np.random.default_rng(0)
    v = np.concatenate([[-1.0, 0.5, 0.2, -4.0], rng.normal(0, 0.3, k)])
    f = lambda v: bits(d, unpack(v, k)).sum()
    th = unpack(v, k)
    _, gww, gla, gle, dist, age = bits(d, th, grad=True)
    G = np.zeros((d.n, d.n))
    np.add.at(G, d.j, gww)
    tau = math.exp(th["lt"])
    g = np.concatenate([[(G * dist).sum() / tau, gla.sum(), gle.sum(), -(G * np.maximum(age - 1, 0)).sum() * math.exp(th["lr"])],
                        -np.einsum("ij,ijk->k", G, d.D) * np.exp(th["s"]) / tau])
    out = []
    for i in list(range(4)) + list(range(6, 4 + k, 9)):
        e = np.zeros_like(v)
        e[i] = 1e-5
        out.append((round(float(g[i]), 4), round(float((f(v + e) - f(v - e)) / 2e-5), 4)))
    return out


def grid():
    for t in (0.05, 0.1, 0.25, 0.5, 1.0, 4.0, 1e6):
        for a in (0.5, 1, 2, 4):
            for b in (0.1, 0.25, 0.5, 1, 2):
                yield {"lt": math.log(t), "la": math.log(a), "le": math.log(b), "lr": -20.0}


def explore():
    out = {}
    for o in ("L1_main", "L1_shuf"):
        d = Data(o)
        print("==", o, "solutions", d.n, "gradient check", check_gradient(d)[:6])
        te = d.pos > 512
        tr = (d.pos <= 512) & (np.arange(d.n) >= 5)
        G = sorted(((float(bits(d, th)[tr].mean()), i, th) for i, th in enumerate(grid())), key=lambda z: z[:2])
        fixed = G[0][2]
        rules = {"hand-set": THETA0, "best fixed (grid on 1-512)": fixed, "best fixed in hindsight": min(grid(), key=lambda th: float(bits(d, th, 512)[te].mean()))}
        for E in (128, 256, 512):
            rules[f"learned, 3 scalars, E={E}"] = fit(d, E, use=("lt", "la", "le"))
            rules[f"learned, all, E={E}"] = fit(d, E)
        base = {lo: bits(d, fixed, lo)[te] for lo in (0, 512)}
        for n, th in rules.items():
            r = out[f"{o}|{n}"] = {}
            for lo, lab in ((512, "same new evidence"), (0, "all evidence")):
                b = bits(d, th, lo)[te]
                r[lab] = [round(float(b.mean()), 2), round(float((b - base[lo]).mean()), 2), round(float((b < base[lo] - 0.25).mean()), 2), round(float((b > base[lo] + 0.25).mean()), 2)]
            r["theta"] = {k: round(math.exp(th[k]), 3) for k in ("lt", "la", "le", "lr")}
            print(f"  {n:30s} {r['same new evidence']}  {r['all evidence']}  tau {r['theta']['lt']} a {r['theta']['la']} edge {r['theta']['le']} forget {r['theta']['lr']}")
    return out


class Shuffled(Data):
    """Control: every solution keeps its edges but gets the visible features of another solution."""

    def __init__(self, order):
        super().__init__(order)
        q = np.random.default_rng(0).permutation(self.n)
        self.D = self.D[q][:, q]


ARMS = ("hand-set", "best counts only", "best fixed", "learned 128", "learned 512", "learned 1071", "learned 1071, features shuffled")


def rules(order):
    d = Data(order)
    tr = (d.pos <= 512) & (np.arange(d.n) >= 5)
    out = {"hand-set": None, "best fixed": min(grid(), key=lambda th: float(bits(d, th)[tr].mean()))}
    only = [{"lt": math.log(t), "la": math.log(x), "le": math.log(1e6), "lr": -20.0} for t in (0.05, 0.1, 0.25, 0.5, 1.0, 4.0, 1e6) for x in (0.03, 0.06, 0.125, 0.25, 0.5, 1, 2, 4)]
    out["best counts only"] = min(only, key=lambda th: float(bits(d, th)[tr].mean()))
    for E in (128, 512, 1071):
        out[f"learned {E}"] = fit(d, E)
    out["learned 1071, features shuffled"] = fit(Shuffled(order), 1071)
    return out


def held_out(j):
    """Same memory, same task, same budget; only the rule differs. Alternative supports decide when the search stops."""
    from p8_frozen import _G, B, score, state
    L, S = state(j["order"], "edges", 1071), _G["S"]
    t, out = S.task(j["tid"], with_alt=True), {}
    for n in ARMS:
        L.set_rule(_G["rules"][j["order"]][n])
        A = L.solve(t, B, verify=True)
        out[n] = [int(A.verified), A.evals if A.verified else B, int(score(A, S.test_outputs(j["tid"])))]
    return {"arms": out}


def cmd_search(a):
    from p8_frozen import _G, B, queries
    from swm2.ws.data import TaskStore
    _G["S"] = S = TaskStore()
    p = P8 / "rules.pkl"
    if not p.exists():
        with p.open("wb") as g:
            pickle.dump({o: rules(o) for o in ("L1_main", "L1_shuf")}, g)
    with p.open("rb") as g:                                                                     # written just above
        _G["rules"] = pickle.load(g)
    tids = [(s, t) for s in ("TARGET", "EVAL_B", "EVAL_C") for t in queries(s)]
    rows = C.run_jobs(P8 / "rule_search.jsonl", [{"order": o, "set": s, "tid": t} for s, t in tids for o in ("L1_main", "L1_shuf")], held_out, a.workers)
    cl = {(r["order"], r["tid"]): C.family(S.meta(r["tid"])) for r in rows}
    X = {n: {(r["order"], r["tid"]): r["arms"][n] for r in rows} for n in ARMS}
    out = {}
    for lab, sel in (("all", lambda r: True), ("unfamiliar concepts", lambda r: r["set"] != "EVAL_B"), ("L1_main", lambda r: r["order"] == "L1_main"), ("L1_shuf", lambda r: r["order"] == "L1_shuf")):
        ks = [(r["order"], r["tid"]) for r in rows if sel(r)]
        out[lab] = {n: {"verified": sum(X[n][k][0] for k in ks), "correct": sum(X[n][k][2] for k in ks), "mean log2 evals": round(float(np.mean([math.log2(X[n][k][1]) for k in ks])), 3)} for n in ARMS}
        print(f"== {lab}: {len(ks)} task runs")
        for n in ARMS:
            print(f"  {n:34s} {out[lab][n]}")
        for x, y in (("learned 1071", "best fixed"), ("learned 1071", "learned 128"), ("learned 1071", "learned 512"), ("learned 1071", "learned 1071, features shuffled"), ("best fixed", "hand-set"), ("best fixed", "best counts only"), ("learned 1071", "best counts only")):
            dl = {k: math.log2(X[x][k][1]) - math.log2(X[y][k][1]) for k in ks}
            ci = boot(dl, cl)
            v = C.paired({k: X[x][k][0] for k in ks}, {k: X[y][k][0] for k in ks}, cl)
            out[f"{lab}|{x} - {y}"] = {"log2 evals": ci, "verified": v}
            print(f"    {x} - {y}: log2 evals {ci['mean']:+.3f} CI [{ci['lo']:+.3f}, {ci['hi']:+.3f}] faster {ci['faster']} slower {ci['slower']} | {C.fmt(v)}")
    out["rules"] = {o: {n: None if th is None else {k: round(math.exp(th[k]), 3) for k in ("lt", "la", "le", "lr")} for n, th in r.items()} for o, r in _G["rules"].items()}
    (RES / "rule_search.json").write_text(json.dumps(out, indent=1))


def boot(d, cl, n=4000):
    """Mean with a family-clustered bootstrap interval."""
    g = defaultdict(list)
    for k, v in d.items():
        g[cl[k]].append(v)
    s, c = np.array([sum(v) for v in g.values()]), np.array([len(v) for v in g.values()])
    i = np.random.default_rng(0).integers(0, len(s), (n, len(s)))
    m = s[i].sum(1) / c[i].sum(1)
    return {"mean": round(float(s.sum() / c.sum()), 4), "lo": round(float(np.quantile(m, 0.025)), 4), "hi": round(float(np.quantile(m, 0.975)), 4),
            "faster": sum(v < -0.01 for v in d.values()), "slower": sum(v > 0.01 for v in d.values())}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "explore":
        (RES / "rule_bits.json").write_text(json.dumps(explore(), indent=1))
    else:
        cmd_search(a)
