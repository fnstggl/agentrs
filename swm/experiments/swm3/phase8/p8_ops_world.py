"""Cycle 11, controlled worlds: can the learner of swm2.sl.ops compound when shared parts exist BY DESIGN?

    python p8_ops_world.py run --lo 0 --hi 4 --tag dev          # development worlds
    python p8_ops_world.py run --lo 100 --hi 140 --tag test     # registered worlds
    python p8_ops_world.py report --tag test
    python p8_ops_world.py retry --lo 200 --hi 230 --tag retry  # cycle 11b: old failures are tried again
    python p8_ops_world.py parts --lo 100 --hi 124 --tag test   # which parts were owned when a query failed

A world has hidden selection rules on three levels; a rule of level k contains one of level k - 1 inside a relation. A task shows one rule with
a random action on fresh random scenes. The query uses a level-3 rule. Cells: earlier tasks on the parts of this world (levels 1 and 2),
of ANOTHER world (same number and sizes), or none; with or without one earlier task that uses the query's own rule with another
action. The worlds are written in the learner's own rule language, so this tests the mechanism, not generality.
"""
import argparse
import json
import multiprocessing as mp
import time
from types import SimpleNamespace

import numpy as np

import p8common as C
from p8common import P8, RES, run_jobs
from p8_frozen import cboot
from swm2.sl import rules as R
from swm2.sl.ops import OpsLearner, make_case

ARMS = {"no memory": dict(count_a=None), "counts": {}, "counts + stored": dict(store=True), "own operations": dict(store=True, build=True),
        "own operations, random labels": dict(store=True, build=True, permute=1)}
REL = ["same_rows", "same_cols", "same_size", "same_color", "beyond_up", "beyond_down", "beyond_left", "beyond_right"]
LIT = ["p_cell", "p_line", "p_rect", "p_square", "p_taller", "p_wider", "p_color_common", "p_border", "p_largest", "p_smallest"]
BIG = "own operations, 8,000 rules instead of 600"                                # can computation replace the earlier tasks?
ARMS[BIG] = dict(store=True, build=True, pool=8000)
ARMS["own operations + retry"] = dict(store=True, build=True, retry=6)            # cycle 11b
ARMS["own operations + retry, random labels"] = dict(store=True, build=True, retry=6, permute=1)
ARMS["own operations, same building cost"] = dict(store=True, build=True, pool=1100)
CELLS = [(x, e) for x in ("none", "parts", "other world") for e in (False, True)]


def scene(rng, H=15, W=15, n=9):
    x = np.zeros((H, W), dtype=np.int8)
    for _ in range(n):
        h, w = rng.integers(1, 4, 2)
        r, c = rng.integers(0, H - h + 1), rng.integers(0, W - w + 1)
        if not x[max(0, r - 1):r + h + 1, max(0, c - 1):c + w + 1].any():
            x[r:r + h, c:c + w] = rng.integers(1, 5)
    return x


def lit(rng):
    e = (str(rng.choice(LIT)),)
    return ("not", e) if rng.random() < 0.3 else e


def world(seed: int) -> dict:
    """level -> rules. Every rule selects some but not all objects in most scenes and differs from its parts and from the others."""
    rng = np.random.default_rng([77, seed])
    V = [R.View(scene(rng), "cc4") for _ in range(24)]
    tot, seen, out = sum(v.n for v in V), {}, {1: [], 2: [], 3: []}

    def add(k, e):
        s = tuple(R.value(e, v, {}) for v in V)
        frac = sum(bin(a).count("1") for a in s) / tot
        mixed = np.mean([0 < a < v.all for a, v in zip(s, V)])
        far = all(0.12 * tot <= sum(bin(a ^ b).count("1") for a, b in zip(s, t)) <= 0.88 * tot for t in seen.values())
        if 0.2 <= frac <= 0.8 and mixed >= 0.75 and far:
            seen[e] = s
            out[k].append(e)
    for c in LIT:                                                                # a rule may not be a single property in disguise
        seen[(c,)] = tuple(R.value((c,), v, {}) for v in V)
    for k, m in ((1, 3), (2, 3), (3, 2)):
        for _ in range(20000):
            if len(out[k]) == m:
                break
            part = lit(rng) if k == 1 else out[k - 1][int(rng.integers(len(out[k - 1])))]
            add(k, (str(rng.choice(["and", "or"])), (str(rng.choice(REL)), part), lit(rng)))
        else:
            return world(seed + 10 ** 6)
    return out


def act(y, V, s, a):
    for i, o in enumerate(V.objs):
        if (s >> i & 1) == (a != "keep"):
            y[o.rows, o.cols] = 0 if a in ("keep", "erase") else a


def task(rule, seed, a, n_sup=7):
    """Three demonstrations, seven supports of three pairs and a query input; the query output is returned separately."""
    rng, P = np.random.default_rng([78, seed]), []
    while len(P) < 3 * n_sup + 4:
        x = scene(rng)
        V = R.View(x, "cc4")
        s = R.value(rule, V, {})
        if 0 < s < V.all:
            y = x.copy()
            act(y, V, s, a)
            P.append((x, y))
    d = P[:3]
    return SimpleNamespace(uid=f"w{seed}", demo_in=[p for p, _ in d], demo_out=[q for _, q in d], test_in=[P[-1][0]],
                           alt_demos=[P[3 + 3 * i:6 + 3 * i] for i in range(n_sup)]), P[-1][1]


def one(j):
    w, arm = j["world"], j["arm"]
    A = [5, 6, 7, 8, "erase", "keep"]
    rng, W, t0 = np.random.default_rng([79, w]), world(w), time.process_time()

    def parts(U, base):
        """Two tasks per rule of levels 1 and 2, lower level first half of the time, random order otherwise."""
        rs = [(k, i, c) for k in (1, 2) for i in range(3) for c in range(2)]
        rs = [rs[i] for i in np.random.default_rng([80, w]).permutation(len(rs))]
        return [make_case(task(U[k][i], base + 100 * k + 10 * i + c, A[(3 * k + i + 2 * c) % 6])[0]) for k, i, c in rs]
    P = {"none": [], "parts": parts(W, 10 ** 5 * w), "other world": parts(world(w + 5000), 10 ** 5 * w + 5000)}
    q = [(task(r, 10 ** 5 * w + 900 + i, A[i])[0], *task(r, 10 ** 5 * w + 950 + i, A[i + 3])) for i, r in enumerate(W[3])]
    P |= {"first 4 parts": P["parts"][:4], "first 8 parts": P["parts"][:8]}
    out = []
    for x in P:
        if (x != "none" and arm == BIG) or (x[:5] == "first" and arm not in ("own operations", "counts + stored", "own operations + retry")):
            continue
        for i, (ev, qt, truth) in enumerate(q):
            for e in (False, True):
                if (arm == "no memory") and (x, e) != ("none", False):
                    continue
                L = OpsLearner(**ARMS[arm])
                for c in P[x] + ([make_case(ev)] if e else []):
                    L.observe(c, L.solve(c, j["B"]))
                Z = L.solve(make_case(qt), j["Bq"])
                out.append({"query": i, "exp": x, "evidence": e, "solved": Z.solved, "right": bool(Z.solved and (Z.preds[0] == truth).all()), "evals": Z.evals,
                            "own": Z.solved and any(s in L.ops for s in R.symbols(Z.expr)), "rules": len(L.ops), "built": sum(o.how == "built" for o in L.ops.values()),
                            "build evals": L.build_evals, "size": R.size(W[3][i])})
    return {"out": out, "cpu": round(time.process_time() - t0, 1)}


def run(a):
    J = [{"world": w, "arm": n, "B": 1000, "Bq": 5000} for w in range(a.lo, a.hi) for n in list(ARMS)[:5] + [BIG]] + \
        [{"world": w, "arm": "no memory", "B": 0, "Bq": 100000} for w in range(a.lo, a.hi)]
    run_jobs(P8 / f"ops_world_{a.tag}.jsonl", J, one, a.workers)
    report(a)


def report(a):
    rows, X, D = [json.loads(l) for l in (P8 / f"ops_world_{a.tag}.jsonl").open()], {}, {}
    for r in rows:
        for o in r["out"]:
            k = (r["world"], o["query"])
            if r["Bq"] > 5000:
                D[k] = o["solved"]
            else:
                X[(r["arm"], o["exp"], o["evidence"], *k)] = o
    U, cl = sorted(D), {k: k[0] for k in D}
    f = lambda arm, x, e, k: int(X[(arm, x, e, *k)]["right"])
    res = {"queries": len(U), "worlds": len(set(cl.values())), "untrained 5k": sum(f("no memory", "none", False, k) for k in U), "untrained 100k": sum(D.values()), "arms": {}}
    print(res)
    big = {k: f(BIG, "none", True, k) for k in U}
    res["one related task, no parts, 8,000 rules"] = sum(big.values())
    for n in ("own operations", "counts + stored"):
        res[f"curve {n}"] = {x: [sum(f(n, x, e, k) for k in U) for e in (False, True)] for x in ("none", "first 4 parts", "first 8 parts", "parts")}
    print(json.dumps(res))
    for n in [n for n in ARMS if n in list(ARMS)[1:5]]:
        c = {f"{x}{' + evidence' if e else ''}": sum(f(n, x, e, k) for k in U) for x, e in CELLS}
        T = {x: {k: f(n, x, True, k) - f(n, x, False, k) for k in U} for x in ("none", "parts", "other world")}
        z = {"right": c, "beyond untrained 100k": sum(f(n, "parts", True, k) and not D[k] for k in U),
             "T(parts) - T(none)": cboot({k: T["parts"][k] - T["none"][k] for k in U}, cl), "T(other world) - T(none)": cboot({k: T["other world"][k] - T["none"][k] for k in U}, cl),
             "T(parts) - T(other world)": cboot({k: T["parts"][k] - T["other world"][k] for k in U}, cl)}
        if n == "own operations":
            z["parts + evidence, minus 8,000 rules without parts"] = cboot({k: f(n, "parts", True, k) - big[k] for k in U}, cl)
        if n != "counts + stored":
            z["parts + evidence, minus counts + stored"] = cboot({k: f(n, "parts", True, k) - f("counts + stored", "parts", True, k) for k in U}, cl)
        res["arms"][n] = z
        print(n, json.dumps(z))
    print("cpu", round(sum(r["cpu"] for r in rows)))
    if a.tag != "dev":
        (RES / f"ops_world_{a.tag}.json").write_text(json.dumps(res, indent=1))


def _owned(j):
    """Which hidden parts does the learner own after the 12 earlier tasks? Compared by value on 60 fresh scenes; complements count."""
    w, L = j["world"], OpsLearner(**ARMS[j["arm"]])
    U, A = world(w), [5, 6, 7, 8, "erase", "keep"]
    rs = [(k, i, c) for k in (1, 2) for i in range(3) for c in range(2)]
    for k, i, c in [rs[i] for i in np.random.default_rng([80, w]).permutation(12)]:
        z = make_case(task(U[k][i], 10 ** 5 * w + 100 * k + 10 * i + c, A[(3 * k + i + 2 * c) % 6])[0])
        L.observe(z, L.solve(z, 1000))
    V = [R.View(scene(np.random.default_rng([5, s])), "cc4") for s in range(60)]
    f = lambda e: tuple(R.value(e, v, L.names) for v in V)
    own = {f((n,)) for n in L.ops}
    own |= {tuple(v.all & ~s for s, v in zip(k, V)) for k in own}
    return {"level 1": [f(e) in own for e in U[1]], "level 2": [f(e) in own for e in U[2]], "part": [f(e[1][1]) in own for e in U[3]]}


def parts(a):
    """After the fact: is a query missed because its part was never learned?"""
    T = [json.loads(l) for l in (P8 / f"ops_world_{a.tag}.jsonl").open()]
    arms, out = [n for n in ("own operations", "own operations + retry", "own operations, same building cost") if any(r["arm"] == n for r in T)], {}
    rows = run_jobs(P8 / "own_parts.jsonl", [{"world": w, "arm": n} for n in arms for w in range(a.lo, a.hi)], _owned, a.workers)
    for n in arms:
        q = {r["world"]: r for r in rows if r["arm"] == n}
        z = {f"part {'owned' if p else 'missing'}": [0, 0] for p in (True, False)}
        for r in T:
            for o in r["out"] if r["arm"] == n else []:
                if o["exp"] == "parts" and o["evidence"]:
                    k = z[f"part {'owned' if q[r['world']]['part'][o['query']] else 'missing'}"]
                    k[0] += o["right"]
                    k[1] += 1
        out[n] = {"queries right, of": z} | {f"level {k} rules owned": round(float(np.mean([r[f"level {k}"] for r in q.values()])), 3) for k in (1, 2)}
        print(n, out[n])
    (RES / f"ops_world_{a.tag}_parts.json").write_text(json.dumps(out, indent=1))


def retry(a):
    """Cycle 11b: does trying old failures again raise what the parts are worth?"""
    A = ["own operations", "own operations + retry", "own operations + retry, random labels", "own operations, same building cost"]
    run_jobs(P8 / f"ops_world_{a.tag}.jsonl", [{"world": w, "arm": n, "B": 1000, "Bq": 5000} for n in A for w in range(a.lo, a.hi)] +
             [{"world": w, "arm": "no memory", "B": 0, "Bq": 100000} for w in range(a.lo, a.hi)], one, a.workers)
    X, D, cost = {}, {}, {}
    for r in map(json.loads, (P8 / f"ops_world_{a.tag}.jsonl").open()):
        for o in r["out"]:
            if r["Bq"] > 5000:
                D[(r["world"], o["query"])] = o["solved"]
            else:
                X[(r["arm"], o["exp"], o["evidence"], r["world"], o["query"])] = int(o["right"])
                if o["exp"] == "parts" and o["evidence"]:
                    cost.setdefault(r["arm"], []).append(o["build evals"])
    U = sorted(D)
    res = {"queries": len(U), "untrained 100k": sum(D.values()), "right": {n: {f"{x}{' + evidence' if e else ''}": sum(X.get((n, x, e, *k), 0) for k in U) for x, e in CELLS} for n in A},
           "curve with evidence": {n: {x: sum(X.get((n, x, True, *k), 0) for k in U) for x in ("none", "first 4 parts", "first 8 parts", "parts")} for n in A[:2]},
           "build evaluations over the 13 tasks": {n: round(float(np.mean(v))) for n, v in cost.items()},
           "T(parts) - T(none)": {n: cboot({k: X[(n, "parts", True, *k)] - X[(n, "parts", False, *k)] - X[(n, "none", True, *k)] + X[(n, "none", False, *k)] for k in U}, {k: k[0] for k in U}) for n in A},
           "retry - no retry, parts + evidence": cboot({k: X[(A[1], "parts", True, *k)] - X[(A[0], "parts", True, *k)] for k in U}, {k: k[0] for k in U}),
           "retry - same building cost, parts + evidence": cboot({k: X[(A[1], "parts", True, *k)] - X[(A[3], "parts", True, *k)] for k in U}, {k: k[0] for k in U}),
           "gained/lost": [sum(X[(A[1], "parts", True, *k)] > X[(A[0], "parts", True, *k)] for k in U), sum(X[(A[1], "parts", True, *k)] < X[(A[0], "parts", True, *k)] for k in U)]}
    print(json.dumps(res, indent=1))
    if a.tag != "dev":
        (RES / f"ops_world_{a.tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report", "retry", "parts"))
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=4)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"run": run, "report": report, "retry": retry, "parts": parts}[a.cmd](a)
