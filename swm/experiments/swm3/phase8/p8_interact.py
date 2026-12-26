"""Cycle 9: the same relevant evidence given to learners with different amounts of other experience.

    python p8_interact.py --workers 2
"""
import argparse
import json
from collections import defaultdict

import numpy as np

import p8_retain as R
from p8common import P8, RES, fmt, paired, run_jobs
from p8_frozen import cboot

NS = (0, 32, "all")


def one(j):
    g, p = R._G[j["order"]], j["pos"]
    old = [i for i, q in enumerate(g["pos"]) if q < p]
    same = [i for i in old if g["concept"][g["pos"][i] - 1] == g["concept"][p - 1]]
    rest = [i for i in old if i not in set(same)]
    if j["n"] != "all":
        rest = np.random.default_rng([9, p]).choice(rest, min(j["n"], len(rest)), replace=False).tolist()
    tid = g["tids"][p - 1]
    A = R.learner(j["order"], p - 1, set(rest) | (set(same) if j["with"] else set())).solve(R._G["S"].task(tid, with_alt=True), R.B, verify=True)
    return {"verified": A.verified, "correct": R.right(A, tid), "evals": A.evals, "same": len(same), "other": len(rest)}


def main(a):
    P, X = range(513, 1072), {}
    jobs = [{"order": o, "pos": p, "n": n, "with": w} for n, w in ((0, True), (32, True), (32, False)) for o in R.ORD for p in P]
    rows = run_jobs(P8 / "interact.jsonl", jobs, one, a.workers, 4)
    for r in rows:
        X[(r["n"], r["with"], r["order"], r["pos"])] = r
    hid = {(r["order"], r["pos"]): r for r in map(json.loads, (P8 / "retain.jsonl").open()) if r["what"] == "concept"}      # all other concepts, own hidden
    for o in R.ORD:
        full = {r["pos"]: r for r in R._G[o]["rows"]}                                                                          # the stream itself
        none = {r["pos"]: r for r in map(json.loads, (P8 / "stream" / f"rich_{o}_none_B5000.jsonl").open())}
        for p in P:
            X[("all", True, o, p)], X[("all", False, o, p)], X[(0, False, o, p)] = full[p], hid[(o, p)], none[p]
    cl = {(o, p): R._G[o]["family"][p - 1] for o in R.ORD for p in P}
    out = {}
    for b in (1000, 5000):
        T = {}
        for n in NS:
            s = {w: {k: int(bool(X[(n, w, *k)]["verified"]) and X[(n, w, *k)]["evals"] <= b) for k in cl} for w in (True, False)}
            T[n] = {k: s[True][k] - s[False][k] for k in cl}
            q = out[f"{b}|other={n}"] = {"with": sum(s[True].values()), "without": sum(s[False].values()), "of": len(cl), "benefit pp": cboot(T[n], cl)}
            q["per order"] = {o: [sum(v for k, v in s[w].items() if k[0] == o) for w in (True, False)] for o in R.ORD}
            by = defaultdict(int)
            for k, v in T[n].items():
                by[R._G[k[0]]["concept"][k[1] - 1]] += v
            q["benefit by concept"] = dict(sorted(by.items()))
            print(f"{b} evaluations, other experience {n}: with {q['with']} without {q['without']} of {len(cl)}; benefit {q['benefit pp']} pp; {q['per order']}")
            print("     by concept", q["benefit by concept"])
        for n in NS[1:]:
            out[f"{b}|T({n}) - T(0)"] = c = cboot({k: T[n][k] - T[0][k] for k in cl}, cl)
            print(f"   T({n}) - T(0): {c} pp")
        own = {k: int(bool(X[(0, True, *k)]["verified"]) and X[(0, True, *k)]["evals"] <= b) for k in cl}                         # privileged relevance: own concept only
        al = {k: int(bool(X[("all", True, *k)]["verified"]) and X[("all", True, *k)]["evals"] <= b) for k in cl}
        d = out[f"{b}|told which past tasks are related - all experience"] = paired(own, al, cl)
        print(f"   told which past tasks are related (own concept only) - all experience: {fmt(d)}")
    print("own-concept / other programs on average:", {n: [round(float(np.mean([r[k] for r in rows if r["n"] == n and r["with"]])), 1) for k in ("same", "other")] for n in (0, 32)})
    (RES / "interact.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    R.load()
    main(ap.parse_args())
