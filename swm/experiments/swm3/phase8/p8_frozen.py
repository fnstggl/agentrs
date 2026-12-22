"""Cycle 7b: frozen states on held-out tasks, and whether practice helps more as experience grows (see P8_LEDGER.md).

    python p8_frozen.py states --workers 3          # rebuild the learner at E = 128, 512, 1071 from its own stream
    python p8_frozen.py transfer --workers 3        # EVAL_B, EVAL_C, TARGET_STREAM; no practice
    python p8_frozen.py practice --workers 3        # E x K with practice on the same or on another concept
    python p8_frozen.py report

Queries give demonstrations only; the answer is the first program that fits them. Test outputs are read only to score.
Concept labels choose practice sets and score; the learner sees opaque tasks.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import time
from collections import defaultdict

import numpy as np

import p8common as C
from p8common import P8, RES, Stream, paired, run_jobs
from p8_stream import ARMS, EDGES, rich_base, score

from swm2.sl.learner import Policy, StructureLearner
from swm2.sl.solver import SolverConfig
from swm2.sl.substrate import rich_language, substrate_language
from swm2.ws.data import TaskStore
from swm2.ws.features import task_features

B, KS, ES = 5000, (0, 4, 8, 16), (0, 128, 512, 1071)
ROT = {"FilledNotFilled": "HorizontalVertical", "HorizontalVertical": "SameDifferent", "SameDifferent": "TopBottom3D", "TopBottom3D": "FilledNotFilled"}
_G: dict = {}


def learner(arm):
    L = StructureLearner(SolverConfig(**ARMS[arm][0]), Policy(ARMS[arm][1], "keep"), count_read=True, lang=rich_language, edge_read=EDGES.get(arm))
    L.solver.two_queues = (rich_base, substrate_language)
    return L


def spath(order, arm, E):
    return P8 / "frozen" / f"{order}_{arm.replace(' ', '_')}_E{E}.pkl"


def rebuild(j):
    """Replay the stream: tasks that taught nothing only add their features, solved ones are solved again (same evals)."""
    order, arm = j["order"], j["arm"]
    rows = {r["pos"]: r for r in map(json.loads, (P8 / "stream" / f"rich_{order}_{arm}_B{B}.jsonl").open())}
    S, st, L, n = _G["S"], Stream(order, _G["S"]), learner(arm), 0
    for pos, tid in enumerate(st.tids, 1):
        t = S.task(tid, with_alt=True)
        if rows[pos]["verified"]:
            A = L.solve(t, B, verify=True)
            assert A.verified and A.evals == rows[pos]["evals"], f"replay differs at {pos}"
            L.observe(t, A)
            n += 1
        else:
            L.F.append(task_features(t.demo_in, t.demo_out))
        if pos in ES:
            spath(order, arm, pos).parent.mkdir(exist_ok=True)
            with spath(order, arm, pos).open("wb") as g:
                pickle.dump({"F": L.F, "progs": L.progs, "edge_mem": L.edge_mem, "pool": L._pool}, g, protocol=4)
    return {"solved": n}


def state(order, arm, E):
    L = learner(arm)
    if E:
        with spath(order, arm, E).open("rb") as g:                                     # written by this script
            s = pickle.load(g)
        L.F, L.progs, L.edge_mem, L._pool = s["F"], s["progs"], s["edge_mem"], s["pool"]
    return L


def ask(L, tid, budget):
    A = L.solve(_G["S"].task(tid), budget)
    return {"tid": tid, "solved": A.expr is not None, "correct": score(A, _G["S"].test_outputs(tid)), "evals": A.evals}


def queries(kind):
    S = _G["S"]
    return {"EVAL_B": S.split["EVAL_B"], "EVAL_C": S.split["EVAL_C"], "TARGET": [t for v in S.split["TARGET_STREAM"].values() for t in v]}[kind]


def transfer(j):
    L, t0 = state(j["order"], j["arm"], j["E"]), time.process_time()
    q = queries(j["set"])[j["part"]::4]
    return {"rows": [ask(L, t, j["B"]) for t in q], "cpu": round(time.process_time() - t0, 1)}


def practice(j):
    S, L, t0 = _G["S"], state(j["order"], j["arm"], j["E"]), time.process_time()
    L.set_rule(_G["rules"]["L1_main" if j["order"] == "none" else j["order"]][j["rule"]])
    c = j["concept"]
    stream = S.split["TARGET_STREAM"][c if j["practice"] == "same concept" else ROT[c]]
    own = S.split["TARGET_STREAM"][c]
    seen = {C.family(S.meta(t)) for t in own[:max(KS)]}                                 # split building only: no family is in practice and test
    qs = [t for t in [x for x in S.split["EVAL_C"] if S.meta(x)["concept"] == c] + own[max(KS):] if C.family(S.meta(t)) not in seen]
    out, prev, solved, evals = [], 0, 0, 0
    for K in KS:
        for tid in stream[prev:K]:
            t = S.task(tid, with_alt=True)
            A = L.solve(t, B, verify=True)
            L.observe(t, A)
            solved += A.verified
            evals += A.evals
        prev = K
        if K or j["practice"] == "same concept":
            out.append({"K": K, "practice solved": solved, "practice evals": evals, "rows": [ask(L, t, B) for t in qs]})
    return {"curve": out, "cpu": round(time.process_time() - t0, 1)}


def cmd_states(a):
    print(run_jobs(P8 / "frozen_states.jsonl", [{"order": o, "arm": m} for m in a.arms.split(",") for o in ("L1_main", "L1_shuf")], rebuild, a.workers))


def cmd_transfer(a):
    cells = [("none", "counts", 0)] + [(o, m, E) for m in a.arms.split(",") for E in ES[1:] for o in ("L1_main", "L1_shuf")]
    jobs = [{"order": o, "arm": m, "E": E, "set": s, "B": B, "part": p} for o, m, E in cells for s in ("EVAL_B", "EVAL_C", "TARGET") for p in range(4)]
    jobs += [{"order": o, "arm": m, "E": E, "set": s, "B": 20000, "part": p} for o, m, E in cells if E in (0, 1071) for s in ("EVAL_B", "EVAL_C") for p in range(4)]
    run_jobs(P8 / "frozen_transfer.jsonl", jobs, transfer, a.workers)


def load_rows(name):
    return [json.loads(l) for l in (P8 / name).open()] if (P8 / name).exists() else []


def report_transfer():
    S, X, out = _G["S"], defaultdict(dict), {}
    for r in load_rows("frozen_transfer.jsonl"):
        for q in r["rows"]:
            for o in (("L1_main", "L1_shuf") if r["E"] == 0 else (r["order"],)):                # E = 0 is the same learner in both orders
                for m in (("counts", "edges") if r["E"] == 0 else (r["arm"],)):
                    X[(m, r["E"], r["B"])][(o, r["set"], q["tid"])] = q
    cl = {k: C.family(S.meta(k[2])) for d in X.values() for k in d}
    groups = {"unfamiliar concepts": ("EVAL_C", "TARGET"), "EVAL_C": ("EVAL_C",), "EVAL_B (familiar)": ("EVAL_B",)}
    for g, sets in groups.items():
        for b in (1000, 5000, 20000):
            src = {k: {q: v for q, v in d.items() if q[1] in sets} for k, d in X.items() if k[2] == max(b, 5000)}
            src = {k: d for k, d in src.items() if d}
            ok = {k: {q: int(v["correct"] and v["evals"] <= b) for q, v in d.items()} for k, d in src.items()}
            full = min((len(d) for d in ok.values()), default=0)
            if not ok or any(len(d) != full for d in ok.values()):
                print("incomplete", g, b, {k: len(d) for k, d in ok.items()})
                continue
            for k in sorted(ok):
                out[f"{g}|{b}|{k[0]}|E={k[1]}"] = {"correct": sum(ok[k].values()), "of": full}
            print(f"{g}, {b} evaluations, {full} runs:", {f"{k[0]} E={k[1]}": sum(ok[k].values()) for k in sorted(ok)})
            top = 1071
            for x, y in ((("edges", top), ("counts", top)), (("counts", top), ("counts", 0)), (("edges", top), ("edges", 0)), (("edges", top), ("edges", 128))):
                kx, ky = (x[0], x[1], max(b, 5000)), (y[0], y[1], max(b, 5000))
                if kx in ok and ky in ok:
                    d = out[f"{g}|{b}|{x[0]} {x[1]} - {y[0]} {y[1]}"] = paired(ok[kx], ok[ky], cl)
                    print(f"    {x[0]} E={x[1]} - {y[0]} E={y[1]}: {C.fmt(d)}")
    (RES / "frozen_transfer.json").write_text(json.dumps(out, indent=1))


def cboot(d, cl, n=4000):
    g = defaultdict(list)
    for k, v in d.items():
        g[cl[k]].append(v)
    s, c = np.array([sum(v) for v in g.values()]), np.array([len(v) for v in g.values()])
    i = np.random.default_rng(0).integers(0, len(s), (n, len(s)))
    m = s[i].sum(1) / c[i].sum(1)
    return [round(100 * float(x), 2) for x in (s.sum() / c.sum(), np.quantile(m, 0.025), np.quantile(m, 0.975))]


def report_practice():
    """Benefit of relevant practice T(E, K) = same concept - another concept, per query; compounding = T(1071, 16) - T(0, 16)."""
    S, R, out = _G["S"], {}, {}
    for r in load_rows("frozen_practice.jsonl"):
        for c in r["curve"]:
            for o in (("L1_main", "L1_shuf") if r["E"] == 0 else (r["order"],)):
                for pr in (("same concept", "another concept") if c["K"] == 0 else (r["practice"],)):
                    for q in c["rows"]:
                        R.setdefault((r["E"], c["K"], pr), {})[(o, q["tid"])] = q
    cl = {k: C.family(S.meta(k[1])) for d in R.values() for k in d}
    for b in (500, 1000, 5000):
        ok = {k: {q: int(v["correct"] and v["evals"] <= b) for q, v in d.items()} for k, d in R.items()}
        T = {}
        print(f"== {b} evaluations per query (runs {len(next(iter(ok.values())))}): correct with practice on the same / another concept")
        for E in ES:
            line = []
            for K in KS:
                x, y = ok[(E, K, "same concept")], ok[(E, K, "another concept")]
                T[(E, K)] = {q: x[q] - y[q] for q in x}
                out[f"{b}|E={E}|K={K}"] = {"same": sum(x.values()), "another": sum(y.values()), "benefit pp": cboot(T[(E, K)], cl)}
                line.append(f"K={K}: {sum(x.values())}/{sum(y.values())}")
            gain = {q: ok[(E, 16, "same concept")][q] - ok[(E, 0, "same concept")][q] for q in ok[(E, 0, "same concept")]}
            out[f"{b}|E={E}|K=16 - K=0"] = cboot(gain, cl)
            print(f"  E={E:5d} {'  '.join(line)}   T(E,16) {out[f'{b}|E={E}|K=16']['benefit pp']} pp;  K=16 minus K=0 {out[f'{b}|E={E}|K=16 - K=0']} pp")
        for E in ES[1:]:
            d = {q: T[(E, 16)][q] - T[(0, 16)][q] for q in T[(E, 16)]}
            out[f"{b}|compounding E={E}"] = cboot(d, cl)
            print(f"    compounding, T({E},16) - T(0,16): {out[f'{b}|compounding E={E}']} pp")
    (RES / "frozen_practice.json").write_text(json.dumps(out, indent=1))


def cmd_report(a):
    report_transfer()
    if load_rows("frozen_practice.jsonl"):
        report_practice()


def cmd_practice(a):
    cells = [("none", 0)] + [(o, E) for E in ES[1:] for o in ("L1_main", "L1_shuf")]
    with (P8 / "rules.pkl").open("rb") as g:                                          # written by p8_rule.py
        _G["rules"] = pickle.load(g)
    jobs = [{"order": o, "arm": "edges", "rule": a.rule, "E": E, "concept": c, "practice": p} for o, E in cells for c in ROT for p in ("same concept", "another concept")]
    run_jobs(P8 / "frozen_practice.jsonl", jobs, practice, a.workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--arms", default="counts,edges")
    ap.add_argument("--rule", default="best counts only")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    _G["S"] = TaskStore()
    {"states": cmd_states, "transfer": cmd_transfer, "practice": cmd_practice, "report": cmd_report}[a.cmd](a)
