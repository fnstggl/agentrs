"""Cycle 4R-2: learned graded generalisation (pre-registered in P8_LEDGER.md).

    python p8_soft.py matched --workers 3        # same new evidence for every arm, rates learned from 1..E
    python p8_soft.py stream --workers 3         # end to end, own experience only
    python p8_soft.py report
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import random
import time
from collections import defaultdict

import numpy as np

import p8common as C
from p8common import P8, RES, Stream, paired, prefix_scale, run_jobs
from p8_base import load_two_queues
from p8_general import Lazy, charge

from swm2.sl import generalise as G
from swm2.sl import templates as T
from swm2.sl.enum import Language
from swm2.sl.learner import Policy, StructureLearner
from swm2.sl.soft import Memory, Spread, proposals
from swm2.sl.solver import SolverConfig
from swm2.sl.substrate import rich_language, substrate_language
from swm2.sl.store import color_roles
from swm2.ws.data import opaque
from swm2.ws.program import names, parse, to_str
from swm2.ws.recognition import counts_of

B, READ, HALF = 5000, 2000, 512
W: dict = {}


def base_solution(rec, left):
    """(program or None, evaluations) of the cached base search within `left` evaluations."""
    for e, t, g in rec["found"]:
        if e > left:
            break
        if g:
            return t, e
    return None, left


def setup(run):
    st, cache = Stream(run), load_two_queues()
    ev = {}
    for pos, t in enumerate(st.tids, 1):
        p = next((x for _, x, g in cache[opaque(t)]["found"] if g), None)
        if p is not None:
            ev[pos] = parse(p)
    W.update(run=run, st=st, cache=cache, ev=ev)
    W["spread"] = {}
    for E in (0, 128, 256, 512):
        seq = [ev[p] for p in sorted(ev) if p <= E]
        W["spread"][E] = train(seq)
        if E == 512:
            W["spread"]["permuted"] = train(permuted(seq))


def train(seq, **kw):
    s = Spread(**kw)
    for e in seq:
        s.observe(e)
    return s


def permuted(seq, seed=0):
    """Control: the same shapes, with leaf values shuffled across programs within each type."""
    rng, pool = random.Random(seed), defaultdict(list)
    for e in seq:
        for v, t, _, _ in G.leaves(e):
            pool[t].append(v)
    for v in pool.values():
        rng.shuffle(v)

    def go(e):
        if len(e) == 1:
            t = G.leaf_type(e[0]) if e[0] != "x" else None
            return (pool[t].pop(),) if t else e
        return (e[0],) + tuple(go(c) for c in e[1:])
    return [go(e) for e in seq]


def arms():
    out = {"none": None, "exact": ("fix", 0.0, 0), "fixed 0.1": ("fix", 0.1, 0), "fixed 0.3": ("fix", 0.3, 0), "fixed 0.6": ("fix", 0.6, 0)}
    for E in (128, 256, 512):
        out[f"learned r E{E}"], out[f"learned q E{E}"], out[f"learned r+q E{E}"] = ("r", 0.3, E), ("q", 0.3, E), ("rq", 0.3, E)
    out["permuted r+q E512"] = ("rq", 0.3, "permuted")
    return out


def spread_for(kind, r0, E):
    s = copy.copy(W["spread"][E])
    s.learn_r, s.learn_q, s.r0 = kind in ("r", "rq"), kind in ("q", "rq"), r0
    return s


class Reader:
    def __init__(self, t):
        self.t, self.nd = t, len(t.demo_in)
        alts = [xy for sup in t.alt_demos for xy in sup]
        self.ys = list(t.demo_out) + [y for _, y in alts]
        self.L = Lazy(list(t.demo_in) + [x for x, _ in alts])
        self.dom, self.roles = T.domains(t), color_roles(t)

    def fits(self, e, lo, hi):
        for i in range(lo, hi):
            v = self.L.val(e, i)
            if v is None or v.shape != self.ys[i].shape or not bool((v == self.ys[i]).all()):
                return False
        return True

    def read(self, mem, spread, f, scale, cap):
        """(verified program or None, evaluations, refuted programs)"""
        used, seen, bad = 0, set(), 0
        if not mem.items:
            return None, 0, 0
        for _, e in proposals(mem, spread, f, scale, self.dom, self.roles, max_n=cap):
            used += charge(e, seen)
            if used > cap:
                return None, cap, bad
            if self.fits(e, 0, self.nd):
                if self.fits(e, self.nd, len(self.ys)):
                    return e, used, bad
                bad += 1
        return None, used, bad


def matched_one(j):
    pos = j["pos"]
    st = W["st"]
    t, rec = st.practice_task(st.tids[pos - 1]), W["cache"][opaque(st.tids[pos - 1])]
    f, scale = st.F[pos - 1], prefix_scale(st.F[:pos])
    mem = Memory()
    for p in sorted(W["ev"]):
        if HALF < p < pos:
            mem.add(W["ev"][p], st.F[p - 1])
    R, out, t0 = Reader(t), {}, time.process_time()
    for name, a in arms().items():
        e, used, bad = (None, 0, 0) if a is None else R.read(mem, spread_for(*a), f, scale, READ)
        got = "read" if e is not None else None
        if e is None:
            p, n = base_solution(rec, B - used)
            used, got = used + n, "base" if p else None
        out[name] = [got, used, bad]
    return {"arms": out, "store": len(mem.items), "cpu": round(time.process_time() - t0, 2)}


EVID = {f"{m}, test {b // 1000}k": (m, b) for b in (5000, 10000) for m in ("no memory", "affordable memory", "10k memory")}


def evidence_one(j):
    """4R-2b: whose budget paid for the memory? Fixed rate 0.3; memory from positions 513 up to the task."""
    pos, st = j["pos"], W["st"]
    t, rec = st.practice_task(st.tids[pos - 1]), W["cache"][opaque(st.tids[pos - 1])]
    f, scale, R, out, mems = st.F[pos - 1], prefix_scale(st.F[:pos]), Reader(t), {}, {"affordable memory": Memory(), "10k memory": Memory()}
    for p in sorted(W["ev"]):
        if HALF < p < pos:
            mems["10k memory"].add(W["ev"][p], st.F[p - 1])
            if base_solution(W["cache"][opaque(st.tids[p - 1])], 5000)[0]:
                mems["affordable memory"].add(W["ev"][p], st.F[p - 1])
    for name, (m, b) in EVID.items():
        e, used, bad = R.read(mems[m], spread_for("fix", 0.3, 0), f, scale, int(0.4 * b)) if m in mems else (None, 0, 0)
        got = "read" if e is not None else None
        if e is None:
            p, n = base_solution(rec, b - used)
            used, got = used + n, "base" if p else None
        out[name] = [got, used, bad]
    return {"arms": out, "store": {m: len(x.items) for m, x in mems.items()}}


def cmd_evidence(a):
    V, cl, out = defaultdict(dict), {}, {}
    for run in ("L1_main", "L1_shuf"):
        setup(run)
        r = run_jobs(P8 / f"soft_evidence_{run}.jsonl", [{"pos": p} for p in range(HALF + 1, len(W["st"].tids) + 1)], evidence_one, a.workers)
        for x in r:
            cl[(run, x["pos"])] = W["st"].fam[x["pos"] - 1]
            for n, y in x["arms"].items():
                V[n][(run, x["pos"])] = int(y[0] is not None)
        out[run] = {n: {"verified": sum(v for k, v in V[n].items() if k[0] == run), "Mevals": round(sum(x["arms"][n][1] for x in r) / 1e6, 2)} for n in EVID}
        out[run]["programs at the end"] = r[-1]["store"]
        print(run, json.dumps(out[run]), flush=True)
    for b in ("5k", "10k"):
        for x in ("affordable memory", "10k memory"):
            for run in ("L1_main", "L1_shuf"):
                ks = [k for k in cl if k[0] == run]
                d = out[f"{run}|{x} - none, test {b}"] = paired({k: V[f"{x}, test {b}"][k] for k in ks}, {k: V[f"no memory, test {b}"][k] for k in ks}, cl)
                print(f"  {run} test {b}: {x} - no memory: {C.fmt(d)}")
    (RES / "soft_evidence.json").write_text(json.dumps(out, indent=1))


REPL = {"none": None, "exact": ("fix", 0.0, "rev"), "fixed 0.1": ("fix", 0.1, "rev"), "fixed 0.3": ("fix", 0.3, "rev"), "fixed 0.6": ("fix", 0.6, "rev"),
        "learned r": ("r", 0.3, "rev"), "learned q": ("q", 0.3, "rev"), "learned r+q": ("rq", 0.3, "rev"), "permuted r+q": ("rq", 0.3, "rev-permuted"),
        "learned r+q, own concept left out": ("rq", 0.3, "loco")}


def setup_replication(run):
    """Spread learned from the second half; ANALYSIS labels (concepts) only build the leave-one-concept-out split."""
    setup(run)
    seq = [(p, W["ev"][p]) for p in sorted(W["ev"]) if p > HALF]
    W["spread"] = {"rev": train([e for _, e in seq]), "rev-permuted": train(permuted([e for _, e in seq]))}
    for c in set(W["st"].concept):
        W["spread"][("loco", c)] = train([e for p, e in seq if W["st"].concept[p - 1] != c])


def replicate_one(j):
    pos, st = j["pos"], W["st"]
    t, rec = st.practice_task(st.tids[pos - 1]), W["cache"][opaque(st.tids[pos - 1])]
    f, scale = st.F[pos - 1], prefix_scale(st.F[:pos])
    mem = Memory()
    for p in sorted(W["ev"]):
        if p < pos:
            mem.add(W["ev"][p], st.F[p - 1])
    R, out, t0 = Reader(t), {}, time.process_time()
    for name, a in REPL.items():
        e, used, bad = None, 0, 0
        if a is not None:
            kind, r0, E = a
            e, used, bad = R.read(mem, spread_for(kind, r0, (E, st.concept[pos - 1]) if E == "loco" else E), f, scale, READ)
        got = "read" if e is not None else None
        if e is None:
            p, n = base_solution(rec, B - used)
            used, got = used + n, "base" if p else None
        out[name] = [got, used, bad]
    return {"arms": out, "store": len(mem.items), "cpu": round(time.process_time() - t0, 2)}


def cmd_replicate(a):
    V, cl, out = defaultdict(dict), {}, {}
    for run in ("L1_main", "L1_shuf"):
        setup_replication(run)
        r = run_jobs(P8 / f"soft_replicate_{run}.jsonl", [{"pos": p} for p in range(1, HALF + 1)], replicate_one, a.workers)
        for x in r:
            cl[(run, x["pos"])] = W["st"].fam[x["pos"] - 1]
            for n, y in x["arms"].items():
                V[n][(run, x["pos"])] = int(y[0] is not None)
        out[run] = {n: {"verified": sum(v for k, v in V[n].items() if k[0] == run), "Mevals": round(sum(x["arms"][n][1] for x in r) / 1e6, 3)} for n in REPL}
        print(run, json.dumps(out[run]), flush=True)
    for x, y in (("learned r+q", "fixed 0.3"), ("learned r+q", "permuted r+q"), ("learned r+q, own concept left out", "fixed 0.3"), ("learned q", "fixed 0.3"), ("learned r", "fixed 0.3"), ("fixed 0.3", "none"), ("fixed 0.3", "exact")):
        for run in ("pooled", "L1_main", "L1_shuf"):
            ks = [k for k in cl if run in ("pooled", k[0])]
            d = out[f"{run}|{x} - {y}"] = paired({k: V[x][k] for k in ks}, {k: V[y][k] for k in ks}, cl)
            print(f"  {run:8s} {x} - {y}: {C.fmt(d)}")
    (RES / "soft_replication.json").write_text(json.dumps(out, indent=1))


def cmd_matched(a):
    for run in ("L1_main", "L1_shuf"):
        setup(run)
        jobs = [{"pos": p} for p in range(HALF + 1, len(W["st"].tids) + 1)]
        random.Random(1).shuffle(jobs)
        r = run_jobs(P8 / f"soft_matched_{run}.jsonl", jobs[:a.limit or None], matched_one, a.workers)
        print(run, "cpu", round(sum(x["cpu"] for x in r)), flush=True)
    if not a.limit:
        cmd_report(a)


def rates(s) -> dict:
    return {t: round(s.rate(t), 2) for t in "CDISKPA"}


def cmd_report(a):
    out = {}
    for run in ("L1_main", "L1_shuf"):
        setup(run)
        p = P8 / f"soft_matched_{run}.jsonl"
        if not p.exists():
            continue
        rows = {r["pos"]: r["arms"] for r in map(json.loads, p.open())}
        cl = {k: W["st"].fam[k - 1] for k in rows}
        V = {n: {k: int(rows[k][n][0] is not None) for k in rows} for n in arms()}
        print("==", run, "tasks", len(rows), "learned change rates by E:", {E: rates(W["spread"][E]) for E in (0, 128, 256, 512)})
        for n in arms():
            q = out[f"{run}|{n}"] = {"verified": sum(V[n].values()), "by reading": sum(rows[k][n][0] == "read" for k in rows),
                                     "Mevals": round(sum(rows[k][n][1] for k in rows) / 1e6, 3), "median evals when read": float(np.median([rows[k][n][1] for k in rows if rows[k][n][0] == "read"] or [0])),
                                     "refuted fits": sum(rows[k][n][2] for k in rows)}
            print(f"  {n:20s}", q)
        fx = max(("none", "exact", "fixed 0.1", "fixed 0.3", "fixed 0.6"), key=lambda n: sum(V[n].values()))
        for x, y in (("learned r+q E512", fx), ("learned r E512", fx), ("learned q E512", fx), ("learned r+q E512", "learned r+q E128"), ("learned r+q E512", "permuted r+q E512"), (fx, "none"), ("learned r+q E512", "none")):
            d = out[f"{run}|{x} - {y}"] = paired(V[x], V[y], cl)
            print(f"  {x} - {y}: {C.fmt(d)}")
    (RES / "soft_matched.json").write_text(json.dumps(out, indent=1))


STREAM = {"none": None, "soft fixed 0.1": dict(r0=0.1, learn_r=False, learn_q=False), "soft fixed 0.3": dict(r0=0.3, learn_r=False, learn_q=False),
          "soft fixed 0.6": dict(r0=0.6, learn_r=False, learn_q=False), "soft learned": dict(r0=0.3),
          "soft fixed 0.3+counts": dict(r0=0.3, learn_r=False, learn_q=False), "soft learned+counts": dict(r0=0.3)}


def count_learner():
    """Operation-count learning (kernel over task features) that re-weights both languages; searches the two queues live."""
    L = StructureLearner(SolverConfig(tpl_share=0.0, macro_share=0.0), Policy("ignore"), count_read=True, lang=rich_language)
    L.solver.two_queues = (Language, substrate_language)
    return L


def stream_arm(job):
    run, arm = job
    path = P8 / "stream" / f"soft_{run}_{arm.replace(' ', '_')}_B{B}.jsonl"
    if path.exists() and sum(1 for _ in path.open()) == 1071:
        return str(path)
    st, cache = Stream(run), load_two_queues()
    mem, sp = Memory(), Spread(**(STREAM[arm] or {}))
    CL = count_learner() if "counts" in arm else None
    with path.open("w") as g:
        for pos, tid in enumerate(st.tids, 1):
            t, f, t0 = st.practice_task(tid), st.F[pos - 1], time.process_time()
            R = Reader(t)
            e, used, bad = R.read(mem, sp, f, prefix_scale(st.F[:pos]), READ) if STREAM[arm] else (None, 0, 0)
            src = "read" if e is not None else None
            if e is None and CL is not None:
                A = CL.solve(t, B - used, verify=True)
                used += A.evals
                if A.verified:
                    e, src = A.expr, "base"
            elif e is None:
                p, n = base_solution(cache[opaque(tid)], B - used)
                used += n
                if p:
                    e, src = parse(p), "base"
            if CL is not None:
                CL.F.append(f)
                if e is not None:
                    CL.progs.append((f, dict(counts_of(names(e)))))
            if e is not None:
                known = e in mem.items
                mem.add(e, f)
                sp.observe(e)
            g.write(json.dumps({"pos": pos, "verified": e is not None, "source": src, "evals": used, "refuted": bad, "store": len(mem.items),
                                "repeat": bool(e is not None and known), "prog": to_str(e) if e is not None else None, "cpu": round(time.process_time() - t0, 3)}) + "\n")
            g.flush()
    return str(path)


def cmd_stream(a):
    jobs = [(o, arm) for arm in (a.arms.split(",") if a.arms else STREAM) for o in ("L1_main", "L1_shuf")]
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as p:
        for r in p.imap_unordered(stream_arm, jobs):
            print("done", r, round(time.time() - t0), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--arms", default="")
    a = ap.parse_args()
    {"matched": cmd_matched, "report": cmd_report, "stream": cmd_stream, "replicate": cmd_replicate, "evidence": cmd_evidence}[a.cmd](a)
