"""Cycle 1e / 1f on the Phase 7 Level D protocol (EVAL_C queries, TARGET_STREAM practice; diagnostic, no tuning).

    python p8_slow.py slow      # what practice teaches the OLD slow pathway: true / permuted / input-only x replay on/off
    python p8_slow.py learned   # the learned read rule under the locked fast-path protocol (exploratory arm)

slow: identical K schedule, sleeps, seeds and wake compute in every arm. "input-only" runs the same practice searches
and then discards everything except the practice inputs, so any effect must come from replay over those inputs.
"""
from __future__ import annotations

import argparse
import json
import time

import p8common as C
from p8common import P8, RES, WS, load_learner, run_jobs

import sys
sys.path.insert(0, str(C.HERE.parent / "nextgen"))
import ng_leveld as NL
from swm2.ws.data import TaskStore

KS = (0, 4, 8, 16)
_G: dict = {}


def slow_one(j):
    S = NL._S
    L = load_learner("L1_main", j["E"])
    L.cfg.use_dreams = j["replay"]
    stream = S.split["TARGET_STREAM"][j["concept"]]
    qs = [t for t in S.split["EVAL_C"] if S.meta(t)["concept"] == j["concept"]]
    out, prev, verified, t0 = [], 0, 0, time.process_time()
    for K in KS:
        if K > prev:
            for tid in stream[prev:K]:
                t = S.task(tid, with_alt=True)
                if j["feedback"] == "permuted":
                    t = NL.permute_feedback(t)
                r = L.wake(t, learn=False, budget=20000)
                rec = {k: v for k, v in r.items() if not k.startswith("_")}
                if j["feedback"] == "input-only":
                    rec.update(corpus=None, found=[], solved=False, ranker_X=[], ranker_y=[], demo_out=[])
                verified += bool(rec.get("corpus"))
                L.memory.append(rec)
            L.consolidate()
            L.sleep()
        rows = NL.eval_queries(L, qs, 5000)
        out.append({"K": K, "correct": [r["tid"] for r in rows if r["correct"]], "verified": verified})
        prev = K
    return {"curve": out, "cpu": round(time.process_time() - t0, 1)}


def cmd_slow(a):
    NL._S = TaskStore()
    concepts = sorted(NL._S.split["TARGET_STREAM"])
    jobs = [{"E": E, "feedback": fb, "replay": rp, "concept": c}
            for E, rp in ((0, True), (0, False), (1071, True)) for fb in ("true", "permuted", "input-only") for c in concepts]
    rows = run_jobs(P8 / "slow.jsonl", jobs, slow_one, a.workers)
    out = {}
    for E, rp in ((0, True), (0, False), (1071, True)):
        for fb in ("true", "permuted", "input-only"):
            rr = [r for r in rows if (r["E"], r["replay"], r["feedback"]) == (E, rp, fb)]
            out[f"E{E}|replay {'on' if rp else 'off'}|{fb}"] = s = {
                "K": list(KS), "correct": [sum(len(r["curve"][i]["correct"]) for r in rr) for i in range(len(KS))],
                "verified practice": [sum(r["curve"][i]["verified"] for r in rr) for i in range(len(KS))],
                "by_concept": {r["concept"]: [len(p["correct"]) for p in r["curve"]] for r in rr}}
            print(f"E{E} replay={'on ' if rp else 'off'} {fb:11s} correct {s['correct']} verified {s['verified practice']}")
    (RES / "slow_feedback.json").write_text(json.dumps(out, indent=1))


def learned_one(j):
    r = NL.fast_job(j["variant"], j["concept"], j["E"], j["run"], list(KS), 20000, [5000])
    return {"curve": [{"K": p["K"], "correct": p["q"]["5000"]["correct"], "items": p["fast_items"]} for p in r["curve"]]}


def cmd_learned(a):
    NL._S = TaskStore()
    TH = NL.NG / "theta"
    names = {0: "E0__theta_prefix512", 128: "E128__theta_from_E128_128-512", 512: "E512__theta_from_E128_128-512",
             1071: "E512__theta_from_E128_128-512"}
    jobs = []
    for E, n in names.items():
        th = json.loads((TH / f"L1_main__{n}.json").read_text())
        for v, other in ((f"learned_{E}", False), (f"learned_irr_{E}", True)):
            NL.FAST[v] = ({"kernel": "feat", "tau": th["tau"], "a": th["a"], "metric": th["metric"]}, False, other)
            jobs += [{"variant": v, "E": E, "run": "L1_main", "concept": c} for c in sorted(NL._S.split["TARGET_STREAM"])]
    rows = run_jobs(P8 / "learned_leveld.jsonl", jobs, learned_one, a.workers)
    out = {}
    for v in dict.fromkeys(j["variant"] for j in jobs):
        rr = [r for r in rows if r["variant"] == v]
        out[v] = [sum(r["curve"][i]["correct"] for r in rr) for i in range(len(KS))]
        print(v, out[v])
    (RES / "learned_read_leveld.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    {"slow": cmd_slow, "learned": cmd_learned}[a.cmd](a)
