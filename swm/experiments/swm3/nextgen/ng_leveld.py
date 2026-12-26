"""Next-generation track, diagnostic C/T: does new target experience help, beyond what re-sleeping alone does?

Level D protocol of ws_run.py (clone the learner at checkpoint E; wake on the first K TARGET_STREAM tasks of a concept
with learning; consolidate + sleep after each block; evaluate frozen copies on the concept's EVAL_C tasks), with
matched controls:

  relevant    the protocol itself (support = the concept's own TARGET_STREAM, in order)
  sham        the same consolidate + sleep calls (same seeds: sleep k uses seed + n_sleeps), but no new tasks
  irrelevant  support = the first K TARGET_STREAM tasks of a DIFFERENT target concept (fixed rotation)
  search      no learning; the query budget is raised by the support's evaluations / number of queries (equal compute)

T(E, K) = correct(relevant) - correct(sham). Query budgets are given by --qbudgets. Only EVAL_C and TARGET_STREAM are
used (never VAL). Per-task records (programs included) stay under /home/user/carc/ng/ (container only).

    python ng_leveld.py --run L1_main --ckpts 0,1071 --variants relevant,sham,irrelevant --ks 0,4,8,16
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(HERE.parent / "hybrid"))

from swm2.ng import fast as FA  # noqa: E402
from swm2.ng import prior as PR  # noqa: E402
from swm2.ws.data import TaskStore  # noqa: E402
from swm2.ws.program import parse  # noqa: E402
from swm2.ws.learner import WakeSleepLearner  # noqa: E402
import ws_run  # noqa: E402  (scoring helper only)

WS = Path("/home/user/carc/ws")
NG = Path("/home/user/carc/ng")
RES = HERE.parents[2] / "results" / "swm3" / "nextgen"
ROT = {"FilledNotFilled": "HorizontalVertical", "HorizontalVertical": "SameDifferent",
       "SameDifferent": "TopBottom3D", "TopBottom3D": "FilledNotFilled"}

_S: TaskStore | None = None


def permute_feedback(task):
    """Same inputs, wrong feedback: each demonstration (and alt-support) output is given to the next input of the
    same set (cyclic). Output distribution unchanged, input-output mapping destroyed."""
    from swm2.ws.data import Task
    def rot(xs):
        return xs[1:] + xs[:1] if len(xs) > 1 else xs
    alt = [list(zip([x for x, _ in sup], rot([y for _, y in sup]))) for sup in task.alt_demos]
    return Task(task.uid, list(task.demo_in), rot(list(task.demo_out)), list(task.test_in), alt)


def trace_slow(L, queries):
    """The slow learner's conditioned distribution on each query (what its next hypotheses would be drawn from)."""
    from swm2.ws.features import task_features
    out = []
    for tid in queries:
        t = _S.task(tid)
        f = task_features(t.demo_in, t.demo_out)
        P = FA._slow_P(L, f, "cond")
        out.append([round(P[n], 6) for n in PR.VOC])
    return out


def eval_queries(L, tids, budget):
    rows = []
    for tid in tids:
        rec = L.wake(_S.task(tid), learn=False, budget=budget)
        sc = ws_run._score(rec, _S.test_outputs(tid))
        rows.append({"tid": tid, "solved": rec["solved"], "correct": sc["correct_all"], "oracle": sc["oracle"],
                     "n_found": rec["n_found"], "first_evals": rec["first_evals"], "evals": rec["evals"],
                     "cpu": rec["cpu"], "selected": rec["selected"]})
    return rows


FAST = {  # variant -> (FastConfig kwargs, preload slow memory, support from another concept)
    "fast": ({"kernel": "feat", "tau": 0.25, "a": 2.0}, False, False),
    "fast_uniform": ({"kernel": "none", "a": 2.0}, False, False),
    "fast_irrelevant": ({"kernel": "feat", "tau": 0.25, "a": 2.0}, False, True),
    "fast_nm": ({"kernel": "feat", "tau": 0.25, "a": 2.0, "w_nearmiss": 1.0}, False, False),
    "mem": ({"kernel": "feat", "tau": 0.25, "a": 2.0}, True, False),
    "mem_fast": ({"kernel": "feat", "tau": 0.25, "a": 2.0}, True, False),
    "fast_nm_perm": ({"kernel": "feat", "tau": 0.25, "a": 2.0, "w_nearmiss": 1.0}, False, False),
    "fast_perm": ({"kernel": "feat", "tau": 0.25, "a": 2.0}, False, False),
}


def fast_job(variant, concept, ck, run, ks, wb, qbs):
    """Frozen slow learner + disposable fast state (ng/fast.py). No consolidation, no sleep, no slow update."""
    kw, preload, other = FAST[variant]
    L = WakeSleepLearner.load(WS / run / f"ckpt_E{ck}.pkl.gz")
    cfg = FA.FastConfig(**kw)
    st = FA.FastState()
    if preload:
        for m in L.memory:
            if m.get("corpus"):
                st.items.append(FA.Item(m["feats"], dict(PR.counts(parse(m["corpus"]))), "verified", 1.0))
    n_pre = len(st.items)
    FA.attach(L, st, cfg)
    src = ROT[concept] if other else concept
    stream = _S.split["TARGET_STREAM"][src]
    queries = [t for t in _S.split["EVAL_C"] if _S.meta(t)["concept"] == concept]
    out = {"variant": variant, "concept": concept, "E": ck, "run": run, "support_concept": src,
           "preloaded": n_pre, "curve": []}
    prev, sup_evals = 0, 0
    use_support = variant != "mem"
    for K in ks:
        tw = time.process_time()
        blk = {"solved": 0, "verified": 0, "nearmiss": 0}
        if K > prev and use_support:
            for tid in stream[prev:K]:
                before = len(st.items)
                t = _S.task(tid, with_alt=True)
                if variant.endswith("_perm"):
                    t = permute_feedback(t)
                r = FA.observe_support(L, t, wb, st, cfg)
                blk["solved"] += r["solved"]
                blk["verified"] += bool(r["corpus"])
                blk["nearmiss"] += (len(st.items) > before) and not r["corpus"]
                sup_evals += r["evals"]
        point = {"K": K, "block": blk, "learn_cpu": time.process_time() - tw, "support_evals": sup_evals,
                 "fast_items": len(st.items) - n_pre, "q": {},
                 "trace": {"kinds": [it.kind for it in st.items[n_pre:]],
                           "evidence": [{k: round(v, 4) for k, v in it.ev.items()} for it in st.items[n_pre:]]}}
        for B in qbs:
            rows = eval_queries(L, queries, B)
            point["q"][str(B)] = {"budget_used": B, "rows": rows, "correct": sum(r["correct"] for r in rows),
                                  "solved": sum(r["solved"] for r in rows),
                                  "oracle": sum(r["oracle"] for r in rows)}
        out["curve"].append(point)
        prev = K
    return out


def job(args):
    variant, concept, ck, run, ks, wb, qbs = args
    if variant in FAST:
        return fast_job(variant, concept, ck, run, ks, wb, qbs)
    L = WakeSleepLearner.load(WS / run / f"ckpt_E{ck}.pkl.gz")
    src = ROT[concept] if variant == "irrelevant" else concept
    stream = _S.split["TARGET_STREAM"][src]
    queries = [t for t in _S.split["EVAL_C"] if _S.meta(t)["concept"] == concept]   # protocol grouping only
    n0 = sum(1 for m in L.memory if m.get("corpus"))
    out = {"variant": variant, "concept": concept, "E": ck, "run": run, "support_concept": src,
           "corpus_at_start": n0, "curve": []}
    prev, sup_evals, sup_cpu = 0, 0, 0.0
    for K in ks:
        tw = time.process_time()
        blk = {"solved": 0, "verified": 0}
        if K > prev:
            if variant in ("relevant", "irrelevant", "relevant_perm"):
                for tid in stream[prev:K]:
                    t = _S.task(tid, with_alt=True)
                    if variant.endswith("_perm"):
                        t = permute_feedback(t)
                    r = L.wake(t, learn=True, budget=wb)
                    blk["solved"] += r["solved"]
                    blk["verified"] += bool(r["corpus"])
                    sup_evals += r["evals"]
            if variant != "search":
                L.consolidate()
                L.sleep()
        learn_cpu = time.process_time() - tw
        sup_cpu += learn_cpu
        n_corpus = sum(1 for m in L.memory if m.get("corpus"))
        point = {"K": K, "block": blk, "learn_cpu": learn_cpu, "support_evals": sup_evals, "corpus": n_corpus,
                 "new_targets": n_corpus - n0, "target_weight_share": (n_corpus - n0) / max(1, n_corpus),
                 "lib_size": len(L.library.items), "n_sleeps": L.n_sleeps, "q": {},
                 "trace": trace_slow(L, queries)}
        for B in qbs:
            # equal compute: the evaluations the relevant support would cost (a wake always spends its full budget)
            Bq = B + ((K * wb) // max(1, len(queries)) if variant == "search" else 0)
            rows = eval_queries(L, queries, Bq)
            point["q"][str(B)] = {"budget_used": Bq, "rows": rows, "correct": sum(r["correct"] for r in rows),
                                  "solved": sum(r["solved"] for r in rows),
                                  "oracle": sum(r["oracle"] for r in rows)}
        out["curve"].append(point)
        prev = K
    return out


def main():
    global _S
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="L1_main")
    ap.add_argument("--ckpts", default="0,1071")
    ap.add_argument("--variants", default="relevant,sham,irrelevant")
    ap.add_argument("--ks", default="0,4,8,16")
    ap.add_argument("--wake-budget", type=int, default=20000)
    ap.add_argument("--qbudgets", default="5000")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    _S = TaskStore()
    ks = [int(k) for k in a.ks.split(",")]
    qbs = [int(b) for b in a.qbudgets.split(",")]
    jobs = [(v, c, int(ck), a.run, ks, a.wake_budget, qbs) for ck in a.ckpts.split(",")
            for v in a.variants.split(",") for c in sorted(_S.split["TARGET_STREAM"])]
    jobs.sort(key=lambda j: (j[0] == "sham", j[0] == "search"))        # long jobs first
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as p:
        res = list(p.imap_unordered(job, jobs, chunksize=1))
    NG.mkdir(parents=True, exist_ok=True)
    name = f"leveld_{a.run}_{a.tag or 'diag'}"
    (NG / f"{name}.json").write_text(json.dumps(res))
    summ = {}
    for r in res:
        for pt in r["curve"]:
            for B, q in pt["q"].items():
                summ.setdefault(f"{r['variant']}|E{r['E']}|B{B}", {}).setdefault(r["concept"], []).append(
                    {"K": pt["K"], "correct": q["correct"], "solved": q["solved"], "oracle": q["oracle"],
                     "new_targets": pt.get("new_targets", pt.get("fast_items")),
                     "target_weight_share": round(pt.get("target_weight_share", 0.0), 4), "block": pt["block"],
                     "support_evals": pt["support_evals"], "learn_cpu": round(pt["learn_cpu"], 1),
                     "query_cpu": round(sum(x["cpu"] for x in q["rows"]), 1)})
    summ["_wall"] = time.time() - t0
    RES.mkdir(parents=True, exist_ok=True)
    p = RES / f"{name}.json"
    p.write_text(json.dumps(summ, indent=1, sort_keys=True))
    for k in sorted(summ):
        if k.startswith("_"):
            continue
        tot = {}
        for c, pts in summ[k].items():
            for x in pts:
                tot[x["K"]] = tot.get(x["K"], 0) + x["correct"]
        print(k, tot, flush=True)
    print("wall", round(summ["_wall"]))


if __name__ == "__main__":
    main()
