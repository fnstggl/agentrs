"""Wake-sleep (ws) research track driver: experience stream, frozen-checkpoint evaluation, base-DSL coverage.

No LLM / API calls anywhere: CPU numpy only. The learner sees train pairs + test INPUTS (+ alternative support sets of
EXPERIENCE tasks as extra demonstrations for verification). Test outputs are read only by the scoring code below.
Generator metadata (concept/layout/selector/action) is never passed to the learner.

    # stream over the first N experience tasks, consolidate+sleep every 8, checkpoints at E in {0,16,64}
    python ws_run.py stream --run smoke --n 64 --budget 5000 --sleep-every 8 --ckpts 0,16,64
    # evaluate frozen checkpoints on EVAL_B and EVAL_C (no learning; each task independent)
    python ws_run.py eval --run smoke --ckpts 0,16,64 --splits EVAL_B,EVAL_C --budgets 5000
    # base-DSL coverage on the first 200 experience tasks at a generous budget (innate prior, no learning)
    python ws_run.py coverage --n 200 --budget 30000
Ablations (stream and/or eval): --no-library --no-recognition --no-dreams --uniform --prior-only --random-rank
--rank learned.  Detailed per-task logs (with programs) stay under /home/user/carc/ws/<run>/ (container only).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")     # one BLAS thread per process (4 worker processes share 4 cores)

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from swm2.ws.data import TaskStore  # noqa: E402
from swm2.ws.learner import Config, WakeSleepLearner  # noqa: E402

WS = Path("/home/user/carc/ws")
RES = Path(__file__).resolve().parents[3] / "results" / "swm3" / "hybrid"

_S: TaskStore | None = None
_L: WakeSleepLearner | None = None
_B: int | None = None


def overrides(a) -> dict:
    o = {}
    if a.no_library:
        o["use_library"] = False
    if a.no_recognition:
        o["use_recognition"] = False
        o["learn_prior"] = False
    if a.prior_only:
        o["use_recognition"] = False
    if a.uniform:
        o["uniform"] = True
    if a.no_dreams:
        o["use_dreams"] = False
    if a.random_rank:
        o["rank"] = "random"
    if a.rank:
        o["rank"] = a.rank
    if a.cdream:
        o.update(cdream=True, use_library=False, learn_prior=False)
    if a.no_portfolio:
        o["portfolio"] = False
    if a.recog_base:
        o["recog_base"] = True
    return o


def tag_of(a) -> str:
    t = [k for k in ("no_library", "no_recognition", "prior_only", "uniform", "no_dreams", "random_rank", "cdream",
                     "no_portfolio", "recog_base") if getattr(a, k)]
    if a.rank:
        t.append("rank_" + a.rank)
    return "+".join(t) or "full"


# ----------------------------------------------------------------------------------------------- workers


def _wake_exp(tid):
    t = _S.task(tid, with_alt=True)
    rec = _L.wake(t, learn=False, budget=_B)
    outs = _S.test_outputs(tid)                       # analysis only (never fed back to the learner)
    rec["_test_correct"] = _score(rec, outs)["correct_all"] if rec["solved"] else False
    rec["_tid"] = tid                                 # analysis bookkeeping (the learner only has the opaque uid)
    rec.pop("_preds", None)
    return rec


def _score(rec, outs) -> dict:
    preds_by_rank = rec["_preds"] if "_preds" in rec else []
    correct = []
    for preds in preds_by_rank:
        correct.append([p is not None and p.shape == o.shape and bool((p == o).all()) for p, o in zip(preds, outs)])
    sel = correct[0] if correct else [False] * len(outs)
    first_ok = next((i for i, c in enumerate(correct) if all(c)), None)
    found_by_order = rec["order"]
    ev_first_correct = rec["found"][found_by_order[first_ok]]["evals"] if first_ok is not None else None
    return {"correct_all": bool(all(sel)) if correct else False, "query_acc": float(np.mean(sel)),
            "rank_first_correct": None if first_ok is None else first_ok + 1, "oracle": first_ok is not None,
            "evals_first_correct": ev_first_correct}


def _eval_task(tid):
    t = _S.task(tid, with_alt=False)
    rec = _L.wake(t, learn=False, budget=_B)
    sc = _score(rec, _S.test_outputs(tid))
    return {"tid": tid, "solved": rec["solved"], "n_found": rec["n_found"], "evals": rec["evals"],
            "first_evals": rec["first_evals"], "cpu": rec["cpu"], "levels": rec["levels"], **sc,
            "selected": rec["selected"], "abstractions_used": rec["abstractions_used"],
            "needed_budget": rec["needed_budget"],
            "phases": [{k: p[k] for k in ("phase", "budget", "evals", "first", "cpu")} for p in rec["phases"]]}


def _pool(n):
    return mp.get_context("fork").Pool(n)


# ----------------------------------------------------------------------------------------------- stream


SHUFFLE_SEED = "ws-shuffle-experience-2026-12-20"


def experience_ids(a, S) -> list:
    ids = list(S.split["EXPERIENCE"])
    if getattr(a, "shuffle_experience", False):
        import random
        random.Random(SHUFFLE_SEED).shuffle(ids)
    return ids[:a.n]


def cmd_stream(a):
    """Experience stream. Consolidate+sleep every `sleep_every` tasks AND at every checkpoint E (so a checkpoint
    reflects all experience up to E) and at the end. Wakes within a block run in parallel: the learner state only
    changes at consolidate/sleep, so this is exactly the sequential order."""
    global _S, _L, _B
    _S = TaskStore()
    run = WS / a.run
    run.mkdir(parents=True, exist_ok=True)
    cfg = Config(budget=a.budget, sleep_every=a.sleep_every, seed=a.seed, n_dreams=a.n_dreams)
    for k, v in overrides(a).items():
        setattr(cfg, k, v)
    _L = WakeSleepLearner(cfg)
    _B = a.budget
    ids = experience_ids(a, _S)
    n = len(ids)
    ckpts = sorted(int(c) for c in a.ckpts.split(","))
    bounds = sorted(set(range(a.sleep_every, n, a.sleep_every)) | {c for c in ckpts if 0 < c <= n} | {n})
    if a.skip_wake:
        assert cfg.cdream, "--skip-wake is only exact for the C-dream control (its state ignores wake outcomes)"
    b0 = 0
    hist = []
    if a.resume:
        # Resume from a saved checkpoint: its state (memory, library, weights, recognizer, ranker, sleep count,
        # history) is complete, every step is deterministic, so the continuation equals an uninterrupted run.
        b0 = a.resume
        _L = WakeSleepLearner.load(run / f"ckpt_E{b0}.pkl.gz")
        assert len(_L.memory) == b0
        hist = list(_L.history)
        keep = [l for l in (run / "stream.jsonl").open() if json.loads(l)["pos"] <= b0]
        log = open(run / "stream.jsonl", "w")
        log.writelines(keep)
        bounds = [E for E in bounds if E > b0]
        print("resumed at", b0, flush=True)
    else:
        log = open(run / "stream.jsonl", "w")
        if 0 in ckpts:
            _L.save(run / "ckpt_E0.pkl.gz")
    t0 = time.time()
    for E in bounds:
        block = ids[b0:E]
        tw = time.time()
        if a.skip_wake:
            recs = []
            for tid in block:
                t = _S.task(tid)
                _L.memory.append({"uid": t.uid, "demo_in": t.demo_in, "demo_out": t.demo_out, "test_in": t.test_in,
                                  "solved": False, "corpus": None, "ranker_X": [], "ranker_y": [], "found": []})
        else:
            with _pool(a.workers) as p:
                recs = list(p.imap(_wake_exp, block, chunksize=1))
        wake_wall = time.time() - tw
        for k, r in enumerate(recs):
            tc = r.pop("_test_correct")
            _L.memory.append({kk: v for kk, v in r.items() if not kk.startswith("_")})
            log.write(json.dumps({
                "pos": b0 + k + 1, "tid": r["_tid"], "uid": r["uid"], "solved": r["solved"], "n_found": r["n_found"],
                "verified": sum(1 for f in r["found"] if f["verified"]), "corpus": r["corpus"],
                "in_corpus": bool(r["corpus"]), "first_evals": r["first_evals"], "evals": r["evals"],
                "needed_budget": r["needed_budget"], "phases": [{kk: p[kk] for kk in ("phase", "budget", "evals",
                                                                                     "first", "cpu")}
                                                                for p in r["phases"]],
                "abstractions_used": r["abstractions_used"], "cpu": r["cpu"], "test_correct_selected": tc,
                "lib_size": r["lib_size"]}) + "\n")
        log.flush()
        ci = _L.consolidate()
        si = _L.sleep()
        h = {"E": E, "wall": time.time() - t0, "wake_wall": wake_wall, "block": len(block),
             "solved_block": sum(r["solved"] for r in recs), "wake_cpu_block": sum(r["cpu"] for r in recs),
             "corpus": ci["corpus"], "lib_size": ci["lib_size"], "new": ci["new"], "consolidate_cpu": ci["cpu"],
             "sleep_cpu": si["cpu"], "dreams": si["dreams"]["n"], "dream_cpu": si["dreams"]["cpu"],
             "recog": None if si["recog"] is None else {"n": si["recog"]["n"], "cpu": si["recog"]["cpu"],
                                                        "loss": si["recog"]["loss"][-1],
                                                        "nll_real": si["recog"].get("nll_real")},
             "ranker": si["ranker"]}
        _L.history.append(h)
        hist.append(h)
        print(json.dumps({k: v for k, v in h.items() if k not in ("new", "ranker")}), "new:", ci["new"], flush=True)
        if E in ckpts:
            _L.save(run / f"ckpt_E{E}.pkl.gz")
        b0 = E
    log.close()
    (run / "stream_history.json").write_text(json.dumps(hist, indent=1, default=str))
    print("stream done", time.time() - t0)


# ----------------------------------------------------------------------------------------------- eval


def summarize(rows) -> dict:
    n = len(rows)
    sol = [r for r in rows if r["solved"]]
    return {
        "n": n, "coverage": sum(r["solved"] for r in rows) / n, "acc_all10": sum(r["correct_all"] for r in rows) / n,
        "query_acc": float(np.mean([r["query_acc"] for r in rows])), "oracle": sum(r["oracle"] for r in rows) / n,
        "n_solved": len(sol), "n_correct": sum(r["correct_all"] for r in rows),
        "mean_first_evals_solved": float(np.mean([r["first_evals"] for r in sol])) if sol else None,
        "median_first_evals_solved": float(np.median([r["first_evals"] for r in sol])) if sol else None,
        "mean_n_found_solved": float(np.mean([r["n_found"] for r in sol])) if sol else None,
        "precision_selected": (sum(r["correct_all"] for r in rows) / len(sol)) if sol else None,
        "mean_rank_first_correct": float(np.mean([r["rank_first_correct"] for r in rows if r["rank_first_correct"]]))
        if any(r["rank_first_correct"] for r in rows) else None,
        "mean_cpu": float(np.mean([r["cpu"] for r in rows])), "mean_evals": float(np.mean([r["evals"] for r in rows])),
    }


def cmd_eval(a):
    global _S, _L, _B
    _S = TaskStore(alt=False)
    run = WS / a.run
    tag = tag_of(a)
    out = {}
    for ck in a.ckpts.split(","):
        path = run / f"ckpt_E{ck}.pkl.gz"
        _L = WakeSleepLearner.load(path, **overrides(a))
        for split in a.splits.split(","):
            ids = _S.split[split]
            for B in (int(b) for b in a.budgets.split(",")):
                _B = B
                t0 = time.time()
                with _pool(a.workers) as p:
                    rows = p.map(_eval_task, ids, chunksize=1)
                s = summarize(rows)
                s["wall"] = time.time() - t0
                key = f"E{ck}|{split}|B{B}|{tag}"
                out[key] = s
                with open(run / f"eval_E{ck}_{split}_B{B}_{tag}.jsonl", "w") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                print(key, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}),
                      flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    p = RES / f"ws_eval_{a.run}.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev.update(out)
    p.write_text(json.dumps(prev, indent=1, sort_keys=True))


# ----------------------------------------------------------------------------------------------- coverage


def cmd_coverage(a):
    global _S, _L, _B
    _S = TaskStore()
    cfg = Config(budget=a.budget)
    for k, v in overrides(a).items():
        setattr(cfg, k, v)
    _L = WakeSleepLearner(cfg)
    _B = a.budget
    ids = _S.split["EXPERIENCE"][a.start:a.start + a.n]
    t0 = time.time()
    with _pool(a.workers) as p:
        recs = p.map(_wake_exp, ids, chunksize=1)
    rows = [{"tid": r["_tid"], "solved": r["solved"], "verified": any(f["verified"] for f in r["found"]),
             "test_correct_selected": r["_test_correct"], "first_evals": r["first_evals"], "cpu": r["cpu"],
             "n_found": r["n_found"], "corpus": r["corpus"]} for r in recs]
    run = WS / "coverage"
    run.mkdir(parents=True, exist_ok=True)
    sfx = f"_s{a.start}" if a.start else ""
    with open(run / f"coverage_n{a.n}{sfx}_B{a.budget}_{tag_of(a)}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = len(rows)
    firsts = [r["first_evals"] for r in rows if r["solved"]]
    s = {"n": n, "budget": a.budget, "solved": sum(r["solved"] for r in rows) / n,
         "alt_verified": sum(r["verified"] for r in rows) / n,
         "selected_test_correct": sum(r["test_correct_selected"] for r in rows) / n,
         "first_evals_quantiles": [float(q) for q in np.quantile(firsts, [0.25, 0.5, 0.75, 1.0])] if firsts else None,
         "solved_within": {b: sum(1 for x in firsts if x <= b) / n for b in (1000, 2000, 5000, 10000, 20000, 50000)
                           if b <= a.budget},
         "mean_cpu": float(np.mean([r["cpu"] for r in rows])), "wall": time.time() - t0}
    print(json.dumps(s, indent=1))
    RES.mkdir(parents=True, exist_ok=True)
    p = RES / "ws_coverage.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev[f"n{a.n}{sfx}_B{a.budget}_{tag_of(a)}"] = s
    p.write_text(json.dumps(prev, indent=1, sort_keys=True))


# ----------------------------------------------------------------------------------------------- retention


def _retain(job):
    tid, nb, big = job
    t = _S.task(tid, with_alt=True)
    out = {"tid": tid, "needed_budget": nb}
    outs = _S.test_outputs(tid)
    for tag, B in (("at_needed", nb), ("at_big", big)):
        rec = _L.wake(t, learn=False, budget=B)
        out[tag] = {"budget": B, "solved": rec["solved"], "first_evals": rec["first_evals"],
                    "verified_any": any(f["verified"] for f in rec["found"]),
                    "test_correct_selected": _score(rec, outs)["correct_all"] if rec["solved"] else False,
                    "cpu": rec["cpu"]}
    return out


def cmd_retention(a):
    """Re-solve every stream-solved experience task from later checkpoints (frozen copy per task), at the budget it
    needed when first solved (exact under the deterministic, prefix-consistent phase schedule) and at a big budget."""
    global _S, _L
    _S = TaskStore()
    run = WS / a.run
    rows = [json.loads(l) for l in (run / "stream.jsonl").open()]
    out = {}
    for ck in (int(c) for c in a.ckpts.split(",")):
        _L = WakeSleepLearner.load(run / f"ckpt_E{ck}.pkl.gz")
        jobs = [(r["tid"], r["needed_budget"], a.budget) for r in rows if r["solved"] and r["pos"] <= ck]
        t0 = time.time()
        with _pool(a.workers) as p:
            res = list(p.imap(_retain, jobs, chunksize=1))
        with open(run / f"retention_E{ck}.jsonl", "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
        n = len(res)
        corpus_tids = {r["tid"] for r in rows if r["in_corpus"] and r["pos"] <= ck}
        rc = [r for r in res if r["tid"] in corpus_tids]
        s = {"n_stream_solved": n, "resolved_at_needed": sum(r["at_needed"]["solved"] for r in res),
             "resolved_at_big": sum(r["at_big"]["solved"] for r in res),
             "n_in_corpus": len(rc), "corpus_resolved_at_needed": sum(r["at_needed"]["solved"] for r in rc),
             "corpus_resolved_at_big": sum(r["at_big"]["solved"] for r in rc),
             "corpus_verified_at_big": sum(r["at_big"]["verified_any"] for r in rc),
             "big_budget": a.budget, "wall": time.time() - t0,
             "cpu": sum(r["at_needed"]["cpu"] + r["at_big"]["cpu"] for r in res)}
        out[f"E{ck}"] = s
        print(ck, json.dumps(s), flush=True)
    p = RES / f"ws_retention_{a.run}.json"
    p.write_text(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------------------------- level D


def _leveld_job(job):
    concept, ck, ks, wb, eb, run = job
    L = WakeSleepLearner.load(WS / run / f"ckpt_E{ck}.pkl.gz")
    stream = _S.split["TARGET_STREAM"][concept]
    evals = [t for t in _S.split["EVAL_C"] if _S.meta(t)["concept"] == concept]   # protocol grouping only
    out = {"concept": concept, "E": ck, "curve": []}
    prev = 0
    for K in ks:
        tw = time.process_time()
        solved = 0
        if K > prev:
            for tid in stream[prev:K]:
                r = L.wake(_S.task(tid, with_alt=True), learn=True, budget=wb)
                solved += r["solved"]
            L.consolidate()
            L.sleep()
        learn_cpu = time.process_time() - tw
        rows = []
        for tid in evals:
            t = _S.task(tid)
            rec = L.wake(t, learn=False, budget=eb)
            sc = _score(rec, _S.test_outputs(tid))
            rows.append({"tid": tid, "solved": rec["solved"], "correct_all": sc["correct_all"],
                         "query_acc": sc["query_acc"], "first_evals": rec["first_evals"], "cpu": rec["cpu"]})
        out["curve"].append({"K": K, "stream_solved": solved, "learn_cpu": learn_cpu,
                             "coverage": sum(r["solved"] for r in rows), "correct": sum(r["correct_all"] for r in rows),
                             "n": len(rows), "rows": rows, "lib_size": len(L.library.items)})
        prev = K
    return out


def cmd_leveld(a):
    global _S
    _S = TaskStore()
    ks = [int(k) for k in a.ks.split(",")]
    jobs = [(c, int(ck), ks, a.budget, int(a.budgets.split(",")[0]), a.run)
            for c in sorted(_S.split["TARGET_STREAM"]) for ck in a.ckpts.split(",")]
    t0 = time.time()
    with _pool(a.workers) as p:
        res = list(p.imap(_leveld_job, jobs, chunksize=1))
    run = WS / a.run
    tag = a.ckpts.replace(",", "_")
    (run / f"leveld_E{tag}.json").write_text(json.dumps(res, indent=1))
    summ = {f"{r['concept']}|E{r['E']}": [{k: v for k, v in c.items() if k != "rows"} for c in r["curve"]]
            for r in res}
    summ["_wall"] = time.time() - t0
    p = RES / f"ws_leveld_{a.run}.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev.update({k: v for k, v in summ.items() if k != "_wall"})
    prev[f"_wall_E{tag}"] = summ["_wall"]
    p.write_text(json.dumps(prev, indent=1))
    print(json.dumps(summ, indent=1))


# ----------------------------------------------------------------------------------------------- diagnosis


def _base_task(tid):
    t = _S.task(tid)
    rec = _L.wake(t, learn=False, budget=_B)
    sc = _score(rec, _S.test_outputs(tid))
    return {"tid": tid, "solved": rec["solved"], "first_evals": rec["first_evals"], "oracle": sc["oracle"],
            "correct_all": sc["correct_all"], "cpu": rec["cpu"]}


def cmd_diagnose(a):
    """For EVAL tasks not correct at checkpoint E (budget B): selection (consistent found, selected wrong), search
    budget (the BASE DSL finds a consistent program within the big budget), or DSL reach (it does not)."""
    global _S, _L, _B
    _S = TaskStore(alt=False)
    run = WS / a.run
    B0 = int(a.budgets.split(",")[0])
    rows = {}
    for split in a.splits.split(","):
        for r in map(json.loads, (run / f"eval_E{a.ckpts}_{split}_B{B0}_full.jsonl").open()):
            rows[r["tid"]] = dict(r, split=split)
    todo = [t for t, r in rows.items() if not r["correct_all"] and not r["solved"]]
    _L = WakeSleepLearner(Config(budget=a.budget))
    _B = a.budget
    t0 = time.time()
    with _pool(a.workers) as p:
        base = {r["tid"]: r for r in p.imap(_base_task, todo, chunksize=1)}
    out = []
    for t, r in rows.items():
        if r["correct_all"]:
            continue
        if r["solved"]:
            cls = "selection:correct_candidate_found" if r["oracle"] else "selection:only_wrong_candidates"
        else:
            b = base[t]
            cls = ("search_budget" if b["solved"] else "dsl_reach") + (":base_correct" if b["correct_all"] else "")
        out.append({"tid": t, "split": r["split"], "class": cls, "base": base.get(t)})
    with open(run / f"diagnose_E{a.ckpts}_B{B0}.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print("diagnose wall", time.time() - t0, len(todo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stream", "eval", "coverage", "retention", "leveld", "diagnose"])
    ap.add_argument("--run", default="smoke")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--budgets", default="5000")
    ap.add_argument("--sleep-every", type=int, default=8)
    ap.add_argument("--ckpts", default="0,16,64")
    ap.add_argument("--splits", default="EVAL_B,EVAL_C")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-dreams", type=int, default=600)
    for f in ("no_library", "no_recognition", "prior_only", "uniform", "no_dreams", "random_rank", "cdream",
              "no_portfolio", "shuffle_experience", "skip_wake", "recog_base"):
        ap.add_argument("--" + f.replace("_", "-"), action="store_true")
    ap.add_argument("--ks", default="0,4,8,16")
    ap.add_argument("--resume", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--rank", default=None, choices=[None, "prior", "learned", "random"])
    a = ap.parse_args()
    assert not ({"VAL_B", "VAL_C"} & set(a.splits.split(","))), "VAL splits are reserved"
    {"stream": cmd_stream, "eval": cmd_eval, "coverage": cmd_coverage, "retention": cmd_retention,
     "leveld": cmd_leveld, "diagnose": cmd_diagnose}[a.cmd](a)


if __name__ == "__main__":
    main()
