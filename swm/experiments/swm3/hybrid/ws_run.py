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
    return o


def tag_of(a) -> str:
    t = [k for k in ("no_library", "no_recognition", "prior_only", "uniform", "no_dreams", "random_rank")
         if getattr(a, k)]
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
            "selected": rec["selected"]}


def _pool(n):
    return mp.get_context("fork").Pool(n)


# ----------------------------------------------------------------------------------------------- stream


def cmd_stream(a):
    global _S, _L, _B
    _S = TaskStore()
    run = WS / a.run
    run.mkdir(parents=True, exist_ok=True)
    cfg = Config(budget=a.budget, sleep_every=a.sleep_every, seed=a.seed, n_dreams=a.n_dreams)
    for k, v in overrides(a).items():
        setattr(cfg, k, v)
    _L = WakeSleepLearner(cfg)
    _B = a.budget
    ids = _S.split["EXPERIENCE"][:a.n]
    ckpts = sorted(int(c) for c in a.ckpts.split(","))
    log = open(run / "stream.jsonl", "w")
    hist = []
    if 0 in ckpts:
        _L.save(run / "ckpt_E0.pkl.gz")
    t0 = time.time()
    for b0 in range(0, len(ids), a.sleep_every):
        block = ids[b0:b0 + a.sleep_every]
        with _pool(a.workers) as p:
            recs = p.map(_wake_exp, block, chunksize=1)
        for r in recs:
            tc = r.pop("_test_correct")
            _L.memory.append({k: v for k, v in r.items() if not k.startswith("_")})
            log.write(json.dumps({"tid": r["_tid"], "uid": r["uid"], "solved": r["solved"], "n_found": r["n_found"],
                                  "verified": sum(1 for f in r["found"] if f["verified"]),
                                  "corpus": r["corpus"], "first_evals": r["first_evals"], "evals": r["evals"],
                                  "cpu": r["cpu"], "test_correct_selected": tc, "lib_size": r["lib_size"]}) + "\n")
        log.flush()
        E = b0 + len(block)
        ci = _L.consolidate()
        si = _L.sleep()
        h = {"E": E, "wall": time.time() - t0, "solved_block": sum(r["solved"] for r in recs),
             "corpus": ci["corpus"], "lib_size": ci["lib_size"], "new": ci["new"], "consolidate_cpu": ci["cpu"],
             "sleep_cpu": si["cpu"], "dreams": si["dreams"]["n"], "dream_cpu": si["dreams"]["cpu"],
             "recog": None if si["recog"] is None else {"n": si["recog"]["n"], "cpu": si["recog"]["cpu"],
                                                        "loss": si["recog"]["loss"][-1],
                                                        "nll_real": si["recog"].get("nll_real")},
             "ranker": si["ranker"]}
        _L.history.append(h)
        hist.append(h)
        print(json.dumps({k: v for k, v in h.items() if k != "new"}), "new:", ci["new"], flush=True)
        if E in ckpts:
            _L.save(run / f"ckpt_E{E}.pkl.gz")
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
    ids = _S.split["EXPERIENCE"][:a.n]
    t0 = time.time()
    with _pool(a.workers) as p:
        recs = p.map(_wake_exp, ids, chunksize=1)
    rows = [{"tid": r["_tid"], "solved": r["solved"], "verified": any(f["verified"] for f in r["found"]),
             "test_correct_selected": r["_test_correct"], "first_evals": r["first_evals"], "cpu": r["cpu"],
             "n_found": r["n_found"], "corpus": r["corpus"]} for r in recs]
    run = WS / "coverage"
    run.mkdir(parents=True, exist_ok=True)
    with open(run / f"coverage_n{a.n}_B{a.budget}_{tag_of(a)}.jsonl", "w") as f:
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
    prev[f"n{a.n}_B{a.budget}_{tag_of(a)}"] = s
    p.write_text(json.dumps(prev, indent=1, sort_keys=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stream", "eval", "coverage"])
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
    for f in ("no_library", "no_recognition", "prior_only", "uniform", "no_dreams", "random_rank"):
        ap.add_argument("--" + f.replace("_", "-"), action="store_true")
    ap.add_argument("--rank", default=None, choices=[None, "prior", "learned", "random"])
    a = ap.parse_args()
    assert not ({"VAL_B", "VAL_C"} & set(a.splits.split(","))), "VAL splits are reserved"
    {"stream": cmd_stream, "eval": cmd_eval, "coverage": cmd_coverage}[a.cmd](a)


if __name__ == "__main__":
    main()
