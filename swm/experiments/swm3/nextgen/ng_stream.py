"""Dual-timescale learner on the experience stream: L1 (slow: consolidate + sleep every 16, unchanged) plus a fast
state that holds every verified program the moment it is verified (ng/fast.py), read by kernel retrieval.

Identical to `ws_run.py stream` for L1 (same Config, order, budget 20k, sleep schedule, checkpoints) except:
  * the conditioned wake phase uses the fast posterior around the slow distribution (identity while memory is empty);
  * wakes run in mini-blocks of `--workers` tasks (the fast state lags by at most workers - 1 tasks); the slow
    learner still changes only at the 16-task boundaries, exactly as in L1.
Variants: --fast-kind feat (retrieval) | none (uniform local prior) | shuffled (memory programs re-paired with other
tasks' features: the retrieval control). Logs use L1's stream.jsonl format (+ phase names) for direct comparison.

    python ng_stream.py --run ngF_main --workers 3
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

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(HERE.parent / "hybrid"))

from swm2.ng import fast as FA  # noqa: E402
from swm2.ng import prior as PR  # noqa: E402
from swm2.ws.data import TaskStore  # noqa: E402
from swm2.ws.learner import Config, WakeSleepLearner  # noqa: E402
from swm2.ws.program import parse  # noqa: E402
import ws_run  # noqa: E402

NG = Path("/home/user/carc/ng")
_S = _L = _ST = _CFG = None
_B = 20000


def build_state(L, kind: str, seed: int = 0) -> FA.FastState:
    st = FA.FastState()
    items = [(m["feats"], dict(PR.counts(parse(m["corpus"])))) for m in L.memory if m.get("corpus")]
    if kind == "shuffled" and len(items) > 1:
        rng = np.random.default_rng(seed + len(items))
        progs = [items[i][1] for i in rng.permutation(len(items))]
        items = [(f, c) for (f, _), c in zip(items, progs)]
    for f, c in items:
        st.items.append(FA.Item(f, c, "verified"))
    return st


def _wake(tid):
    t = _S.task(tid, with_alt=True)
    rec = _L.wake(t, learn=False, budget=_B)
    outs = _S.test_outputs(tid)                      # analysis only
    rec["_test_correct"] = ws_run._score(rec, outs)["correct_all"] if rec["solved"] else False
    rec["_tid"] = tid
    rec.pop("_preds", None)
    return rec


def main():
    global _S, _L, _ST, _CFG, _B
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ngF_main")
    ap.add_argument("--n", type=int, default=1071)
    ap.add_argument("--budget", type=int, default=20000)
    ap.add_argument("--sleep-every", type=int, default=16)
    ap.add_argument("--ckpts", default="0,128,512,1071")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--fast-kind", default="feat", choices=["feat", "none", "shuffled"])
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--a", type=float, default=2.0)
    ap.add_argument("--shuffle-experience", action="store_true")
    a = ap.parse_args()
    _S = TaskStore()
    _B = a.budget
    run = NG / a.run
    run.mkdir(parents=True, exist_ok=True)
    cfg = Config(budget=a.budget, sleep_every=a.sleep_every, seed=0, n_dreams=600, recog_base=True)
    _L = WakeSleepLearner(cfg)
    _CFG = FA.FastConfig(kernel="none" if a.fast_kind == "none" else "feat", tau=a.tau, a=a.a)
    ids = ws_run.experience_ids(a, _S)[:a.n]
    n = len(ids)
    ckpts = sorted(int(c) for c in a.ckpts.split(","))
    bounds = sorted(set(range(a.sleep_every, n, a.sleep_every)) | {c for c in ckpts if 0 < c <= n} | {n})
    log = open(run / "stream.jsonl", "w")
    (run / "args.json").write_text(json.dumps(vars(a)))
    if 0 in ckpts:
        _L.save(run / "ckpt_E0.pkl.gz")
    t0 = time.time()
    b0 = 0
    hist = []
    for E in bounds:
        tw = time.time()
        recs = []
        for m0 in range(b0, E, a.workers):
            mini = ids[m0:min(m0 + a.workers, E)]
            _ST = build_state(_L, a.fast_kind)
            if _CFG.kernel == "feat" and _L.recog is None and _ST.items:
                F = np.array([it.feats for it in _ST.items])
                _CFG.metric = list(1.0 / (F.std(0) + 1e-6)) if len(F) > 1 else None
            else:
                _CFG.metric = None
            FA.attach(_L, _ST, _CFG)
            with mp.get_context("fork").Pool(min(a.workers, len(mini))) as p:
                part = list(p.imap(_wake, mini, chunksize=1))
            del _L.phases_for
            for k, r in enumerate(part):
                tc = r.pop("_test_correct")
                _L.memory.append({kk: v for kk, v in r.items() if not kk.startswith("_")})
                log.write(json.dumps({
                    "pos": m0 + k + 1, "tid": r["_tid"], "uid": r["uid"], "solved": r["solved"],
                    "n_found": r["n_found"], "verified": sum(1 for f in r["found"] if f["verified"]),
                    "corpus": r["corpus"], "in_corpus": bool(r["corpus"]), "first_evals": r["first_evals"],
                    "evals": r["evals"], "needed_budget": r["needed_budget"],
                    "phases": [{kk: ph[kk] for kk in ("phase", "budget", "evals", "first", "cpu")}
                               for ph in r["phases"]],
                    "abstractions_used": r["abstractions_used"], "cpu": r["cpu"], "test_correct_selected": tc,
                    "lib_size": r["lib_size"], "fast_items": len(_ST.items)}) + "\n")
            recs += part
        log.flush()
        wake_wall = time.time() - tw
        ci = _L.consolidate()
        si = _L.sleep()
        h = {"E": E, "wall": time.time() - t0, "wake_wall": wake_wall, "block": E - b0,
             "solved_block": sum(r["solved"] for r in recs), "wake_cpu_block": sum(r["cpu"] for r in recs),
             "corpus": ci["corpus"], "lib_size": ci["lib_size"], "consolidate_cpu": ci["cpu"],
             "sleep_cpu": si["cpu"]}
        _L.history.append(h)
        hist.append(h)
        print(json.dumps(h), flush=True)
        if E in ckpts:
            _L.save(run / f"ckpt_E{E}.pkl.gz")
        b0 = E
    log.close()
    (run / "stream_history.json").write_text(json.dumps(hist, indent=1))
    print("stream done", time.time() - t0)


if __name__ == "__main__":
    main()
