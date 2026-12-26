"""Search validation of the fast retrieval path on chronological experience queries (no learning during the test).

Queries: verified experience programs at stream positions > Q0 (their programs are only used to select the query set;
the searches see demonstrations and test inputs only, and test outputs are read only to score). For each slow
checkpoint E in {0, 128, 512}, search every query at budgets B with
  slow       the frozen L1 checkpoint (exactly L1's wake)
  fast       slow + fast state = the run's verified memory strictly BEFORE the query (kernel retrieval, ng/fast.py)
  shuffled   slow + the same memory with programs re-paired to other tasks' features (retrieval control)
Reports solved (demo-consistent), correct (all test outputs) and search CPU.

    python ng_search_validate.py --run L1_main --ckpts 0,128,512 --budgets 1000,5000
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
from swm2.ws.features import task_features  # noqa: E402
from swm2.ws.learner import Config, WakeSleepLearner  # noqa: E402
from swm2.ws.program import parse  # noqa: E402
import ws_run  # noqa: E402

WS = Path("/home/user/carc/ws")
NG = Path("/home/user/carc/ng")
RES = HERE.parents[2] / "results" / "swm3" / "nextgen"
_S = _MEM = _L = _A = None


def load(ck, run):
    if ck == 0:
        return WakeSleepLearner(Config(recog_base=True))
    return WakeSleepLearner.load(WS / run / f"ckpt_E{ck}.pkl.gz")


def one(job):
    qi, variant, B = job
    q = _MEM[qi]
    L = _L
    st = FA.FastState()
    if variant != "slow":
        lo = _A.q0 if variant == "fast_recent" else 0      # recent: only experience after the slow checkpoint window
        mem = [m for m in _MEM if lo <= m["pos"] < q["pos"]]
        progs = [m["c"] for m in mem]
        if variant == "shuffled":
            rng = np.random.default_rng(q["pos"])
            progs = [progs[i] for i in rng.permutation(len(progs))]
        for m, c in zip(mem, progs):
            st.items.append(FA.Item(m["f"], c, "verified"))
    if _A.theta_obj is not None:
        th = _A.theta_obj
        cfg = FA.FastConfig(kernel="feat", tau=th["tau"], a=th["a"], metric=th["metric"])
    else:
        cfg = FA.FastConfig(kernel="feat", tau=_A.tau, a=_A.a, mode=_A.mode, share=_A.share,
                            metric=None if L.recog is not None else list(1.0 / _A.sdF))
    FA.attach(L, st, cfg)
    t = _S.task(q["tid"])
    rec = L.wake(t, learn=False, budget=B)
    sc = ws_run._score(rec, _S.test_outputs(q["tid"]))
    del L.phases_for                                         # restore the class method for the next job
    return {"pos": q["pos"], "variant": variant, "B": B, "solved": rec["solved"], "correct": sc["correct_all"],
            "first_evals": rec["first_evals"], "cpu": rec["cpu"], "fam_prev": q["fam_prev"]}


def main():
    global _S, _MEM, _L, _A
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="L1_main")
    ap.add_argument("--ckpts", default="0,128,512")
    ap.add_argument("--budgets", default="1000,5000")
    ap.add_argument("--q0", type=int, default=512)
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--a", type=float, default=2.0)
    ap.add_argument("--variants", default="slow,fast,shuffled")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--theta", default="", help="learned read rule (json from ng_surrogate.protocol_v2)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--mode", default="mix")
    ap.add_argument("--share", type=float, default=0.25)
    _A = a = ap.parse_args()
    a.theta_obj = json.loads(Path(a.theta).read_text()) if a.theta else None
    _S = TaskStore(alt=False)
    rows = [json.loads(l) for l in (WS / a.run / "stream.jsonl").open()]
    _MEM = []
    fams = []
    for r in rows:
        if not r.get("corpus"):
            continue
        t = _S.task(r["tid"])
        m = _S.meta(r["tid"])
        fam = "/".join(str(m.get(x)) for x in ("concept", "layout", "selector", "action"))
        _MEM.append({"pos": r["pos"], "tid": r["tid"], "c": dict(PR.counts(parse(r["corpus"]))),
                     "f": task_features(t.demo_in, t.demo_out), "fam_prev": fam in fams})
        fams.append(fam)
    a.sdF = np.array([m["f"] for m in _MEM]).std(0) + 1e-6
    qidx = [i for i, m in enumerate(_MEM) if m["pos"] > a.q0]
    out = {}
    allrows = []
    for ck in (int(c) for c in a.ckpts.split(",")):
        _L = load(ck, a.run)
        jobs = [(qi, v, int(B)) for qi in qidx for v in a.variants.split(",") for B in a.budgets.split(",")]
        t0 = time.time()
        with mp.get_context("fork").Pool(a.workers) as p:
            res = list(p.imap(one, jobs, chunksize=4))
        for r in res:
            r["E"] = ck
        allrows += res
        for v in a.variants.split(","):
            for B in a.budgets.split(","):
                rr = [r for r in res if r["variant"] == v and r["B"] == int(B)]
                key = f"E{ck}|{v}|B{B}"
                out[key] = {"n": len(rr), "solved": sum(r["solved"] for r in rr),
                            "correct": sum(r["correct"] for r in rr), "cpu": round(sum(r["cpu"] for r in rr), 1),
                            "correct_fam_prev": sum(r["correct"] for r in rr if r["fam_prev"]),
                            "correct_no_fam_prev": sum(r["correct"] for r in rr if not r["fam_prev"]),
                            "n_fam_prev": sum(1 for r in rr if r["fam_prev"])}
                print(key, out[key], flush=True)
        print("wall", round(time.time() - t0), flush=True)
    NG.mkdir(parents=True, exist_ok=True)
    (NG / f"search_validate_{a.run}{a.tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in allrows))
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"ng_search_validate_{a.run}{a.tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
