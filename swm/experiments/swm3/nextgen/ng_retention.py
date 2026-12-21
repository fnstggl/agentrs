"""L3 (pre-registered): retention at matched compute, slow learner alone vs slow + fast state.

Tasks: every experience task whose SELECTED program was test-correct in the L1 stream at positions <= E (default 512).
Re-solve each from the checkpoint at E (frozen; no learning), at (i) the budget it needed when first solved and
(ii) 5k, with
  slow   the L1 checkpoint alone (the WS5 setting)
  fast   + fast state = all verified programs at positions <= E (kernel retrieval, locked defaults tau 0.25, a 2)
Measures, reported separately: selected-output test correctness (primary), demonstration consistency (solved),
verified-candidate availability (a found program passes the alternative supports). Test outputs only score.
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
from swm2.ws.learner import WakeSleepLearner  # noqa: E402
from swm2.ws.program import parse  # noqa: E402
import ws_run  # noqa: E402

WS = Path("/home/user/carc/ws")
NG = Path("/home/user/carc/ng")
RES = HERE.parents[2] / "results" / "swm3" / "nextgen"
_S = _L = _ST = None
_MODE, _SHARE = "mix", 0.25


def one(job):
    tid, B, arm = job
    L = _L
    if arm == "fast":
        FA.attach(L, _ST, FA.FastConfig(kernel="feat", tau=0.25, a=2.0, mode=_MODE, share=_SHARE))
    t = _S.task(tid, with_alt=True)
    rec = L.wake(t, learn=False, budget=B)
    sc = ws_run._score(rec, _S.test_outputs(tid))
    if arm == "fast":
        del L.phases_for
    return {"tid": tid, "B": B, "arm": arm, "solved": rec["solved"], "correct": sc["correct_all"],
            "verified_any": any(f["verified"] for f in rec["found"]), "cpu": rec["cpu"]}


def main():
    global _S, _L, _ST, _MODE, _SHARE
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="mix")
    ap.add_argument("--share", type=float, default=0.25)
    ap.add_argument("--run", default="L1_main")
    ap.add_argument("--E", type=int, default=512)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    _MODE, _SHARE = a.mode, a.share
    tag = "" if a.mode == "mix" else f"_{a.mode}{a.share}"
    _S = TaskStore()
    rows = [json.loads(l) for l in (WS / a.run / "stream.jsonl").open()]
    _L = WakeSleepLearner.load(WS / a.run / f"ckpt_E{a.E}.pkl.gz")
    _ST = FA.FastState()
    for m in _L.memory:
        if m.get("corpus"):
            _ST.items.append(FA.Item(m["feats"], dict(PR.counts(parse(m["corpus"]))), "verified"))
    tasks = [r for r in rows if r["pos"] <= a.E and r.get("test_correct_selected")]
    jobs = []
    for r in tasks:
        nb = r.get("needed_budget") or 20000
        for arm in ("slow", "fast"):
            jobs += [(r["tid"], int(nb), arm), (r["tid"], 5000, arm)]
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as p:
        res = list(p.imap(one, jobs, chunksize=4))
    (NG / f"retention_{a.run}_E{a.E}{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
    nb = {r["tid"]: int(r.get("needed_budget") or 20000) for r in tasks}
    out = {"run": a.run, "E": a.E, "n_tasks": len(tasks), "wall": time.time() - t0}
    for arm in ("slow", "fast"):
        for lab, sel in (("needed", lambda x: x["B"] == nb[x["tid"]]), ("5k", lambda x: x["B"] == 5000)):
            rr = [x for x in res if x["arm"] == arm and sel(x)]
            out[f"{arm}|{lab}"] = {"n": len(rr), "correct": sum(x["correct"] for x in rr),
                                   "solved": sum(x["solved"] for x in rr),
                                   "verified_any": sum(x["verified_any"] for x in rr),
                                   "correct_rate": sum(x["correct"] for x in rr) / max(1, len(rr)),
                                   "cpu": round(sum(x["cpu"] for x in rr), 1)}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"ng_retention_{a.run}_E{a.E}{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
