"""CAM-REHAB-VC2 runner (reviewer code). (a) REX-CAM (rehab_c.rex, builder code, read-only) on the fresh VC1 seeds
100-119: does any CAM-type learner pass REHAB-C's Level-6 criterion on fresh seeds (claim 2 is borderline for
rex / learned / delayed on REHAB-C's own seeds)? Pairs with the VC1 retrieval cell of the same task and seed (same
sealed seed and family). (b) claim 5 spot check: (iii) evaluation with decision traces; (v) archive deleted, same
process; (vi) a FRESH OS PROCESS (subprocess) that unpickles the evaluator saved after training, builds a new
RexAgent, loads the saved state and re-runs the same evaluations; (vi-b) the same fresh process with the
non-parametric memories (context prior and retrieval memory) emptied after loading — attribution of the persisted
decisions to parametric vs memory state.
usage: vc2_run.py --phase rex|persist [--seeds 100-119] ;  vc2_run.py --child <dir>   (internal: fresh process)
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from vc_common import OUT_ROOT, ROOT, InprocHandle, atomic_json, run_cell  # noqa: E402

torch.set_num_threads(1)

from rehab_c.tasks import eval_regimes, learning_schedule, make_evaluator  # noqa: E402

EXP = "CAM-REHAB-VC2"
TASK_INDEX = {"markov": 0, "recurring": 1, "delayed": 2}
N_EP, BLOCK, EVAL_EPS = 120, 30, 48
LOG = os.path.join(HERE, "logs", "vc2_run.log")


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def make_rex(seed: int):
    from rehab_c.agents_c import make_agent_c
    return make_agent_c("rex", seed=seed)


def evaluate(ev, h, task, pols):
    regs = eval_regimes(task)
    return {f"{pol}/r{r}": ev.heldout_eval(h, 0, EVAL_EPS // len(regs), key="eval", policy=pol, regime=r)
            for pol in pols for r in regs}


def train(task: str, seed: int):
    np.random.seed(12345)
    random.seed(12345)
    torch.manual_seed(12345)
    ev = make_evaluator(task, 9_700_000 + 10_000 * TASK_INDEX[task] + seed, family_offset=seed - 60)
    h = InprocHandle(make_rex(seed))
    h.call("begin_run", {"run_id": "run0", "family": ev.labels[0]})
    tr = []
    for r in learning_schedule(task, N_EP, BLOCK):
        ev.set_regime(r)
        tr += ev.run_block(h, 0, BLOCK, stream="train")
    return ev, h, tr


def rex_cell(task: str, seed: int):
    def fn(d: str) -> dict:
        ev, h, tr = train(task, seed)
        out = {"exp": EXP, "task": task, "arm": "rex", "seed": seed, "family_offset": seed - 60,
               "sealed_hash": ev.sealed_hash(), "train": tr,
               "eval": evaluate(ev, h, task, ("ordinary", "learned", "param_init")),
               "diag": h.call("diagnostics", {}), "executed_decisions": int(sum(x["steps"] for x in tr))}
        return out
    return fn


POLS = ("ordinary", "learned")


def traced(ev, h, task):
    h.call("trace", {"reset": True})
    res = evaluate(ev, h, task, POLS)
    return res, h.call("trace", {"reset": True})


def persist_cell(task: str, seed: int):
    def fn(d: str) -> dict:
        ev, h, tr = train(task, seed)
        with open(os.path.join(d, "evaluator.pkl"), "wb") as f:
            pickle.dump(ev, f)
        state = os.path.join(d, "rex_state.pt")
        h.call("save", state)
        iii, t3 = traced(ev, h, task)
        vdel = h.call("delete_archive", {})
        v, t5 = traced(ev, h, task)
        atomic_json(os.path.join(d, "parent_traces.json"), {"iii": iii, "t3": t3, "v": v, "t5": t5})
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   NUMEXPR_NUM_THREADS="1")
        t0 = time.time()
        cp = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", d, "--task", task,
                             "--seed", str(seed)], env=env, capture_output=True, text=True, timeout=3600)
        if cp.returncode != 0:
            raise RuntimeError(f"child failed: {cp.stderr[-3000:]}")
        ch = json.load(open(os.path.join(d, "child_traces.json")))
        same = lambda a, b: json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)  # noqa: E731

        def n_diff(a, b):
            return int(sum(1 for x, y in zip(a, b) if x["a"] != y["a"])) + abs(len(a) - len(b))
        out = {"exp": EXP, "task": task, "seed": seed, "n_trace": len(t3), "v_deleted": vdel,
               "v_decisions_bitwise": same(t3, t5), "v_results_bitwise": same(iii, v),
               "vi_child_pid_differs": ch["pid"] != os.getpid(), "vi_child_seconds": time.time() - t0,
               "vi_decisions_bitwise": same(t3, ch["t6"]), "vi_results_bitwise": same(iii, ch["vi"]),
               "vi_load": ch["load"],
               "vib_memories_emptied_n_changed_actions": n_diff(t3, ch["t6b"]),
               "vib_by_policy": {p: {"changed": int(sum(1 for x, y in zip(t3, ch["t6b"]) if x["policy"] == p and
                                                        x["a"] != y["a"])),
                                     "n": int(sum(1 for x in t3 if x["policy"] == p))} for p in POLS},
               "vib_results": ch["vib"], "iii": iii}
        os.remove(state)
        os.remove(os.path.join(d, "evaluator.pkl"))
        return out
    return fn


def child(d: str, task: str, seed: int) -> None:
    """Fresh process: nothing shared with the parent except the two files."""
    torch.set_num_threads(1)
    with open(os.path.join(d, "evaluator.pkl"), "rb") as f:
        ev = pickle.load(f)
    h = InprocHandle(make_rex(seed))
    load = h.call("load", os.path.join(d, "rex_state.pt"))
    vi, t6 = traced(ev, h, task)
    h2 = InprocHandle(make_rex(seed))
    h2.call("load", os.path.join(d, "rex_state.pt"))
    ag = h2.agent
    ag.ctx.keys, ag.ctx.vals, ag.retr.keys, ag.retr.vals = [], [], [], []
    vib, t6b = traced(ev, h2, task)
    atomic_json(os.path.join(d, "child_traces.json"), {"pid": os.getpid(), "load": load, "vi": vi, "t6": t6,
                                                       "vib": vib, "t6b": t6b})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="")
    ap.add_argument("--seeds", default="100-119")
    ap.add_argument("--child", default="")
    ap.add_argument("--task", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.child:
        child(a.child, a.task, a.seed)
        sys.exit(0)
    lo, hi = (int(x) for x in a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    log(f"start phase={a.phase} seeds={seeds} pid={os.getpid()} affinity={sorted(os.sched_getaffinity(0))}")
    if a.phase == "rex":
        for s in seeds:
            for t in ("delayed", "recurring", "markov"):
                run_cell(os.path.join(OUT_ROOT, EXP, t, "rex", f"seed{s}"), rex_cell(t, s), log=log)
    elif a.phase == "persist":
        for t, s in (("delayed", 100), ("recurring", 101), ("markov", 102)):
            run_cell(os.path.join(OUT_ROOT, EXP, "persist", t, f"seed{s}"), persist_cell(t, s), log=log)
    log(f"end phase={a.phase}")
