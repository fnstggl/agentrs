"""CAM-REHAB-VC1 runner (reviewer code): is mech's Level-6 advantage the learned mechanism statistics or the hand-coded
goal parse + planner?  usage (from the research root):

  OMP_NUM_THREADS=1 ... taskset -c 96 /workspace/venvs/clr/bin/python \
      reviews/repro/code/REHAB-C-VERIFY/vc1_run.py --phase primary|secondary|markov|fidelity [--seeds 100-119]

Environment: REHAB-C's TaskEvaluator (rehab_c.tasks, read-only) = REHAB-A's sealed evaluator with the recurring /
delayed transforms; REHAB-C's learning schedule (120 learning episodes in 4 blocks of 30; recurring R0 R1 R0 R1);
one evaluation after the last block on 48 sealed episodes (recurring: 24 per regime), REHAB-C's eval key "eval".
Agents run in-process behind a pickle round-trip handle (vc_common.InprocHandle). Intermediate checkpoints are not
evaluated (the fidelity phase checks that this leaves the final evaluation bitwise unchanged on REHAB-C's own cells).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from vc_common import OUT_ROOT, REHABC_RESULTS, InprocHandle, atomic_json, run_cell  # noqa: E402

torch.set_num_threads(1)

from rehab_c.tasks import eval_regimes, learning_schedule, make_evaluator  # noqa: E402

from vc_agents import make_vc_agent  # noqa: E402

EXP = "CAM-REHAB-VC1"
TASK_INDEX = {"markov": 0, "recurring": 1, "delayed": 2}
N_EP, BLOCK, EVAL_EPS = 120, 30, 48
PRIMARY_ARMS = ["mech", "retrieval", "pknn", "pridge", "pknnh"]
SECONDARY_ARMS = ["mech_gated"]
LOG = os.path.join(HERE, "logs", "vc1_run.log")


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def policies(arm: str):
    if arm == "retrieval":
        return ["ordinary"]
    if arm == "mech_gated":
        return ["ordinary", "learned", "param_init"]
    return ["ordinary", "param_init"]          # mech / planner controls: alpha fixed 4 -> learned == ordinary


def cell_fn(task: str, arm: str, seed: int, sealed: int, fam: int):
    def fn(d: str) -> dict:
        np.random.seed(12345)                   # process-global RNGs fixed per cell (in-process runs)
        random.seed(12345)
        torch.manual_seed(12345)
        ev = make_evaluator(task, sealed, family_offset=fam)
        h = InprocHandle(make_vc_agent(arm, seed))
        out = {"exp": EXP, "task": task, "arm": arm, "seed": seed, "family_offset": fam, "sealed_seed_base": "vc",
               "sealed_hash": ev.sealed_hash(), "train": [], "eval": {}}
        h.call("begin_run", {"run_id": "run0", "family": ev.labels[0]})
        for r in learning_schedule(task, N_EP, BLOCK):
            ev.set_regime(r)
            out["train"] += ev.run_block(h, 0, BLOCK, stream="train")
        regs = eval_regimes(task)
        for pol in policies(arm):
            for r in regs:
                out["eval"][f"{pol}/r{r}"] = ev.heldout_eval(h, 0, EVAL_EPS // len(regs), key="eval", policy=pol,
                                                            regime=r)
        out["diag"] = h.call("diagnostics", {})
        out["executed_decisions"] = int(sum(x["steps"] for x in out["train"]))
        out["regime_log"] = ev.describe().get("regime_log")
        return out
    return fn


def vc_cells(phase: str, seeds):
    q = []
    if phase == "primary":
        q = [(t, a, s) for s in seeds for t in ("recurring", "delayed") for a in PRIMARY_ARMS]
    elif phase == "secondary":
        q = [(t, a, s) for s in seeds for t in ("recurring", "delayed") for a in SECONDARY_ARMS]
    elif phase == "markov":
        q = [("markov", a, s) for s in seeds for a in PRIMARY_ARMS]
    return q


def run_vc(phase: str, seeds):
    for t, a, s in vc_cells(phase, seeds):
        sealed = 9_700_000 + 10_000 * TASK_INDEX[t] + s          # never used by REHAB-C (9_200_000 / 8_000_000 bases)
        fam = s - 60                                              # seeds 100-119 -> families 40-59 (REHAB-C: 0-19)
        run_cell(os.path.join(OUT_ROOT, EXP, t, a, f"seed{s}"), cell_fn(t, a, s, sealed, fam), log=log)


def fidelity(cells):
    """Rerun REHAB-C cells (their seeds, sealed seeds and families) through this runner; compare the final evaluation
    with their result.json (last checkpoint) bitwise."""
    rep = []
    for t, a, s in cells:
        sealed = 9_200_000 + 10_000 * TASK_INDEX[t] + s
        d = os.path.join(OUT_ROOT, "FIDELITY", t, a, f"seed{s}")
        res = run_cell(d, cell_fn(t, a, s, sealed, s), log=log)
        theirs_p = os.path.join(REHABC_RESULTS, "CAM-REHAB-C1", t, a, f"seed{s}", "result.json")
        theirs = json.load(open(theirs_p))
        last = theirs["checkpoints"][-1]["eval"]
        row = {"cell": f"{t}/{a}/seed{s}", "keys": {}}
        for k, v in res["eval"].items():
            if k not in last:
                row["keys"][k] = "missing in REHAB-C"
                continue
            row["keys"][k] = {f: [v[f], last[k][f], v[f] == last[k][f]] for f in ("success", "return", "norm_return")}
        row["all_bitwise"] = all(isinstance(x, dict) and all(z[2] for z in x.values()) for x in row["keys"].values())
        row["train_equal"] = res["train"] == theirs["train"]
        rep.append(row)
        log(f"[fidelity] {row['cell']} bitwise={row['all_bitwise']} train_equal={row['train_equal']}")
    atomic_json(os.path.join(OUT_ROOT, "FIDELITY", "fidelity_report.json"), rep)
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--seeds", default="100-119")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    log(f"start phase={a.phase} seeds={seeds} pid={os.getpid()} affinity={sorted(os.sched_getaffinity(0))}")
    if a.phase == "fidelity":
        fidelity([("recurring", "mech", 5), ("delayed", "mech", 5), ("recurring", "retrieval", 5)])
    else:
        run_vc(a.phase, seeds)
    log(f"end phase={a.phase}")
