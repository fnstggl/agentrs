"""RES-E-EB10 (interactive) — continual control on E-B10 levels 1-5 with IDENTICAL interaction and planning budgets.

Stream: clr.bench.eb10_continual_rl.control_stream(ep) (evaluator-side; reduced: ctrl_tasks 8, n_unseen 4), runner
clr.planning.run_control_stream (unchanged): per task 3 training rounds x 2 parallel envs x ep_len 24 steps; every
model-based agent uses CEMPlanner with the episode's planning budget (pop 80, horizon 8, iters 3); the reward function
is given (as in OA). Scores: normalised return (R - R_random) / (R_oracle - R_random), oracle = true full-state model
with a larger budget (privileged reference). Agents:
  mech       clr.mech.agent.MechAgent over a MechLearner (input [o, a, ctx] as delivered by the runner; ctx chunks per
             variable; declared parents at levels 1-2) with online identification from its own transitions
  ridgewm    clr.planning.RidgeWM (relu 512 random features, lam 0.1) + CEM  (BENCH's interactive calibration agent)
  mlpwm      clr.planning.MLPLearner (200x200x200, reservoir replay 1000) + CEM
  random     uniform random actions
The runner calls agent.end_task() after every task (a boundary signal): MechAgent ignores it; RidgeWM/MLPLearner use it
only to clear an MLP's FIFO window (as in clr.planning).
Usage: python experiments/RES-E-EB10/run_control.py <seed> [level ...]   (resumable)
"""
import os
import re
import sys
import time
import traceback

import numpy as np

from clr.analytic import FeatureMap
from clr.bench import eb10_continual_rl as F
from clr.mech import MechLearner
from clr.mech.agent import MechAgent
from clr.mech.harness import atomic_json
from clr.planning import (ControlCfg, MLPLearner, ModelBasedAgent, PlannerCfg, RandomAgent, RidgeWM,
                          control_summary, run_control_stream)

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "RES-E", "EB10control")
AGENTS = ["mech", "ridgewm", "mlpwm", "random"]


def build(name, ep, stream, seed):
    fam = stream.family
    pb = ep.protocol["interactive"]["planning_budget"]
    pc = PlannerCfg(pop=pb["pop"], horizon=pb["horizon"], iters=pb["iters"])
    n, m = fam.n, fam.m
    cdim = len(stream.tasks[0].ctx)
    d = n + m + cdim
    if name == "mech":
        lay = {"inputs": list(range(n + m))}
        if cdim and cdim % n == 0:
            c = cdim // n
            lay["ctx_chunks"] = [list(range(n + m + i * c, n + m + (i + 1) * c)) for i in range(n)]
        adj = ep.public_info.get("declared_structure_adjacency")
        if adj is not None:
            A = np.asarray(adj, bool)
            lay["parents"] = [[i for i in range(n + m) if A[i, j]] for j in range(n)]
        return MechAgent(MechLearner(d, n, layout=lay, seed=seed), pc, fam, seed=seed, name="mech")
    if name == "ridgewm":
        return ModelBasedAgent(RidgeWM(FeatureMap("relu", d, 512, seed=1000 + seed), n, lam=0.1), pc, fam, seed=seed,
                               name="ridgewm")
    if name == "mlpwm":
        return ModelBasedAgent(MLPLearner(d, n, replay=1000, seed=seed), pc, fam, seed=seed, name="mlpwm")
    if name == "random":
        return RandomAgent(fam, seed=seed)
    raise KeyError(name)


def main():
    seed = int(sys.argv[1])
    levels = [int(x) for x in sys.argv[2:]] or [1, 2, 3, 4, 5]
    for lv in levels:
        ep = F.make({"level": lv, "ctrl_tasks": 8, "n_unseen": 4}, seed=seed)
        stream = F.control_stream(ep)
        for an in AGENTS:
            path = os.path.join(OUT, f"L{lv}__{an}__s{seed}.json")
            if os.path.exists(path):
                continue
            t0 = time.time()
            try:
                agent = build(an, ep, stream, seed)
                cfg = ControlCfg(train_rounds=ep.config["train_rounds"], n_par=ep.config["n_par"], eval_every=4,
                                 seed=seed)
                res = run_control_stream(agent, stream, cfg)
                summ = control_summary(res)
                out = {"seed": seed, "level": lv, "agent": an, "summary": summ, "result": res.to_json(),
                       "wall_s": time.time() - t0,
                       "planning_budget": ep.protocol["interactive"]["planning_budget"]}
                if an == "mech":
                    L = agent.model
                    out["counts"] = dict(L.counts)
                    out["versions_confirmed"] = L.n_modules("confirmed")
                    out["id_updates"] = agent.n_id_updates
                atomic_json(path, out)
                print(f"done L{lv} {an} s{seed} {time.time() - t0:.0f}s final={summ['acc_final']:.3f} "
                      f"unseen={summ['unseen_final']:.3f}", flush=True)
            except Exception:
                atomic_json(path.replace(".json", ".FAILED.json"), {"traceback": traceback.format_exc()})
                print(f"FAILED L{lv} {an} s{seed}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
