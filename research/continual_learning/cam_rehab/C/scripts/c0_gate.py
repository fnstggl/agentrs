"""CAM-REHAB-C0: SYN-MECH §7 Stage C0 gate (sparse in-degree + recurring mechanism versions), label-free, on the public
transition stream of every REHAB-C task. usage: python c0_gate.py [--seeds 0,1,2] [--tasks ...]"""
from __future__ import annotations

import argparse
import json
import os

import ckit
from ckit import RESULTS, atomic_json, run_cell

from rehab_c.mechgate import measure

EXP = "CAM-REHAB-C0"
TASKS = ["markov", "recurring", "delayed", "silent_rare", "labworld"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--tasks", default=",".join(TASKS))
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    ckit.registry_event(EXP, "started", cpus=os.environ.get("REHABC_CPU", "100"))
    summ = {}
    for t in a.tasks.split(","):
        rows = [run_cell(EXP, t, s, lambda d, t=t, s=s: measure(t, s)) for s in seeds]
        n_s = sum(r.get("sparse_indegree", False) for r in rows)
        n_r = sum(r.get("recurring_versions", False) for r in rows)
        n_p = sum(r.get("pass", False) for r in rows)
        summ[t] = {"seeds": seeds, "sparse_seeds": n_s, "recurring_seeds": n_r, "pass_seeds": n_p,
                   "PASS": n_p >= 2, "per_seed": [{k: r.get(k) for k in ("sparse_indegree", "recurring_versions",
                                                                           "counts", "n_transitions")} |
                                                  {"confirmed": [v["n_confirmed"] for v in r.get("per_var", [])],
                                                   "max_indeg": [v["max_nonself_indegree"] for v in r.get("per_var", [])]}
                                                  for r in rows]}
        print(t, json.dumps({k: summ[t][k] for k in ("sparse_seeds", "recurring_seeds", "PASS")}), flush=True)
    atomic_json(os.path.join(RESULTS, EXP, "summary.json"), summ)
    ckit.registry_event(EXP, "completed", outcome={t: summ[t]["PASS"] for t in summ})


if __name__ == "__main__":
    main()
