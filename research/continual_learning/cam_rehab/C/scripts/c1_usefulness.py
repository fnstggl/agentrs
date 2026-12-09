"""CAM-REHAB-C1: Stage F decision usefulness + item 10 (REX-CAM six arms) at matched decision budgets.
usage: REHABC_CPU=<cpu> python c1_usefulness.py --groups 1,2,3 [--list]   (lanes share the queue through cell locks)"""
from __future__ import annotations

import argparse
import json
import os

import ckit
from ckit import CPU, SMOKE, atomic_json, run_cell

from rehab_c.harness_c import LearnerHandle
from rehab_c.tasks import TaskEvaluator, eval_regimes, learning_schedule, make_evaluator

EXP = "CAM-REHAB-C1"
TASK_INDEX = {"markov": 0, "recurring": 1, "delayed": 2, "silent_rare": 3, "labworld": 4, "sparse": 5}
N_EP, BLOCK, EVAL_EPS = (120, 30, 48) if not SMOKE else (4, 2, 4)
EP_TASK = {"labworld": (80, 20)} if not SMOKE else {}                  # LabWorld: 10 decisions per episode
CONTROLLED = ["markov", "recurring", "delayed"]
DECISIVE = ["cam_live", "rex", "retrieval", "rehab", "rehab_off", "cam_frozen"]
C0_PASS = ("recurring", "delayed", "silent_rare", "labworld")     # CAM-REHAB-C0 outcome (summary.json), registered


def arms_for(task: str):
    return DECISIVE + (["mech", "mech_gated"] if task in C0_PASS else [])


CAMLIKE = {"cam_live", "cam_frozen", "rehab", "rehab_off", "rehab_noretr", "rehab_ungov", "cam_live_a2rep"}


def arm_spec(arm: str, seed: int):
    gov = seed < 5
    return {"cam_frozen": ("cam_frozen", {}), "cam_live": ("cam_live", {}), "cam_live_a2rep": ("cam_live", {}),
            "rehab": ("rehab", {"rehab_cfg": {"governed": gov}}),
            "rehab_off": ("rehab_off", {"rehab_cfg": {"governed": gov}}),
            "rehab_noretr": ("rehab_noretr", {"rehab_cfg": {"governed": gov}}),
            "rehab_ungov": ("rehab", {"rehab_cfg": {"governed": False}}),
            "rex": ("rex", {}), "retrieval": ("retrieval", {}),
            "mech": ("mech", {"governed": gov}), "mech_gated": ("mech_gated", {"governed": gov})}[arm]


def policies(arm: str):
    if arm == "retrieval":
        return ["ordinary"]
    if arm == "cam_frozen":
        return ["ordinary", "learned"]
    return ["ordinary", "learned", "param_init"]


def evaluate(ev, h, task, arm, n):
    regs = eval_regimes(task)
    per = EVAL_EPS // len(regs)
    row = {"episodes": n, "eval": {}}
    for pol in policies(arm):
        for r in regs:
            row["eval"][f"{pol}/r{r}"] = ev.heldout_eval(h, 0, per, key="eval", policy=pol, regime=r)
    row["diag"] = h.call("diagnostics", {})
    return row


def rex_end_checks(ev, h, task, seed, d, kw):
    """(iii) final evaluation with decision traces, (v) archive deleted, (vi) fresh process after a hard kill."""
    regs = eval_regimes(task)
    per = EVAL_EPS // len(regs)

    def run(hh):
        hh.call("trace", {"reset": True})
        res = {f"{pol}/r{r}": ev.heldout_eval(hh, 0, per, key="eval", policy=pol, regime=r)
               for pol in ("ordinary", "learned") for r in regs}
        return res, hh.call("trace", {"reset": True})

    iii, tr3 = run(h)
    path = os.path.join(d, "rex_state.pt")
    h.call("save", path)
    out = {"iii": iii}
    out["v_delete"] = h.call("delete_archive", {})
    v, tr5 = run(h)
    h.kill()
    h2 = LearnerHandle("subprocess", "rex", {"seed": seed, **kw}, cpu=CPU)
    out["vi_load"] = h2.call("load", path)
    vi, tr6 = run(h2)
    h2.close()
    os.remove(path)
    same = lambda a, b: json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)   # noqa: E731
    out.update(v=v, vi=vi, n_trace=len(tr3), v_bitwise_decisions=same(tr3, tr5), vi_bitwise_decisions=same(tr3, tr6),
               v_bitwise_results=same(iii, v), vi_bitwise_results=same(iii, vi))
    return out


def cell(task: str, arm: str, seed: int):
    def fn(d: str) -> dict:
        if arm == "cam_live_a2rep":
            ev = TaskEvaluator("markov", 8_000_000 + seed, family_offset=seed, withhold_label=False)
        else:
            ev = make_evaluator(task, 9_200_000 + 10_000 * TASK_INDEX[task] + seed, family_offset=seed)
        cond, kw = arm_spec(arm, seed)
        h = LearnerHandle("subprocess", cond, {"seed": seed, **kw}, cpu=CPU)
        out = {"exp": EXP, "task": task, "arm": arm, "condition": cond, "agent_kw": kw, "seed": seed,
               "sealed_hash": ev.sealed_hash(), "env": ev.describe(), "checkpoints": [], "train": []}
        ckit_label = ev.labels[0]
        h.call("begin_run", {"run_id": "run0", "family": ckit_label})
        n = 0
        out["checkpoints"].append(evaluate(ev, h, task, arm, n))
        n_ep, block = EP_TASK.get(task, (N_EP, BLOCK))
        for r in learning_schedule(task, n_ep, block):
            ev.set_regime(r)
            res = ev.run_block(h, 0, block, stream="train")
            out["train"] += res
            n += block
            out["checkpoints"].append(evaluate(ev, h, task, arm, n))
            atomic_json(os.path.join(d, "partial.json"), out)
        out["env"] = ev.describe()
        out["executed_decisions"] = int(sum(x["steps"] for x in out["train"]))
        if arm in CAMLIKE:
            out["end_promotion"] = h.call("end_run", {})
        out["resources"] = h.call("resources", {})
        if arm in ("rehab", "rehab_off", "rehab_noretr") and kw.get("rehab_cfg", {}).get("governed"):
            out["operator_log"] = h.call("op_log", os.path.join(d, "operator_log.jsonl"))
        if arm == "rex":
            out["rex_end"] = rex_end_checks(ev, h, task, seed, d, kw)
        else:
            h.close()
        return out
    return fn


def queue(groups):
    q = []
    for g in groups:
        if g == 1:
            q += [(t, a, s) for s in range(5) for t in CONTROLLED for a in arms_for(t)]
            q += [("markov", "rehab_ungov", s) for s in range(5)] + [("markov", "cam_live_a2rep", s) for s in range(5)]
        elif g == 2:
            q += [(t, a, s) for s in range(5, 10) for t in CONTROLLED for a in arms_for(t)]
        elif g == 3:
            q += [(t, a, s) for s in range(10) for t in ("silent_rare", "labworld") for a in arms_for(t)]
        elif g == 4:
            q += [(t, "rehab_noretr", s) for s in range(6) for t in CONTROLLED]           # >= 6 seeds (REHAB-VERIFY)
            q += [("sparse", a, s) for s in range(6) for a in ("cam_frozen", "cam_live", "rex", "retrieval")]
        elif g == 5:
            q += [(t, a, s) for s in range(10, 20) for t in CONTROLLED for a in arms_for(t)]
        elif g == 6:
            q += [(t, a, s) for s in range(10, 20) for t in ("silent_rare", "labworld") for a in arms_for(t)]
        elif g == 7:      # item-10 core arms (+ cheap mech arms), seeds 5-19, controlled tasks
            q += [(t, a, s) for s in range(5, 20) for t in CONTROLLED
                  for a in ["cam_live", "rex", "retrieval", "cam_frozen"] + (["mech", "mech_gated"] if t in C0_PASS else [])]
        elif g == 8:      # Stage F rehab arms, seeds 5-9, controlled tasks
            q += [(t, a, s) for s in range(5, 10) for t in CONTROLLED for a in ("rehab", "rehab_off")]
        elif g == 9:      # LabWorld and silent_rare, all decisive arms, seeds 0-4
            q += [(t, a, s) for s in range(5) for t in ("labworld", "silent_rare") for a in arms_for(t)]
        elif g == 10:     # LabWorld and silent_rare, seeds 5-9
            q += [(t, a, s) for s in range(5, 10) for t in ("labworld", "silent_rare") for a in arms_for(t)]
        elif g == 11:     # Stage F rehab arms, seeds 10-19, controlled tasks
            q += [(t, a, s) for s in range(10, 20) for t in CONTROLLED for a in ("rehab", "rehab_off")]
    seen, out = set(), []
    for c in q:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="1,2,3,4,5,6")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    q = queue([int(x) for x in a.groups.split(",")])
    if a.only:
        t, arm, s = a.only.split(":")
        q = [(t, arm, int(s))]
    if a.list:
        print(len(q), q[:10])
    else:
        for t, arm, s in q:
            run_cell(EXP, f"{t}/{arm}", s, cell(t, arm, s))
