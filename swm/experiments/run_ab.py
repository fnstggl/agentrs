"""Run one condition on AutomationBench (learning stream + frozen checkpoint evaluation).

Run inside the AutomationBench venv:
  PYTHONPATH=swm/src /home/user/swm_ext/venvs/automationbench/bin/python swm/experiments/run_ab.py \
      --run-id ab_pilot_swm_s0 --condition swm --exec ds-flash --learn ds-flash \
      --n-learn 20 --n-test 20 --checkpoints 0,10,20 --cap 3.0

Conditions: none | notes | notes_consolidated | rag | notes_skills | swm | swm_rules | swm_skills | swm_map |
            swm_mdskills (skills shown as Markdown procedures, not executable)
Task order: learning tasks are taken from the split's learn list in its fixed hashed order, optionally
rotated by --order-seed (different learning orders for replicate runs); test tasks are the first n of the
held-out list (fixed across runs so every condition is scored on the same tasks).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from swm.adapters.automationbench import AutomationBenchAdapter
from swm.harness import Condition, Run
from swm.llm import LLMClient

CONDITIONS = {
    "none": Condition("none", "none"),
    "notes": Condition("notes", "notes"),
    "notes_consolidated": Condition("notes_consolidated", "notes_consolidated", learner_kwargs={"every": 5}),
    "rag": Condition("rag", "rag"),
    "notes_skills": Condition("notes_skills", "notes_skills", use_map=False, use_rules=False),
    "swm": Condition("swm", "swm"),
    "swm_rules": Condition("swm_rules", "swm", use_map=False, use_skills=False),
    "swm_skills": Condition("swm_skills", "swm", use_map=False, use_rules=False),
    "swm_map": Condition("swm_map", "swm", use_rules=False, use_skills=False),
    "swm_nomap": Condition("swm_nomap", "swm", use_map=False),
    "swm_mdskills": Condition("swm_mdskills", "swm", skills_as_markdown=True),
    # skill admission by replay in a fresh copy of the source task (Team J / ASI) + paired synthesis
    "swm_gated": Condition("swm_gated", "swm", learner_kwargs={"replay_gate": True, "skill_pair_jaccard": 0.3}),
    "notes_skills_gated": Condition("notes_skills_gated", "notes_skills", use_map=False, use_rules=False,
                                    learner_kwargs={"replay_gate": True, "skill_pair_jaccard": 0.3}),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--condition", required=True, choices=sorted(CONDITIONS))
    ap.add_argument("--exec", default="ds-flash")
    ap.add_argument("--learn", default="ds-flash")
    ap.add_argument("--n-learn", type=int, default=20)
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--checkpoints", default="0,10,20")
    ap.add_argument("--order-seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--cap", type=float, required=True, help="hard $ cap for this run")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--thinking", choices=["on", "off", "default"], default="default")
    ap.add_argument("--effort", default=None)
    ap.add_argument("--domains", default="", help="comma list to restrict learn/test domains")
    a = ap.parse_args()

    ad = AutomationBenchAdapter()
    learn = ad.task_refs("learn")
    test = ad.task_refs("held_out")
    if a.domains:
        ds = set(a.domains.split(","))
        learn = [t for t in learn if t.split(".")[0] in ds]
        test = [t for t in test if t.split(".")[0] in ds]
    if a.order_seed:
        random.Random(a.order_seed).shuffle(learn)
    learn = learn[: a.n_learn]
    test = test[: a.n_test]
    thinking = {"on": True, "off": False, "default": None}[a.thinking]
    exec_llm = LLMClient(a.exec, run_id=a.run_id, run_cap_usd=a.cap, thinking=thinking, effort=a.effort)
    learn_llm = LLMClient(a.learn, run_id=a.run_id, run_cap_usd=a.cap, thinking=thinking, effort=a.effort)
    cond = CONDITIONS[a.condition]
    run = Run(a.run_id, ad, cond, exec_llm, learn_llm, max_steps=a.max_steps, workers=a.workers,
              extra_manifest={"learn_tasks": learn, "test_tasks": test, "order_seed": a.order_seed,
                              "cap_usd": a.cap, "thinking": a.thinking, "effort": a.effort,
                              "split": "archaeology/raw/F2/automationbench_split_seed0.json",
                              "feedback": "scalar: pass/fail + partial credit",
                              "argv": sys.argv})
    cps = [int(x) for x in a.checkpoints.split(",") if x != ""]
    res = run.run(learn, test, cps, repeats=a.repeats, progress=lambda m: print(m, flush=True))
    (run.out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
