"""Probes the pilot skills beyond their single source instance (no LLM, no grader except where marked).

  P1  JSON built by string concatenation: a parameter containing a double quote (file_asana_task).
  P2  wiring: the agent-facing tool schema types `emails` (list[str]) as "string" (agent.py:133-137), so an agent
      call passes a string; and `exclude_demo_requested` (bool) as "string", so "false" is truthy.
  P3  generalisation of file_asana_task / create_verified_gmail_draft to other DEV tasks of the same unit-effect
      family (args copied from those tasks' instructions; checks execution and preconditions only).
  P4  dialect: which builtins commonly used by LLM-written Python are missing from SAFE_BUILTINS, and whether the
      static validator catches them (it does not check names against the whitelist).

Run: PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python archaeology/raw/P2_skills/robustness_probes.py
"""
from __future__ import annotations

import ast
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from swm.adapters.automationbench import AutomationBenchAdapter  # noqa: E402
from swm.agent import _coerce_skill_args, skill_tool_schemas  # noqa: E402
from swm.skills import SAFE_BUILTINS, SkillRuntime, validate_skill_source  # noqa: E402
from swm.store import SWM  # noqa: E402

AD = AutomationBenchAdapter()
S = SWM.load(ROOT / "results/ab_pilot_swm_s0/memory/final")
SRC = {k: v.code for k, v in S.skills.items()}


def run(ref, name, args, seed=0):
    random.seed(seed)
    env, _ = AD.make(ref)
    r = SkillRuntime(lambda n, a: env.execute(n, a), SRC).run(name, args)
    return r, env


def show(tag, r, extra=""):
    print(f"{tag}: ok={r.ok} {r.error_type} {r.error[:160]!r} actions={[a['action'] + ('' if a['ok'] else '!') for a in r.actions]} {extra}")


print("== P1 string-built JSON")
base = {"project_gid": "proj_facilities", "workspace": "ws_ops", "section_name": "February",
        "due_on": "2026-02-18", "tag_name": "Compliance"}
r, _ = run("operations.asana_fire_drill", "file_asana_task", {**base, "task_name": 'Fire drill "B" wing'})
show("task_name with a double quote", r)
r, _ = run("operations.asana_fire_drill", "file_asana_task", {**base, "task_name": "Fire drill\nsecond line"})
show("task_name with a newline", r)

print("\n== P2 tool-schema typing")
sch = {s["function"]["name"]: s["function"]["parameters"]["properties"] for s in skill_tool_schemas(S, None)}
print("schema emails:", sch["skill__add_emails_to_google_ads_user_list"]["emails"]["type"],
      "| exclude_demo_requested:", sch["skill__sync_hubspot_contacts_to_google_ads_list"]["exclude_demo_requested"]["type"],
      "| tag_name required:", "tag_name" in [p for p in sch["skill__file_asana_task"]])
args = _coerce_skill_args(S, "add_emails_to_google_ads_user_list",
                          {"customer_id": "acc_1", "list_resource_name": "customers/acc_1/userLists/list_hi",
                           "emails": "ivy@north.example.com"})
r, env = run("marketing.google_ads_high_intent_list_from_hubspot", "add_emails_to_google_ads_user_list", args)
members = [cl for cl in env.world.model_dump(mode="json")["google_ads"].get("customer_lists", [])]
show("emails passed as a string (as the schema says)", r,
     f"queued={json.loads(r.actions[1]['args']['body'])['operations'][:3] if len(r.actions) > 1 else None} ...")
args = _coerce_skill_args(S, "sync_hubspot_contacts_to_google_ads_list",
                          {"customer_id": "acc_1", "list_name": "High Intent", "min_lead_score": "80",
                           "exclude_demo_requested": "false"})
print("coerced bool arg:", args, "-> truthy:", bool(args["exclude_demo_requested"]))

print("\n== P3 same-family DEV tasks")
r, env = run("operations.contractor_onboarding_workflow", "file_asana_task",
             {"project_gid": "proj_onboarding", "workspace": "ws_hr", "section_name": "New Contractors",
              "task_name": "<contractor name>", "due_on": "2026-02-16", "tag_name": None})
show("file_asana_task on contractor_onboarding_workflow", r)
r, env = run("operations.sheets_asana_approved_request", "file_asana_task",
             {"project_gid": "proj_facilities", "workspace": "ws_ops", "section_name": "Backlog",
              "task_name": "<request>", "due_on": "2026-02-10", "tag_name": None})
show("file_asana_task on sheets_asana_approved_request", r,
     "(task needs a description: the skill has no notes parameter -> coverage gap)")
for ref, to, subj in [("sales.create_important_draft", "board@example.com", "Q4 2025 Results Summary"),
                      ("hr.offer_letter_generation", "<hiring manager>", "<offer>")]:
    r, env = run(ref, "create_verified_gmail_draft", {"to_email": to, "subject": subj, "body": "<body>"})
    show(f"create_verified_gmail_draft on {ref}", r)

print("\n== P4 dialect")
common = ["next", "iter", "hasattr", "print", "repr", "format", "divmod", "pow", "chr", "ord", "any", "all",
          "frozenset", "slice", "callable", "hash", "id", "type", "getattr", "AttributeError", "IndexError",
          "StopIteration", "RuntimeError", "json_dumps"]
print("missing from SAFE_BUILTINS:", [n for n in common if n not in SAFE_BUILTINS])
code = "def f(xs):\n    return next(x for x in xs)\n"
print("validate_skill_source accepts a call to `next`:", validate_skill_source(code, "f"))
used = set()
for k, c in SRC.items():
    for node in ast.walk(ast.parse(c)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            used.add((k, node.func.id))
params = {k: set(validate_skill_source(c, k)[1]) for k, c in SRC.items()}
undefined = sorted({(k, n) for k, n in used if n not in SAFE_BUILTINS and n not in SRC and n not in
                    {"call", "require", "check", "json_loads"} and n not in params[k]})
print("names called by the six skills that the runtime does not provide:", undefined)
