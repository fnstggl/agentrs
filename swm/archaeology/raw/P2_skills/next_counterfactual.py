"""Counterfactual: is the missing `next` builtin the ONLY defect of draft_intercom_auto_responses?
Adds `next` to SAFE_BUILTINS in THIS PROCESS ONLY (src/swm is not modified), replays the skill on a fresh copy of
its source task and compares with the re-executed episode (record-level diff) and, analyst-only, the grader.
Run: PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python archaeology/raw/P2_skills/next_counterfactual.py"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import swm.skills as SK
SK.SAFE_BUILTINS["next"] = next
from replay_gate import AD, RUN, records, diff, reexecute_episode, grader  # noqa: E402
from swm.store import SWM
S = SWM.load(RUN / "memory/final")
src = {k: v.code for k, v in S.skills.items()}
ref = "support.intercom_auto_response_drafts"
random.seed(1)
env, _ = AD.make(ref)
r = SK.SkillRuntime(lambda n, a: env.execute(n, a), src).run(
    "draft_intercom_auto_responses",
    {"spreadsheet_id": "ss_templates", "template_tab_keyword": "topic", "config_tab_keyword": "config"})
print("ok", r.ok, r.error_type, r.error[:200], "n_actions", len(r.actions), "nested", r.nested_skills)
print("result", json.dumps(r.result, default=str)[:600])
traj = json.loads((RUN / "trajectories/learn_0012_support_intercom_auto_response_drafts.json").read_text())
env_e, mism, _ = reexecute_episode(ref, traj, 3)
init = records(AD.make(ref)[0].world)
ds, de = diff(init, records(env.world)), diff(init, records(env_e.world))
print("skill changed:", {p: len(v["added"]) for p, v in ds.items()}, "episode changed:", {p: len(v["added"]) for p, v in de.items()})
print("skill vs episode end state identical (record view):", records(env.world) == records(env_e.world))
print("analyst-only grader: skill", round(grader(env)[0], 3), "episode", round(grader(env_e)[0], 3))
