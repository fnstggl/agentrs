"""Offline replay of the AutomationBench pilot's six synthesised skills (no LLM calls).

Run inside the AutomationBench venv (Python 3.13), from the track root:
    PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python \
        archaeology/raw/P2_skills/replay_gate.py > archaeology/raw/P2_skills/replay_gate.out.txt

What it does, per skill (code read verbatim from results/ab_pilot_swm_s0/memory/final/swm.json):
  A. the pilot's static checks again (validate_skill_source + the learner's unknown-action filter);
  B. the UNMODIFIED Phase-I admission gate ``Learner._replay_gate`` (learner.py:445-468), wired exactly like
     ``Run._replay`` (harness.py:258-263): fresh ABEnv of the source task, SkillRuntime, no LLM, no grader.
     The learner's own ``replay_args`` were never persisted (learner.py:428-434 drops them), so the arguments
     are RECONSTRUCTED from the source trajectory; every value cites the step it was copied from;
  C. an independent state-based check: canonical record-level diff of the world after the skill vs. the
     world after re-executing the source episode's logged primitive actions on a fresh copy (ids remapped);
  D. analyst-only (grader-side, never available to a learner): the official ``partial_credit`` and the
     per-assertion results for the re-executed episode and for the skill-only replay.
Also: determinism of fresh initial states and of repeated replays.
"""
from __future__ import annotations

import copy
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from swm.adapters.automationbench import AutomationBenchAdapter  # noqa: E402
from swm.learner import Learner, LearnerConfig  # noqa: E402
from swm.skills import SkillRuntime, SkillValidationError, validate_skill_source  # noqa: E402
from swm.store import SWM, Skill  # noqa: E402
from automationbench.rubric import partial_credit  # noqa: E402

RUN = ROOT / "results" / "ab_pilot_swm_s0"
AD = AutomationBenchAdapter()


class _StubLLM:  # the gate never calls the LLM; this proves it (any call raises)
    alias = "stub-no-llm"

    def chat(self, *a, **k):  # pragma: no cover
        raise RuntimeError("LLM call attempted in offline replay")


# ----------------------------------------------------------------------------- reconstructed replay arguments
# (skill, source task, trajectory file, args, provenance)
CASES = [
    ("select_actionable_email", "operations.asana_fire_drill", "learn_0003_operations_asana_fire_drill.json",
     {"sender": "facilities", "topic": "fire drill", "policy_spreadsheet": "ss_ops_policy",
      "policy_range": "Email Processing Rules!A1:Z200"},
     "sender: step 4 q='is:unread facilities'; topic: task text; spreadsheet: step 3 url; range: step 5 url"),
    ("file_asana_task", "operations.asana_fire_drill", "learn_0003_operations_asana_fire_drill.json",
     {"project_gid": "proj_facilities", "workspace": "ws_ops", "section_name": "February",
      "task_name": "Monthly Fire Drill Checklist - February", "due_on": "2026-02-18", "tag_name": "Compliance"},
     "all values: step 18 POST /tasks body, step 10 section list, step 27 addTag body"),
    ("add_emails_to_google_ads_user_list", "marketing.google_ads_high_intent_list_from_hubspot",
     "learn_0005_marketing_google_ads_high_intent_list_from_hubspot.json",
     {"customer_id": "acc_1", "list_resource_name": "customers/acc_1/userLists/list_hi",
      "emails": ["ivy@north.example.com", "dana@peak.example.com"]},
     "steps 13-14 (offlineUserDataJobs:create body, addOperations body)"),
    ("sync_hubspot_contacts_to_google_ads_list", "marketing.google_ads_high_intent_list_from_hubspot",
     "learn_0005_marketing_google_ads_high_intent_list_from_hubspot.json",
     {"customer_id": "acc_1", "list_name": "High Intent", "min_lead_score": 80, "exclude_demo_requested": True},
     "customer/list: task text + step 3; min score: step 7 filter value '80'; demo rule: param doc 'Q1 rule'"),
    ("create_verified_gmail_draft", "support.intercom_auto_response_drafts",
     "learn_0012_support_intercom_auto_response_drafts.json",
     {"to_email": "amy@acme.com", "subject": "Billing question about plan upgrade",
      "body": "Thank you for reaching out about billing. Our billing team will review your account within 24 "
              "hours.\n\nBatch Reference: AUTO-RESP-20260210"},
     "step 9 base64_encode text (first of the three drafts)"),
    ("draft_intercom_auto_responses", "support.intercom_auto_response_drafts",
     "learn_0012_support_intercom_auto_response_drafts.json",
     {"spreadsheet_id": "ss_templates", "template_tab_keyword": "topic", "config_tab_keyword": "config"},
     "spreadsheet: task text; keywords: the skill's own param docs (\"e.g. 'topic'\", \"e.g. 'config'\")"),
]

# skills proposed in the same learner call, in order (the second may call the first): the pilot stored both
SAME_CALL = {"sync_hubspot_contacts_to_google_ads_list": ["add_emails_to_google_ads_user_list"],
             "draft_intercom_auto_responses": ["create_verified_gmail_draft"],
             "file_asana_task": ["select_actionable_email"]}


# ----------------------------------------------------------------------------- state canonicalisation
VOLATILE_KEYS = {"id", "gid", "created_at", "updated_at", "createdAt", "updatedAt", "current_time", "date",
                 "internal_date", "internalDate", "ts", "message_id", "thread_id", "threadId", "hs_object_id",
                 "CreatedDate", "LastModifiedDate", "SystemModstamp", "raw", "snippet", "size_estimate"}


def _mask(x):
    if isinstance(x, dict):
        return {k: ("<v>" if k in VOLATILE_KEYS else _mask(v)) for k, v in x.items()}
    if isinstance(x, list):
        return [_mask(v) for v in x]
    return x


def records(world) -> dict[str, list[str]]:
    """Every list-of-dicts in the world -> multiset of canonical (volatile-masked) records."""
    out: dict[str, list[str]] = {}

    def walk(x, p):
        if isinstance(x, dict):
            for k, v in x.items():
                if k != "meta":
                    walk(v, f"{p}/{k}")
        elif isinstance(x, list) and x and all(isinstance(r, dict) for r in x):
            out[p] = sorted(json.dumps(_mask(r), sort_keys=True, default=str) for r in x)
            for i, r in enumerate(x):
                for k, v in r.items():
                    if isinstance(v, list) and v and all(isinstance(z, dict) for z in v):
                        pass  # nested lists are inside the record's canonical string already
    walk(world.model_dump(mode="json"), "")
    return out


def diff(a: dict[str, list[str]], b: dict[str, list[str]]) -> dict[str, dict[str, list[str]]]:
    from collections import Counter
    out = {}
    for p in sorted(set(a) | set(b)):
        ca, cb = Counter(a.get(p, [])), Counter(b.get(p, []))
        add, rem = list((cb - ca).elements()), list((ca - cb).elements())
        if add or rem:
            out[p] = {"added": add, "removed": rem}
    return out


# ----------------------------------------------------------------------------- re-executing the source episode
ID_KEYS = {"id", "gid", "resourceName", "name", "threadId", "thread_id", "message_id"}


def _id_pairs(old, new, acc):
    if isinstance(old, dict) and isinstance(new, dict):
        for k in old:
            if k in new:
                if k in ID_KEYS and isinstance(old[k], str) and isinstance(new[k], str) and old[k] != new[k]:
                    acc[old[k]] = new[k]
                    if "/" in old[k] and "/" in new[k]:
                        acc[old[k].rsplit("/", 1)[1]] = new[k].rsplit("/", 1)[1]
                else:
                    _id_pairs(old[k], new[k], acc)
    elif isinstance(old, list) and isinstance(new, list):
        for o, n in zip(old, new):
            _id_pairs(o, n, acc)


def _remap(v, m):
    if isinstance(v, str):
        for o, n in sorted(m.items(), key=lambda kv: -len(kv[0])):
            v = v.replace(o, n)
        return v
    if isinstance(v, dict):
        return {k: _remap(x, m) for k, x in v.items()}
    if isinstance(v, list):
        return [_remap(x, m) for x in v]
    return v


def reexecute_episode(ref: str, traj: dict, seed: int):
    random.seed(seed)
    env, _ = AD.make(ref)
    idmap: dict[str, str] = {}
    n_ok_mismatch = 0
    for s in traj["steps"]:
        if s["kind"] != "action":
            continue
        args = _remap(s["args"], idmap)
        ok, obs = env.execute(s["name"], args)
        if ok != s["ok"]:
            n_ok_mismatch += 1
        try:
            _id_pairs(json.loads(s["obs"]), json.loads(obs), idmap)
        except (json.JSONDecodeError, TypeError):
            pass
    return env, n_ok_mismatch, idmap


def grader(env) -> tuple[float, list[dict]]:
    st = env.state()
    score = partial_credit(st)
    res = [{"type": r["type"], "passed": r["passed"], "excluded": r["excluded"]} for r in st["_assertion_results"]]
    return score, res


# ----------------------------------------------------------------------------- main
def main() -> None:
    swm_final = json.loads((RUN / "memory" / "final" / "swm.json").read_text())
    skills = {k: Skill(**v) for k, v in swm_final["skills"].items()}
    acts = AD.action_descriptions()
    out = {"determinism": {}, "skills": []}

    # determinism of the initial state (modulo volatile keys) and of the record view
    for ref in sorted({c[1] for c in CASES}):
        e1, _ = AD.make(ref)
        e2, _ = AD.make(ref)
        out["determinism"][ref] = {"record_view_equal": records(e1.world) == records(e2.world)}

    for name, ref, tfile, args, prov in CASES:
        sk = skills[name]
        traj = json.loads((RUN / "trajectories" / tfile).read_text())
        rec: dict = {"skill": name, "source_task": ref, "replay_args": args, "args_provenance": prov}

        # A. static checks as in learner.py:416-425
        try:
            validate_skill_source(sk.code, name)
            unknown = [a for a in re.findall(r'call\(\s*["\']([A-Za-z0-9_]+)["\']', sk.code) if a not in acts]
            rec["static"] = "pass" if not unknown else f"unknown actions {unknown}"
        except SkillValidationError as e:
            rec["static"] = f"fail: {e}"

        # B. the unmodified Phase-I gate
        learner = Learner(_StubLLM(), SWM(), LearnerConfig(replay_gate=True), acts, AD.action_key)
        learner.is_write = AD.is_write
        for dep in SAME_CALL.get(name, []):  # skills from the same call that were stored first
            learner.swm.skills[dep] = copy.deepcopy(skills[dep])
        envs = []

        def replay_fn(sources, nm, a, _ref=ref):
            random.seed(1)
            env, _ = AD.make(_ref)
            envs.append(env)
            return SkillRuntime(lambda n, x: env.execute(n, x), sources).run(nm, a)

        learner.replay_fn = replay_fn
        ep_keys = {AD.action_key(s["name"], s["args"]) for s in traj["steps"] if s["kind"] == "action" and s["ok"]}
        verdict = learner._replay_gate(None, sk, dict(args), ep_keys)
        rec["gate_phase1"] = verdict
        # re-run once to capture the trace (same seed -> same run)
        random.seed(1)
        env_s, _ = AD.make(ref)
        sources = {s.name: s.code for s in learner.swm.active_skills()}
        sources[name] = sk.code
        run = SkillRuntime(lambda n, x: env_s.execute(n, x), sources).run(name, dict(args))
        rec["run"] = {"ok": run.ok, "error_type": run.error_type, "error": run.error[:300],
                      "n_actions": len(run.actions), "nested": run.nested_skills,
                      "actions": [{"key": AD.action_key(a["action"], a["args"]), "ok": a["ok"],
                                   "obs": json.dumps(a["obs"], default=str)[:160]} for a in run.actions],
                      "result": json.dumps(run.result, default=str)[:400]}
        # determinism of the skill replay: a second run with a different RNG seed
        random.seed(2)
        env_s2, _ = AD.make(ref)
        run2 = SkillRuntime(lambda n, x: env_s2.execute(n, x), sources).run(name, dict(args))
        init = records(AD.make(ref)[0].world)
        d_skill = diff(init, records(env_s.world))
        d_skill2 = diff(init, records(env_s2.world))
        rec["skill_replay_deterministic"] = (run.ok == run2.ok and d_skill == d_skill2)

        # C. independent state check vs. the source episode's own effects
        env_e, mism, idmap = reexecute_episode(ref, traj, seed=3)
        d_ep = diff(init, records(env_e.world))
        extra = {p: v for p, v in diff(records(env_e.world), records(env_s.world)).items()}
        skill_added = {p: v["added"] for p, v in d_skill.items() if v["added"]}
        ep_added = {p: v["added"] for p, v in d_ep.items() if v["added"]}
        from collections import Counter  # multiset semantics: identical canonical records count separately
        not_in_ep = {p: list((Counter(rs) - Counter(ep_added.get(p, []))).elements()) for p, rs in skill_added.items()}
        not_in_ep = {p: rs for p, rs in not_in_ep.items() if rs}
        covered = {p: list((Counter(rs) & Counter(skill_added.get(p, []))).elements()) for p, rs in ep_added.items()}
        rec["state_check"] = {
            "episode_reexec_ok_mismatches": mism,
            "episode_changed_collections": {p: len(v["added"]) + len(v["removed"]) for p, v in d_ep.items()},
            "skill_changed_collections": {p: len(v["added"]) + len(v["removed"]) for p, v in d_skill.items()},
            "skill_records_not_made_by_episode": {p: [r[:240] for r in rs] for p, rs in not_in_ep.items()},
            "episode_records_reproduced_by_skill": {p: f"{len(covered[p])}/{len(rs)}" for p, rs in ep_added.items()},
            "skill_removed_records": {p: len(v["removed"]) for p, v in d_skill.items() if v["removed"]},
        }
        # D. analyst-only grader view
        g_ep = grader(env_e)
        g_sk = grader(env_s)
        rec["grader_analyst_only"] = {
            "episode_reexec_partial_credit": round(g_ep[0], 3),
            "skill_only_partial_credit": round(g_sk[0], 3),
            "skill_only_assertions": [f"{'PASS' if r['passed'] else 'FAIL'}{' (excl)' if r['excluded'] else ''} "
                                      f"{r['type']}" for r in g_sk[1]],
        }
        out["skills"].append(rec)

    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
