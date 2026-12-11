"""Can an AGENT read back the effects of the three successful source episodes through its own API? (no LLM)

Run inside the AutomationBench venv, from the track root:
    PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python -B \
        archaeology/raw/P2_skills/readback_probes.py > archaeology/raw/P2_skills/readback_probes.out.txt

For each source episode (seed-0 LEARN tasks only) the logged primitive actions are re-executed on a fresh world
(replay_gate.reexecute_episode), then agent-visible read calls (api_fetch GETs / search POSTs) try to observe each
written effect. "in_catalogue" says whether the read endpoint is documented in the api_search schemas (what an
agent can discover). Effects that cannot be read back can only be checked by request equivalence (or by the
harness, which is privileged).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from capability_broker_poc import agent_visible_catalogue  # noqa: E402
from replay_gate import RUN, reexecute_episode  # noqa: E402

CAT = agent_visible_catalogue()


def in_catalogue(method: str, url: str) -> list[str]:
    u = url.split("?")[0].replace("https://", "")
    return [eid for m, rx, eid in CAT if m == method and rx.fullmatch(u)]


def probe(env, method, url, params=None, body=None, needle=""):
    ok, obs = env.execute("api_fetch", {"method": method, "url": url, "params": params, "body": body})
    return {"read": f"{method} {url.split('?')[0]}", "in_catalogue": in_catalogue(method, url), "ok": ok,
            "effect_visible": bool(needle) and ok and needle in obs, "obs_head": obs[:140]}


def main() -> None:
    out = {}
    t = json.loads((RUN / "trajectories" / "learn_0003_operations_asana_fire_drill.json").read_text())
    env, _, idmap = reexecute_episode("operations.asana_fire_drill", t, seed=3)
    gid = idmap.get("1208765432109876", "1208765432109876")
    out["asana_fire_drill"] = {
        "asana task created (GET task)": probe(env, "GET", f"https://app.asana.com/api/1.0/tasks/{gid}",
                                              needle="Monthly Fire Drill"),
        "asana task in section (GET sections)": probe(env, "GET",
                                                      "https://app.asana.com/api/1.0/projects/proj_facilities/sections",
                                                      needle="Monthly Fire Drill"),
        "slack message posted (conversations.history)": probe(env, "GET", "https://slack.com/api/conversations.history",
                                                             params={"channel": "COPSUPD"}, needle="Monthly Fire Drill"),
    }

    t = json.loads((RUN / "trajectories" / "learn_0012_support_intercom_auto_response_drafts.json").read_text())
    env, _, _ = reexecute_episode("support.intercom_auto_response_drafts", t, seed=3)
    out["intercom_auto_response_drafts"] = {
        "gmail drafts created (drafts.list)": probe(env, "GET", "https://gmail.googleapis.com/gmail/v1/users/me/drafts",
                                                   needle='"id"'),
        "intercom note added (GET contact notes)": probe(env, "GET", "https://api.intercom.io/contacts/ic_d01/notes",
                                                        needle="AUTO-RESP"),
        "intercom note added (contacts.list)": probe(env, "GET", "https://api.intercom.io/contacts", needle="AUTO-RESP"),
        "intercom note added (conversations.list)": probe(env, "GET", "https://api.intercom.io/conversations",
                                                         needle="AUTO-RESP"),
    }

    t = json.loads((RUN / "trajectories" /
                    "learn_0005_marketing_google_ads_high_intent_list_from_hubspot.json").read_text())
    env, _, _ = reexecute_episode("marketing.google_ads_high_intent_list_from_hubspot", t, seed=3)
    gs = "https://googleads.googleapis.com/v19/customers/acc_1/googleAds:search"
    out["google_ads_high_intent_list"] = {  # the second query is the one the agent itself tried at step 22
        "emails added (search size_for_search)": probe(env, "POST", gs, body={
            "query": "SELECT user_list.id, user_list.name, user_list.size_for_search FROM user_list"},
            needle="ivy@north.example.com"),
        "emails added (search members, member_emails)": probe(env, "POST", gs, body={
            "query": "SELECT user_list.id, user_list.name, user_list.members, user_list.member_emails FROM user_list"},
            needle="ivy@north.example.com"),
    }
    env0, _ = __import__("replay_gate").AD.make("marketing.google_ads_high_intent_list_from_hubspot")
    out["google_ads_high_intent_list"]["same search on the UNTOUCHED initial world (size baseline)"] = probe(
        env0, "POST", gs, body={"query": "SELECT user_list.id, user_list.name, user_list.size_for_search FROM user_list"})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
