"""Drive an AutomationBench task WITHOUT verifiers' rollout loop: build the world, call tools directly,
score with the upstream rubric. Zero LLM calls. Demonstrates the adapter surface our SWM learner needs."""
import copy, json, sys
sys.path.insert(0, "/home/user/swm_ext/AutomationBench")
from automationbench.domains import DOMAINS
from automationbench.runner import compute_allowed_services, strip_none_values
from automationbench.schema.world import WorldState
from automationbench.tools.api import api_search, api_fetch
from automationbench.rubric import partial_credit, task_completed_correctly

ds = DOMAINS["simple"]()
row = next(r for r in ds if json.loads(r["info"])["task_name"] == "simple.email_sf_contact_phone_update")
info = json.loads(row["info"])
init = strip_none_values(info["initial_state"])
world = WorldState(**init)
world.meta.allowed_services = compute_allowed_services(init, info["assertions"], info["zapier_tools"])
print("prompt:", row["prompt"][-1]["content"])
print("allowed services:", world.meta.allowed_services)
state = {"info": info, "world": world, "initial_state": copy.deepcopy(init)}
print("score before acting:", partial_credit(state))
# 1) discover endpoints (what an environment map would cache)
print([r["id"] for r in json.loads(api_search("salesforce contact update", 5))["results"]])
# 2) read the email
msgs = json.loads(api_fetch(world, "GET", "https://gmail.googleapis.com/gmail/v1/users/me/messages", params=json.dumps({"q": "Jordan Lee"})))
mid = msgs["messages"][0]["id"]
msg = json.loads(api_fetch(world, "GET", f"https://gmail.googleapis.com/gmail/v1/users/me/messages/{mid}"))
print("email snippet:", str(msg.get("snippet") or msg)[:200])
# 3) find + update the contact (values taken from the assertion for this smoke test)
a = info["assertions"][0]
print("assertion:", a)
q = json.loads(api_fetch(world, "GET", "https://x.salesforce.com/services/data/v61.0/query", params=json.dumps({"q": "SELECT Id, Name, Phone FROM Contact WHERE Name = 'Jordan Lee'"})))
print("sf query:", json.dumps(q)[:200])
r = api_fetch(world, "PATCH", f"https://x.salesforce.com/services/data/v61.0/sobjects/Contact/{a['record_id']}", body=json.dumps({"Phone": a["value"]}))
print("patch ->", r[:120])
print("out-of-scope call ->", api_fetch(world, "GET", "https://api.hubapi.com/crm/v3/objects/contacts")[:140])
s = partial_credit(state); print("score after:", s, "pass:", task_completed_correctly(state))
