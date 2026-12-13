import json, collections, sys
sys.path.insert(0, "/home/user/swm_ext/AutomationBench")
from automationbench.domains import DOMAINS
from automationbench.runner import compute_allowed_services
out = {}
allrows = []
for d, fn in DOMAINS.items():
    ds = fn()
    rows = []
    for r in ds:
        info = json.loads(r["info"]) if isinstance(r["info"], str) else r["info"]
        services = compute_allowed_services(info.get("initial_state", {}), info.get("assertions", []), info.get("zapier_tools", []))
        rows.append(dict(domain=d, example_id=r["example_id"], task_name=info["task_name"], n_assert=len(info.get("assertions", [])), services=services, n_tools=len(info.get("zapier_tools", [])), user_len=len(r["prompt"][-1]["content"])))
    allrows += rows
    ids = [x["example_id"] for x in rows]
    print(d, len(rows), "ids", min(ids), "-", max(ids), "unique", len(set(ids)), "unique names", len(set(x["task_name"] for x in rows)))
pub = [r for r in allrows if r["domain"] != "simple"]
print("public total", len(pub))
svc = collections.Counter(s for r in pub for s in r["services"])
print("services used across public tasks:", len(svc))
print(svc.most_common())
nsvc = collections.Counter(len(r["services"]) for r in pub)
print("n services per task:", sorted(nsvc.items()))
print("mean assertions", sum(r["n_assert"] for r in pub)/len(pub))
# duplicates of example_id across domains
c = collections.Counter(r["example_id"] for r in allrows)
print("dup example_ids across all domains:", [k for k,v in c.items() if v>1][:20])
json.dump(allrows, open("/tmp/claude-0/s/037109926040/scratchpad/f2/ab_tasks.json","w"), indent=0)
