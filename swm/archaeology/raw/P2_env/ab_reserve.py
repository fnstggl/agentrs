import json, sys, collections, hashlib
sys.path.insert(0, "/home/user/swm_ext/AutomationBench")
from automationbench.domains import DOMAINS
from automationbench.runner import compute_allowed_services, strip_none_values
split=json.load(open("/home/user/agentrs/swm/archaeology/raw/F2/automationbench_split_seed0.json"))
learn=[e["task_name"] for e in split["learn"]]; held=[e["task_name"] for e in split["held_out"]]
m1=json.load(open("/home/user/agentrs/swm/results/ab_pilot_swm_s0/manifest.json")); m0=json.load(open("/home/user/agentrs/swm/results/ab_smoke_swm/manifest.json"))
touched=set(m1["learn_tasks"]+m1["test_tasks"]+m0["learn_tasks"]+m0["test_tasks"]+["sales.multi_hop_lookup","finance.invoice_email_extract"])
serv={}
for dom in ["sales","marketing","operations","support","finance","hr"]:
    for row in DOMAINS[dom]():
        info=json.loads(row["info"]); init=strip_none_values(info["initial_state"])
        serv[info["task_name"]]=set(compute_allowed_services(init, info["assertions"], info["zapier_tools"]))
app_tasks=collections.defaultdict(set)
for t,s in serv.items():
    for a in s: app_tasks[a].add(t)
touched_apps=set().union(*[serv[t] for t in touched if t in serv])
print("touched tasks", len(touched), "in held_out:", len([t for t in held if t in touched]), "in learn:", len([t for t in learn if t in touched]))
print("F2 failure-analysed tasks in split:", {t:("learn" if t in learn else "held" if t in held else "outside") for t in ["sales.multi_hop_lookup","finance.invoice_email_extract"]})
rare=sorted(((a,len(ts)) for a,ts in app_tasks.items()), key=lambda x:x[1])
print("apps by #public tasks:", rare)
print("apps never touched in Phase I:", sorted(a for a in app_tasks if a not in touched_apps))
# candidate reserved-app set: apps untouched with 3..25 tasks
cand=[a for a,n in rare if a not in touched_apps]
res=set().union(*[app_tasks[a] for a in cand])
print("tasks using any untouched app:", len(res), "of which in seed0 learn:", len(res & set(learn)), "held:", len(res & set(held)))
