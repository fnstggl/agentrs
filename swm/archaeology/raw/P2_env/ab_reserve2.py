import json, sys, collections, hashlib
sys.path.insert(0, "/home/user/swm_ext/AutomationBench")
from automationbench.domains import DOMAINS
from automationbench.runner import compute_allowed_services, strip_none_values
split=json.load(open("/home/user/agentrs/swm/archaeology/raw/F2/automationbench_split_seed0.json"))
learn=[e["task_name"] for e in split["learn"]]; held=[e["task_name"] for e in split["held_out"]]
m1=json.load(open("/home/user/agentrs/swm/results/ab_pilot_swm_s0/manifest.json")); m0=json.load(open("/home/user/agentrs/swm/results/ab_smoke_swm/manifest.json"))
touched=set(m1["learn_tasks"]+m1["test_tasks"]+m0["learn_tasks"]+m0["test_tasks"]+["sales.multi_hop_lookup","finance.invoice_email_extract"])
serv={}; dom_of={}
for dom in ["sales","marketing","operations","support","finance","hr"]:
    for row in DOMAINS[dom]():
        info=json.loads(row["info"]); init=strip_none_values(info["initial_state"])
        serv[info["task_name"]]=set(compute_allowed_services(init, info["assertions"], info["zapier_tools"])); dom_of[info["task_name"]]=dom
R_APPS={"helpscout","hiver","reamaze","gorgias","helpcrunch","quickbooks","monday","notion"}
ho_apps=sorted(t for t,s in serv.items() if s & R_APPS)
ho_id=[t for t in held if t not in touched and t not in set(ho_apps)]
print("AB-HO-APPS", len(ho_apps), "by domain", collections.Counter(dom_of[t] for t in ho_apps), "touched∩", len(set(ho_apps)&touched))
print("AB-HO-ID (seed0 held_out minus touched minus HO-APPS)", len(ho_id), collections.Counter(dom_of[t] for t in ho_id))
dev=[t for t in serv if t not in set(ho_apps) and t not in set(ho_id)]
print("AB-DEV public", len(dev), "of which seed0 learn", len(set(dev)&set(learn)), "touched", len(set(dev)&touched))
# does dev cover the services used by HO-ID?
dev_serv=set().union(*[serv[t] for t in dev])
print("HO-ID tasks fully covered by dev services:", sum(1 for t in ho_id if serv[t] <= dev_serv))
print("HO-APPS tasks: per reserved app", {a: sum(1 for t in ho_apps if a in serv[t]) for a in sorted(R_APPS)})
h=lambda L: hashlib.sha256("\n".join(sorted(L)).encode()).hexdigest()[:16]
print("sha256 sorted HO-APPS", h(ho_apps), "HO-ID", h(ho_id), "DEV", h(dev))
json.dump({"AB_HO_ID":ho_id,"AB_HO_APPS":ho_apps,"AB_DEV":sorted(dev),"R_APPS":sorted(R_APPS),"touched":sorted(touched)}, open("/tmp/claude-0/s/037109926040/scratchpad/p2env/ab_reservation.json","w"), indent=0)
