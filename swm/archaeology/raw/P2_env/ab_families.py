import json, sys, collections
sys.path.insert(0, "/home/user/swm_ext/AutomationBench")
from automationbench.domains import DOMAINS
from automationbench.runner import compute_allowed_services, strip_none_values
names=[]; serv={}
for dom in ["sales","marketing","operations","support","finance","hr"]:
    for row in DOMAINS[dom]():
        info=json.loads(row["info"]); n=info["task_name"]; names.append(n)
        init=strip_none_values(info["initial_state"])
        serv[n]=tuple(sorted(compute_allowed_services(init, info["assertions"], info["zapier_tools"])))
# service-signature recurrence
sig=collections.Counter(serv.values())
print("distinct service sets:", len(sig), "tasks whose exact service set recurs >=3:", sum(c for s,c in sig.items() if c>=3))
print("top service sets:", sig.most_common(8))
# first-token families
fam=collections.Counter(n.split(".")[1].split("_")[0] for n in names)
print("first-token families >=5:", [(k,v) for k,v in fam.most_common() if v>=5][:30])
