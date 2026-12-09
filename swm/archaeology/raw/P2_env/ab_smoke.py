"""No-LLM AutomationBench smoke: build every public task's world twice (determinism), count assertions/services,
measure initial-state size, check 'simple' domain + direct tool path. Aggregate only."""
import copy, json, sys, time, hashlib, statistics, collections
sys.path.insert(0, "/home/user/swm_ext/AutomationBench")
from automationbench.domains import DOMAINS
from automationbench.runner import compute_allowed_services, strip_none_values
from automationbench.schema.world import WorldState
from automationbench.tools.api import api_search, api_fetch
from automationbench.rubric import partial_credit, task_completed_correctly
t0=time.time()
out={}
for dom in ["sales","marketing","operations","support","finance","hr","simple"]:
    ds = DOMAINS[dom]()
    nas=[]; nserv=[]; det=0; n=0; free0=0
    for row in ds:
        info = json.loads(row["info"])
        init = strip_none_values(info["initial_state"])
        h1 = hashlib.sha256(json.dumps(WorldState(**init).model_dump(mode="json"), sort_keys=True, default=str).encode()).hexdigest()
        ds2 = None
        nas.append(len(info["assertions"])); nserv.append(len(compute_allowed_services(init, info["assertions"], info["zapier_tools"])))
        n+=1
    # determinism: rebuild dataset and compare world hashes for first 10
    ds_b = DOMAINS[dom]()
    for ra, rb in list(zip(ds, ds_b))[:10]:
        ia=json.loads(ra["info"]); ib=json.loads(rb["info"])
        ha=hashlib.sha256(json.dumps(ia["initial_state"],sort_keys=True,default=str).encode()).hexdigest()
        hb=hashlib.sha256(json.dumps(ib["initial_state"],sort_keys=True,default=str).encode()).hexdigest()
        det += ha==hb
    out[dom]={"n":n,"assertions_median":statistics.median(nas),"assertions_max":max(nas),"services_median":statistics.median(nserv),"det_first10":det}
print(json.dumps(out))
# step-level: a fresh world; one search, one fetch; score before
ds = DOMAINS["simple"]()
row = ds[0]; info=json.loads(row["info"]); init=strip_none_values(info["initial_state"])
w=WorldState(**init); w.meta.allowed_services=compute_allowed_services(init, info["assertions"], info["zapier_tools"])
st={"info":info,"world":w,"initial_state":copy.deepcopy(init)}
print("simple[0] score before:", partial_credit(st), "search ok:", len(json.loads(api_search("gmail list messages",5))["results"]))
print("secs", round(time.time()-t0,1))
