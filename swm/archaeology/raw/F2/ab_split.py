"""Reproducible NeoCognition-style AutomationBench split: 200 of the 600 public tasks,
100 learn / 100 held-out, stratified by domain, ordered by sha256(seed|task_name).
Identifier = info.task_name (example_id is NOT unique across domains)."""
import hashlib, json, sys, collections
sys.path.insert(0, "/home/user/swm_ext/AutomationBench")
from automationbench.domains import DOMAINS, PUBLIC_DOMAINS
from automationbench.runner import compute_allowed_services
from automationbench.task_contract import task_contract_sha256

SEED = sys.argv[1] if len(sys.argv) > 1 else "swm-ab-v1.0.6-seed0"
# 200 tasks over 6 domains: 34,34,33,33,33,33 (domain order fixed below); learn/held-out = 17/17 or 17/16 / 16/17
PER_DOMAIN = dict(zip(PUBLIC_DOMAINS, [34, 34, 33, 33, 33, 33]))
key = lambda name: hashlib.sha256(f"{SEED}|{name}".encode()).hexdigest()
learn, held, meta = [], [], {}
flip = 0
for d in PUBLIC_DOMAINS:
    rows = []
    for r in DOMAINS[d]():
        info = json.loads(r["info"])
        name = info["task_name"]
        meta[name] = dict(domain=d, example_id=r["example_id"],
            services=compute_allowed_services(info["initial_state"], info["assertions"], info["zapier_tools"]),
            contract_sha256=task_contract_sha256(example_id=r["example_id"], prompt=r["prompt"], info=info))
        rows.append(name)
    chosen = sorted(rows, key=key)[: PER_DOMAIN[d]]
    n = len(chosen)
    nl = n // 2 + (n % 2) * (1 - flip)
    if n % 2: flip ^= 1          # alternate which side gets the odd task -> exactly 100/100
    learn += chosen[:nl]; held += chosen[nl:]
# Order learn stream: deterministic interleave by hash (online learning order)
learn.sort(key=lambda n: key("order|" + n)); held.sort(key=lambda n: key("order|" + n))
assert len(learn) == 100 and len(held) == 100 and not set(learn) & set(held)
svc_learn = collections.Counter(s for n in learn for s in meta[n]["services"])
svc_held = collections.Counter(s for n in held for s in meta[n]["services"])
unseen = sorted(set(svc_held) - set(svc_learn))
cov = sum(1 for n in held if set(meta[n]["services"]) <= set(svc_learn))
out = dict(benchmark="zapier/AutomationBench", version="1.0.6", commit="4a8e1061254004d9dac807054eed33fad7d1ff14",
           seed=SEED, method="per-domain sha256(seed|task_name) order; take 34/34/33/33/33/33; split ~half learn/half held-out; streams ordered by sha256('order|'+name)",
           learn=[dict(task_name=n, **meta[n]) for n in learn], held_out=[dict(task_name=n, **meta[n]) for n in held],
           stats=dict(learn_by_domain=collections.Counter(meta[n]["domain"] for n in learn),
                      held_by_domain=collections.Counter(meta[n]["domain"] for n in held),
                      held_services_unseen_in_learn=unseen, held_tasks_fully_covered_by_learn_services=cov))
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else "split.json", "w"), indent=1)
print(json.dumps(out["stats"], indent=1))
