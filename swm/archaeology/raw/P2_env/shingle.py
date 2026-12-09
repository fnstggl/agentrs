import re, sys
from servelearnbench import scenarios
def sh(x,k=5):
    w=re.findall(r"[a-z0-9_]+", x.lower()); return {" ".join(w[i:i+k]) for i in range(len(w)-k+1)}
b = scenarios.get_bundle("retail_l1", fresh=True)
slb = b["policy_md"] + "\n" + b["workflow_md"]
tau = open("/home/user/swm_ext/tau-bench/tau_bench/envs/retail/wiki.md").read()
A,B=sh(slb),sh(tau)
print("docs 5-gram: tau shingles", len(B), "shared", len(A&B), "frac of tau %.2f" % (len(A&B)/len(B)))
e1=open("/home/user/swm_ext/ServeLearnBench/servelearnbench/engine/env.py").read(); e2=open("/home/user/swm_ext/tau-bench/tau_bench/envs/base.py").read()
A,B=sh(e1),sh(e2); print("engine 5-gram shared frac of tau base.py %.2f" % (len(A&B)/len(B)))
import os
S="/home/user/swm_ext/ServeLearnBench/servelearnbench/domains/retail/tools"; T="/home/user/swm_ext/tau-bench/tau_bench/envs/retail/tools"
for f in ["get_order_details.py","return_delivered_order_items.py","exchange_delivered_order_items.py"]:
    A,B=sh(open(f"{S}/{f}").read()),sh(open(f"{T}/{f}").read()); print(f, "shared frac %.2f" % (len(A&B)/len(B)))
print("tau sample shared shingles:", sorted(sh(slb)&sh(tau))[:12])
