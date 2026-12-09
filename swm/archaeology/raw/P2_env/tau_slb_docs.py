import difflib, re
from servelearnbench import scenarios
b = scenarios.get_bundle("retail_l1", fresh=True)
slb = (b["policy_md"] + "\n" + b["workflow_md"]).lower()
tau = open("/home/user/swm_ext/tau-bench/tau_bench/envs/retail/wiki.md").read().lower()
def sents(x): return {s.strip() for s in re.split(r"[.\n]", x) if len(s.strip()) > 25}
a, c = sents(slb), sents(tau)
exact = a & c
near = sum(1 for s in c if difflib.get_close_matches(s, list(a), n=1, cutoff=0.85))
print("retail_l1 docs chars", len(slb), "tau wiki chars", len(tau))
print("tau wiki sentences", len(c), "exact in SLB retail_l1 docs", len(exact), "near-identical (>=0.85)", near)
print("SequenceMatcher ratio (docs vs wiki, first 6000 chars): %.2f" % difflib.SequenceMatcher(None, slb[:6000], tau[:6000]).ratio())
e1=open("/home/user/swm_ext/ServeLearnBench/servelearnbench/engine/env.py").read(); e2=open("/home/user/swm_ext/tau-bench/tau_bench/envs/base.py").read()
print("engine/env.py vs tau envs/base.py similarity %.2f" % difflib.SequenceMatcher(None,e1,e2).ratio())
