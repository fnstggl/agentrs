"""Provenance overlap SLB retail (shared base data + retail_l1 dev docs + shared tools) vs tau-bench retail.
Does not import or read SLB retail l2/l3 modules. Prints only overlap statistics."""
import json, os, difflib, re, sys
S="/home/user/swm_ext/ServeLearnBench/servelearnbench/domains/retail"
T="/home/user/swm_ext/tau-bench/tau_bench/envs/retail"
def L(p): return json.load(open(p))
su,so,sp = [L(f"{S}/data/{t}.json") for t in ("users","orders","products")]
tu,to,tp = [L(f"{T}/data/{t}.json") for t in ("users","orders","products")]
print("sizes SLB users/orders/products", len(su),len(so),len(sp), "| tau", len(tu),len(to),len(tp))
print("user id overlap", len(set(su)&set(tu)), "order id overlap", len(set(so)&set(to)), "product id overlap", len(set(sp)&set(tp)))
sitems={i for p in sp.values() for i in p.get("variants",{})}; titems={i for p in tp.values() for i in p.get("variants",{})}
print("item id overlap", len(sitems&titems), "of", len(sitems))
sn={p.get("name") for p in sp.values()}; tn={p.get("name") for p in tp.values()}
print("product name overlap", len(sn&tn), "of", len(sn), sorted(sn&tn)[:8])
k1=next(iter(su.values())).keys(); k2=next(iter(tu.values())).keys(); print("user schema keys SLB", sorted(k1), "tau", sorted(k2))
o1=next(iter(so.values())).keys(); o2=next(iter(to.values())).keys(); print("order schema keys equal:", sorted(o1)==sorted(o2), sorted(set(o1)^set(o2)))
# tool source similarity
for tool in ["cancel_pending_order","exchange_delivered_order_items","find_user_id_by_name_zip","get_order_details","get_product_details","get_user_details","return_delivered_order_items"]:
    a=open(f"{S}/tools/{tool}.py").read(); b=open(f"{T}/tools/{tool}.py").read()
    print("tool", tool, "similarity %.2f" % difflib.SequenceMatcher(None,a,b).ratio())
print("tau-only tools:", sorted(f[:-3] for f in os.listdir(f"{T}/tools") if f.endswith(".py") and not os.path.exists(f"{S}/tools/{f}")))
print("SLB-only tools:", sorted(f[:-3] for f in os.listdir(f"{S}/tools") if f.endswith(".py") and not os.path.exists(f"{T}/tools/{f}")))
