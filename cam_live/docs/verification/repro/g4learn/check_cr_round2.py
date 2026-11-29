"""G4-learn: recompute CR round 2 (docs/CR.md 3.3) from CR's raw cr_agent_eval outputs: pairing (first differing
decision vs first policy update consuming RUDDER credit), paired difference of expected adopters with SE and a
t-based 95 % CI, credit-truth correlations. Usage: python -I check_cr_round2.py <dir with {simple,rudder}_s<k>.json>"""
import json, math, sys, os
D = sys.argv[1]
seeds = sorted({int(f.split('_s')[1].split('.')[0]) for f in os.listdir(D) if f.endswith('.json') and '_s' in f})
diffs, quarters, out = [], [], []
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}
for s in seeds:
    a = json.load(open(f"{D}/simple_s{s}.json")); b = json.load(open(f"{D}/rudder_s{s}.json"))
    ra, rb = a["decision_rows"], b["decision_rows"]
    first = next((i for i, (x, y) in enumerate(zip(ra, rb)) if x != y), None)
    # first policy update consuming rudder credit in the rudder arm, and the decision count it follows
    pu = b["policy_updates"]
    k = next((i for i, u in enumerate(pu) if "rudder" in (u.get("estimators") or [])), None)
    nd = sum(u.get("n_decisions", 0) for u in pu[:k]) if k is not None else None
    dec_at = pu[k].get("n_decisions") if k is not None else None
    ta, tb = a["summary"]["expected_adopters_total"], b["summary"]["expected_adopters_total"]
    qa, qb = a["summary"]["expected_adopters_per_decision"]["quarter_totals"], b["summary"]["expected_adopters_per_decision"]["quarter_totals"]
    diffs.append(tb - ta); quarters.append([y - x for x, y in zip(qa, qb)])
    out.append({"seed": s, "first_differing_decision": first, "first_rudder_policy_update_index": k,
                "uids": [a.get("agent_uid"), b.get("agent_uid")], "salt": [a.get("id_salt"), b.get("id_salt")],
                "hashseed": [a["_code"].get("python_hash_seed"), b["_code"].get("python_hash_seed")],
                "learn_budget": [a.get("learn_budget_s"), b.get("learn_budget_s")],
                "simple": ta, "rudder": tb, "diff": tb - ta, "quarter_diffs": quarters[-1],
                "credit_truth_simple_arm": a.get("summary", {}).get("credit_truth_pearson") or None})
n = len(diffs); m = sum(diffs) / n
sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1)); se = sd / math.sqrt(n)
res = {"pairs": out, "n": n, "mean_diff": m, "sd": sd, "se": se, "t95": [m - T975[n - 1] * se, m + T975[n - 1] * se],
       "rudder_better_in": sum(d > 0 for d in diffs),
       "quarter_mean_diffs": [sum(q[i] for q in quarters) / n for i in range(4)]}
print(json.dumps(res, indent=1))
