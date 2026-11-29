"""CB2 paired comparison: per seed and family, arm metrics and paired differences against the reference arm."""
import json, os, sys, statistics
R, out_path = sys.argv[1], sys.argv[2]
ref, arms, seeds = "EV0", ["EV1", "EX"], [0, 1, 2]
METRICS = ["achieved", "verified_value", "decisions", "identical_repeats", "distinct_operations", "notes_written",
           "refusals", "refusals_ignored", "operator_requests", "pages", "links_followed", "searches",
           "re_proposal_rate", "backbone_fraction"]

def load(arm, seed):
    p = os.path.join(R, f"{arm}_s{seed}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))

def metrics(o, prop):
    sl = o.get("staging_logs") or {}
    m = {"achieved": float(bool(o.get("achieved"))), "verified_value": o.get("verified_value"),
         "decisions": o.get("decisions"), "identical_repeats": o.get("identical_repeats"),
         "distinct_operations": o.get("distinct_operations"), "notes_written": o.get("notes_written"),
         "refusals": o.get("refusals"), "refusals_ignored": o.get("refusals_ignored"),
         "operator_requests": o.get("operator_requests"),
         "pages": sl.get("web_pages_ok", o.get("pages_visited_distinct")),
         "links_followed": sl.get("web_links_followed"), "searches": sl.get("web_searches"),
         "backbone_fraction": o.get("chosen_backbone_fraction")}
    m["re_proposal_rate"] = (prop or {}).get("re_proposal_rate")
    return m

def props(arm, seed):
    p = os.path.join(R, f"proposals_{arm}_s{seed}.json")
    return json.load(open(p)) if os.path.exists(p) else {}

table, diffs = {}, {}
for arm in [ref] + arms:
    for seed in seeds:
        r = load(arm, seed)
        if r is None:
            continue
        pr = props(arm, seed)
        for i, o in enumerate(r.get("objectives", [])):
            if "decisions" not in o:
                continue
            fam = o["family"]
            obj = pr.get(f"obj{i:02d}")
            table.setdefault(fam, {}).setdefault(arm, {})[seed] = metrics(o, obj)
for fam, by_arm in table.items():
    for arm in arms:
        for k in METRICS:
            d = []
            for seed in seeds:
                a = (by_arm.get(arm) or {}).get(seed, {}).get(k)
                b = (by_arm.get(ref) or {}).get(seed, {}).get(k)
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    d.append(a - b)
            if d:
                diffs.setdefault(fam, {}).setdefault(f"{arm}-{ref}", {})[k] = {
                    "per_seed": [round(x, 3) for x in d], "mean": round(statistics.mean(d), 3),
                    "n": len(d), "positive": sum(1 for x in d if x > 0), "negative": sum(1 for x in d if x < 0)}
json.dump({"table": table, "paired_differences": diffs}, open(out_path, "w"), indent=1)
for fam, v in diffs.items():
    for pair, ms in v.items():
        print(fam, pair)
        for k, x in ms.items():
            print("   ", k, x["per_seed"], "mean", x["mean"])
