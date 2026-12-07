"""Compare constructed_unchanged.py outputs of 75e7298c9 and 6f47b2278: constructed rows, constructed_report and the
e9 pooled headline must be identical. Usage: python diff_constructed.py base.json new.json"""
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
res = {}
for mode in a:
    same_c = all(x["constructed"] == y["constructed"] and x.get("constructed_report") == y.get("constructed_report")
                 for x, y in zip(a[mode], b[mode]))
    same_h = all(x.get("headline") == y.get("headline") for x, y in zip(a[mode], b[mode]))
    nat = [(x["natural"], x["natural_detail"], y["natural"], y["natural_detail"]) for x, y in zip(a[mode], b[mode])]
    res[mode] = {"constructed_identical": same_c, "e9_headline_identical": same_h, "natural_base_vs_new": nat}
print(json.dumps(res, indent=1))
