"""G4-core: per CB evaluation run (runs/cam_live/cb/**/obj*/decisions.jsonl, read-only), the selection rules actually
applied and the largest residual weights (CAM's goal residual, CB2's execution residual).
Usage: python -I cb_rules.py <runs/cam_live/cb>"""
import collections, glob, json, os, sys
root = sys.argv[1]
tot = collections.Counter()
for f in sorted(glob.glob(os.path.join(root, "*", "*", "obj*", "decisions.jsonl")) +
                glob.glob(os.path.join(root, "*", "*", "*", "obj*", "decisions.jsonl"))):
    c, wmax, exw = collections.Counter(), 0.0, 0.0
    for line in open(f):
        try:
            d = json.loads(line)["data"]["decision"]
        except (ValueError, KeyError):
            continue
        c[d["exploration"]] += 1
        pr = ((d.get("diagnostics") or {}).get("selection") or {}).get("prior_residual") or {}
        if "weight" in pr:
            wmax = max(wmax, pr["weight"]["weight"])
        if "exec_weight" in pr:
            exw = max(exw, pr["exec_weight"]["weight"])
    if c.get("backbone_prior"):
        tot.update(c)
        print(os.path.relpath(f, root), dict(c), "goal_w_max", wmax, "exec_w_max", round(exw, 3))
print("TOTAL over runs with backbone_prior decisions", dict(tot))
