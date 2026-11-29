import json, sys, os, glob
run = sys.argv[1]
for od in sorted(glob.glob(os.path.join(run, "obj*"))):
    rows = []
    for line in open(os.path.join(od, "decisions.jsonl")):
        d = (json.loads(line).get("data") or {}).get("decision")
        if d: rows.append(d)
    if not rows: continue
    ops = []
    for d in rows:
        a = d["chosen"]; ops.append(a["arguments"].get("station", "") + a["arguments"].get("recipe", "") if a["operation"] == "workshop.run" else a["operation"][9:12])
    la = (rows[-1]["diagnostics"].get("selection") or {}).get("la")
    tail = ""
    if la:
        kls = [((r["diagnostics"].get("selection") or {}).get("la") or {}).get("kl", 0) for r in rows]
        tail = "W=%s budget=%.3f meanKL=%.3f coef=%s val=%s" % ([round(x, 2) for x in la["wealth_learned"]], la["kl_budget"], sum(kls) / len(kls), {k[:12]: round(v, 2) for k, v in la["coef"].items()}, la["validated"])
    print(os.path.basename(od), len(rows), " ".join(ops), tail)
