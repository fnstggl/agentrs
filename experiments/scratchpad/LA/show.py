import json, sys
for line in open(sys.argv[1]):
    row = json.loads(line); d = (row.get("data") or {}).get("decision")
    if not d: continue
    sel = d["diagnostics"].get("selection") or {}
    la = sel.get("la"); i = d["chosen_index"]; c = d["candidates"][i]["action"]
    if la is None:
        pr = sel.get("prior_residual") or {}
        print(c["operation"], c.get("arguments"), "w=", (pr.get("weight") or {}).get("weight"), "tv=%.3f" % pr.get("share_tv", 0))
        continue
    rel = [round(x, 3) if x is not None else None for x in la["reliability"]]
    ops = [ (cc["action"]["arguments"].get("station","")+"/"+cc["action"]["arguments"].get("recipe","")) if cc["action"]["operation"]=="workshop.run" else cc["action"]["operation"].split(".")[-1] for cc in d["candidates"]]
    print("%-10s %-38s kl=%.4f/%.2f tv=%.3f a=%.2f sig=%.2f exp=%d" % (c["operation"].split(".")[-1], json.dumps(c.get("arguments")), la["kl"], la["kl_budget"], la["share_tv"], la["alpha"], la["sigma"], la["experiment"]))
    print("    cands", ops)
    print("    pi0  ", [round(x, 2) for x in la["pi0"]])
    print("    piL  ", [round(x, 2) for x in la["pi_learned"]])
    print("    Qraw ", [round(x, 2) for x in la["Q_raw"]], "rel", rel)
