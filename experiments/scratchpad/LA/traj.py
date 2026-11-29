import json, sys
for p in sys.argv[1:]:
    r = json.load(open(p))
    rows = []
    for o in r.get("objectives", []):
        s = o.get("la_summary") or {}
        lv = s.get("learned_vs_prior") or {}
        inf = (o.get("influence") or {}).get("decisions") or []
        kl = sum(float(d.get("kl") or 0) for d in inf) / max(1, len(inf))
        bud = [d.get("kl_budget") for d in inf if d.get("kl_budget") is not None]
        sk = s.get("skill") or {}
        ok = sk.get("action.succeeded") or {}
        w = o.get("workshop") or {}
        rows.append("obj%d W+=%.2f KL=%.3f budget=%.2f rho(ok)=%.2f auc(ok)=%s q=%.3f pol=%.3f prior=%.3f ref=%.2f" % (
            len(rows), lv.get("wealth_better", 1.0), kl, max(bud) if bud else 0.0, (ok.get("rho_raw") or 0) + (ok.get("rho_cal") or 0),
            ("%.2f" % ok["auc"]) if ok.get("auc") is not None else "-", w.get("mean_quality", 0), w.get("policy_quality", 0),
            w.get("prior_quality", 0), w.get("refused_rate", 0)))
    print("==", r["arm"], r["seed"]); print("\n".join(rows))
