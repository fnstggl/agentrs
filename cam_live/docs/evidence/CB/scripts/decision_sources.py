"""Where the chosen actions of a competence run came from (evaluation only): per objective directory of a run, the
provenance of the chosen action, the probability mass on backbone-written candidates, the policy's and imagination's
share of the decision (thompson_policy), and for backbone_prior the share of CAM's residual and the weight."""
import glob, json, os, statistics, sys, collections

def summarise(run_dir):
    out = {}
    for d in sorted(glob.glob(os.path.join(run_dir, "obj*"))):
        p = os.path.join(d, "decisions.jsonl")
        if not os.path.exists(p):
            continue
        rows = []
        for line in open(p):
            try:
                rows.append(json.loads(line)["data"]["decision"])
            except Exception:
                pass
        if not rows:
            continue
        src = collections.Counter(r["chosen"].get("provenance", "").split("+")[0] for r in rows)
        mass, ptv, itv, rtv, w, rules = [], [], [], [], [], collections.Counter()
        for r in rows:
            isb = ["backbone" in c["action"].get("provenance", "").split("+") for c in r["candidates"]]
            mass.append(sum(p for p, b in zip(r["probabilities"], isb) if b))
            sel = (r.get("diagnostics") or {}).get("selection") or {}
            rules[r.get("exploration")] += 1
            if "policy_share_tv" in sel:
                ptv.append(sel["policy_share_tv"])
            im = sel.get("imagination") or {}
            if "share_tv" in im:
                itv.append(im["share_tv"])
            pr = sel.get("prior_residual") or {}
            if "share_tv" in pr:
                rtv.append(pr["share_tv"])
                w.append((pr.get("weight") or {}).get("weight", 0.0))
        m = lambda x: round(statistics.mean(x), 4) if x else None
        out[os.path.basename(d)] = {"decisions": len(rows), "chosen_by_source": dict(src), "rules": dict(rules),
                                    "mass_on_backbone_candidates": m(mass), "policy_share_tv": m(ptv),
                                    "imagination_share_tv": m(itv), "cam_residual_share_tv": m(rtv),
                                    "residual_weight_max": max(w) if w else None,
                                    "candidates_per_decision": m([len(r["candidates"]) for r in rows]),
                                    "backbone_candidates_per_decision": m([sum("backbone" in c["action"].get("provenance", "").split("+") for c in r["candidates"]) for r in rows])}
    return out

res = {r.rstrip("/").split("/gpu/")[-1]: summarise(r) for r in sys.argv[2:]}
json.dump(res, open(sys.argv[1], "w"), indent=1)
print(json.dumps(res, indent=1))
