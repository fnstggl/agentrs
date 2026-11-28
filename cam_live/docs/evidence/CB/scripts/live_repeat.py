"""Read-only analysis of the live planning run (attempt 3): where did the chosen actions come from, and how was
discord.modify_guild selected? Evaluation only."""
import json, sys, collections, statistics
path = sys.argv[1]
rows = []
with open(path) as f:
    for line in f:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        d = r.get("data", r).get("decision") or r.get("decision")
        if not d:
            continue
        rows.append(d)
print("decisions", len(rows))
src = collections.Counter()
mg = []
pchosen = []
bb_offered = []
for d in rows:
    ch = d["chosen"]; i = d["chosen_index"]; cands = d["candidates"]; probs = d["probabilities"]
    prov = ch.get("provenance", "")
    src[(ch["operation"], prov.split("+")[0])] += 1
    nb = sum(1 for c in cands if "backbone" in c["action"].get("provenance", "").split("+"))
    bb_offered.append(nb)
    pchosen.append(probs[i])
    sel = (d.get("diagnostics") or {}).get("selection") or {}
    vo = sel.get("value_only_probabilities")
    im = sel.get("imagination") or {}
    if ch["operation"] == "discord.modify_guild":
        ops = collections.Counter(c["action"]["operation"] for c in cands)
        q = [c.get("extras", {}).get("q_goal") for c in cands]
        mg.append({"p": round(probs[i], 3), "n": len(cands), "prov": prov, "max_p": round(max(probs), 3),
                   "ops_offered_modify": ops.get("discord.modify_guild", 0), "backbone_offered": nb,
                   "policy_share_tv": round(sel.get("policy_share_tv", 0), 3),
                   "im_share_tv": round(im.get("share_tv", 0) or 0, 3),
                   "q_chosen": q[i], "q_rank": sorted([x for x in q if x is not None], reverse=True).index(q[i]) if q[i] is not None else None,
                   "args": json.dumps(ch["arguments"])[:80], "exploration": d.get("exploration")})
print("chosen by (operation, source):")
for k, v in src.most_common(25):
    print("  ", v, k)
print("mean chosen probability", statistics.mean(pchosen), "median", statistics.median(pchosen))
print("backbone candidates offered per decision: mean", statistics.mean(bb_offered))
print("modify_guild decisions:", len(mg))
for m in mg:
    print("  ", m)
mass, vo_mass, uni, ptv, n_q0 = [], [], [], [], 0
ident = collections.Counter()
for d in rows:
    cands = d["candidates"]; probs = d["probabilities"]
    isb = ["backbone" in c["action"].get("provenance", "").split("+") for c in cands]
    mass.append(sum(p for p, b in zip(probs, isb) if b))
    uni.append(sum(isb) / len(cands))
    sel = (d.get("diagnostics") or {}).get("selection") or {}
    vo = sel.get("value_only_probabilities")
    if vo:
        vo_mass.append(sum(p for p, b in zip(vo, isb) if b))
    if "policy_share_tv" in sel:
        ptv.append(sel["policy_share_tv"])
    cal = sel.get("calibration") or {}
    if cal.get("n", 0) == 0:
        n_q0 += 1
    ch = d["chosen"]
    ident[json.dumps([ch["operation"], ch["arguments"]], sort_keys=True)] += 1
print("probability mass on backbone-written candidates per decision: mean", round(statistics.mean(mass), 3),
      "(their share of the offered set", round(statistics.mean(uni), 3), ")")
print("policy share (TV) mean", round(statistics.mean(ptv), 4) if ptv else None, "decisions with an empty calibration", n_q0)
rep = sum(v - 1 for v in ident.values() if v > 1)
print("identical re-executions", rep, "most repeated:", [(v, k[:90]) for k, v in ident.most_common(4)])
tot = collections.Counter(d["chosen"].get("provenance", "").split("+")[0] for d in rows)
print("chosen by source (all decisions):", dict(tot))
