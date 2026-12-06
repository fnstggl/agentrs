"""Reviewer's recomputation of E6/v2 from the RAW worlds.jsonl (own code; Wilson and bootstrap re-implemented)."""
import json, math, sys, collections
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]
by = collections.defaultdict(list)
for r in rows: by[r["set"]].append(r)
def wilson(k, n, z=1.959963984540054):
    if n == 0: return (None, None)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))
out = {}
ref_seeds = {r["seed_used"] for r in by["REF"]}
dup = [r for r in by["SAME"] if r["seed_used"] in ref_seeds]
by["SAME"] = [r for r in by["SAME"] if r["seed_used"] not in ref_seeds]
out["C1"] = {n: len(by[n]) for n in ("REF", "SAME", "OOD-LAW", "OOD-CHEM")}
out["C1"]["same_dropped"] = len(dup)
out["C1"]["all_rows_valid_nonempty_R"] = all(r["rx_cond_rows"] == r["R"] and all(r["valid"]) and all(r["non_empty"]) for r in rows)
V = {f for r in by["REF"] for f in r["fp"]["skeleton"]}
out["REF_vocabulary"] = len(V)
# saturation of the REF vocabulary (worlds in seed order)
seen, curve, last_new_world, cond_i, last_new_cond = set(), [], None, 0, None
counts = collections.Counter()
for j, r in enumerate(sorted(by["REF"], key=lambda r: r["seed"])):
    for f in r["fp"]["skeleton"]:
        cond_i += 1; counts[f] += 1
        if f not in seen: seen.add(f); last_new_world, last_new_cond = j + 1, cond_i
out["REF_saturation"] = {"conditions": cond_i, "last_new_skeleton_at_world": last_new_world, "at_condition": last_new_cond,
                         "skeletons_seen_once": sum(1 for c in counts.values() if c == 1), "seen_twice": sum(1 for c in counts.values() if c == 2),
                         "good_turing_unseen_mass": round(sum(1 for c in counts.values() if c == 1) / cond_i, 5),
                         "rarest_counts": sorted(counts.values())[:6]}
def unseen(r): return [i for i, f in enumerate(r["fp"]["skeleton"]) if f not in V]
for n in ("SAME", "OOD-LAW", "OOD-CHEM"):
    k = sum(1 for r in by[n] if unseen(r)); out[f"world_unseen_{n}"] = (k, len(by[n]), wilson(k, len(by[n])))
a = np.array([1.0 if unseen(r) else 0.0 for r in by["OOD-LAW"]]); b = np.array([1.0 if unseen(r) else 0.0 for r in by["SAME"]])
g = np.random.default_rng(6); diffs = a[g.integers(0, len(a), (10000, len(a)))].mean(1) - b[g.integers(0, len(b), (10000, len(b)))].mean(1)
out["C5_diff"] = (round(a.mean() - b.mean(), 4), [round(x, 4) for x in np.percentile(diffs, [2.5, 97.5])])
ood = by["OOD-LAW"]
nov = [(r, i) for r in ood for i in unseen(r)]
k_nc = sum(1 for r, i in nov if r["nontrivial"]["constancy"][i] == "non_constant")
out["C6"] = (k_nc, len(nov), wilson(k_nc, len(nov)), dict(collections.Counter(r["nontrivial"]["constancy"][i] for r, i in nov)))
k_fc = sum(1 for r in ood if any(r["nontrivial"]["firing_changed"][i] for i in unseen(r)))
out["C7"] = (k_fc, len(ood), wilson(k_fc, len(ood)))
iso = [r for r in ood if r["nontrivial"].get("isolated")]
k_own = sum(1 for r in iso if any(r["nontrivial"]["firing_changed_isolated"][i] for i in r["nontrivial"]["isolated"]))
out["D5_isolated_own"] = (k_own, len(iso), wilson(k_own, len(iso)), "over all 200:", wilson(k_own, len(ood)))
out["isolated_equals_unseen"] = all(r["nontrivial"].get("isolated", []) == unseen(r) for r in ood)
# nature of the firing changes on unseen-skeleton reactions (D5 attribution)
kinds = collections.Counter()
for r in iso:
    nt = r["nontrivial"]
    for i in nt["isolated"]:
        w, wo = nt["fired_with"][i], nt["fired_without_isolated"][i]
        if w == wo: kinds["unchanged"] += 1
        elif w == 0: kinds["blocked_completely(with=0)"] += 1
        elif w < wo: kinds["reduced_not_blocked"] += 1
        else: kinds["increased"] += 1
out["D5_reaction_level"] = dict(kinds)
# worlds whose D5 change is only via complete blocking
only_block = sum(1 for r in iso if any(r["nontrivial"]["firing_changed_isolated"][i] for i in r["nontrivial"]["isolated"])
                 and all(r["nontrivial"]["fired_with"][i] == 0 for i in r["nontrivial"]["isolated"] if r["nontrivial"]["firing_changed_isolated"][i]))
out["D5_worlds_where_every_change_is_complete_blocking"] = only_block
# C7 vs D5: worlds counted by C7 but not by D5 (change only through other conditions / trajectory divergence)
c7 = {id(r) for r in ood if any(r["nontrivial"]["firing_changed"][i] for i in unseen(r))}
d5 = {id(r) for r in iso if any(r["nontrivial"]["firing_changed_isolated"][i] for i in r["nontrivial"]["isolated"])}
out["C7_not_D5"], out["D5_not_C7"] = len(c7 - d5), len(d5 - c7)
# size: is unseen == beyond default limits?
LIM = (8, 4)
beyond = lambda r, i: r["size"][i] > LIM[0] or r["depth"][i] > LIM[1]
allc = [(r, i) for r in ood for i in range(len(r["fp"]["skeleton"]))]
out["OOD_conditions"] = len(allc)
out["unseen_within_limits"] = sum(1 for r, i in nov if not beyond(r, i))
out["beyond_limits_total"] = sum(1 for r, i in allc if beyond(r, i))
out["beyond_limits_but_seen"] = sum(1 for r, i in allc if beyond(r, i) and r["fp"]["skeleton"][i] in V)
out["worlds_with_a_beyond_limit_condition"] = sum(1 for r in ood if any(beyond(r, i) for i in range(len(r["fp"]["skeleton"]))))
out["distinct_unseen_skeletons"] = len({r["fp"]["skeleton"][i] for r, i in nov})
out["distinct_unseen_ops_level"] = len({r["fp"]["ops"][i] for r, i in nov})
out["ops_level_unseen_but_skeleton_seen"] = sum(1 for r in ood for i in range(len(r["fp"]["ops"])) if r["fp"]["skeleton"][i] in V and r["fp"]["ops"][i] not in {f for x in by["REF"] for f in x["fp"]["ops"]})
# fields: excitation / bonds present in the sampled fields?
for n in ("SAME", "OOD-LAW", "OOD-CHEM"):
    X = [r for r in by[n] if "nontrivial" in r]
    out[f"field_occupancy_{n}"] = {"worlds": len(X), "worlds_with_any_excited_sample": sum(r["nontrivial"]["excited_cell_samples"] > 0 for r in X),
                                   "worlds_with_any_bond_sample": sum(r["nontrivial"]["bond_cell_samples"] > 0 for r in X)}
# admission tries
for n in ("REF", "SAME", "OOD-LAW", "OOD-CHEM"):
    X = by[n]
    reasons = collections.Counter(tuple(rr) for r in X for rr in r["rejection_reasons"])
    out[f"tries_{n}"] = {"mean": round(sum(r["tries"] for r in X) / len(X), 3), "max": max(r["tries"] for r in X),
                        "rejection_reason_sets": {"+".join(k): v for k, v in reasons.most_common(8)},
                        "first_reason": dict(collections.Counter(rr[0] for r in X for rr in r["rejection_reasons"]).most_common(8)),
                        "R_hist": dict(sorted(collections.Counter(r["R"] for r in X).items()))}
print(json.dumps(out, indent=1, default=str))
