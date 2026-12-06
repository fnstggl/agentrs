"""Reviewer's independent recomputation of E7/v3 pass/fail from a raw run directory, re-deriving each criterion from
the raw metrics and (for C7) directly from power.jsonl, against the registered thresholds. Does not call the runner's
criterion code. Usage: python recompute_e7.py <raw_dir> [<other_raw_dir>]"""
import json, os, sys
MIN_C1 = {"delivered_pairs": 5000, "range_non_deliveries": 5000, "line_of_sight_blocks": 200, "hear_far_deliveries": 500}
MIN_C2 = {"paid_checked": 5000, "unaffordable": 30}
MIN_C6 = {"transfer_e_ok": 400, "transfer_m_ok": 400, "transfer_failed": 100}
FAULT_KINDS = ("symbol_altered", "out_of_range_shown", "los_blocked_delivered", "utterance_charged_twice",
               "utterance_heat_on_neighbour", "non_energy_change_outside_cone", "transfer_creates_energy",
               "recv_off_by_one", "mark_erased_after_restore", "heard_count_off_by_one")
K = 3

def facts(d):
    r = json.load(open(os.path.join(d, "result.json")))
    cv = {c["id"]: c for c in r["criteria"]}
    f = {}
    v1 = cv["E7v3.C1"]["value"]
    f["C1.mismatch_fields"] = (v1["inbox_mismatch_pairs"], v1["heard_count_mismatch"], v1["observation_mismatches"])
    f["C1.coverage_ok"] = all(v1.get(k, 0) >= m for k, m in MIN_C1.items())
    f["C1.pass"] = sum(f["C1.mismatch_fields"]) == 0 and f["C1.coverage_ok"]
    f["C1.coverage"] = {k: v1.get(k) for k in MIN_C1}
    v2 = cv["E7v3.C2"]["value"]
    f["C2.pass"] = v2["exact"] + v2["expected_death"] + v2["unaffordable"] == v2["paid_checked"] + v2["unaffordable"] \
        and v2["paid_checked"] >= MIN_C2["paid_checked"] and v2["unaffordable"] >= MIN_C2["unaffordable"]
    f["C2.paid_checked"] = v2["paid_checked"]; f["C2.unaffordable"] = v2["unaffordable"]
    v3 = cv["E7v3.C3"]["value"]
    ca = v3.get("causes") or {}
    explained_by_causes = ca.get("speaker_death_events", 0) + sum(v for k, v in ca.items() if k.startswith("heat_threshold"))
    f["C3.pass"] = (v3["exact"] + v3["explained"] == v2["paid_checked"] and v3["unaffordable"] == v2["unaffordable"]
                    and explained_by_causes == v3["explained"] and "unexplained" not in v3 and "fail" not in v3)
    f["C3.exact"] = v3["exact"]; f["C3.explained"] = v3["explained"]; f["C3.causes"] = v3["causes"]
    f["C4"] = cv["E7v3.C4"]["value"]; f["C5"] = cv["E7v3.C5"]["value"]
    v6 = cv["E7v3.C6"]["value"]
    f["C6.mismatches"] = (v6["turn_mismatches"], v6["recv_mismatches"], v6["identity_violations"])
    f["C6.coverage_ok"] = all(v6.get(k, 0) >= m for k, m in MIN_C6.items())
    f["C6.pass"] = sum(f["C6.mismatches"]) == 0 and f["C6.coverage_ok"]
    f["C6.coverage"] = {k: v6.get(k) for k in MIN_C6}
    v8 = cv["E7v3.C8"]["value"]; f["C8.pass"] = v8["mismatching"] == 0 and v8["trajectories"] > 0; f["C8.trajectories"] = v8["trajectories"]
    v9 = cv["E7v3.C9"]["value"]; f["C9.pass"] = v9["failures"] == 0 and v9["support_mismatches"] == 0 and v9["worst_max_abs_diff"] <= 1e-6
    f["C9.ticks"] = v9["ticks"]; f["C9.worst"] = v9["worst_max_abs_diff"]
    # C7 recomputed directly from power.jsonl
    rows = [json.loads(l) for l in open(os.path.join(d, "power.jsonl"))]
    counts = next((x["counts"] for x in rows if x.get("kind") == "_applicable_counts"), {})
    per = {}
    for kind in FAULT_KINDS:
        rk = [x for x in rows if x.get("kind") == kind]
        det = sum(1 for x in rk if x.get("detected"))
        per[kind] = {"applicable": counts.get(kind), "injected": len(rk), "detected": det,
                     "pass": len(rk) >= K and det == len(rk) and counts.get(kind, 0) >= K}
    f["C7.per_kind"] = per
    f["C7.injected_total"] = sum(p["injected"] for p in per.values())
    f["C7.detected_total"] = sum(p["detected"] for p in per.values())
    f["C7.pass"] = all(p["pass"] for p in per.values())
    f["all_pass_recomputed"] = all(f[k] for k in ("C1.pass", "C2.pass", "C3.pass", "C6.pass", "C7.pass", "C8.pass", "C9.pass")) \
        and f["C4"] == {"D1": "8/8", "D2": "8/8"} and f["C5"] == "8/8"
    f["runner_verdict"] = r.get("version"), all(c["pass"] for c in r["criteria"])
    return f

if __name__ == "__main__":
    a = facts(sys.argv[1])
    if len(sys.argv) > 2:
        b = facts(sys.argv[2])
        diff = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
        print(json.dumps({"reviewer": a, "ws_o": b, "differences": diff}, indent=1, default=str))
    else:
        print(json.dumps(a, indent=1, default=str))
