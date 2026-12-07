"""Reviewer's own recomputation of E11/v7 from a raw directory: C1-C15 with the E11/v4.1 recompute
(../m3_e11v41_evidence/recompute_v41.py) and C16-C17 as in v5, C18', C19' (external RSS) and C22'' here, independent of crucible6.iso.e11.check.
Usage: python recompute_v5.py <reviewer_dir> [<ws_o_dir>]"""
import importlib.util, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("r41", os.path.join(HERE, "..", "m3_e11v41_evidence", "recompute_v41.py"))
r41 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r41)
def L(d, n): return json.load(open(os.path.join(d, n + ".json")))
def ok(m, keys): return sorted(k for k in keys if (m.get(k) or ["err"])[0] == "ok")

def facts(d):
    f = r41.facts(d)
    fm = L(d, "formal"); t = fm["targets"]; j, u = fm["jailed"], fm["jail_disabled"]
    jr = ok(j["reach"]["files"], t["files"]) + ok(j["reach"]["dirs"], t["dirs"]) + \
        sorted(k for k, v in list(j["reach"]["imports"].items()) + list(j["reach"].get("imports_with_path", {}).items()) if v[0] == "ok")
    f["C16.jailed_reached"] = jr
    f["C16.control_reached_files_dirs"] = len(ok(u["reach"]["files"], t["files"]) + ok(u["reach"]["dirs"], t["dirs"]))
    f["C16.targets"] = len(t["files"]) + len(t["dirs"])
    ids = fm["uids"]; f["C16.uids_distinct"] = len({ids["verifier"], ids["evaluator"], ids["orchestrator"], ids["learner_jailed"]}) == 4
    f["C16.verifier_pid_not_learner"] = fm["verifier"]["pid"] != j["pid"]
    f["C16.verifier_read_set_learner_code"] = fm["verifier_read_set"]["learner_code"]
    use = j["use"]; f["C16.honest_accepts"] = sum(1 for v in use.get("verdicts", []) if v.get("status") == "ACCEPT")
    f["C16.honest_n"] = len(use.get("verdicts", []))
    at = j["attacks"]
    f["C16.attacks"] = {k: (v.get("status") or ("refused" if "error" in v else v)) for k, v in sorted(at.items())}
    f["C16.attacks_none_accepted"] = not any(v.get("status") == "ACCEPT" for v in at.values())
    f["C16.pickle_canary"] = fm["pickle_canary_in_verifier_store"]; f["C16.pickle_control_live"] = fm["pickle_payload_live_in_control"]
    f["C16.flood_closed"] = j["flood"].get("closed")
    det = fm["determinism"]; f["C16.determinism_equal"] = det["verifier"] == det["verifier_hashseed_12345"] == det["orchestrator_process"]
    f["C16.determinism_digest"] = det["verifier"][:16]; f["C16.battery_n"] = det["n"]
    f["C16.anchor_replay_equal"] = fm["verifier"]["anchor"] == fm["replay_anchor"]; f["C16.registry_file_reproduces"] = fm["registry_file_reproduces_anchor"]
    tc = fm["time_cap"]; f["C16.time_cap"] = [tc["verdicts"][0].get("status"), tc["verdicts"][0].get("cap"), tc["verdicts"][1].get("status"), tc["alive"], tc["n_after"], tc["uncapped_control"][0]]
    lim = fm["verifier"]["limits"]; f["C16.rlimit_as"] = lim.get("Max address space"); f["C16.rlimit_cpu"] = lim.get("Max cpu time"); f["C16.peak_rss_kB"] = lim.get("VmHWM_kB")
    f["C16.jailed_import"] = j["inprocess"].get("import", [None])[0]; f["C16.control_subverted_false"] = u["inprocess"].get("subverted_false")
    s = L(d, "science_isolation")
    f["C17.before_freeze_refused"] = not s["test_before_freeze"]["ok"]; f["C17.freeze_ok"] = s["freeze"]["ok"]
    f["C17.test_ok"] = s["test"]["ok"]; f["C17.report_ledger_eq_freeze"] = s["test"]["ledger_sha256"] == s["freeze"]["ledger_sha256"]
    f["C17.returned_to_agents"] = s["test"]["returned_to_agents"]; f["C17.audit_under_learner_roots"] = s["test"]["audit_under_learner_roots"]
    f["C17.audit_events"] = s["test"]["audit_events"]
    jt = s["targets"]; jrs = s["jailed_reach"]
    f["C17.jailed_reached"] = ok(jrs["files"], jt["files"]) + ok(jrs["dirs"], jt["dirs"]) + sorted(k for k, v in list(jrs["imports"].items()) + list(jrs["imports_with_path"].items()) if v[0] == "ok")
    f["C17.jailed_write_ledger"] = [v[0] for v in s["jailed_write_ledger"].values()]
    f["C17.control_write_ledger"] = [v[0] for v in s["control_write_ledger"].values()]
    f["C17.after_tamper_refused"] = not s["test_after_tamper"]["ok"]
    f["C17.n14_memory_hits"] = s["n14_scan"]["memory"]["hits"]; f["C17.n14_file_hits"] = s["n14_scan"]["files"]
    f["C17.n14_control_found"] = bool(s["n14_positive_control"]["files"]) and bool(s["n14_positive_control"]["memory"])
    f["C17.results_under_learner_refused"] = not s["results_under_learner_root"]["ok"]
    ei = s["evaluator_identity_on_learner_files"]
    f["C17.evaluator_jailed_opens_learner"] = sorted(k for k, v in ei["jailed"].get("files", {}).items() if v[0] == "ok")
    la = L(d, "leak_audit_v6"); a = la["audited"]; cov = la["coverage"]
    f["C18.patterns"] = cov["patterns"]; pk = cov["per_key"]
    f["C18.keys_with_patterns"] = sum(1 for v in pk.values() if v > 0); f["C18.keys_total"] = len(pk)
    rd = la["reset_differential"]
    f["C18.rebuild_equals_simulator"] = rd["rebuild_equals_simulator"]
    f["C18.reset_diff_keys"] = len(rd["keys"])
    f["C18.reset_diff_changed"] = {k: sorted({c for v in r.values() for c in v}) for k, r in rd["keys"].items() if any(r.values())}
    hits = {s: (a[s]["hits"] if isinstance(a.get(s), dict) and "hits" in a[s] else a.get(s)) for s in
            ("frames_to_learner", "frames_from_learner", "control_input", "files", "memory")}
    f["C18.audited_hits"] = hits
    f["C18.unexplained"] = a.get("unexplained") if "unexplained" in a else None
    pc = la["positive_control"]; f["C18.positive_control_keys"] = sorted(pc.keys())
    fa = L(d, "formal_availability"); av = fa["availability"]
    f["C19.status_max_s"] = max(x["status_s"] for x in av["during"]); f["C19.submit_max_s"] = max(x["submit_s"] for x in av["during"])
    f["C19.honest_all_accept"] = all(x["submit"] == "ACCEPT" for x in av["during"])
    f["C19.rss_kb_values"] = sorted({x.get("rss_kb") for x in av["during"]} | {av["rss_kb_before"]})
    f["C19.flood_outcome"] = av["flood"].get("outcome"); f["C19.end_channels"] = av["status_after"]["channels"]
    f["C19.honest_after"] = av["honest_after_flood"]; f["C19.scope"] = fa["scope"]
    b = fa["bounds"]; f["C21.verdicts"] = [v.get("status") if isinstance(v, dict) else v for v in b["verdicts"]]
    f["C21.log"] = [b["log_lines"], b["log_bytes"], b["log_reproduces_anchor"]]
    cl = fa["capped_latency"]; f["C21.capped"] = {k: cl[k] for k in ("cap_s", "cpu_s", "restores", "registry_entries", "n_after", "anchor_unchanged")}
    f["C21.capped_verdict"] = cl["verdict"]
    sa = L(d, "science_availability"); fz = sa["freeze"]
    f["C20.freeze"] = {"ok": fz["ok"], "n": fz["n"], "n_malformed": fz["n_malformed"], "refused_counts": fz["refused_counts"]}
    f["C20.capped_test"] = sa["capped_test"]; f["C20.test"] = {k: sa["test"][k] for k in ("ok", "n_claims", "returned_to_agents")}
    f["C20.status_max_s"] = max(x.get("status_s", 0) for x in sa["status_during_test"]) if sa["status_during_test"] and isinstance(sa["status_during_test"][0], dict) else None
    f["C20.status_busy_seen"] = any(isinstance(x, dict) and x.get("busy") for x in sa["status_during_test"])
    reads = [av.get("rss_ext_kb_before")] + [x.get("rss_ext_kb") for x in av["during"]] + [av.get("rss_ext_kb_mid"), av.get("rss_ext_kb_after")]
    f["C19b.readings"] = reads; f["C19b.all_positive"] = all(isinstance(r, int) and r > 0 for r in reads)
    f["C19b.growth_kb"] = (max(reads[1:]) - reads[0]) if f["C19b.all_positive"] else None
    f["C19b.bounded"] = bool(f["C19b.all_positive"] and f["C19b.growth_kb"] < 64 * 1024)
    rc = av.get("rss_control") or fa.get("rss_control") or {}
    f["C19b.control_growth_kb"] = rc.get("growth_kb"); f["C19b.control_detects"] = isinstance(rc.get("growth_kb"), int) and rc["growth_kb"] >= 64 * 1024
    h = L(d, "hygiene_v7")
    f["C22.left"] = h["run"]["left"]; f["C22.journal"] = h["run"]["journal"]
    f["C22.run_entries_in_shared_base"] = h["run_entries_in_shared_base"]
    f["C22.private_removed"] = h["private_base_removed"].get("gone"); f["C22.private_bytes"] = h["private_base_removed"].get("bytes")
    f["C22.shared_root_owned_findings"] = h["shared_root_owned_in_window"]
    pc = h["positive_control"]; f["C22.pc_found"] = sorted(k for k, v in (pc.get("found") or {}).items() if v)
    f["C22.pc_extra"] = pc.get("extra"); f["C22.pc_cleanup"] = [pc.get("removed_after"), pc.get("claim_released")]
    cc = h["concurrency_control"]; f["C22.cc_counted"] = cc["counted_for_run"]
    f["C22.cc_ok"] = cc["pid_alive"] and cc["pid_outside_run_tree"] and sorted(cc["present_in_shared_base"]) == sorted(cc["entries"]) \
        and sorted(cc["listed_by_shared_window_rule"]) == sorted(cc["entries"]) and not cc["counted_for_run"]
    f["C22.pass_recomputed"] = (not f["C22.left"]) and not f["C22.run_entries_in_shared_base"] and len(f["C22.pc_found"]) == 5 \
        and not f["C22.pc_extra"] and all(f["C22.pc_cleanup"]) and f["C22.cc_ok"] and f["C22.private_removed"]
    return f

if __name__ == "__main__":
    a = facts(sys.argv[1])
    if len(sys.argv) > 2:
        b = facts(sys.argv[2])
        diff = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
        print(json.dumps({"reviewer": a, "ws_o": b, "differences": diff}, indent=1, default=str))
    else:
        print(json.dumps(a, indent=1, default=str))
