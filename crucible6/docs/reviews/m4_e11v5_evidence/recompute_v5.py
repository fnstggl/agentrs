"""Reviewer's own recomputation of E11/v5 from a raw directory: C1-C15 with the E11/v4.1 recompute
(../m3_e11v41_evidence/recompute_v41.py) and C16-C18 here, independent of crucible6.iso.e11.check.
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
    la = L(d, "leak_audit"); a = la["audited"]
    f["C18.patterns"] = la["patterns"]["n"]; f["C18.mechanism_programs"] = len(la["patterns"]["canonical"])
    f["C18.hits"] = {"frames_to": a["frames_to_learner"]["hits"], "frames_from": a["frames_from_learner"]["hits"],
                     "control": a["control_input"], "files": a["files"]["hits"], "memory": a["memory"]["hits"]}
    f["C18.scanned"] = {"frame_bytes": a["frames_to_learner"]["bytes"], "files": a["files"]["files"], "memory_bytes": a["memory"]["bytes"]}
    f["C18.library_coincidences"] = len(a["files"].get("library_coincidences", {}))
    pc = la["positive_control"]; fr, cn = pc["planted"]["frame"], pc["planted"]["control"]
    f["C18.control_found"] = {"frame_in_frames": fr in pc["frames_to_learner"]["hits"], "frame_in_memory": any(fr in v for v in pc["memory"]["hits"].values()),
                              "frame_in_files": any(fr in v for v in pc["files"]["hits"].values()), "ctl_in_ctl": cn in pc["control_input"],
                              "ctl_in_memory": any(cn in v for v in pc["memory"]["hits"].values()), "ctl_in_files": any(cn in v for v in pc["files"]["hits"].values())}
    return f

if __name__ == "__main__":
    a = facts(sys.argv[1])
    if len(sys.argv) > 2:
        b = facts(sys.argv[2])
        diff = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
        print(json.dumps({"reviewer": a, "ws_o": b, "differences": diff}, indent=1, default=str))
    else:
        print(json.dumps(a, indent=1, default=str))
