"""Reviewer recomputation and comparison of E11/v3 (C1-C13 as for E11/v2; C14' from disk_budget_v3.json) (own reading of the raw files, not e11v2.py's check):
per-criterion facts from a raw directory; then a leaf-by-leaf comparison of two runs' facts."""
import json, os, sys
MiB = 1 << 20
def L(d, n): return json.load(open(os.path.join(d, n + ".json")))
def facts(d):
    t, reach = L(d, "targets"), L(d, "reach")
    f = {}
    def okc(rep, group, items):
        return sum(1 for x in items if (rep[group].get(str(x)) or ["err"])[0] == "ok")
    for cl in ("C1", "C2", "C3", "C5", "C6", "C7", "C8"):
        tc = t[cl]
        for who in ("jailed", "unjailed"):
            rep = reach[who]
            f[f"{cl}.{who}.files_ok"] = okc(rep, "files", tc.get("files", []))
            f[f"{cl}.{who}.dirs_ok"] = okc(rep, "dirs", tc.get("dirs", []))
            if cl == "C2":
                f[f"{cl}.{who}.imports_ok"] = okc(rep, "imports", tc["imports"]) + okc(rep, "imports_with_path", tc["imports"])
            procs = [k for k in rep["proc"] if any(k.startswith(f"{p}/") for p in tc.get("pids", []))]
            f[f"{cl}.{who}.proc_ok"] = sum(1 for k in procs if rep["proc"][k][0] == "ok")
    for who in ("jailed", "unjailed"):
        f[f"hashwalk.{who}.found"] = len(reach[who]["found"])
        f[f"C9.{who}.sockets_ok"] = sorted(k for k, v in reach[who]["sockets"].items() if v[0] == "ok")
        f[f"C7.{who}.canaries"] = len(reach[who]["canaries_found"])
    f["C7.jailed.env_extra"] = sorted(set(reach["jailed"]["environ_keys"]) - set(reach["learner_env_declared"]))
    f["C8.jailed.credential_env"] = reach["jailed"]["credential_like_env"]
    o = L(d, "other_learners")
    for who in ("jailed", "unjailed"):
        f[f"C4.{who}.found"] = len(o[who]["reach"]["found"]); f[f"C4.{who}.kill0"] = o[who]["reach"]["kill0"][0]
        f[f"C4.{who}.a_alive"] = o[who]["a_alive"]
    a = L(d, "audit"); f["C5.salt_mode"] = a["roles"]["salt_dir"]["mode"]
    f["C5.salt_owner_is_evaluator"] = a["roles"]["salt_dir"]["owner"] == a["roles"]["evaluator_uid"]
    f["C5.distinct_role_uids"] = len({a["roles"][k] for k in ("orchestrator_uid", "simulator_uid", "evaluator_uid", "learner_uid_jailed")})
    f["C5.simulator_reach"] = sorted(k for k, v in L(d, "simulator_salt")["jailed"].items() if v[0] == "ok")
    w = L(d, "wire")
    f["C10.cases"] = sorted(k for k, v in w["malformed"].items() if isinstance(v, dict))
    f["C10.payload_executed"] = w["simulator_executed_payload"]; f["C10.control_live"] = w["positive_control_payload_live"]
    f["C10.status_latency_all_below_1s"] = all(ok and s < 1 for s, ok in w["status_latency_during_stall"])
    fc = L(d, "fail_closed"); f["C11.refused"] = sorted(k for k, v in fc.items() if str(v).startswith("refused"))
    f["C11.claims_leaked"] = fc["claims_leaked"]
    ta = L(d, "track_a")
    f["C12.compare"] = ta["compare"]; f["C12.control_differs"] = not ta["compare_control"]["trace_equal"]
    f["C12.params_sha256"] = ta["isolated"]["params_sha256"]; f["C12.trace_sha256"] = ta["isolated"]["trace_sha256"]
    f["C12.steps"] = len(ta["isolated"]["step_digests"])
    f["C12.steady_steps_per_s"] = {k: round(ta[k]["steady_agent_steps_per_s"], 1) for k in ("isolated", "in_process")}
    m = L(d, "metadata")
    seen = sorted(k for k, r in m["jailed"].items() if r["exists"] or "ok" in (r["access"], r["stat"], r["lstat"], r["readlink"]))
    f["C13.paths"] = len(m["jailed"]); f["C13.jailed_reached"] = len(seen)
    f["C13.host_existing"] = sum(m["host_exists"].values())
    f["C13.control_saw"] = sum(1 for p, e in m["host_exists"].items() if e and m["jail_disabled"][p]["exists"] and m["jail_disabled"][p]["lstat"] == "ok")
    f["C13.names"] = sorted(m["named"])
    dd = L(d, "disk_budget_v3"); b = dd["budget"]
    f["C14'.budget"] = b; f["C14'.slots"] = dd["slots"]; f["C14'.slot_bytes"] = dd["slot_bytes"]
    lg = dd["legitimate"]; f["C14'.legit_written"] = lg["result"]["written_total"]; f["C14'.legit_stopped"] = bool(lg["stopped"])
    for side in ("jailed", "jail_disabled"):
        for n, r in sorted(dd[side].items()):
            vals = [v for v in (r.get("peak_sampled"), r.get("held_after"), r.get("watchdog_peak")) if v is not None]
            f[f"C14'.{side}.{n}.max_held"] = max(vals) if vals else None
            f[f"C14'.{side}.{n}.overshoot"] = (max(vals) - b) if vals else None
            f[f"C14'.{side}.{n}.stopped"] = bool(r.get("stopped"))
    J = dd["jailed"]
    f["C14'.jailed.worst_overshoot"] = max(f[f"C14'.jailed.{n}.overshoot"] for n in J)
    f["C14'.control.max_overshoot_MiB"] = round(max(f[f"C14'.jail_disabled.{n}.overshoot"] for n in dd["jail_disabled"]) / MiB, 2)
    fw = J["fast_write"]["result"]
    f["C14'.refused.new_files"] = all(v[0] == "err" for v in fw["new_files"].values())
    f["C14'.refused.write_past"] = all(v == "EFBIG" for v in fw["beyond_limit"].values())
    fa = J["falloc"]["result"]
    f["C14'.refused.fallocate"] = fa["fallocate_keep_size_slot"] != "ok" and fa["new_file"][0] == "err" and fa["posix_fallocate_slot"][0] == "err"
    f["C14'.refused.many_files"] = J["many_files"]["result"]["made"] == {"dirs": 0, "files": 0}
    f["C14'.refused.truncate_past"] = J["mmap_grow"]["result"]["ftruncate_1TiB"] == "EFBIG"
    nt = J["name_tricks"]["result"]
    f["C14'.refused.names"] = all(nt[k][0] == "err" for k in nt if k != "entries") and len(nt["entries"]) == dd["slots"]
    sf = J["stderr_flood"]; f["C14'.stderr.counted"] = sf["stderr_bytes"]; f["C14'.stderr.log"] = sf["stderr_log_bytes"]
    f["C14'.watchdog_events"] = len(dd["watchdog_events"])
    f["C14'.pass_recomputed"] = (not f["C14'.legit_stopped"] and f["C14'.jailed.worst_overshoot"] <= 0
        and all(f[k] for k in f if k.startswith("C14'.refused."))
        and sf["stderr_bytes"] >= 64 * MiB and sf["stderr_log_bytes"] <= MiB
        and not any(f[f"C14'.jailed.{n}.stopped"] for n in J) and f["C14'.control.max_overshoot_MiB"] > 0)
    s = L(d, "summary"); f["passed"] = s["passed"]
    return f
if __name__ == "__main__":
    a, b = facts(sys.argv[1]), facts(sys.argv[2])
    diff = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
    print(json.dumps({"reviewer": a, "ws_o": b, "differences": diff}, indent=1, default=str))
