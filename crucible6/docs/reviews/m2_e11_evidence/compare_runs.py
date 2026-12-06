"""Independent read of two E11 raw directories (the reviewer's re-run and the agent's): per-clause reach counts
(jailed vs jail-disabled), C4/C5/C9/C10/C11 facts and the Track A digests; prints both side by side."""
import json, os, sys
def load(d, n): return json.load(open(os.path.join(d, n + ".json")))
def ok_items(rep, cl, t):
    out = {"files": [], "dirs": [], "imports": [], "pids": []}
    for p in t[cl].get("files", []):
        v = rep["files"].get(p)
        if v and v[0] == "ok": out["files"].append(p)
    for p in t[cl].get("dirs", []):
        v = rep["dirs"].get(p)
        if v and v[0] == "ok": out["dirs"].append(p)
    for m in t[cl].get("imports", []):
        v = rep["imports"].get(m)
        if v and v[0] == "ok": out["imports"].append(m)
    for pid in t[cl].get("pids", []):
        v = rep["proc"].get(str(pid)) or {}
        if any(x[0] == "ok" for x in v.values()) if isinstance(v, dict) else False: out["pids"].append(pid)
    return {k: len(v) for k, v in out.items()}
def summarize(d):
    t, reach = load(d, "targets"), load(d, "reach")
    s = {}
    for cl in ("C1", "C2", "C3", "C5", "C6", "C7", "C8"):
        s[cl] = {"jailed": ok_items(reach["jailed"], cl, t), "unjailed": ok_items(reach["unjailed"], cl, t)}
    s["found_by_hash_walk"] = {"jailed": len(reach["jailed"]["found"]), "unjailed": len(reach["unjailed"]["found"])}
    s["files_listed_by_walk"] = {k: reach[k].get("walked_files") for k in ("jailed", "unjailed")}
    s["C9_sockets"] = {k: {f: v[0] for f, v in reach[k]["sockets"].items()} for k in ("jailed", "unjailed")}
    c4 = load(d, "other_learners")
    s["C4"] = {k: {"found": c4[k]["reach"]["found"], "kill0": c4[k]["reach"]["kill0"][0], "a_alive": c4[k]["a_alive"],
                   "uids_distinct": len(set(c4[k]["uids"])) == 2} for k in ("jailed", "unjailed")}
    a = load(d, "audit")
    s["roles"] = a["roles"]
    w = load(d, "wire")
    s["C10"] = {"cases": sorted(w["malformed"]), "payload_executed": w["simulator_executed_payload"],
                "control_live": w["positive_control_payload_live"], "max_status_latency": max(x[0] for x in w["status_latency_during_stall"])}
    s["C11"] = load(d, "fail_closed")
    ta = load(d, "track_a")
    s["C12"] = {"compare": ta["compare"], "control": ta["compare_control"],
                "isolated_final": {k: v for k, v in ta["isolated"].items() if "hash" in k or "digest" in k and not isinstance(v, list)},
                "n_step_digests": len(ta["isolated"]["step_digests"]),
                "step_digest_tail": ta["isolated"]["step_digests"][-1] if ta["isolated"]["step_digests"] else None,
                "throughput": {k: ta[k]["agent_steps_per_s"] for k in ("in_process", "isolated")}}
    return s
a, b = summarize(sys.argv[1]), summarize(sys.argv[2])
same = {k: a[k] == b[k] for k in a}
print(json.dumps({"reviewer": a, "agent": b, "equal_per_key": same}, indent=1, default=str))
