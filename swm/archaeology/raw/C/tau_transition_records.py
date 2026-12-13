"""Demo: turn EE's tau-bench probing loop into explicit transition records with DB deltas
(the 'environment map' record our SWM wants). Reuses EE iwm_rollout.invoke + the same replay logic."""
import json, sys, copy, importlib.util
spec = importlib.util.spec_from_file_location("iwm", "/home/user/swm_ext/EarlyExperience_f39f970/envs/tau-bench/scripts/iwm_rollout.py")
iwm = importlib.util.module_from_spec(spec); spec.loader.exec_module(iwm)
from tau_bench.envs.retail.data import load_data

def delta(before, after):
    out = {}
    for table in before:
        b, a = before[table], after[table]
        ch = sorted(k for k in set(b) | set(a) if b.get(k) != a.get(k))
        if ch:
            out[table] = {k: {"field_changes": sorted(f for f in set(b.get(k, {})) | set(a.get(k, {}))
                                                     if (b.get(k) or {}).get(f) != (a.get(k) or {}).get(f))} for k in ch}
    return out

alts = {}
for l in open(sys.argv[2]):
    r = json.loads(l); alts[(r["task_id"], r["trial"], r["obs_idx"])] = r["alts"]
out = open(sys.argv[3], "w"); n = 0
for ti, line in enumerate(open(sys.argv[1])):
    if ti >= int(sys.argv[4]): break
    r = json.loads(line); data = load_data()
    for i, m in enumerate(r["traj"]):
        if m["role"] != "assistant": continue
        name, eargs, is_tool = iwm.expert_action_from_turn(m)
        snap = copy.deepcopy(data)
        for src, a in [("expert", {"name": name, "arguments": eargs})] + [("alt", x) for x in alts.get((r["task_id"], 0, i), [])]:
            if a["name"] == "respond": continue
            probe = copy.deepcopy(snap); obs = iwm.invoke(a["name"], a["arguments"], probe)
            out.write(json.dumps({"task_id": r["task_id"], "step": i, "kind": src, "tool": a["name"], "args": a["arguments"],
                                  "outcome": "error" if obs.startswith(("Error", "Unknown")) else "ok",
                                  "obs_head": obs[:160], "db_delta": delta(snap, probe)}) + "\n"); n += 1
        data = snap
        if is_tool: iwm.invoke(name, eargs, data)
print("records", n)
