"""G4-ops probe p01: recount the live planning attempts from the run directories (read-only) and compare with the
README of docs/evidence/live/planning_20261128/ and docs/evidence/live_run_planning_attempt4.json.

usage: python -I p01_live_records.py RUNS_LIVE_DIR REPO_CAM_LIVE_DIR
Opens every file read-only; writes nothing."""
import collections, gzip, json, os, sys, yaml

LIVE, REPO = sys.argv[1], sys.argv[2]
RUNS = {"1": "discord-100-planning-20261128T083454Z", "2": "discord-100-planning-20261128T104208Z",
        "3": "discord-100-planning-20261128T144554Z", "4": "discord-100-planning-20261128T223555Z"}


def jl(p):
    if not os.path.exists(p):
        return []
    out = []
    with open(p, "rb") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


task_obj = yaml.safe_load(open(os.path.join(REPO, "tasks/discord_100_planning.yaml")))["objective"]
res = {}
for att, rid in RUNS.items():
    R = os.path.join(LIVE, rid)
    r = {}
    tdir = yaml.safe_load(open(os.path.join(R, "task.yaml")))
    r["task_yaml_objective_equals_repo_task"] = (tdir.get("objective") == task_obj)
    decs = jl(os.path.join(R, "decisions.jsonl"))
    r["decisions"] = len(decs)
    objs = collections.Counter(d["data"].get("objective") for d in decs)
    r["decision_objective_verbatim"] = sum(n for o, n in objs.items() if o == tdir.get("objective"))
    prov = collections.Counter()
    ops = collections.Counter()
    keyset = collections.Counter()
    navig = 0
    notes = 0
    req = 0
    for d in decs:
        ch = d["data"]["decision"].get("chosen") or {}
        prov[ch.get("provenance")] += 1
        op = ch.get("operation", "")
        ops[op] += 1
        keyset[(op, json.dumps(ch.get("arguments"), sort_keys=True))] += 1
        a = ch.get("arguments") or {}
        if op.startswith("browser.") and op.endswith(("navigate", "open_tab", "goto")) and any(
                str(v).startswith(("http://", "https://")) for v in a.values()):
            navig += 1
        if "note" in op:
            notes += 1
        if "operator" in op or "request" in op and op.startswith("internal"):
            req += 1
    r["chosen_provenance"] = dict(prov)
    r["top_operations"] = ops.most_common(6)
    r["distinct_operation_argument_pairs"] = len(keyset)
    r["identical_repeats"] = sum(n - 1 for n in keyset.values() if n > 1)
    r["navigations_to_an_address"] = navig
    r["note_operations_chosen"] = notes
    evs = jl(os.path.join(R, "events.jsonl"))
    et = collections.Counter(e.get("type") for e in evs)
    r["event_types"] = dict(et.most_common(40))
    st = json.load(open(os.path.join(R, "state.json"))) if os.path.exists(os.path.join(R, "state.json")) else {}
    r["state_counters"] = st.get("counters")
    r["state_status"] = st.get("status")
    r["operator_requests_file"] = len(jl(os.path.join(R, "operator_requests.jsonl")))
    r["operator_report_lines"] = len(jl(os.path.join(R, "operator_report.jsonl")))
    lu = jl(os.path.join(R, "learning_updates.jsonl"))
    r["learning_update_kinds"] = dict(collections.Counter((u.get("data") or {}).get("kind") or u.get("kind") or u.get("type") for u in lu))
    mu = jl(os.path.join(R, "meta_updates.jsonl"))
    r["meta_updates_lines"] = len(mu)
    res[att] = r
print(json.dumps(res, indent=1, default=str))
