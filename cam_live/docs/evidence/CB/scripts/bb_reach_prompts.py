"""BB / live attempt 5: rebuild Ornith's native proposer prompt at given decisions of a live run from the run's own
records (read only): the task's objective, OWN RECORDS from the executed actions and their results, the digest of
the latest observations, the tools in the order the decision listed them (descriptions from the environment's
descriptors, tools.json), each prompt with and without agent.proposer_tool_reach. Writes JSON lines
{decision, variant, messages, tools} for bb_reach_gen.py.

    python bb_reach_prompts.py RUN_DIR TOOLS_JSON OUT.jsonl DECISION [DECISION ...]"""
import json
import sys

import yaml

from cam_live.agent import tool_reach
from cam_live.contracts import ToolDescriptor
from cam_live.native_format import native_messages, native_tools


def load(run):
    task = yaml.safe_load(open(f"{run}/task.yaml"))
    decs = [json.loads(ln)["data"]["decision"] for ln in open(f"{run}/decisions.jsonl")]
    res, obs = {}, {}
    for ln in open(f"{run}/events.jsonl"):
        e = json.loads(ln)
        if e["type"] == "action_result":
            res[e["data"]["action_id"]] = e["data"]
        elif e["type"] == "observation":
            o = (e["data"] or {}).get("observation") or {}
            if o.get("obs_id"):
                obs[o["obs_id"]] = {"kind": o.get("kind"), "text": str(o.get("text") or ""), "ts": e["ts"]}
    return task, decs, res, obs


def one_line(x, n):
    s = " ".join(str(x).split())
    return s if len(s) <= n else s[:n - 4] + " ..."


def memory_at(decs, res, obs, k):
    lines = []
    for i, d in enumerate(decs[:k]):
        a = d.get("chosen") or {}
        r = res.get(a.get("action_id")) or {}
        args = a.get("arguments") or {}
        if a.get("operation") == "internal.note":
            astr = "text: " + one_line(args.get("text", ""), 160)
        else:
            astr = one_line(json.dumps(args, sort_keys=True), 160)
        seen = ""
        for oid in (r.get("observation_ids") or [])[:1]:
            seen = one_line((obs.get(oid) or {}).get("text", ""), 160)
        st = r.get("status", "unknown")
        det = "" if st == "ok" else f" ({r.get('failure_class', '')}: {one_line(r.get('failure_detail', ''), 160)})"
        lines.append(f"[{i + 1}] {a.get('operation')} {astr} -> {st}{det}" + (f" | returned: {seen}" if seen else ""))
    return "\n".join(lines)


def digest_at(task, decs, res, obs, k, n_obs=6):
    t_k = decs[k]["ts"] if k < len(decs) else 1e18
    recent = sorted((o for o in obs.values() if o["ts"] < t_k and o["kind"] != "metric"), key=lambda o: o["ts"])[-n_obs:]
    head = "[task] success definition: " + json.dumps(task.get("success") or {}, sort_keys=True, default=str)
    return "\n".join([head] + [f"[{o['kind']}] {o['text'][:600]}" for o in recent])


if __name__ == "__main__":
    run, tools_json, out = sys.argv[1], sys.argv[2], sys.argv[3]
    ks = [int(x) for x in sys.argv[4:]]
    task, decs, res, obs = load(run)
    rows = {r["name"]: r for r in json.load(open(tools_json))}
    with open(out, "w") as f:
        for k in ks:
            names = ((decs[k].get("diagnostics") or {}).get("generation") or {}).get("prompt_tools") or []
            tds = [ToolDescriptor(name=n, modality=rows[n]["modality"], description=rows[n]["description"],
                                  arg_schema=rows[n]["arg_schema"], side_effects=rows[n]["side_effects"],
                                  auth_scope=rows[n]["auth_scope"]) for n in names if n in rows]
            missing = [n for n in names if n not in rows]
            memory, digest = memory_at(decs, res, obs, k), digest_at(task, decs, res, obs, k)
            for variant in ("as_run", "reach"):
                ts = tds if variant == "as_run" else [ToolDescriptor(**{**t.__dict__, "description": (
                    t.description + " " + tool_reach(t, task.get("resources") or {})).strip()}) for t in tds]
                f.write(json.dumps({"decision": k, "variant": variant, "missing_tools": missing,
                                    "messages": native_messages(task.get("objective", ""), memory, digest),
                                    "tools": native_tools(ts)}) + "\n")
            print(k, len(tds), "tools", "missing", missing, "memory lines", memory.count("\n") + 1 if memory else 0)
