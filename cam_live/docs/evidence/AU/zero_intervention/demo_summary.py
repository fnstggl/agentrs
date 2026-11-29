"""Summary of the zero-intervention staging demonstration (AU round 5): what the run recorded, counts only.

    python demo_summary.py <rehearsal root>
"""
import collections
import json
import os
import sys


def jl(path):
    out = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


def main(root):
    R = os.path.join(root, "run")
    st = json.load(open(os.path.join(R, "state.json")))
    ev = jl(os.path.join(R, "events.jsonl"))
    res = [e["data"] for e in ev if e.get("type") == "action_result"]
    auth = [e["data"] for e in ev if e.get("type") == "authorization"]
    by = collections.Counter()
    for r in res:
        unavailable = str(r.get("failure_detail", "")).startswith("unavailable")
        by[(r.get("status"), "unavailable" if unavailable else r.get("failure_class"), r.get("kind"))] += 1
    ops = collections.Counter((r.get("operation") or r.get("action", {}).get("operation") or "?", r.get("status"))
                              for r in res)
    pids = collections.Counter(p for a in auth for p in (a.get("policy_ids") or []))
    report = jl(os.path.join(R, "operator_report.jsonl"))
    holds = json.load(open(os.path.join(root, "holds.json"))) if os.path.exists(os.path.join(root, "holds.json")) else []
    out = {
        "status": st.get("status"), "status_reason": st.get("status_reason"), "counters": st.get("counters"),
        "awaiting_operator": st.get("awaiting_operator"), "approvals_in_state": len(st.get("approvals") or {}),
        "paused_total_s": st.get("paused_total_s", 0.0),
        "authorization_verdicts": dict(collections.Counter(a.get("verdict") for a in auth)),
        "needs_approval_verdicts": sum(1 for a in auth if a.get("verdict") == "needs_approval"),
        "results_by_status_class_kind": {" / ".join(map(str, k)): v for k, v in sorted(by.items(), key=str)},
        "results_by_operation_status": {" / ".join(map(str, k)): v for k, v in sorted(ops.items(), key=str)},
        "policy_ids": dict(pids.most_common()),
        "events_paused": sum(1 for e in ev if e.get("type") == "paused"),
        "operator_commands": sum(1 for e in ev if e.get("type") == "operator_command"),
        "operator_report_entries": len(report),
        "operator_report_kinds": dict(collections.Counter(str(r.get("kind") or r.get("category") or "?") for r in report)),
        "gpu": st.get("gpu"), "holds": [{k: h.get(k) for k in ("hold", "command", "seconds", "status", "decisions")}
                                        for h in holds],
    }
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))
