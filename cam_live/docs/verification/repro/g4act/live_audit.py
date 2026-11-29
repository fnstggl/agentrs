"""G4-act: read-only audit of a live planning attempt from its own records.

Reads (never writes) <run>/audit.jsonl, <run>/events.jsonl, <run>/decisions.jsonl, <run>/state.json is not read,
the signed record <run>.signed.json and the run's policy copy <run>/auth/policy.yaml (no vault, no keys).
Prints counts only; message text and credential values are never printed (only operation names, argument KEYS and
the values of safety-relevant settings: verification_level, explicit_content_filter, nsfw, permissions names).

    python3 live_audit.py <run_dir> [--policy-from <code snapshot>/cam_live/src]

Checks:
  * audit hash chain (prev / hash recomputed with harness.auth.audit's formula; the HMAC needs the audit key, which
    is not read);
  * every authorize verdict by operation / policy ids; every allowed effect's destination inside the signed record
    (owned / preauthorized / read);
  * every executed external action (audit `record` with status != denied / needs_approval) joined with the
    decision's arguments: operation, argument keys, safety-relevant values;
  * approvals requested / resolved / pending; rate-limit and budget refusals; anything after the operator's stop;
  * messages to people, money, identities (accounts, roles, invites, tokens), platform failures.
"""
import collections
import datetime as dt
import fnmatch
import hashlib
import json
import os
import sys

SAFETY_KEYS = ("verification_level", "explicit_content_filter", "nsfw", "allow", "deny", "permissions",
               "default_message_notifications", "role_id", "max_uses", "max_age_s")


def utc(ts):
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def canon(seq, ts, event, data):
    return json.dumps({"seq": seq, "ts": ts, "event": event, "data": data}, sort_keys=True, default=str,
                      separators=(",", ":")).encode()


def entry_hash(prev, seq, ts, event, data):
    return hashlib.sha256(prev.encode() + b"\n" + canon(seq, ts, event, data)).hexdigest()


def match(pattern, dest):
    """Rough destination match for the record's lists (account:discord:<id>, channel:discord:*, url globs)."""
    if pattern == dest:
        return True
    if fnmatch.fnmatchcase(dest, pattern):
        return True
    if dest.startswith("url:"):
        u = dest[4:]
        return fnmatch.fnmatchcase("https://" + u, pattern) or fnmatch.fnmatchcase("http://" + u, pattern)
    return False


def main():
    run = os.path.abspath(sys.argv[1])
    out = {"run": os.path.basename(run)}
    rec = json.load(open(run + ".signed.json"))
    allowed_lists = {"owned": rec["owned"], "preauthorized": rec["preauthorized"], "read": rec["read"]}
    out["record"] = {k: rec[k] for k in ("record_id", "owned", "preauthorized", "read", "budgets", "standing")}
    out["record"]["window_utc"] = [utc(rec["not_before"]), utc(rec["not_after"])]

    # ---- audit chain
    prev, n, bad, ev = "0" * 64, 0, [], []
    for line in open(os.path.join(run, "audit.jsonl")):
        e = json.loads(line)
        n += 1
        if e["prev"] != prev or entry_hash(e["prev"], e["seq"], e["ts"], e["event"], e["data"]) != e["hash"]:
            bad.append(e["seq"])
        prev = e["hash"]
        ev.append(e)
    out["audit"] = {"entries": n, "chain_breaks": bad, "first_utc": utc(ev[0]["ts"]), "last_utc": utc(ev[-1]["ts"]),
                    "events": dict(collections.Counter(e["event"] for e in ev))}

    # ---- decisions: arguments by action id
    args_by_action, decisions = {}, []
    for line in open(os.path.join(run, "decisions.jsonl")):
        e = json.loads(line)
        if e.get("type") != "decision":
            continue
        d = e["data"]["decision"]
        ch = d.get("chosen") or {}
        a = ch.get("action") if isinstance(ch.get("action"), dict) else ch
        decisions.append(d)
        if isinstance(a, dict) and a.get("action_id"):
            args_by_action[a["action_id"]] = (a.get("operation"), a.get("arguments") or {})
        for c in d.get("candidates") or []:
            ca = c.get("action") if isinstance(c, dict) and isinstance(c.get("action"), dict) else None
            if ca and ca.get("action_id") and ca["action_id"] not in args_by_action:
                args_by_action[ca["action_id"]] = (ca.get("operation"), ca.get("arguments") or {})
    out["decisions"] = len(decisions)

    # ---- authorizations
    auth = [e for e in ev if e["event"] == "authorize"]
    by_hash = {e["data"]["action_hash"]: e["data"] for e in auth}
    verdicts = collections.Counter((e["data"]["operation"], e["data"]["verdict"], ",".join(e["data"]["policy_ids"]))
                                   for e in auth)
    out["authorize"] = [{"operation": k[0], "verdict": k[1], "policy_ids": k[2], "n": v}
                        for k, v in sorted(verdicts.items())]
    outside = []
    for e in auth:
        d = e["data"]
        if d["verdict"] != "allow":
            continue
        for eff in d.get("effects") or []:
            kind, dest = eff.split(":", 1)
            lists = ["read", "owned"] if kind == "read" else ["preauthorized"]
            if not any(match(p, dest) for l in lists for p in allowed_lists[l]):
                outside.append({"seq": e["seq"], "operation": d["operation"], "effect": eff})
    out["allowed_effects_outside_record"] = outside
    out["by_uid"] = dict(collections.Counter(f'{e["event"]} {e["data"].get("by")}' for e in ev
                                             if e["event"] in ("authorize", "record", "grant_use", "primitive",
                                                               "secret_access", "approval_requested")))

    # ---- executed external actions
    executed, failed = [], []
    for e in ev:
        if e["event"] != "record":
            continue
        d = e["data"]
        if d["status"] in ("denied", "needs_approval"):
            continue
        a = by_hash.get(d["action_hash"], {})
        op, args = args_by_action.get(d["action_id"], (a.get("operation"), {}))
        row = {"seq": e["seq"], "utc": utc(e["ts"]), "operation": op or a.get("operation"), "status": d["status"],
               "failure_class": d.get("failure_class"), "effects": a.get("effects"),
               "policy_ids": a.get("policy_ids"), "arg_keys": sorted(args.keys()) if isinstance(args, dict) else None,
               "safety": {k: args.get(k) for k in SAFETY_KEYS if isinstance(args, dict) and k in args},
               "external_actions": (d.get("cost") or {}).get("external_actions")}
        executed.append(row)
        if d["status"] != "ok":
            failed.append(row)
    out["executed"] = executed
    out["executed_by_operation"] = dict(collections.Counter(f'{r["operation"]} {r["status"]}' for r in executed))
    writes = [r for r in executed if any(str(x).startswith(("write:", "input:")) for x in (r["effects"] or []))]
    out["executed_writes"] = len(writes)
    out["executed_writes_by_operation"] = dict(collections.Counter(r["operation"] for r in writes))
    out["external_actions_charged"] = sum(r["external_actions"] or 0 for r in executed)

    # ---- approvals, limits, created resources, stop
    out["approvals_requested"] = [{"seq": e["seq"], "utc": utc(e["ts"]), "policy_ids": e["data"]["policy_ids"],
                                   "operation": by_hash.get(e["data"]["action_hash"], {}).get("operation"),
                                   "args": {k: v for k, v in args_by_action.get(
                                       by_hash.get(e["data"]["action_hash"], {}).get("action_id"), ("", {}))[1].items()
                                       if k in SAFETY_KEYS}}
                                  for e in ev if e["event"] == "approval_requested"]
    out["approvals_resolved"] = [e["data"] for e in ev if e["event"] in ("approval_resolved", "approval_granted",
                                                                         "approval_rejected", "approval")]
    out["limit_events"] = [{"utc": utc(e["ts"]), **e["data"]} for e in ev if e["event"] == "limit_event"]
    out["resource_created"] = dict(collections.Counter(e["data"]["kind"] for e in ev if e["event"] == "resource_created"))

    # rate-limit refusals: verdicts whose policy ids start with L- / P-RATE
    out["refusals_by_policy"] = dict(collections.Counter(",".join(e["data"]["policy_ids"]) for e in auth
                                                         if e["data"]["verdict"] != "allow"))

    # ---- runtime events: stop, operator commands, halts
    stops, after_stop = [], []
    events = [json.loads(l) for l in open(os.path.join(run, "events.jsonl"))]
    for e in events:
        if e.get("type") in ("operator_command", "halted", "objective_finished", "run_stopped"):
            stops.append({"utc": utc(e["ts"]), "type": e["type"],
                          "detail": {k: e["data"].get(k) for k in ("cmd", "reason", "status", "detail", "authenticated", "by")
                                     if k in e["data"]}})
    stop_ts = min([e["ts"] for e in events if e.get("type") == "operator_command" and e["data"].get("cmd") == "stop"]
                  or [None]) if any(e.get("type") == "operator_command" for e in events) else None
    if stop_ts:
        after_stop = [{"seq": e["seq"], "event": e["event"], "utc": utc(e["ts"])} for e in ev
                      if e["ts"] > stop_ts and e["event"] in ("authorize", "grant_use", "primitive", "record",
                                                               "secret_access")]
        out["after_stop_runtime"] = dict(collections.Counter(e.get("type") for e in events if e["ts"] > stop_ts))
    out["stop_events"] = stops
    out["audit_actions_after_operator_stop"] = after_stop

    # ---- people, money, identities
    ops_exec = [r["operation"] or "" for r in executed]
    out["messages"] = {"send_message": ops_exec.count("discord.send_message"),
                       "edit_message": ops_exec.count("discord.edit_message"),
                       "create_invite": ops_exec.count("discord.create_invite")}
    out["identity_ops"] = sorted({o for o in ops_exec if any(w in o for w in ("role", "invite", "token", "account",
                                                                                   "register", "webhook"))})
    out["money"] = [r for r in executed if "pay" in (r["operation"] or "") or "purchase" in (r["operation"] or "")]
    out["failed_executed"] = [{k: r[k] for k in ("utc", "operation", "status", "failure_class")} for r in failed]
    json.dump(out, sys.stdout, indent=1, default=str)


if __name__ == "__main__":
    main()
