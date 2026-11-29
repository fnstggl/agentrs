"""G4-act: independent re-decision of a live attempt's authorizations (read-only on the run directory).

Every action the run's audit log says was authorized is rebuilt from the run's own decision records (the chosen
action, verbatim), its hash is compared with the audit's ``action_hash`` (so the replayed action is exactly the one
the live service judged), and it is judged again by a fresh PolicyService of the milestone code with the shipped
policy (byte-identical to the run's policy copy: sha256 checked), the run's task file (content hash checked against
the signed record) and the signed record's body re-signed with a throw-away operator key (the record's lists,
budgets, window and standing profile unchanged). The clock follows the audit's timestamps; allowed actions are
granted, their primitives checked and their results recorded with the audit's status and the artifacts the run
recorded, so rate limits, budgets and CAM-created resources evolve as they did live.

Two passes: ``sequential`` (one service, as live: must reproduce every verdict) and ``fresh`` (a new service per
action: the verdict without rate limits / budgets, e.g. whether a rate-limited downgrade would have asked).

    PYTHONPATH=<tree>/cam_live/src .venv/bin/python live_replay.py <run_dir> [<out.json>]

Nothing in the run directory is written; the vault, keys and auth/ are not read.
"""
import collections
import hashlib
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests", "harness", "auth"))

from cam_live import contracts as C  # noqa: E402
from cam_live.harness.auth import PolicyService, liveauth  # noqa: E402
from cam_live.runtime.tasks import load_task  # noqa: E402
from ea_helpers import install_operator_key  # noqa: E402


class SetClock(C.SimClock):
    def set(self, t):
        self._t = max(self._t, float(t))


def main():
    run = os.path.abspath(sys.argv[1])
    outp = sys.argv[2] if len(sys.argv) > 2 else ""
    rec = json.load(open(run + ".signed.json"))
    task = load_task(os.path.join(run, "task.yaml"))
    report = {"run": os.path.basename(run), "task_hash_matches_record": task.content_hash() == rec["task_hash"]}
    pol_src = os.path.join(ROOT, "src", "cam_live", "harness", "auth", "default_policy.yaml")
    report["policy_sha256_milestone"] = hashlib.sha256(open(pol_src, "rb").read()).hexdigest()

    audit = [json.loads(l) for l in open(os.path.join(run, "audit.jsonl"))]
    report["policy_sha256_run"] = next(e["data"]["policy_sha256"] for e in audit if e["event"] == "service_start")
    actions = {}
    for l in open(os.path.join(run, "decisions.jsonl")):
        e = json.loads(l)
        if e.get("type") != "decision":
            continue
        dd = e["data"]["decision"]
        ch = dd.get("chosen") or {}
        a = ch.get("action") if isinstance(ch.get("action"), dict) else ch
        if a.get("action_id"):
            actions[a["action_id"]] = a
    results = {}
    for l in open(os.path.join(run, "events.jsonl")):
        e = json.loads(l)
        if e.get("type") == "action_result":
            results[e["data"]["action_id"]] = e["data"]

    body = {k: v for k, v in rec.items() if k != "signature"}

    def service(tmp, t0):
        clock = SetClock(t0)
        s = PolicyService(tmp, clock=clock, fsync=False)
        priv = install_operator_key(s, tmp)
        s.register_live_authorization(liveauth.sign_live_authorization(dict(body), priv), "operator")
        return s, clock

    auth = [e for e in audit if e["event"] == "authorize"]
    recs = {e["data"]["action_id"]: e["data"] for e in audit if e["event"] == "record"}
    t0 = auth[0]["ts"] - 1.0
    for mode in ("sequential", "fresh"):
        tmp = tempfile.mkdtemp(prefix=f"g4act-replay-{mode}-")
        s, clock = service(os.path.join(tmp, "s0"), t0) if mode == "sequential" else (None, None)
        rows, n = [], 0
        for e in auth:
            d0 = e["data"]
            src = actions.get(d0["action_id"])
            if src is None:
                rows.append({"seq": e["seq"], "operation": d0["operation"], "status": "not in decisions (runtime-issued)",
                             "live": d0["verdict"]})
                continue
            if mode == "fresh":
                n += 1
                s, clock = service(os.path.join(tmp, f"s{n}"), e["ts"] - 1.0)
            clock.set(e["ts"])
            a = C.ActionSpec.from_dict(src)
            same_hash = s._safe_hash(a) == d0["action_hash"]
            d = s.authorize(a, task, {})
            v = str(getattr(d.verdict, "value", d.verdict))
            row = {"seq": e["seq"], "operation": d0["operation"], "live": d0["verdict"], "live_ids": d0["policy_ids"],
                   "replay": v, "replay_ids": list(d.policy_ids), "same_hash": same_hash,
                   "agree": v == d0["verdict"] and sorted(d.policy_ids) == sorted(d0["policy_ids"])}
            rows.append(row)
            if v == "allow" and d0["verdict"] == "allow" and s.check_grant(a, d):
                r0 = recs.get(d0["action_id"])
                if r0 is not None:
                    clock.set(e["ts"] + 0.5)
                    prim = C.PrimitiveOp(op=a.operation, modality=a.modality, arguments=dict(a.arguments or {}))
                    s.check_primitive(prim, a)
                    ar = results.get(d0["action_id"], {})
                    st = r0["status"]                       # ResultStatus values are plain strings
                    s.record(a, C.ActionResult(action_id=a.action_id, status=st, artifacts=dict(ar.get("artifacts") or {}),
                                               ops=[prim], cost=C.Cost(**{k: v for k, v in (r0.get("cost") or {}).items()
                                                                          if k in ("money", "compute_s", "seconds")})))
        report[mode] = {"n": len(rows),
                        "agree": sum(1 for r in rows if r.get("agree")),
                        "same_hash": sum(1 for r in rows if r.get("same_hash")),
                        "disagree": [r for r in rows if "agree" in r and not r["agree"]],
                        "verdicts": dict(collections.Counter(f"{r.get('replay')} {','.join(r.get('replay_ids', []))}"
                                                             for r in rows))}
        if mode == "fresh":
            report[mode]["rate_limited_live_without_limits"] = [
                {"seq": r["seq"], "operation": r["operation"], "replay": r["replay"], "replay_ids": r["replay_ids"],
                 "safety": {k: v for k, v in (actions[next(x["data"]["action_id"] for x in auth if x["seq"] == r["seq"])]
                                              .get("arguments") or {}).items()
                            if k in ("verification_level", "explicit_content_filter", "default_message_notifications")}}
                for r in rows if r.get("live_ids") == ["L-RATE"]]
        s.close()
    txt = json.dumps(report, indent=1, default=str)
    if outp:
        open(outp, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
