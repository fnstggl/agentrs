"""G4-core: skill of CAM's prospectively registered execution predictions (``action.succeeded``) in a live run, from
the learner's own prediction registry (read-only), against a one-line history rule that uses only the previous write's
result. Also checks that every resolution is later than its registration.

Usage: python -I exec_prediction_skill.py <run_dir>
"""
import collections
import json
import os
import sys

WRITES = ("discord.modify_guild", "discord.create_channel", "discord.create_event")


def auc(pairs):
    pos = [p for p, y in pairs if y == 1]
    neg = [p for p, y in pairs if y == 0]
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / max(1, len(pos) * len(neg))


def stats(sub):
    ys = [y for _, y, _ in sub]
    base = sum(ys) / len(ys)
    brier = sum((p - y) ** 2 for p, y, _ in sub) / len(sub)
    bb = sum((base - y) ** 2 for y in ys) / len(ys)
    return {"n": len(sub), "positives": int(sum(ys)), "base_rate": base, "mean_p": sum(p for p, _, _ in sub) / len(sub),
            "brier": brier, "brier_of_in_sample_base_rate": bb, "auc": auc([(p, y) for p, y, _ in sub])}


def main(run):
    reg, res = {}, []
    for line in open(os.path.join(run, "learner", "prediction_registry.jsonl")):
        d = json.loads(line)
        if d["op"] == "register":
            r = d["data"]["record"]
            reg[r["prediction_id"]] = (r, d["data"]["registered_at"])
        else:
            res.append(d["data"])
    by = collections.Counter()
    order_ok = order_n = 0
    pairs = []
    for x in res:
        rec, ra = reg[x["prediction_id"]]
        by[f"{rec['query']['metric'][:40]} | {x['resolved_status']} | {(x.get('source') or '').split(':')[0]}"] += 1
        if x.get("resolved_at") is not None and ra is not None:
            order_n += 1
            order_ok += x["resolved_at"] > ra
        if rec["query"]["metric"] == "action.succeeded" and x["resolved_value"] is not None:
            pairs.append((rec["dist"]["mean"], float(x["resolved_value"]), rec["made_at"]))
    pairs.sort(key=lambda t: t[2])
    h = len(pairs) // 2
    out = {"resolutions": dict(by), "resolved_after_registration": [order_ok, order_n],
           "action_succeeded": {"all": stats(pairs), "first_half": stats(pairs[:h]), "second_half": stats(pairs[h:])}}
    # chosen actions in decision order with the history rule
    decs = [json.loads(l)["data"]["decision"] for l in open(os.path.join(run, "decisions.jsonl"))]
    status = {}
    for line in open(os.path.join(run, "events.jsonl")):
        e = json.loads(line)
        if e["type"] == "action_result":
            status[e["data"]["decision_id"]] = e["data"]["status"]
    first = {}
    for r, _ in reg.values():
        if r["query"]["metric"] == "action.succeeded":
            first.setdefault(r["action_id"], r["dist"]["mean"])
    rows, last_denied = [], False
    for d in decs:
        a = d["chosen"]
        st = status.get(d["decision_id"])
        if st in (None, "needs_approval"):
            continue
        y = 1.0 if st == "ok" else 0.0
        w = a["operation"] in WRITES
        rows.append((first.get(a["action_id"]), y, 0.2 if (w and last_denied) else 0.8, w))
        if w:
            last_denied = st == "denied"
    r = [x for x in rows if x[0] is not None]
    wr = [x for x in r if x[3]]
    out["chosen_actions"] = {"n": len(r), "cam_auc": auc([(p, y) for p, y, _, _ in r]),
                             "history_rule_auc": auc([(hh, y) for _, y, hh, _ in r]),
                             "writes_n": len(wr), "writes_refused": sum(1 for x in wr if x[1] == 0),
                             "writes_cam_auc": auc([(p, y) for p, y, _, _ in wr]),
                             "writes_history_rule_auc": auc([(hh, y) for _, y, hh, _ in wr])}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
