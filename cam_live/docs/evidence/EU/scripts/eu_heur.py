"""EU: targets and simple history heuristics on the extracted records (CPU, no model).

Targets per executed record (needs_approval skipped):
  ok        1 if status == ok else 0           (the registered action.succeeded)
  refused   1 if status == denied              (refusal by the runtime / harness: rate limit, permission scope)
  repeat    1 if the result signature equals that of an earlier execution of the identical action in the objective
Heuristics (all use only the objective's earlier records):
  rule      the G4-core one-liner: write after a refused write -> 0.2, else 0.8
  op_last   the last outcome of the same operation (0.5 if none)
  key_last  the last outcome of the identical action, else op_last
  op_rate   Laplace rate of ok over the operation's earlier executions
  rep_seen  for repeat: 1 if the identical action was executed before
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import sys
from collections import defaultdict

WRITE_HINTS = ("create", "modify", "delete", "edit", "send", "post", "update", "set_", "add_", "remove", "ban",
               "kick", "pin", "invite")


def is_write(op: str) -> bool:
    tail = op.split(".", 1)[-1]
    return op.startswith("discord.") and any(tail.startswith(h) for h in WRITE_HINTS)


def auc(pairs):
    pos = [p for p, y in pairs if y == 1]
    neg = [p for p, y in pairs if y == 0]
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def history_features(rows):
    """Per row (in order, per objective): heuristic predictions and targets."""
    out = []
    state = {}
    for r in rows:
        if r["status"] == "needs_approval":
            continue
        s = state.setdefault(r["objective_id"], {"op": defaultdict(list), "key": defaultdict(list),
                                                 "last_write": None, "sig": defaultdict(set), "writes": []})
        a = r["chosen"]
        op, key = a["operation"], a["key"]
        y = 1 if r["status"] == "ok" else 0
        w = is_write(op)
        oph, kh = s["op"][op], s["key"][key]
        op_last = oph[-1] if oph else 0.5
        key_last = kh[-1] if kh else op_last
        rule = 0.2 if (w and s["last_write"] == "denied") else 0.8
        op_rate = (1 + sum(oph)) / (2 + len(oph))
        t = r["ts"]
        writes_1h = sum(1 for (tw, st) in s["writes"] if t - tw < 3600 and st == "ok")
        out.append({"store": r.get("_store"), "objective": r["objective_id"], "op": op, "write": w, "y": y,
                    "refused": int(r["status"] == "denied"), "status": r["status"], "fc": r["failure_class"],
                    "rule": rule, "op_last": op_last, "key_last": key_last, "op_rate": op_rate,
                    "rep_seen": int(bool(kh)), "repeat": int(r["signature"] in s["sig"][key]) if kh else 0,
                    "has_prev_same": int(bool(kh)), "writes_1h": writes_1h, "cam_p": next(
                        (c["p_exec"] for c in r["candidates"] if c["action_id"] == a["action_id"]), None)})
        oph.append(y)
        kh.append(y)
        s["sig"][key].add(r["signature"])
        if w:
            s["last_write"] = r["status"]
            s["writes"].append((t, r["status"]))
    return out


def load(ds_dir):
    data = {}
    for p in sorted(glob.glob(os.path.join(ds_dir, "*.pkl"))):
        d = pickle.load(open(p, "rb"))
        for r in d["rows"]:
            r["_store"] = d["name"]
        data[d["name"]] = d
    return data


def main(ds_dir):
    data = load(ds_dir)
    summary = {}
    allrows = []
    for name, d in data.items():
        h = history_features(d["rows"])
        allrows += h
        st = defaultdict(int)
        for x in h:
            st[x["status"] + "/" + x["fc"]] += 1
        rep = [x for x in h if x["has_prev_same"]]
        summary[name] = {
            "n": len(h), "statuses": dict(st),
            "auc_ok": {k: auc([(x[k], x["y"]) for x in h]) for k in ("rule", "op_last", "key_last", "op_rate")},
            "auc_ok_cam": auc([(x["cam_p"], x["y"]) for x in h if x["cam_p"] is not None]),
            "n_repeat_candidates": len(rep), "repeat_rate": (sum(x["repeat"] for x in rep) / len(rep)) if rep else None,
        }
    print(json.dumps(summary, indent=1))
    live = [x for x in allrows if x["store"].startswith("live")]
    for k in ("rule", "op_last", "key_last", "op_rate", "cam_p"):
        print("live pooled", k, auc([(x[k], x["y"]) for x in live if x[k] is not None]))


if __name__ == "__main__":
    main(sys.argv[1])
