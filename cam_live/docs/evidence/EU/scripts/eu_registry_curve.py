"""EU §6: the prequential skill of CAM's registered consequence predictions inside a run, from the run's own
prediction registry (read-only): every resolved ``result.new`` / ``action.refused`` / ``action.ok.consequence`` /
``action.succeeded`` prediction was registered before its outcome; AUC and Brier per block of decisions in decision
order (chosen actions only: those are the resolved ones).

    python eu_registry_curve.py REGISTRY.jsonl [--blocks 3]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from eu_common import auc, brier  # noqa: E402

METRICS = ("result.new", "action.refused", "action.ok.consequence", "action.succeeded")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("registries", nargs="+")
    ap.add_argument("--blocks", type=int, default=3)
    a = ap.parse_args()
    out = {}
    for path in a.registries:
        reg, res = {}, {}
        for line in open(path):
            d = json.loads(line)
            if d["op"] == "register":
                r = d["data"]["record"]
                reg[r["prediction_id"]] = r
            elif d["op"] == "resolve":
                res[d["data"]["prediction_id"]] = d["data"]
        rows = {m: [] for m in METRICS}
        for pid, x in res.items():
            r = reg.get(pid)
            if r is None or r["query"]["metric"] not in rows or x.get("resolved_value") is None:
                continue
            rows[r["query"]["metric"]].append((r["made_at"], r["dist"]["mean"], int(float(x["resolved_value"]) > 0.5)))
        cur = {}
        for m, v in rows.items():
            v.sort()
            if not v:
                continue
            n = len(v)
            blocks = []
            for b in range(a.blocks):
                part = v[b * n // a.blocks:(b + 1) * n // a.blocks]
                pairs = [(p, y) for _, p, y in part]
                blocks.append({"n": len(pairs), "auc": auc(pairs), "brier": brier(pairs),
                               "base": sum(y for _, y in pairs) / max(1, len(pairs))})
            cur[m] = {"n": n, "auc_all": auc([(p, y) for _, p, y in v]), "blocks": blocks}
        out[path] = cur
        print(path)
        for m, c in cur.items():
            print("  ", m, "n", c["n"], "auc", None if c["auc_all"] is None else round(c["auc_all"], 3),
                  [None if b["auc"] is None else round(b["auc"], 3) for b in c["blocks"]])
    print(json.dumps(out)[:200])


if __name__ == "__main__":
    main()
