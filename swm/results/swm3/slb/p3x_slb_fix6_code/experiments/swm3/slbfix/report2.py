"""report2.py <results dir> [ledger]: per arm AND stream -- test Hidden / FS, serving Hidden by 12, exploration
suggested / taken / taken-and-scored-100 (serving rows, ``rules_explore``), learner sub-sessions, refused writes,
rule classes, executor actions, errors/refusals, cost by run id. Reads exported rows only."""
from __future__ import annotations

import collections
import glob
import json
import re
import sys
from pathlib import Path

d = Path(sys.argv[1])
ledger = Path(sys.argv[2] if len(sys.argv) > 2 else "/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl")
rows = [json.loads(x) for f in sorted(glob.glob(str(d / "rows_shard*.jsonl"))) for x in open(f)]
m = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None  # noqa: E731
lines, out = [f"== {d.name}"], {}
for f in sorted(glob.glob(str(d / "serving_*_r*.jsonl"))):
    arm, rep = re.match(r"serving_(.+)_r(\d+)\.jsonl", Path(f).name).groups()
    serving = [json.loads(x) for x in open(f)]
    test = {}
    for r in rows:
        if r["arm"] == arm and int(r.get("rep", 1)) == int(rep):
            test[r["ref"]] = r
    ok = [r for r in test.values() if r.get("status", "ok") == "ok"]
    hid = [float(r["score"]) for r in ok if r["category"] == "hidden"]
    fs = [float(r["score"]) for r in ok if r["category"] != "hidden"]
    curve = []
    for i in range(0, len(serving), 12):
        h = [float(r["score"]) for r in serving[i:i + 12] if r["category"] == "hidden"]
        curve.append(f"{round(sum(h) / len(h), 2) if h else '-'}({len(h)})")
    ex = [r["rules_explore"] for r in serving if r.get("rules_explore")]
    blocks = [r["l2_block"] for r in serving if (r.get("l2_block") or {}).get("block")]
    ff = d / f"blocks_flush_{arm}_r{rep}.jsonl"
    blocks += [json.loads(x) for x in open(ff)] if ff.exists() else []
    ses = [o for b in blocks for o in (b.get("sessions") or [])]
    last = blocks[-1] if blocks else {}
    a = {"test_hidden": m(hid), "n_hidden": len(hid), "test_fs": m(fs), "n_fs": len(fs),
         "test_not_ok": len(test) - len(ok), "serving_hidden": m([float(r["score"]) for r in serving if r["category"] == "hidden"]),
         "serving_fs": m([float(r["score"]) for r in serving if r["category"] != "hidden"]), "served": len(serving),
         "serving_hidden_by_12": " ".join(curve),
         "explore": {"suggested": len(ex), "taken": sum(1 for x in ex if x["taken"]),
                     "taken_scored_100": sum(1 for x in ex if x["taken"] and x["score"] >= 1.0)},
         "sessions": {"n": len(ses), "writing": sum(1 for o in ses if o.get("writes")),
                      "exhausted": sum(int(o.get("exhausted") or 0) for o in ses),
                      "tool_calls": sum(int(o.get("tool_calls") or 0) for o in ses),
                      "refused_writes": sum(int(o.get("tool_calls") or 0) - int(o.get("ok_calls") or 0) for o in ses),
                      "stopped": dict(collections.Counter(o.get("stopped") for o in ses))},
         "rules_end": {k: last.get(k) for k in ("rules", "settled", "tentative", "contradicted")},
         "test_own_actions": round(sum(float(r.get("own_actions") or 0) for r in ok) / max(1, len(ok)), 2),
         "test_skill_actions": round(sum(float(r.get("skill_actions") or 0) for r in ok) / max(1, len(ok)), 2),
         "serving_stopped": dict(collections.Counter(r.get("stopped") for r in serving))}
    out[f"{arm}_r{rep}"] = a
    lines += [f"-- {arm} r{rep}: test Hidden {a['test_hidden']} ({a['n_hidden']}) FS {a['test_fs']} ({a['n_fs']}) not-ok "
              f"{a['test_not_ok']} | serving Hidden {a['serving_hidden']} FS {a['serving_fs']} ({a['served']})",
              f"   serving Hidden by 12: {a['serving_hidden_by_12']}",
              f"   explore {json.dumps(a['explore'])} sessions {json.dumps(a['sessions'])}",
              f"   rules {json.dumps(a['rules_end'])} test actions own {a['test_own_actions']} skill "
              f"{a['test_skill_actions']} serving stopped {a['serving_stopped']}"]
cost: dict = collections.defaultdict(float)
stops: dict = collections.Counter()
for line in open(ledger):
    if d.name in line:
        r = json.loads(line)
        cost[str(r.get("run_id"))] += float(r.get("cost_usd") or 0)
        stops[str(r.get("stop_reason"))] += 1
out["cost_usd"] = {k: round(v, 4) for k, v in sorted(cost.items())}
out["cost_total_usd"], out["stop_reasons"] = round(sum(cost.values()), 4), dict(stops)
lines.append(f"cost {json.dumps(out['cost_usd'])} total {out['cost_total_usd']} | model stop reasons {dict(stops)}")
(d / "fix_report.json").write_text(json.dumps(out, indent=1))
(d / "fix_report.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
