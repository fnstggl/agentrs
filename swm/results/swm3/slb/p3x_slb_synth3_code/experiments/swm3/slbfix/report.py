"""report.py <results dir of a slbfix run> [ledger]: the fast-test table from the exported rows (no API call).

Per arm: test Hidden / Fully Specified (rows_shard*.jsonl), serving Hidden and Fully Specified by block of 12
(serving_<arm>_r1.jsonl), learner sessions (from the l2_block summaries in the serving rows and the flush file:
sub-sessions, exhausted replies, forced continuations, sessions that wrote), rule classes at the end, executor tool
calls per test task, cost from the ledger by run id."""
from __future__ import annotations

import collections
import glob
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
ledger = Path(sys.argv[2] if len(sys.argv) > 2 else "/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl")
out: dict = {"dir": str(d)}
rows = [json.loads(x) for f in sorted(glob.glob(str(d / "rows_shard*.jsonl"))) for x in open(f)]
arms = sorted({r["arm"] for r in rows} | {Path(f).name.split("_")[1] for f in glob.glob(str(d / "serving_*_r1.jsonl"))})


def mean(xs: list[float]) -> float | None:
    return round(100 * sum(xs) / len(xs), 1) if xs else None


for arm in arms:
    a: dict = {}
    test = {}
    for r in rows:   # the last row of a test task wins (an "error" row is re-run by the runner)
        if r["arm"] == arm:
            test[r.get("ref") or r.get("task")] = r
    ok = [r for r in test.values() if r.get("status", "ok") == "ok"]
    for cat, key in (("hidden", "hidden"), ("fully_specified", "fs")):
        sub = [r for r in ok if r.get("category") == cat]
        a[f"test_{key}"] = mean([float(r["score"]) for r in sub])
        a[f"test_{key}_n"] = len(sub)
    a["test_all"] = mean([float(r["score"]) for r in ok])
    a["test_rows"] = {"ok": len(ok), "other": len(test) - len(ok)}
    for k in ("own_actions", "skill_actions", "exec_turns", "exec_prompt_tokens", "exec_cost_usd"):
        xs = [float(r[k]) for r in ok if r.get(k) is not None]
        a[f"test_{k}"] = round(sum(xs) / len(xs), 5 if "cost" in k else 2) if xs else None
    f = d / f"serving_{arm}_r1.jsonl"
    serving = [json.loads(x) for x in open(f)] if f.exists() else []
    a["served"] = len(serving)
    curve_h, curve_f = [], []
    for i in range(0, len(serving), 12):
        blk = serving[i:i + 12]
        h = [float(r["score"]) for r in blk if r.get("category") == "hidden"]
        fs = [float(r["score"]) for r in blk if r.get("category") == "fully_specified"]
        curve_h.append(f"{round(sum(h) / len(h), 2) if h else '-'}({len(h)})")
        curve_f.append(f"{round(sum(fs) / len(fs), 2) if fs else '-'}({len(fs)})")
    a["serving_hidden_by_12"], a["serving_fs_by_12"] = " ".join(curve_h), " ".join(curve_f)
    a["serving_hidden"] = mean([float(r["score"]) for r in serving if r.get("category") == "hidden"])
    a["serving_fs"] = mean([float(r["score"]) for r in serving if r.get("category") == "fully_specified"])
    a["serving_explore_shown"] = sum(1 for r in serving if (r.get("rules_explore") or 0))
    blocks = [r["l2_block"] for r in serving if (r.get("l2_block") or {}).get("block")]
    ff = d / f"blocks_flush_{arm}_r1.jsonl"
    if ff.exists():
        blocks += [json.loads(x) for x in open(ff)]
    ses = [o for b in blocks for o in (b.get("sessions") or [])]
    a["blocks"] = len(blocks)
    a["sessions"] = {"n": len(ses), "writing": sum(1 for o in ses if o.get("writes")),
                     "exhausted_replies": sum(int(o.get("exhausted") or 0) for o in ses),
                     "forced_with_calls": sum(int(o.get("forced_with_calls") or 0) for o in ses),
                     "stopped": dict(collections.Counter(o.get("stopped") for o in ses)),
                     "tool_calls": sum(int(o.get("tool_calls") or 0) for o in ses),
                     "refused_writes": sum(int(o.get("tool_calls") or 0) - int(o.get("ok_calls") or 0) for o in ses),
                     "auto_retired": sum(len(o.get("auto_retired") or []) for o in ses),
                     "by_kind": dict(collections.Counter(o.get("kind") for o in ses)),
                     "learner_cost_usd": round(sum(float((o.get("usage") or {}).get("cost_usd") or 0) for o in ses), 4)}
    if blocks:
        last = blocks[-1]
        a["rules_end"] = {k: last.get(k) for k in ("rules", "settled", "tentative", "contradicted", "explore",
                                                    "briefing_tokens")}
    out[arm] = a
cost: dict = collections.defaultdict(float)
name = d.name
if ledger.exists():
    for line in open(ledger):
        if name not in line:
            continue
        r = json.loads(line)
        cost[str(r.get("run_id"))] += float(r.get("cost_usd") or 0)
out["cost_usd"] = {k: round(v, 4) for k, v in sorted(cost.items())}
out["cost_total_usd"] = round(sum(cost.values()), 4)
(d / "fix_report.json").write_text(json.dumps(out, indent=1))
lines = [f"== {name}"]
for arm in arms:
    a = out[arm]
    lines += [f"-- {arm}: test Hidden {a['test_hidden']} ({a['test_hidden_n']})  FS {a['test_fs']} ({a['test_fs_n']})  "
              f"all {a['test_all']}  rows {a['test_rows']} | own actions {a['test_own_actions']} skill actions "
              f"{a['test_skill_actions']} turns {a['test_exec_turns']} $exec/test {a['test_exec_cost_usd']}",
              f"   serving ({a['served']}): Hidden {a['serving_hidden']} FS {a['serving_fs']}",
              f"   serving Hidden by 12: {a['serving_hidden_by_12']}",
              f"   serving FS by 12    : {a['serving_fs_by_12']}",
              f"   learner: blocks {a['blocks']} sessions {json.dumps(a['sessions'])}",
              f"   rules at end: {json.dumps(a.get('rules_end'))}"]
lines.append(f"cost: {json.dumps(out['cost_usd'])} total {out['cost_total_usd']}")
(d / "fix_report.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
