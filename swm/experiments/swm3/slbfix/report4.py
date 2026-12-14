"""experiments/swm3/slbfix/report4.py <results dir> -- round 5 (systematic exploration) report of one run:
per stream test Hidden / FS (MIN and mean over streams), trials and winner sources, the knowledge-action gap at
test (a supported rule matched and the final decision contradicted it), Hidden misses by cause, lookup holds,
per-request briefing size, cost. Reads the rows and the exported learner state; categories only for the report."""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

d = Path(sys.argv[1])
ledger = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl")
rows = [json.loads(x) for f in sorted(d.glob("rows*.jsonl")) for x in open(f) if x.strip()]
lines, out = [f"== {d.name}"], {}
pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None  # noqa: E731
for sf in sorted(d.glob("serving_*.jsonl")):
    tag = sf.stem[len("serving_"):]
    arm, rep = tag.rsplit("_r", 1)
    serving = [json.loads(x) for x in open(sf) if x.strip()]
    test = {}
    for r in rows:   # the last row of a test task counts (a re-run replaces an error row)
        if r.get("arm") == arm and str(r.get("rep")) == rep and r.get("phase", "test") == "test":
            test[r["ref"]] = r
    test = list(test.values())
    ok = [r for r in test if r.get("stopped") != "error"]
    hid = [r for r in ok if r["category"] == "hidden"]
    fs = [r for r in ok if r["category"] != "hidden"]
    xpf = d / f"rules_{tag}" / "explore.json"
    xp = json.loads(xpf.read_text()) if xpf.exists() else {}
    trials = xp.get("trials") or []
    wins = [t for t in trials if t.get("taken") and t.get("score", 0) >= 1.0]

    def xrow(r):
        x = r.get("rules_xp") or {}
        ruled = [y for y in (x.get("agreed") or []) + (x.get("fired") or []) if y.get("mode") == "rule"]
        done = bool([y for y in x.get("agreed") or [] if y.get("mode") == "rule"]
                    or [y for y in x.get("fired") or [] if y.get("mode") == "rule" and y.get("executed")])
        return bool(ruled), done
    ruled = [r for r in ok if xrow(r)[0]]
    gap = [r for r in ruled if not xrow(r)[1]]
    causes = collections.Counter()
    for r in hid:
        if float(r["score"]) >= 1.0:
            continue
        m, done = xrow(r)
        causes["rule matched and was carried out" if m and done else "rule matched, decision contradicted it" if m
               else "request stated its decision" if (r.get("rules_xp") or {}).get("stated") else "no supported rule"] += 1
    a = {"test_hidden": pct([float(r["score"]) >= 1.0 for r in hid]), "n_hidden": len(hid),
         "test_fs": pct([float(r["score"]) >= 1.0 for r in fs]), "n_fs": len(fs), "test_not_ok": len(test) - len(ok),
         "serving_hidden": pct([float(r["score"]) >= 1.0 for r in serving if r["category"] == "hidden"]),
         "serving_fs": pct([float(r["score"]) >= 1.0 for r in serving if r["category"] != "hidden"]),
         "served": len(serving), "trials": len(trials), "trials_taken": sum(1 for t in trials if t.get("taken")),
         "wins": len(wins), "wins_by_source": dict(collections.Counter(t.get("source") for t in wins)),
         "trials_by_source": dict(collections.Counter(t.get("source") for t in trials)),
         "last_win_t": max((t["t"] for t in wins), default=None),
         "learner_rankings": len(xp.get("rank") or {}),
         "test_rule_matched": len(ruled), "test_gap": len(gap),
         "gap_share": round(100 * len(gap) / len(ok), 1) if ok else None,
         "hidden_misses_by_cause": dict(causes),
         "test_rule_matched_100": pct([float(r["score"]) >= 1.0 for r in ruled]),
         "test_unruled_100": pct([float(r["score"]) >= 1.0 for r in ok if not xrow(r)[0]]),
         "lookup_holds_test": sum(int((r.get("rules_xp") or {}).get("lookup_holds") or 0) for r in ok),
         "system_lookups_test": sum(int((r.get("rules_xp") or {}).get("system_lookups") or 0) for r in ok),
         "brief_tokens_max": max([int(((r.get("rules_xp") or {}).get("brief") or {}).get("tokens") or 0) for r in ok] + [0]),
         "unsolved_regions": sum(1 for ls in (xp.get("regions") or {}).values() for lf in ls if not (lf.get("label") and lf.get("clean"))),
         "explore_rules": sum(1 for ls in (xp.get("regions") or {}).values() for lf in ls if lf.get("label") and lf.get("clean")),
         "dissent": xp.get("dissent"),
         "stated_serving": sum(1 for r in serving if (r.get("rules_xp") or {}).get("stated")),
         "stated_trialled": sum(1 for r in serving if (r.get("rules_xp") or {}).get("stated") and r.get("rules_explore"))}
    out[tag] = a
    lines += [f"-- {tag}: test Hidden {a['test_hidden']} ({a['n_hidden']}) FS {a['test_fs']} ({a['n_fs']}) not-ok {a['test_not_ok']}"
              f" | serving Hidden {a['serving_hidden']} FS {a['serving_fs']} ({a['served']})",
              f"   trials {a['trials']} (taken {a['trials_taken']}) by source {json.dumps(a['trials_by_source'])}; wins {a['wins']} "
              f"by source {json.dumps(a['wins_by_source'])}; last win t={a['last_win_t']}; learner rankings {a['learner_rankings']}; "
              f"regions solved {a['explore_rules']} / unsolved {a['unsolved_regions']}",
              f"   test: supported rule matched on {a['test_rule_matched']} tasks ({a['test_rule_matched_100']}% scored 100; "
              f"tasks without one: {a['test_unruled_100']}%); knowledge-action gap {a['test_gap']} tasks = {a['gap_share']}%",
              f"   Hidden misses by cause {json.dumps(a['hidden_misses_by_cause'])}; lookup holds at test {a['lookup_holds_test']}, "
              f"system lookups {a['system_lookups_test']}; largest per-request briefing {a['brief_tokens_max']} tokens; "
              f"decision-stating requests in serving {a['stated_serving']}, of them trialled {a['stated_trialled']}; "
              f"executor-vs-rule disagreements let through in serving {json.dumps(a['dissent'])}"]
hs = [a["test_hidden"] for a in out.values() if a["test_hidden"] is not None]
fss = [a["test_fs"] for a in out.values() if a["test_fs"] is not None]
if hs:
    fmin, fmean = (min(fss), round(sum(fss) / len(fss), 1)) if fss else (None, None)
    out["summary"] = {"hidden_min": min(hs), "hidden_mean": round(sum(hs) / len(hs), 1), "hidden_per_stream": hs,
                      "fs_min": fmin, "fs_mean": fmean, "streams": len(hs)}
    lines.append(f"SUMMARY test Hidden per stream {hs} MIN {min(hs)} mean {out['summary']['hidden_mean']} | FS per stream {fss} "
                 f"MIN {fmin} mean {fmean}")
cost: dict = collections.defaultdict(float)
stops: dict = collections.Counter()
for line in open(ledger):
    if d.name in line:
        r = json.loads(line)
        if not re.match(re.escape(d.name) + r"_(R\d|test|plan)", str(r.get("run_id"))):
            continue
        cost[str(r.get("run_id"))] += float(r.get("cost_usd") or 0)
        stops[str(r.get("stop_reason"))] += 1
out["cost_usd"], out["cost_total_usd"] = {k: round(v, 4) for k, v in sorted(cost.items())}, round(sum(cost.values()), 4)
lines.append(f"cost total {out['cost_total_usd']} {json.dumps(out['cost_usd'])} | model stop reasons {dict(stops)}")
(d / "fix6_report.json").write_text(json.dumps(out, indent=1))
(d / "fix6_report.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
