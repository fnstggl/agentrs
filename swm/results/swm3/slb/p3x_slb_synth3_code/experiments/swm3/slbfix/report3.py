"""report3.py <results dir> [ledger]: round 4 (p3x_slb_fix5_*) -- per learning stream: test Hidden / FS; the Hidden
test misses by cause; learner writes refused, plain-language notes, conditions dropped, combination rules; guard
fires and what the held requests scored; mean and range over the streams. Reads exported rows, traces and the
exported learner state (``rules_<arm>_r<rep>/rulebook.json``) only.

Cause of a Hidden test miss (from the trace's own lookups and decision and the frozen rulebook -- no grader
internals):
    multi-part       the request has parts (ranked alternatives / batch lines)
    rule not followed a live rule's conditions hold on the looked-up facts and the decision taken is another one
    rule followed     a live rule's conditions hold, its decision was taken, and it scored below 100
    no rule          no live rule's conditions hold (includes: the fact a rule needs was not looked up)
    other            no decision was made / the request ended in an error
"""
from __future__ import annotations

import collections
import glob
import gzip
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from swm2.learner import block as B  # noqa: E402
from swm2.learner import rulecheck as rc  # noqa: E402

READ_PREFIX = ("get_", "read_", "find_", "list_", "search", "lookup", "calculate", "think")
d = Path(sys.argv[1])
ledger = Path(sys.argv[2] if len(sys.argv) > 2 else "/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl")
rows = [json.loads(x) for f in sorted(glob.glob(str(d / "rows_shard*.jsonl"))) for x in open(f)]
m = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None  # noqa: E731


def cause(st: dict, arm: str, rep: str, ref: str) -> tuple[str, str]:
    f = d / "traces" / arm / f"r{rep}_{ref}.json.gz"
    if not f.exists():
        return "other", "no trace"
    t = json.load(gzip.open(f))["trace"]
    rec = B.episode_record(evidence_id="x", t=0, instruction=t.get("instruction") or "", transitions=t.get("transitions") or [],
                           score=0.0, is_read=lambda n, a: n.startswith(READ_PREFIX))
    case = rc.case_of(rec)
    B.with_kinds(st, [case]) if st.get("kind_spec") else None
    kind = str(case["facts"].get(rc.KIND_FIELD))
    if rc.composite_member(case, st.get("kind_spec")):
        view = (st.get("part_kinds") or {}).get(kind)
        detail = kind
        if view:
            parts, rules = B.parts_of_case(st, case, view)
            detail += f": {sum(1 for r in rules if r is not None)}/{len(parts)} parts decided by a rule"
            combo = (st.get("combos") or {}).get(kind)
            if combo:
                ok, det, _ = rc.combo_judge(combo, parts, [None if r is None else (r["decision_action"], dict(r.get("decision_args") or {})) for r in rules], case.get("calls") or [])
                detail += f"; decision {'agrees with' if ok else 'AGAINST'} rules+combination" + (" (fully determined)" if det else "")
            else:
                detail += "; no combination rule"
        return "multi-part", detail
    if not case["decisions"]:
        return "other", f"{kind}: no decision ({t.get('stopped')})"
    live = [r for r in (st.get("rules") or {}).values() if r.get("when") and r.get("status") in ("settled", "tentative")
            and rc.matches(r["when"], case["facts"])]
    if not live:
        return "no rule", kind
    r = max(live, key=lambda r: (len(r["when"]), r["status"] == "settled", int(r["id"][1:])))
    ag = rc.agrees(case, r["decision_action"], r.get("decision_args") or {})
    return ("rule followed" if ag else "rule not followed"), f"{kind}: [{r['id']}] {r['status']} -> {rc.call_text(r['decision_action'], r.get('decision_args'))}; took {rc.decision_text(case)}"


lines, out = [f"== {d.name}"], {}
for f in sorted(glob.glob(str(d / "serving_*_r*.jsonl"))):
    arm, rep = re.match(r"serving_(.+)_r(\d+)\.jsonl", Path(f).name).groups()
    serving = [json.loads(x) for x in open(f)]
    test = {r["ref"]: r for r in rows if r["arm"] == arm and int(r.get("rep", 1)) == int(rep)}
    ok = [r for r in test.values() if r.get("status", "ok") == "ok"]
    hid = [r for r in ok if r["category"] == "hidden"]
    fs = [r for r in ok if r["category"] != "hidden"]
    sp = d / f"rules_{arm}_r{rep}" / "rulebook.json"
    st = json.loads(sp.read_text()) if sp.exists() else {}
    causes: dict = collections.Counter()
    details = []
    for r in hid:
        if float(r["score"]) < 1.0:
            c, why = cause(st, arm, rep, r["ref"])
            causes[c] += 1
            details.append(f"{r['ref']} {c}: {why}")
    fs_miss = [f"{r['ref']} {' '.join(cause(st, arm, rep, r['ref']))}" for r in fs if float(r["score"]) < 1.0]
    blocks = [r["l2_block"] for r in serving if (r.get("l2_block") or {}).get("block")]
    ff = d / f"blocks_flush_{arm}_r{rep}.jsonl"
    blocks += [json.loads(x) for x in open(ff)] if ff.exists() else []
    ses = [o for b in blocks for o in (b.get("sessions") or [])]
    # a guard firing = a decision held because a rule (or rules + combination) prescribes another one; a lookup
    # hold (rule id "lookups", snapshot fix5e on) = a multi-part decision held until the parts' lookups are made
    is_hold = lambda r: any(x.get("rule") == "lookups" for x in r.get("rules_guard_detail") or [])  # noqa: E731
    is_rule = lambda r: bool(r.get("rules_guard_fired")) and (  # noqa: E731
        any(x.get("rule") != "lookups" for x in r.get("rules_guard_detail") or []) or not r.get("rules_guard_detail"))
    fired_t = [r for r in ok if is_rule(r)]
    fired_s = [r for r in serving if is_rule(r)]
    holds_t = [r for r in ok if is_hold(r)]
    gh = [float(r["score"]) for r in fired_t if r["category"] == "hidden"]
    a = {"test_hidden": m([float(r["score"]) for r in hid]), "n_hidden": len(hid),
         "test_fs": m([float(r["score"]) for r in fs]), "n_fs": len(fs), "test_not_ok": len(test) - len(ok),
         "serving_hidden": m([float(r["score"]) for r in serving if r["category"] == "hidden"]),
         "serving_fs": m([float(r["score"]) for r in serving if r["category"] != "hidden"]), "served": len(serving),
         "hidden_misses_by_cause": dict(causes), "hidden_miss_detail": details, "fs_misses": fs_miss,
         "learner": {"sessions": len(ses), "tool_calls": sum(int(o.get("tool_calls") or 0) for o in ses),
                     "refused_calls": sum(int(o.get("tool_calls") or 0) - int(o.get("ok_calls") or 0) for o in ses),
                     "refused_rule_writes": sum(int(o.get("refused_writes") or 0) for o in ses),
                     "notes_written": sum(int(o.get("notes") or 0) for o in ses),
                     "conditions_dropped": sum(int(o.get("pruned") or 0) for o in ses),
                     "combination_writes": sum(int(o.get("combos") or 0) for o in ses),
                     "exhausted": sum(int(o.get("exhausted") or 0) for o in ses)},
         "state_end": {"rules": len(st.get("rules") or {}),
                       "settled": sum(1 for r in (st.get("rules") or {}).values() if r.get("status") == "settled"),
                       "tentative": sum(1 for r in (st.get("rules") or {}).values() if r.get("status") == "tentative"),
                       "notes": sum(len(v) for v in (st.get("free") or {}).values()),
                       "combos": {k: v.get("status") for k, v in (st.get("combos") or {}).items()},
                       "intent_types": bool((st.get("kind_spec") or {}).get("intent")),
                       "types": sorted({str(c["value"]) for r in (st.get("rules") or {}).values() for c in r.get("when") or [] if c["field"] == rc.KIND_FIELD})},
         "guard_test": {"fired": len(fired_t), "fired_hidden": len(gh), "hidden_scored_100": sum(1 for x in gh if x >= 1.0),
                        "fired_fs": len(fired_t) - len(gh),
                        "fs_scored_100": sum(1 for r in fired_t if r["category"] != "hidden" and float(r["score"]) >= 1.0),
                        "parts_fired": sum(int(r.get("rules_guard_parts_fired") or 0) for r in ok),
                        "overridden": sum(int(r.get("rules_guard_overridden") or 0) for r in ok),
                        "lookup_holds": len(holds_t),
                        "lookup_holds_hidden_100": f"{sum(1 for r in holds_t if r['category'] == 'hidden' and float(r['score']) >= 1.0)}"
                                                   f"/{sum(1 for r in holds_t if r['category'] == 'hidden')}",
                        "lookup_holds_fs_100": f"{sum(1 for r in holds_t if r['category'] != 'hidden' and float(r['score']) >= 1.0)}"
                                               f"/{sum(1 for r in holds_t if r['category'] != 'hidden')}"},
         "guard_serving": {"fired": len(fired_s), "scored_100": sum(1 for r in fired_s if float(r["score"]) >= 1.0)},
         "parts_notes_test": sum(1 for r in ok if r.get("rules_parts_notes")),
         "explore_serving": {"suggested": sum(1 for r in serving if r.get("rules_explore")),
                             "taken": sum(1 for r in serving if (r.get("rules_explore") or {}).get("taken"))}}
    out[f"{arm}_r{rep}"] = a
    lines += [f"-- {arm} r{rep}: test Hidden {a['test_hidden']} ({a['n_hidden']}) FS {a['test_fs']} ({a['n_fs']}) not-ok "
              f"{a['test_not_ok']} | serving Hidden {a['serving_hidden']} FS {a['serving_fs']} ({a['served']})",
              f"   Hidden misses by cause: {json.dumps(a['hidden_misses_by_cause'])}",
              *[f"     {x}" for x in details],
              *([f"   FS misses: {'; '.join(fs_miss)}"] if fs_miss else []),
              f"   learner {json.dumps(a['learner'])}",
              f"   end state {json.dumps(a['state_end'])}",
              f"   guard at test {json.dumps(a['guard_test'])} serving {json.dumps(a['guard_serving'])} | parts briefings "
              f"at test {a['parts_notes_test']} | exploration {json.dumps(a['explore_serving'])}"]
hs = [a["test_hidden"] for a in out.values() if a["test_hidden"] is not None]
fss = [a["test_fs"] for a in out.values() if a["test_fs"] is not None]
if hs:
    out["summary"] = {"hidden_mean": round(sum(hs) / len(hs), 1), "hidden_range": [min(hs), max(hs)],
                      "fs_mean": round(sum(fss) / len(fss), 1), "fs_range": [min(fss), max(fss)], "streams": len(hs)}
    lines.append(f"SUMMARY test Hidden mean {out['summary']['hidden_mean']} range {min(hs)}-{max(hs)} | FS mean "
                 f"{out['summary']['fs_mean']} range {min(fss)}-{max(fss)} | {len(hs)} streams")
cost: dict = collections.defaultdict(float)
stops: dict = collections.Counter()
for line in open(ledger):
    if d.name in line:
        r = json.loads(line)
        if not re.match(re.escape(d.name) + r"_(R\d|test|plan)", str(r.get("run_id"))):
            continue   # another run whose name merely starts with this one's
        cost[str(r.get("run_id"))] += float(r.get("cost_usd") or 0)
        stops[str(r.get("stop_reason"))] += 1
out["cost_usd"] = {k: round(v, 4) for k, v in sorted(cost.items())}
out["cost_total_usd"], out["stop_reasons"] = round(sum(cost.values()), 4), dict(stops)
lines.append(f"cost {json.dumps(out['cost_usd'])} total {out['cost_total_usd']} | model stop reasons {dict(stops)}")
(d / "fix_report.json").write_text(json.dumps(out, indent=1))
(d / "fix_report.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
