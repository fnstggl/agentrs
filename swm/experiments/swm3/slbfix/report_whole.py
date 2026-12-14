"""experiments/swm3/slbfix/report_whole.py <scenario> [<results root>] -- whole-scenario report (p3x_slb_whole_*):
arm R2BS + exploration (dir p3x_slb_whole_<scenario>, two streams) against the plain agent R0 on the same model
(dir p3x_slb_whole_r0_<scenario>). Per window and overall, per stream and mean: test Hidden / Fully Specified, the
serving curve, trials and wins, the knowledge-action gap at test, Hidden misses by cause, executor tool calls and
cost per test task, learner cost per serving task, total cost, and a paired bootstrap over test tasks for R2BS - R0.
The overall score is the benchmark's setting score: 100 x mean reward over ALL test tasks of the scenario in one
category, pooled over windows (docs/protocol.md, servelearnbench/scoring.py). Categories only for the report."""
from __future__ import annotations

import collections
import json
import random
import re
import sys
from pathlib import Path

scenario = sys.argv[1]
root = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results/swm3/slb")
LEDGER = Path("/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl")
d, d0 = root / f"p3x_slb_whole_{scenario}", root / f"p3x_slb_whole_r0_{scenario}"
# published rows (docs/leaderboard.csv, DeepSeek V4.1 Flash), Hidden / Fully Specified
BOARD = {"banking_l2": {"Blind": (19.4, 82.1), "RAG": (48.4, 77.1), "Mem0": (36.0, 96.5), "CH": (61.8, 91.0),
                        "Prime": (70.4, 89.1), "SkillOpt": (37.6, 95.5), "Oracle": (100.0, 100.0)},
         "retail_l1": {"Blind": (1.2, 100.0), "RAG": (51.2, 91.7), "Mem0": (18.8, 95.8), "CH": (50.0, 95.8),
                       "Prime": (80.0, 95.1), "SkillOpt": (23.8, 93.8), "Oracle": (100.0, 100.0)}}[scenario]
plan = json.loads((d / "plan.json").read_text())
W = plan["windows"]
n_units = {w: len(plan["tests"][str(w)]) for w in W}


def pct(xs):
    xs = list(xs)
    return round(100 * sum(xs) / len(xs), 1) if xs else None


def mean(xs, nd=2):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), nd) if xs else None


def test_rows(dd, arm):
    out = collections.defaultdict(dict)     # rep -> ref -> last ok row
    bad = 0
    for f in sorted(dd.glob("rows_shard*.jsonl")):
        for x in open(f):
            r = json.loads(x)
            if r.get("arm") != arm:
                continue
            if r.get("status") == "ok":
                out[int(r["rep"])][r["ref"]] = r
            else:
                bad += 1
    return out, bad


def full(r):
    return float(r["score"]) >= 1.0


def xrow(r):   # (a supported rule matched, the final decision is the rule's) -- as in report4.py
    x = r.get("rules_xp") or {}
    ruled = [y for y in (x.get("agreed") or []) + (x.get("fired") or []) if y.get("mode") == "rule"]
    done = bool([y for y in x.get("agreed") or [] if y.get("mode") == "rule"]
                or [y for y in x.get("fired") or [] if y.get("mode") == "rule" and y.get("executed")])
    return bool(ruled), done


def cause(r):
    m, done = xrow(r)
    return ("rule matched and was carried out" if m and done else "rule matched, decision contradicted it" if m
            else "request stated its decision" if (r.get("rules_xp") or {}).get("stated") else "no supported rule")


def cell(rs, cat):
    rs = [r for r in rs if (r["category"] == "hidden") == (cat == "hidden")]
    return pct(full(r) for r in rs), len(rs)


def ledger_costs(prefix):
    """run id -> {purpose -> usd}; and per learning run the non-executor cost by window (a ledger line belongs to
    the window of the most recent executor call of a served episode in that run)."""
    cost = collections.defaultdict(lambda: collections.defaultdict(float))
    stops = collections.Counter()
    lines = collections.defaultdict(list)
    for line in open(LEDGER):
        if prefix not in line:
            continue
        r = json.loads(line)
        rid = str(r.get("run_id"))
        if not re.fullmatch(re.escape(prefix) + r"_(R\w+_r\d+_learn|test_s\d+)", rid):
            continue
        cost[rid][str(r.get("purpose"))] += float(r.get("cost_usd") or 0)
        stops[str(r.get("stop_reason"))] += 1
        lines[rid].append(r)
    return cost, stops, lines


res: dict = {"scenario": scenario, "windows": W, "streams": {}}
L = [f"== whole scenario {scenario}: R2BS + exploration (2 streams) vs R0, claude-haiku-5-5; frozen code p3x_slb_fix6b_code"]
t2, bad2 = test_rows(d, "R2BS")
t0, bad0 = test_rows(d0, "R0")
r0 = t0.get(1, {})
cost, stops, led = ledger_costs(d.name)
cost0, stops0, _ = ledger_costs(d0.name)

# ---------------------------------------------------------------- per stream
for sf in sorted(d.glob("serving_R2BS_r*.jsonl")):
    rep = int(sf.stem.rsplit("_r", 1)[1])
    tag = f"R2BS_r{rep}"
    serving = [json.loads(x) for x in open(sf) if x.strip()]
    t_to_w = {int(r["timestamp"]): r["window"] for r in serving}
    test = list(t2.get(rep, {}).values())
    xpf = d / f"rules_{tag}" / "explore.json"
    xp = json.loads(xpf.read_text()) if xpf.exists() else {}
    trials = xp.get("trials") or []
    # learner cost by window from the ledger
    wcost = collections.defaultdict(float)
    idx_w = {i + 1: r["window"] for i, r in enumerate(serving)}
    cur = W[0]
    for r in led.get(f"{d.name}_{tag}_learn", []):
        m = re.fullmatch(r"ep(\d+)", str((r.get("meta") or {}).get("task")))
        if r.get("purpose") == "act":
            if m and int(m.group(1)) in idx_w:
                cur = idx_w[int(m.group(1))]
            continue
        wcost[cur] += float(r.get("cost_usd") or 0)
    S = {"windows": {}, "snapshots_tested": sorted({r["window"] for r in test})}
    for w in W + ["all"]:
        sv = [r for r in serving if w == "all" or r["window"] == w]
        ts = [r for r in test if w == "all" or r["window"] == w]
        tr = [t for t in trials if w == "all" or t_to_w.get(int(t.get("t") or -1)) == w]
        wins = [t for t in tr if t.get("taken") and float(t.get("score") or 0) >= 1.0]
        ruled = [r for r in ts if xrow(r)[0]]
        gap = [r for r in ruled if not xrow(r)[1]]
        h, nh = cell(ts, "hidden")
        f, nf = cell(ts, "fs")
        lc = sum(wcost.values()) if w == "all" else wcost.get(w, 0.0)
        S["windows"][str(w)] = {
            "test_hidden": h, "n_hidden": nh, "test_fs": f, "n_fs": nf, "n_test": len(ts),
            "n_test_planned": sum(n_units.values()) if w == "all" else n_units[w],
            "served": len(sv), "serving_hidden": cell(sv, "hidden")[0], "serving_n_hidden": cell(sv, "hidden")[1],
            "serving_fs": cell(sv, "fs")[0],
            "trials": len(tr), "trials_taken": sum(1 for t in tr if t.get("taken")), "wins": len(wins),
            "trials_by_source": dict(collections.Counter(t.get("source") for t in tr)),
            "wins_by_source": dict(collections.Counter(t.get("source") for t in wins)),
            "rule_matched": len(ruled), "rule_matched_100": pct(full(r) for r in ruled),
            "unruled_100": pct(full(r) for r in ts if not xrow(r)[0]),
            "gap": len(gap), "gap_share": round(100 * len(gap) / len(ts), 1) if ts else None,
            "hidden_misses_by_cause": dict(collections.Counter(cause(r) for r in ts
                                                               if r["category"] == "hidden" and not full(r))),
            "fs_misses_by_cause": dict(collections.Counter(cause(r) for r in ts
                                                           if r["category"] != "hidden" and not full(r))),
            "exec_tool_calls_per_test": mean(r.get("exec_tool_calls") for r in ts),
            "exec_cost_per_test": mean((r.get("exec_cost_usd") for r in ts), 5),
            "exec_tool_calls_per_serving": mean(r.get("exec_tool_calls") for r in sv),
            "learner_cost": round(lc, 4), "learner_cost_per_serving": round(lc / len(sv), 5) if sv else None,
            "rules_tokens_mean_test": mean((r.get("rules_tokens") for r in ts), 0),
            "not_finished_test": sum(1 for r in ts if not r.get("finished")),
            "stopped_test": dict(collections.Counter(str(r.get("stopped")) for r in ts)),
        }
    S["dissent"] = xp.get("dissent")
    S["regions_solved"] = sum(1 for ls in (xp.get("regions") or {}).values() for lf in ls if lf.get("label") and lf.get("clean"))
    S["regions_unsolved"] = sum(1 for ls in (xp.get("regions") or {}).values() for lf in ls if not (lf.get("label") and lf.get("clean")))
    S["learner_rankings"] = len(xp.get("rank") or {})
    S["l2_sessions"] = dict(collections.Counter(str(r.get("l2")) for r in serving if r.get("l2")))
    lib = ((serving[-1].get("skills_auto") or {}).get("library") or {}) if serving else {}
    S["skills_library_end"] = lib
    S["skill_calls_test"] = sum(int(r.get("skill_calls") or 0) for r in test)
    res["streams"][tag] = S

# ---------------------------------------------------------------- R0
R0 = {}
for w in W + ["all"]:
    ts = [r for r in r0.values() if w == "all" or r["window"] == w]
    h, nh = cell(ts, "hidden")
    f, nf = cell(ts, "fs")
    R0[str(w)] = {"test_hidden": h, "n_hidden": nh, "test_fs": f, "n_fs": nf, "n_test": len(ts),
                  "exec_tool_calls_per_test": mean(r.get("exec_tool_calls") for r in ts),
                  "exec_cost_per_test": mean((r.get("exec_cost_usd") for r in ts), 5)}
res["R0"] = R0

# ---------------------------------------------------------------- tables
tags = sorted(res["streams"])


def row(label, fn, ws=None):
    ws = ws if ws is not None else [str(w) for w in W] + ["all"]
    return f"{label:<34}" + "".join(f"{str(fn(w)):>14}" for w in ws)


def both(key, n=None):
    def fn(w):
        vs = [res["streams"][t]["windows"][w][key] for t in tags]
        s = " / ".join("-" if v is None else str(v) for v in vs)
        return s
    return fn


def avg(key, nd=1):
    return lambda w: mean([res["streams"][t]["windows"][w][key] for t in tags], nd)


hdr = f"{'':<34}" + "".join(f"{('w' + str(w)):>14}" for w in W) + f"{'ALL (pooled)':>14}"
L += ["", "TEST (frozen snapshot of each window; streams r1 / r2)", hdr,
      row("n test tasks Hidden / FS", lambda w: f"{R0[w]['n_hidden']} / {R0[w]['n_fs']}"),
      row("R2BS Hidden per stream", both("test_hidden")), row("R2BS Hidden mean", avg("test_hidden")),
      row("R0   Hidden", lambda w: R0[w]["test_hidden"]),
      row("R2BS FS per stream", both("test_fs")), row("R2BS FS mean", avg("test_fs")),
      row("R0   FS", lambda w: R0[w]["test_fs"]),
      row("R2BS test rows ok per stream", both("n_test")),
      "", "SERVING (learning on)", hdr,
      row("served per stream", both("served")), row("n serving Hidden (r1)", lambda w: res["streams"][tags[0]]["windows"][w]["serving_n_hidden"] if tags else None),
      row("serving Hidden per stream", both("serving_hidden")), row("serving Hidden mean", avg("serving_hidden")),
      row("serving FS per stream", both("serving_fs")), row("serving FS mean", avg("serving_fs")),
      row("trials per stream", both("trials")), row("wins per stream", both("wins")),
      "", "KNOWLEDGE-ACTION GAP AT TEST (supported rule matched, final decision contradicted it)", hdr,
      row("rule matched, tasks", both("rule_matched")), row("  of them scored 100, %", both("rule_matched_100")),
      row("no rule matched: scored 100, %", both("unruled_100")),
      row("gap tasks", both("gap")), row("gap share of test tasks, %", both("gap_share")),
      "", "EFFORT AND COST", hdr,
      row("exec tool calls / test, R2BS", avg("exec_tool_calls_per_test", 2)),
      row("exec tool calls / test, R0", lambda w: R0[w]["exec_tool_calls_per_test"]),
      row("exec USD / test task, R2BS", avg("exec_cost_per_test", 5)),
      row("exec USD / test task, R0", lambda w: R0[w]["exec_cost_per_test"]),
      row("learner USD / serving task", avg("learner_cost_per_serving", 5)),
      row("briefing tokens at test (mean)", avg("rules_tokens_mean_test", 0)), ""]
for t in tags:
    S = res["streams"][t]
    a = S["windows"]["all"]
    L.append(f"-- {t}: trials {a['trials']} (taken {a['trials_taken']}) by source {json.dumps(a['trials_by_source'])}; wins "
             f"{a['wins']} by source {json.dumps(a['wins_by_source'])}; regions solved {S['regions_solved']} / unsolved "
             f"{S['regions_unsolved']}; learner rankings {S['learner_rankings']}; executor-vs-rule disagreements let through "
             f"in serving {json.dumps(S['dissent'])}; skills library at end {json.dumps(S['skills_library_end'])}; skill calls "
             f"at test {S['skill_calls_test']}; test episodes by stop {json.dumps(a['stopped_test'])}")
    for w in [str(x) for x in (S["snapshots_tested"] or W)[-2:]]:   # the last two windows that were tested
        L.append(f"   w{w} Hidden misses by cause {json.dumps(S['windows'][w]['hidden_misses_by_cause'])}; FS misses by cause "
                 f"{json.dumps(S['windows'][w]['fs_misses_by_cause'])}")

# ---------------------------------------------------------------- paired bootstrap over test tasks
# only windows whose test set is complete in EVERY stream are paired (a stopped run leaves later windows untested)
full_w = [w for w in W if tags and all(res["streams"][t]["windows"][str(w)]["n_test"] == n_units[w] for t in tags)]
res["windows_fully_tested"] = full_w
refs = [r for r in r0 if r0[r]["window"] in full_w and all(r in t2.get(int(t.rsplit('_r', 1)[1]), {}) for t in tags)]
pairs = []
for ref in refs:
    a = [float(t2[int(t.rsplit("_r", 1)[1])][ref]["score"]) for t in tags]
    pairs.append((r0[ref]["category"] == "hidden", sum(a) / len(a), float(r0[ref]["score"])))
rng = random.Random(20261213)


def boot(ps):
    if not ps:
        return None
    n = len(ps)
    pt = 100 * sum(a - b for _, a, b in ps) / n
    diffs = [a - b for _, a, b in ps]
    ds = []
    for _ in range(10000):
        ds.append(100 * sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    ds.sort()
    return {"n": n, "r2bs": round(100 * sum(a for _, a, _ in ps) / n, 1), "r0": round(100 * sum(b for _, _, b in ps) / n, 1),
            "diff": round(pt, 1), "ci95": [round(ds[249], 1), round(ds[9749], 1)]}


res["paired"] = {"hidden": boot([p for p in pairs if p[0]]), "fully_specified": boot([p for p in pairs if not p[0]]),
                 "all_tasks": boot(pairs), "n_paired": len(pairs), "n_planned": sum(n_units.values())}
L += ["", f"PAIRED R2BS - R0 over test tasks (per task: mean of the R2BS streams minus R0; 10,000 resamples of tasks; "
          f"{len(pairs)} of {sum(n_units.values())} planned tasks paired: windows {full_w}, the ones fully tested in every stream)"]
for k in ("hidden", "fully_specified", "all_tasks"):
    b = res["paired"][k]
    if b:
        L.append(f"   {k:<16} n={b['n']:<4} R2BS {b['r2bs']:>5}  R0 {b['r0']:>5}  diff {b['diff']:+.1f}  95% CI [{b['ci95'][0]:+.1f}, {b['ci95'][1]:+.1f}]")

# ---------------------------------------------------------------- leaderboard (NOT comparable)
ours_h, ours_f = avg("test_hidden")("all"), avg("test_fs")("all")
cov = "all windows" if full_w == W else f"ONLY the tested rows (windows fully tested: {full_w} of {W}) -- not a scenario score"
r0cov = [r for r in r0.values() if r["window"] in full_w]
L += ["", "PUBLISHED LEADERBOARD ROWS, DeepSeek V4.1 Flash (docs/leaderboard.csv) -- NOT COMPARABLE with our rows: a different",
      "model (ours: claude-haiku-5-5), and our arm adds tools, skills and a guard that the official method interface does",
      "not allow, on our own acting loop with block size 1. Same aggregation (pooled over all test tasks of the scenario).",
      f"   {'method':<28}{'Hidden':>8}{'FS':>8}"]
for m, (h, f) in BOARD.items():
    L.append(f"   {m + ' (DeepSeek V4.1 Flash)':<28}{h:>8}{f:>8}")
L.append(f"   {'ours R0 (Haiku)':<28}{str(R0['all']['test_hidden']):>8}{str(R0['all']['test_fs']):>8}")
L.append(f"   {'ours R2BS+explore (Haiku)':<28}{str(ours_h):>8}{str(ours_f):>8}   per stream Hidden {both('test_hidden')('all')}, FS {both('test_fs')('all')}; {cov}")
if full_w != W:
    L.append(f"   {'ours R0, same windows':<28}{str(cell(r0cov, 'hidden')[0]):>8}{str(cell(r0cov, 'fs')[0]):>8}   (R0 on windows {full_w} only)")

# ---------------------------------------------------------------- cost
tot = {k: round(sum(v.values()), 4) for k, v in sorted(cost.items())}
tot0 = {k: round(sum(v.values()), 4) for k, v in sorted(cost0.items())}
bypurpose = collections.defaultdict(float)
for v in cost.values():
    for p, c in v.items():
        bypurpose[p] += c
res["cost"] = {"r2bs_runs": tot, "r0_runs": tot0, "r2bs_total": round(sum(tot.values()), 4), "r0_total": round(sum(tot0.values()), 4),
               "r2bs_by_purpose": {k: round(v, 4) for k, v in sorted(bypurpose.items())},
               "stop_reasons": dict(stops), "stop_reasons_r0": dict(stops0)}
res["not_ok_rows"] = {"R2BS": bad2, "R0": bad0}
L += ["", f"COST (ledger) R2BS {res['cost']['r2bs_total']} USD {json.dumps(tot)}; by purpose {json.dumps(res['cost']['r2bs_by_purpose'])}",
      f"   R0 {res['cost']['r0_total']} USD {json.dumps(tot0)}; scenario total {round(res['cost']['r2bs_total'] + res['cost']['r0_total'], 4)} USD",
      f"   model stop reasons R2BS {dict(stops)} R0 {dict(stops0)}; test rows not ok (re-run on resume) R2BS {bad2}, R0 {bad0}"]
(d / "whole_report.json").write_text(json.dumps(res, indent=1))
(d / "whole_report.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
