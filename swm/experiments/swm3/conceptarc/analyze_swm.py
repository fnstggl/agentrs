"""Analysis of the ConceptARC control arm 'swm' (run_swm.py): the unchanged SWM learner, fresh vs experienced.

    analyze_swm.py [--empty test_empty] [--ga test_GA] [--gb test_GB] [--streams stream_GA,stream_GB] [--write]

Arms: empty (no experience), GA-exp (frozen final state of the GA stream), GB-exp (of the GB stream); all on the 32
DEV tasks, test input 0. For an experienced arm, DEV tasks of the stream's own half are level B (unfamiliar tasks of
experienced concept groups), those of the other half level C (unfamiliar concept groups).
Per cell: solved rate (correct within 3 attempts), first-attempt rate, mean model calls, mean USD; paired by task:
experienced - empty, with bootstrap 95% intervals over tasks (and, as in the prereg, clustered by concept group).
DEV is exploratory. Note: this arm receives correct/incorrect feedback after every submission (native protocol).

--write: counts-only results/swm3/conceptarc/swm_control.json and swm_control.md (no grids, programs or task content;
task ids only).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402

RUNS = Path("/home/user/carc/ca")
LEDGER = Path("/home/user/carc/session/ledger.jsonl")
RES = HERE.parents[2] / "results" / "swm3" / "conceptarc"
METRICS = ("solved", "first", "calls", "usd")
B = 10_000


def load(name: str) -> dict[str, dict]:
    p = RUNS / f"swm_{name}" / "records.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["tid"]] = {"solved": float(r["solved"]), "first": float(r["first_correct"]), "calls": float(r["calls"]),
                             "usd": float(r["usd"]), "tokens": float(r.get("tokens") or 0), "wall": float(r["wall"]),
                             "demos": float(r["demos"]), "n_submits": float(r["n_submits"]),
                             "transfer": float(bool(r.get("transfer"))), "group": r["group"], "half": r["half"]}
    return out


def mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 6) if xs else None


def boot(diffs: dict[str, float], groups: dict[str, str], seed: int) -> dict:
    """Mean paired difference with 95% bootstrap intervals: over tasks, and clustered by concept group."""
    tids = sorted(diffs)
    if not tids:
        return {"n": 0}
    rng = random.Random(seed)
    m = sum(diffs[t] for t in tids) / len(tids)
    bs = []
    for _ in range(B):
        s = [diffs[tids[rng.randrange(len(tids))]] for _ in tids]
        bs.append(sum(s) / len(s))
    bs.sort()
    by: dict[str, list[str]] = defaultdict(list)
    for t in tids:
        by[groups[t]].append(t)
    gl = sorted(by)
    bg = []
    for _ in range(B):
        s = [diffs[t] for _ in gl for t in by[gl[rng.randrange(len(gl))]]]
        bg.append(sum(s) / len(s))
    bg.sort()
    q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))]  # noqa: E731
    return {"n": len(tids), "n_groups": len(gl), "mean": round(m, 6),
            "ci95_task": [round(q(bs, 0.025), 6), round(q(bs, 0.975), 6)],
            "ci95_group": [round(q(bg, 0.025), 6), round(q(bg, 0.975), 6)]}


def cell(rows: dict[str, dict], tids: list[str]) -> dict:
    have = [t for t in tids if t in rows]
    c = {"n": len(have)}
    for k in METRICS + ("tokens", "wall", "demos", "transfer"):
        c[k] = mean([rows[t][k] for t in have])
    return c


def stream_summary(name: str) -> dict:
    d = RUNS / f"swm_{name}"
    p = d / "records.jsonl"
    if not p.exists():
        return {}
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    out = {"n": len(rows), "solved": mean([float(r["solved"]) for r in rows]),
           "first": mean([float(r["first_correct"]) for r in rows]), "calls": mean([float(r["calls"]) for r in rows]),
           "learn_calls": mean([float(r["learn_calls"]) for r in rows]), "usd_solve": round(sum(r["usd"] for r in rows), 4),
           "usd_learn": round(sum(r["learn_usd"] for r in rows), 4), "transfer": sum(bool(r.get("transfer")) for r in rows),
           "complete": (d / "final-state.json").exists()}
    fs = d / "final-state.json"
    if fs.exists():
        st = json.loads(fs.read_text())["stores"]
        out["final_state"] = {"skills_ok": sum(1 for e in st["skills"].values() if e["status"] == "ok"),
                              "helpers": len(st["knowledge"]["helpers"]), "concepts": len(st["knowledge"]["concepts"]),
                              "tasks_unsolved": sum(1 for v in st["status"].values() if v == "unsolved")}
    return out


def spend() -> dict:
    by: dict[str, float] = defaultdict(float)
    n: dict[str, int] = defaultdict(int)
    with LEDGER.open("rb") as f:
        for line in f:
            if b"p4ca_swm" not in line:
                continue
            r = json.loads(line)
            rid = str(r.get("run_id", ""))
            if rid.startswith("p4ca_swm"):
                by[rid] += float(r.get("cost_usd") or 0.0)
                n[rid] += 1
    return {"total_usd": round(sum(by.values()), 4), "calls": sum(n.values()),
            "by_run": {k: {"usd": round(v, 4), "calls": n[k]} for k, v in sorted(by.items())}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--empty", default="test_empty")
    p.add_argument("--ga", default="test_GA")
    p.add_argument("--gb", default="test_GB")
    p.add_argument("--streams", default="stream_GA,stream_GB")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    dev = {h: D.ids("DEV", h) for h in ("GA", "GB")}
    groups = {t: D.SPLIT["tasks"][t]["group"] for h in dev for t in dev[h]}
    arms = {"empty": load(a.empty), "GA-exp": load(a.ga), "GB-exp": load(a.gb)}
    own = {"GA-exp": "GA", "GB-exp": "GB"}
    res: dict = {"arm": "swm (EnsembleCarcLearner, unchanged; F200, claude-haiku-5-5, no escalation)",
                 "protocol": {"test_input": 0, "attempt_cap": 3, "demo_cap": "len(train), file order",
                              "feedback": "correct/incorrect after every submission (more than the label-free arms)",
                              "split": "DEV (exploratory)"},
                 "cells": {}, "paired": {}, "negative_transfer": {}, "per_task": {}, "streams": {}}
    lines = []
    hdr = f"{'arm':8s} {'tasks':16s} {'n':>3s} {'solved':>7s} {'first':>7s} {'calls':>6s} {'usd':>8s}"
    lines.append(hdr)
    for arm, rows in arms.items():
        if not rows:
            continue
        parts = {"all": dev["GA"] + dev["GB"]}
        if arm == "empty":
            parts.update({"GA-half": dev["GA"], "GB-half": dev["GB"]})
        else:
            h = own[arm]
            o = "GB" if h == "GA" else "GA"
            parts.update({f"B ({h}-half)": dev[h], f"C ({o}-half)": dev[o]})
        for part, tids in parts.items():
            c = cell(rows, tids)
            res["cells"][f"{arm} | {part}"] = c
            lines.append(f"{arm:8s} {part:16s} {c['n']:3d} {c['solved'] or 0:7.3f} {c['first'] or 0:7.3f} "
                         f"{c['calls'] or 0:6.2f} {c['usd'] or 0:8.4f}")
    lines.append("")
    lines.append("paired experienced - empty (mean [95% CI over tasks] [95% CI clustered by group])")
    base = arms["empty"]
    seed = 0
    for arm in ("GA-exp", "GB-exp"):
        rows = arms[arm]
        if not rows or not base:
            continue
        h = own[arm]
        o = "GB" if h == "GA" else "GA"
        for lvl, tids in ((f"B ({h}-half)", dev[h]), (f"C ({o}-half)", dev[o]), ("all", dev["GA"] + dev["GB"])):
            both = [t for t in tids if t in rows and t in base]
            for k in METRICS:
                seed += 1
                b = boot({t: rows[t][k] - base[t][k] for t in both}, groups, seed)
                res["paired"][f"{arm} - empty | {lvl} | {k}"] = b
                if b["n"]:
                    lines.append(f"{arm:7s} {lvl:14s} {k:6s} n={b['n']:2d} {b['mean']:+.4f} "
                                 f"[{b['ci95_task'][0]:+.4f}, {b['ci95_task'][1]:+.4f}] "
                                 f"[{b['ci95_group'][0]:+.4f}, {b['ci95_group'][1]:+.4f}]")
        worse = [t for t in dev["GA"] + dev["GB"] if t in rows and t in base and rows[t]["solved"] < base[t]["solved"]]
        better = [t for t in dev["GA"] + dev["GB"] if t in rows and t in base and rows[t]["solved"] > base[t]["solved"]]
        res["negative_transfer"][arm] = {"solved_lost": worse, "solved_gained": better}
    for arm, rows in arms.items():
        res["per_task"][arm] = {t: {k: rows[t][k] for k in ("solved", "first", "calls", "usd")} for t in sorted(rows)}
    for s in a.streams.split(","):
        res["streams"][s] = stream_summary(s)
    res["spend"] = spend()
    lines.append("")
    for s, v in res["streams"].items():
        lines.append(f"stream {s}: " + json.dumps(v))
    lines.append(f"spend p4ca_swm*: ${res['spend']['total_usd']:.4f} over {res['spend']['calls']} calls")
    print("\n".join(lines))
    if a.write:
        RES.mkdir(parents=True, exist_ok=True)
        (RES / "swm_control.json").write_text(json.dumps(res, indent=1))
        (RES / "swm_control.md").write_text(markdown(res))
        print(f"wrote {RES / 'swm_control.json'} and swm_control.md")


def markdown(res: dict) -> str:
    """Short counts-only summary (task ids only)."""
    f = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"  # noqa: E731
    out = ["# ConceptARC control arm `swm`: the unchanged SWM learner, fresh vs experienced (DEV, exploratory)", "",
           "Generated by `experiments/swm3/conceptarc/analyze_swm.py` from `run_swm.py` runs. Learner: "
           "`swm2.carc.ensemble.EnsembleCarcLearner` unchanged, F200 settings, claude-haiku-5-5 only, no escalation. "
           "One instance = a DEV task's test input 0 under its opaque key; demonstrations = the task's train pairs in "
           "file order (the learner buys up to all of them); 3 attempts. **This arm is told correct/incorrect after "
           "every submission (its native protocol)**, which the label-free arms are not; in the stream a confirmed "
           "answer is also stored as an example of its task. Experienced arms: the frozen final state of the 32-task "
           "EXP stream of one half; level B = DEV tasks of that half, level C = of the other half.", "",
           "| arm | DEV tasks | n | solved (any of 3) | first attempt | mean calls | mean USD |", "|---|---|---|---|---|---|---|"]
    for k, c in res["cells"].items():
        arm, part = k.split(" | ")
        out.append(f"| {arm} | {part} | {c['n']} | {f(c['solved'])} | {f(c['first'])} | {f(c['calls'], 2)} | "
                   f"{f(c['usd'], 4)} |")
    out += ["", "Paired by task, experienced - empty: mean [95% bootstrap CI over tasks] (CI clustered by concept "
            "group in the JSON).", "", "| contrast | level | solved | first attempt | calls | USD |", "|---|---|---|---|---|---|"]
    rows: dict = {}
    for k, b in res["paired"].items():
        con, lvl, m = k.split(" | ")
        if b.get("n"):
            d = 4 if m == "usd" else 3 if m in ("solved", "first") else 2
            rows.setdefault((con, lvl), {})[m] = (f"{b['mean']:+.{d}f} [{b['ci95_task'][0]:+.{d}f}, "
                                                 f"{b['ci95_task'][1]:+.{d}f}]")
    for (con, lvl), v in rows.items():
        out.append(f"| {con} | {lvl} (n={res['paired'][f'{con} | {lvl} | solved']['n']}) | {v.get('solved', '-')} | "
                   f"{v.get('first', '-')} | {v.get('calls', '-')} | {v.get('usd', '-')} |")
    out += ["", "Tasks solved by empty but not by the experienced arm (negative transfer) / the reverse:", ""]
    for arm, v in res["negative_transfer"].items():
        out.append(f"- {arm}: lost {', '.join(v['solved_lost']) or 'none'}; gained {', '.join(v['solved_gained']) or 'none'}")
    out += ["", "Streams (32 EXP tasks each, learn=True, prequential):", ""]
    for s, v in res["streams"].items():
        if v:
            fs = v.get("final_state") or {}
            out.append(f"- {s}: n={v['n']}, solved {f(v['solved'])}, first {f(v['first'])}, mean calls "
                       f"{f(v['calls'], 2)}, USD solve {v['usd_solve']:.4f} + learn {v['usd_learn']:.4f}; final state: "
                       f"{fs.get('skills_ok')} verified task programs, {fs.get('helpers')} helpers, "
                       f"{fs.get('concepts')} concepts")
    out += ["", f"Spend (session ledger, run ids `p4ca_swm*`): ${res['spend']['total_usd']:.4f} over "
            f"{res['spend']['calls']} calls.", ""]
    return "\n".join(out)


if __name__ == "__main__":
    main()
