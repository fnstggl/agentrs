"""Report of the all-window R3P measurement (`p3x_slb_synth2_*`):
    python experiments/swm3/synth/report_synth2.py <scenario> <R3P run dir> [--plain <R0 run dir>] [--p0 <P0 w0 run dir>]
Per window and overall (the benchmark's setting score = mean reward x 100 over ALL test tasks of the scenario of one
category, docs/protocol.md): Hidden / FS per stream with MIN and mean; test decisions by source with accuracy; change
points accepted (stream position against the true window boundaries); the serving curve; cost per task split into
executor and proposer; next to it the plain agent (arm R0, another engineer's rows, reused) and the published
leaderboard rows (NOT comparable). Reads row files only (no request text). Writes <run dir>/synth2_report.json."""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
from pathlib import Path

LEADERBOARD = Path("/Users/beckettzahedi/Projects/agentrs/swm/ext/ServeLearnBench/docs/leaderboard.csv")


def pct(xs):
    return round(100 * sum(xs) / len(xs), 1) if xs else None


def load(d: Path):
    test = {}
    for f in sorted(glob.glob(str(d / "rows_shard*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if r.get("phase") == "test" and r.get("status") == "ok":
                test[(r["arm"], r["rep"], r["window"], r["ref"])] = r
    serving = collections.defaultdict(list)
    for f in sorted(glob.glob(str(d / "serving_*_r*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            serving[r["rep"]].append(r)
    for v in serving.values():
        v.sort(key=lambda r: (r["window"], r["pos"]))
    flush = collections.defaultdict(list)
    for f in sorted(glob.glob(str(d / "synth_flush_*_r*.jsonl"))):
        rep = int(f.rsplit("_r", 1)[1].split(".")[0])
        flush[rep] = [json.loads(line) for line in open(f)]
    return list(test.values()), serving, flush


def hf(rows):
    return [pct([r["score"] for r in rows if r["category"] == "hidden"]),
            pct([r["score"] for r in rows if r["category"] != "hidden"]),
            sum(1 for r in rows if r["category"] == "hidden"), sum(1 for r in rows if r["category"] != "hidden")]


def stat(xs):
    xs = [x for x in xs if x is not None]
    return {"per_stream": xs, "min": min(xs) if xs else None, "mean": round(sum(xs) / len(xs), 1) if xs else None}


def usage(rows, role):
    return sum(float(((r.get("usage") or {}).get(role) or {}).get("cost_usd", 0) or 0) for r in rows)


def ledger_cost(name: str) -> dict:
    """USD by stream / test and role from the cost ledger (the authority on spend): proposer = purposes synth_*."""
    import os
    p = Path(os.environ.get("SWM_COST_LEDGER", "/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl"))
    out: dict = collections.defaultdict(float)
    if not p.exists():
        return {}
    with p.open() as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 120_000_000))
        f.readline()
        for line in f:
            if name not in line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            rid = str(r.get("run_id", ""))
            if not rid.startswith(name + "_"):
                continue
            part = rid[len(name) + 1:]
            pur = str(r.get("purpose", ""))
            role = "proposer" if pur.startswith("synth_") else "skills" if pur.startswith("skill") else "executor"
            out[f"{'test' if part.startswith('test') else part}|{role}"] += float(r.get("cost_usd") or 0)
    return {k: round(v, 3) for k, v in sorted(out.items())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("run")
    ap.add_argument("--plain", default="")
    ap.add_argument("--p0", default="")
    a = ap.parse_args()
    d = Path(a.run)
    test, serving, flush = load(d)
    reps = sorted({r["rep"] for r in test} | set(serving))
    wins = sorted({r["window"] for r in test})
    out: dict = {"scenario": a.scenario, "run": d.name, "streams": reps, "windows": wins, "test": {}, "sources": {}}
    print(f"===== {d.name} ({a.scenario}): streams {reps}, windows with test rows {wins}, test rows {len(test)}")
    for w in wins + ["all"]:
        per = {rep: hf([r for r in test if r["rep"] == rep and (w == "all" or r["window"] == w)]) for rep in reps}
        out["test"][str(w)] = {"hidden": stat([per[r][0] for r in reps]), "fs": stat([per[r][1] for r in reps]),
                               "n": {r: per[r][2:] for r in reps}}
        print(f"test w{w}: Hidden {out['test'][str(w)]['hidden']}  FS {out['test'][str(w)]['fs']}  n(H,FS) {per[reps[0]][2:] if reps else None}")
        src = collections.defaultdict(list)
        for r in test:
            if w == "all" or r["window"] == w:
                s = r.get("synth") or {}
                k = (s.get("source") or "-") + ("/" + str(s.get("why")) if s.get("source") != "program-unanimous" else "")
                src[k].append(r["score"])
        out["sources"][str(w)] = {k: [len(v), pct(v)] for k, v in sorted(src.items())}
        print("    decisions by source [n, % right]:", json.dumps(out["sources"][str(w)]))
    closes = collections.Counter((bool((r.get("synth") or {}).get("closed")), bool((r.get("synth") or {}).get("close_held")))
                                 for r in test)
    out["closing"] = {"system_closed": closes[(True, False)] + closes[(True, True)], "held": closes[(False, True)] + closes[(True, True)]}
    out["serving"] = {}
    for rep in reps:
        rows = serving.get(rep) or []
        if not rows:
            continue
        bounds = [i for i, r in enumerate(rows) if i and r["window"] != rows[i - 1]["window"]]
        changes, events = [], []
        for i, r in enumerate(rows):
            s = r.get("synth") or {}
            ch = (s.get("round") or {}).get("change") or {}
            if ch.get("accepted"):
                changes.append({"accepted_at": i + 1, "window": r["window"], "new_segment_n": ch.get("new_segment_n"),
                                "split_after_case": i + 1 - int(ch.get("new_segment_n") or 0),
                                "provisional": ch.get("provisional"), "votes": ch.get("votes")})
            if s.get("provisional"):
                events.append({"at": i + 1, "event": s["provisional"]})
        blocks = [hf(rows[i:i + 20])[:2] for i in range(0, len(rows), 20)]
        src = collections.defaultdict(list)
        for r in rows:
            s = r.get("synth") or {}
            src[(s.get("source") or "-") + ("/" + str(s.get("why")) if s.get("source") == "model" else "")].append(r["score"])
        prop = max([(r.get("synth") or {}).get("cost_usd") or 0 for r in rows] or [0])
        fl = sum(float(x.get("cost_usd") or 0) + float((x.get("select") or {}).get("cost_usd") or 0) for x in flush.get(rep) or [])
        rounds = [x for x in ((r.get("synth") or {}).get("round") for r in rows) if x]
        trows = [r for r in test if r["rep"] == rep]
        o = {"n": len(rows), "true_boundaries_after_case": bounds, "changes": changes, "provisional_events": events,
             "by_window": {w: hf([r for r in rows if r["window"] == w])[:2] for w in sorted({r["window"] for r in rows})},
             "first36_by_window": {w: pct([r["score"] for r in rows if r["window"] == w][:36])
                                   for w in sorted({r["window"] for r in rows})},
             "blocks_of_20_H_FS": blocks, "by_source": {k: [len(v), pct(v)] for k, v in sorted(src.items())},
             "rounds": len(rounds), "selection": [{"window": x.get("window"), **(x.get("select") or {})}
                                                  for x in flush.get(rep) or [] if x.get("select")],
             "cost": {"executor_serving": round(usage(rows, "executor"), 3), "executor_test": round(usage(trows, "executor"), 3),
                      "proposer_stream": round(prop, 3), "proposer_flush_included_or_extra": round(fl, 3),
                      "tasks": len(rows) + len(trows),
                      "executor_per_task": round((usage(rows, "executor") + usage(trows, "executor")) / max(1, len(rows) + len(trows)), 5),
                      "proposer_per_task": round(prop / max(1, len(rows) + len(trows)), 5)}}
        out["serving"][rep] = o
        print(f"serving r{rep}: n {o['n']} true boundaries after case {bounds}")
        print(f"    change points accepted: {json.dumps(changes)}  provisional events: {json.dumps(events)}")
        print(f"    Hidden/FS by window {json.dumps(o['by_window'])}  first 36 of each window (all categories) {json.dumps(o['first36_by_window'])}")
        print(f"    Hidden/FS by block of 20: {blocks}")
        print(f"    decisions by source [n, % right]: {json.dumps(o['by_source'])}")
        print(f"    cost: {json.dumps(o['cost'])}  rounds {o['rounds']}  selections {len(o['selection'])}")
    led = ledger_cost(d.name)
    n_tasks = sum(len(v) for v in serving.values()) + len(test)
    out["ledger_cost"] = {**led, "total": round(sum(led.values()), 3), "tasks": n_tasks,
                          "proposer_per_task": round(sum(v for k, v in led.items() if k.endswith("proposer")) / max(1, n_tasks), 5),
                          "executor_and_skills_per_task": round(sum(v for k, v in led.items() if not k.endswith("proposer")) / max(1, n_tasks), 5)}
    print(f"cost from the ledger: {json.dumps(out['ledger_cost'])}")
    if a.plain:
        pt, _, _ = load(Path(a.plain))
        out["plain"] = {str(w): hf([r for r in pt if w == "all" or r["window"] == w]) for w in wins + ["all"]}
        out["plain"]["cost_per_task"] = round(usage(pt, "executor") / max(1, len(pt)), 5)
        print(f"plain Haiku (arm R0, {Path(a.plain).name}, reused): [Hidden, FS, nH, nFS] by window {json.dumps(out['plain'])}")
    if a.p0:
        _, ps, _ = load(Path(a.p0))
        p0 = next(iter(ps.values()), [])
        out["early"] = {"plain_first36": pct([r["score"] for r in p0[:36]]), "plain_first10": pct([r["score"] for r in p0[:10]]),
                        "r3p_first36": [pct([r["score"] for r in serving[rep][:36]]) for rep in reps if serving.get(rep)],
                        "r3p_first10": [pct([r["score"] for r in serving[rep][:10]]) for rep in reps if serving.get(rep)]}
        print(f"early window 0 (served requests 1-36 / 1-10, all categories): {json.dumps(out['early'])}")
    if LEADERBOARD.exists():
        dom, lvl = a.scenario.split("_")
        col = f"{dom}_H_{lvl.upper()}"
        rows = [r for r in csv.DictReader(LEADERBOARD.open()) if r.get(col) not in (None, "")]
        fcol = col.replace("_H_", "_F_")
        pub = [{"model": r["model"], "method": r["method"], "hidden": float(r[col]), "fs": float(r[fcol])}
               for r in rows if r["method"] not in ("Oracle", "Blind")]   # Oracle is told the policy; Blind = no learning
        best = {}
        for x in pub:
            if x["model"] not in best or x["hidden"] > best[x["model"]]["hidden"]:
                best[x["model"]] = x
        out["published_not_comparable"] = {"best_method_per_model": sorted(best.values(), key=lambda x: -x["hidden"]),
                                           "blind": [{"model": r["model"], "hidden": float(r[col]), "fs": float(r[fcol])}
                                                     for r in rows if r["method"] == "Blind"]}
        print(f"published rows ({col} / {fcol}; best learning method per model; other models and a method interface "
              f"without tools or code execution: NOT comparable): {json.dumps(out['published_not_comparable']['best_method_per_model'])}")
    (d / "synth2_report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
